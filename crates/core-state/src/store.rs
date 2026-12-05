//! SQLite store (rusqlite, bundled): `scripts` + `recordings` tables with CRUD.
//!
//! Schema matches PROMPT.md exactly. M2 extends queries; M1 guarantees the
//! tables, the CRUD surface, and tests.

use parking_lot::Mutex;
use rusqlite::{params, Connection, OptionalExtension};

/// Words-per-minute baseline used for read-time estimates.
pub const READ_WPM: f32 = 145.0;

/// One saved teleprompter script.
#[derive(Debug, Clone, PartialEq)]
pub struct Script {
    pub id: String,
    pub title: String,
    pub body: String,
    pub created_at: i64,
    pub updated_at: i64,
}

impl Script {
    /// Live word counter for the Tab1 sidebar / editor.
    pub fn word_count(&self) -> usize {
        self.body.split_whitespace().count()
    }

    /// Estimated read time at 145 WPM, in seconds (fractional).
    pub fn read_seconds(&self) -> f32 {
        self.word_count() as f32 / READ_WPM * 60.0
    }
}

/// One recording session (raw + optional mastered file).
#[derive(Debug, Clone, PartialEq)]
pub struct Recording {
    pub id: i64,
    pub script_id: Option<String>,
    pub raw_path: String,
    pub mastered_path: Option<String>,
    pub duration_ms: i64,
    pub created_at: i64,
}

/// Thread-safe SQLite store.
pub struct Store {
    conn: Mutex<Connection>,
}

impl Store {
    /// Open (or create) the database file, creating tables if needed.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let conn = Connection::open(path).map_err(|e| e.to_string())?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// In-memory database (tests and ephemeral use).
    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory().map_err(|e| e.to_string())?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<(), String> {
        let conn = self.conn.lock();
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS scripts(
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS recordings(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                script_id TEXT REFERENCES scripts(id) ON DELETE SET NULL,
                raw_path TEXT NOT NULL,
                mastered_path TEXT,
                duration_ms INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            );",
        )
        .map_err(|e| e.to_string())
    }

    fn now_ms() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    fn new_id(prefix: &str) -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CTR: AtomicU64 = AtomicU64::new(0);
        let n = CTR.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{}_{n}", Self::now_ms())
    }

    // ---- scripts ----

    pub fn create_script(&self, title: &str, body: &str) -> Result<Script, String> {
        let now = Self::now_ms();
        let script = Script {
            id: Self::new_id("scr"),
            title: title.to_string(),
            body: body.to_string(),
            created_at: now,
            updated_at: now,
        };
        self.conn
            .lock()
            .execute(
                "INSERT INTO scripts(id,title,body,created_at,updated_at) VALUES(?,?,?,?,?)",
                params![script.id, script.title, script.body, script.created_at, script.updated_at],
            )
            .map_err(|e| e.to_string())?;
        Ok(script)
    }

    pub fn get_script(&self, id: &str) -> Result<Option<Script>, String> {
        self.conn
            .lock()
            .query_row(
                "SELECT id,title,body,created_at,updated_at FROM scripts WHERE id=?",
                params![id],
                |row| {
                    Ok(Script {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        body: row.get(2)?,
                        created_at: row.get(3)?,
                        updated_at: row.get(4)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())
    }

    pub fn list_scripts(&self) -> Result<Vec<Script>, String> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare("SELECT id,title,body,created_at,updated_at FROM scripts ORDER BY updated_at DESC")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| {
                Ok(Script {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    body: row.get(2)?,
                    created_at: row.get(3)?,
                    updated_at: row.get(4)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }

    pub fn update_script(&self, id: &str, title: &str, body: &str) -> Result<bool, String> {
        let n = self
            .conn
            .lock()
            .execute(
                "UPDATE scripts SET title=?, body=?, updated_at=? WHERE id=?",
                params![title, body, Self::now_ms(), id],
            )
            .map_err(|e| e.to_string())?;
        Ok(n == 1)
    }

    pub fn delete_script(&self, id: &str) -> Result<bool, String> {
        let n = self
            .conn
            .lock()
            .execute("DELETE FROM scripts WHERE id=?", params![id])
            .map_err(|e| e.to_string())?;
        Ok(n == 1)
    }

    // ---- recordings ----

    pub fn insert_recording(
        &self,
        script_id: Option<&str>,
        raw_path: &str,
        duration_ms: i64,
    ) -> Result<Recording, String> {
        let now = Self::now_ms();
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO recordings(script_id,raw_path,mastered_path,duration_ms,created_at) VALUES(?,?,NULL,?,?)",
            params![script_id, raw_path, duration_ms, now],
        )
        .map_err(|e| e.to_string())?;
        let id = conn.last_insert_rowid();
        Ok(Recording {
            id,
            script_id: script_id.map(str::to_string),
            raw_path: raw_path.to_string(),
            mastered_path: None,
            duration_ms,
            created_at: now,
        })
    }

    pub fn set_mastered_path(&self, id: i64, mastered_path: &str) -> Result<bool, String> {
        let n = self
            .conn
            .lock()
            .execute(
                "UPDATE recordings SET mastered_path=? WHERE id=?",
                params![mastered_path, id],
            )
            .map_err(|e| e.to_string())?;
        Ok(n == 1)
    }

    pub fn list_recordings(&self) -> Result<Vec<Recording>, String> {
        let conn = self.conn.lock();
        let mut stmt = conn
            .prepare("SELECT id,script_id,raw_path,mastered_path,duration_ms,created_at FROM recordings ORDER BY created_at DESC")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| {
                Ok(Recording {
                    id: row.get(0)?,
                    script_id: row.get(1)?,
                    raw_path: row.get(2)?,
                    mastered_path: row.get(3)?,
                    duration_ms: row.get(4)?,
                    created_at: row.get(5)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(|e| e.to_string())?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_body() -> &'static str {
        "Welcome to Lenspeak. This is a short test script with exactly twelve words total here."
    }

    #[test]
    fn script_crud_round_trip() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_script("Demo", sample_body()).unwrap();
        assert_eq!(s.word_count(), 15);
        assert!((s.read_seconds() - 15.0 / READ_WPM * 60.0).abs() < 1e-3);

        let got = store.get_script(&s.id).unwrap().expect("script missing");
        assert_eq!(got, s);

        assert!(store.update_script(&s.id, "Demo 2", "one two three").unwrap());
        let got = store.get_script(&s.id).unwrap().unwrap();
        assert_eq!(got.title, "Demo 2");
        assert_eq!(got.word_count(), 3);

        let list = store.list_scripts().unwrap();
        assert_eq!(list.len(), 1);

        assert!(store.delete_script(&s.id).unwrap());
        assert!(store.get_script(&s.id).unwrap().is_none());
        assert!(!store.delete_script(&s.id).unwrap());
    }

    #[test]
    fn recordings_link_to_scripts() {
        let store = Store::open_in_memory().unwrap();
        let s = store.create_script("T", "hello world").unwrap();
        let r = store
            .insert_recording(Some(&s.id), "/tmp/raw.mp4", 3_000)
            .unwrap();
        assert_eq!(r.script_id.as_deref(), Some(s.id.as_str()));
        assert!(r.mastered_path.is_none());

        assert!(store.set_mastered_path(r.id, "/tmp/master.mp4").unwrap());
        let list = store.list_recordings().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].mastered_path.as_deref(), Some("/tmp/master.mp4"));

        // Recording without a script (free record) is allowed.
        store.insert_recording(None, "/tmp/raw2.mp4", 1_000).unwrap();
        assert_eq!(store.list_recordings().unwrap().len(), 2);
    }

    #[test]
    fn file_backed_store_persists() {
        let path = std::env::temp_dir().join("lenspeak_m1_store_test.sqlite");
        std::fs::remove_file(&path).ok();
        let id = {
            let store = Store::open(&path).unwrap();
            store.create_script("Persist", "a b c").unwrap().id
        };
        let store = Store::open(&path).unwrap();
        assert!(store.get_script(&id).unwrap().is_some());
        std::fs::remove_file(&path).ok();
    }
}
