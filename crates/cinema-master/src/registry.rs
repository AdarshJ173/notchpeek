//! Model registry + streaming downloader.
//!
//! Safety rule (M5 keeps this): [`ModelRegistry::download`] refuses any
//! entry whose `verified` flag is false. M5 flips entries to verified only
//! after checking the URL out-of-band. Nothing downloads from an unverified
//! URL, ever.

use std::path::{Path, PathBuf};

/// One ONNX (or weight) asset needed by a pipeline stage.
#[derive(Debug, Clone)]
pub struct ModelEntry {
    /// Stable key, also the on-disk file name stem.
    pub name: &'static str,
    /// Pipeline stage that needs it (e.g. `"vad"`, `"superres-span"`).
    pub stage: &'static str,
    /// Direct download URL. `None` until M5 verifies and fills it in.
    pub url: Option<&'static str>,
    /// Expected file size in bytes, if known (used to skip re-download).
    pub size_bytes: Option<u64>,
    /// Set ONLY after the URL was verified out-of-band by a human/agent.
    pub verified: bool,
}

impl ModelEntry {
    pub fn file_name(&self) -> String {
        format!("{}.onnx", self.name)
    }
}

/// Registry of every model the mastering pipeline may need.
#[derive(Debug, Clone)]
pub struct ModelRegistry {
    entries: Vec<ModelEntry>,
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self {
            entries: vec![
                ModelEntry {
                    name: "silero_vad_v5",
                    stage: "vad",
                    url: None,
                    size_bytes: None,
                    verified: false,
                },
                ModelEntry {
                    name: "moonshine_tiny",
                    stage: "asr",
                    url: None,
                    size_bytes: None,
                    verified: false,
                },
                ModelEntry {
                    name: "deepfilternet3",
                    stage: "audio-master",
                    url: None,
                    size_bytes: None,
                    verified: false,
                },
                ModelEntry {
                    name: "span_x2",
                    stage: "superres",
                    url: None,
                    size_bytes: None,
                    verified: false,
                },
                ModelEntry {
                    name: "ultraface_scrfd",
                    stage: "face-recovery",
                    url: None,
                    size_bytes: None,
                    verified: false,
                },
            ],
        }
    }
}

impl ModelRegistry {
    pub fn entries(&self) -> &[ModelEntry] {
        &self.entries
    }

    /// `<data_dir>/lenspeak/models`, created on demand.
    pub fn data_dir() -> Result<PathBuf, String> {
        let dir = directories::ProjectDirs::from("com", "lenspeak", "Lenspeak")
            .map(|d| d.data_dir().join("models"))
            .ok_or_else(|| "no user data dir".to_string())?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Ok(dir)
    }

    /// On-disk path for `name` (download target / load source).
    pub fn model_path(name: &str) -> Result<PathBuf, String> {
        Ok(Self::data_dir()?.join(format!("{name}.onnx")))
    }

    /// Is `name` present on disk with the expected size (when known)?
    pub fn is_ready(&self, name: &str) -> bool {
        let entry = match self.entries.iter().find(|e| e.name == name) {
            Some(e) => e,
            None => return false,
        };
        let path = match Self::model_path(name) {
            Ok(p) => p,
            Err(_) => return false,
        };
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(_) => return false,
        };
        match entry.size_bytes {
            Some(n) => meta.len() == n,
            None => meta.len() > 0,
        }
    }

    /// Stream-download a VERIFIED entry with progress + atomic rename.
    /// Refuses unverified or URL-less entries with a clear error.
    pub async fn download(
        &self,
        name: &str,
        on_progress: impl Fn(u64, Option<u64>),
    ) -> Result<PathBuf, String> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| format!("unknown model {name:?}"))?;
        if !entry.verified {
            return Err(format!(
                "model {name:?} is not verified yet (M5 must verify its URL first)"
            ));
        }
        let url = entry
            .url
            .ok_or_else(|| format!("model {name:?} has no URL yet"))?;
        let dest = Self::model_path(name)?;
        download_to_temp(url, &dest, on_progress).await?;
        Ok(dest)
    }
}

/// Stream `url` to `dest` via a `.part` temp file, then atomically rename.
/// `on_progress(downloaded_bytes, total_bytes_if_known)`.
pub async fn download_to_temp(
    url: &str,
    dest: &Path,
    on_progress: impl Fn(u64, Option<u64>),
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| e.to_string())?;
    }
    let tmp = dest.with_extension("part");
    let resp = reqwest::get(url).await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("download failed: HTTP {}", resp.status()));
    }
    let total = resp.content_length();
    let mut file = tokio::fs::File::create(&tmp)
        .await
        .map_err(|e| e.to_string())?;
    let mut downloaded = 0u64;
    let mut resp = resp;
    use tokio::io::AsyncWriteExt as _;
    loop {
        let chunk = resp.chunk().await.map_err(|e| e.to_string())?;
        match chunk {
            Some(bytes) => {
                file.write_all(&bytes).await.map_err(|e| e.to_string())?;
                downloaded += bytes.len() as u64;
                on_progress(downloaded, total);
            }
            None => break,
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    tokio::fs::rename(&tmp, dest).await.map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_lists_expected_stages() {
        let reg = ModelRegistry::default();
        let names: Vec<_> = reg.entries().iter().map(|e| e.name).collect();
        for want in ["silero_vad_v5", "moonshine_tiny", "deepfilternet3", "span_x2"] {
            assert!(names.contains(&want), "missing {want}");
        }
        // Nothing is trusted by default.
        assert!(reg.entries().iter().all(|e| !e.verified));
    }

    #[test]
    fn download_refuses_unverified_entries() {
        let reg = ModelRegistry::default();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt
            .block_on(reg.download("silero_vad_v5", |_, _| {}))
            .expect_err("unverified download must fail");
        assert!(err.contains("not verified"), "{err}");
    }

    #[test]
    fn model_path_lives_under_models_dir() {
        let p = ModelRegistry::model_path("probe").unwrap();
        assert!(p.ends_with("models/probe.onnx"), "{p:?}");
        assert!(p.parent().unwrap().exists());
    }
}
