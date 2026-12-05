//! Model registry + streaming downloader.
//!
//! Safety rule (kept from M1): [`ModelRegistry::download`] refuses any
//! entry whose `verified` flag is false. Every URL below was checked with an
//! HTTP range request (`curl -r 0-1`) before being added.
//!
//! Verified 2026-12-05 (all returned HTTP 206 + a stable `content-length`,
//! then full-downloaded to `/home/aaj7/scratch-m5b/models` with byte-exact
//! sizes, loaded in ort 2.0.0-rc.15, and run on real frames — see the
//! gated tests in `tests/models_real.rs` and the stage wiring in
//! [`crate::pipeline`]):
//! * Silero VAD v5 — snakers4/silero-vad `src/silero_vad/data/silero_vad.onnx`
//! * Moonshine tiny encoder/decoder — `onnx-community/moonshine-tiny-ONNX`
//! * Depth Anything V2 small — `onnx-community/depth-anything-v2-small`
//! * UltraFace RFB-640 — onnx/models (via media.githubusercontent.com; the
//!   raw URLs serve a Git-LFS pointer, the media URL serves the binary)
//! * SCRFD 2.5G — `RuteNL/SCRFD-face-detection-ONNX` (`2.5g_bnkps.onnx`)
//! * Real-ESRGAN x2 — `SceneWorks/real-esrgan-onnx` (`real_esrgan_x2.onnx`)
//! * GFPGAN v1.4 — `HowToSD/GFPGAN-ONNX` (`GFPGANv1.4.onnx`)
//! * CodeFormer — `bluefoxcreation/Codeformer-ONNX` (`codeformer.onnx`)
//! * DeepFilterNet3 enc/erb_dec/df_dec — `Alice-Sabrina-Ivy/deepfilternet3-onnx`
//! * Zero-DCE++ — `Hawkynt/photomanager-models` (`zero-dce-pp.onnx`, 51 927 B,
//!   single `input`->`enhanced` graph, dynamic HW; upstream code is
//!   Li-Chongyi/Zero-DCE_extension, marked research-only/CC BY-NC 4.0 —
//!   runtime download only, never bundled)
//! * RVM MobileNetV3 fp32 — `PeterL1n/RobustVideoMatting` v1.0.0 release
//!   asset `rvm_mobilenetv3_fp32.onnx` (14 975 696 B, opset 12; inputs
//!   `src`+`r1i..r4i`+`downsample_ratio`, outputs `fgr`+`pha`+`r1o..r4o`;
//!   GPL-3.0 — runtime download only, never bundled or linked in)
//! * SPAN x2 ch48 — `notaneimu/onnx-image-models` (`2x-spanx2-ch48.onnx`,
//!   1 659 067 B, batch-1 `image`->`output` 2x; author weights Apache-2.0)

use std::path::{Path, PathBuf};

/// Models the pipeline wants but for which NO verifiable public ONNX exists.
/// Empty right now: every previously dropped model (Zero-DCE++, RVM
/// MobileNetV3, SPAN x2) now has a verified public ONNX above, proven by a
/// real local inference run. Keep the constant (and its test) so a future
/// gap stays documented instead of silent.
pub const DROPPED_MODELS: &[(&str, &str)] = &[];

/// One ONNX (or weight) asset needed by a pipeline stage.
#[derive(Debug, Clone)]
pub struct ModelEntry {
    /// Stable key, also the on-disk file name stem.
    pub name: &'static str,
    /// Pipeline stage that needs it (e.g. `"vad"`, `"superres-span"`).
    pub stage: &'static str,
    /// Direct download URL. `None` until verified out-of-band.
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

fn entry(
    name: &'static str,
    stage: &'static str,
    url: &'static str,
    size_bytes: u64,
) -> ModelEntry {
    ModelEntry {
        name,
        stage,
        url: Some(url),
        size_bytes: Some(size_bytes),
        verified: true,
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
                entry(
                    "silero_vad_v5",
                    "vad",
                    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
                    2_204_103,
                ),
                entry(
                    "moonshine_tiny_encoder",
                    "asr",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/onnx/encoder_model.onnx",
                    30_882_331,
                ),
                entry(
                    "moonshine_tiny_decoder",
                    "asr",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/onnx/decoder_model_merged.onnx",
                    78_227_550,
                ),
                entry(
                    "depth_anything_v2_small",
                    "depth",
                    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
                    99_060_839,
                ),
                entry(
                    "ultraface_rfb640",
                    "face-detect",
                    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/ultraface/models/version-RFB-640.onnx",
                    1_588_012,
                ),
                entry(
                    "scrfd_2_5g",
                    "face-detect",
                    "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx",
                    3_291_737,
                ),
                entry(
                    "real_esrgan_x2",
                    "superres",
                    "https://huggingface.co/SceneWorks/real-esrgan-onnx/resolve/main/real_esrgan_x2.onnx",
                    67_073_434,
                ),
                entry(
                    "span_x2",
                    "superres",
                    "https://huggingface.co/notaneimu/onnx-image-models/resolve/main/2x-spanx2-ch48.onnx",
                    1_659_067,
                ),
                entry(
                    "zero_dce_pp",
                    "lowlight",
                    "https://huggingface.co/Hawkynt/photomanager-models/resolve/main/zero-dce-pp.onnx",
                    51_927,
                ),
                entry(
                    "rvm_mobilenetv3",
                    "matting",
                    "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
                    14_975_696,
                ),
                entry(
                    "gfpgan_v14",
                    "face-restore",
                    "https://huggingface.co/HowToSD/GFPGAN-ONNX/resolve/main/GFPGANv1.4.onnx",
                    340_357_025,
                ),
                entry(
                    "codeformer",
                    "face-restore",
                    "https://huggingface.co/bluefoxcreation/Codeformer-ONNX/resolve/main/codeformer.onnx",
                    376_821_950,
                ),
                entry(
                    "deepfilternet3_enc",
                    "audio-master",
                    "https://huggingface.co/Alice-Sabrina-Ivy/deepfilternet3-onnx/resolve/main/enc.onnx",
                    1_954_042,
                ),
                entry(
                    "deepfilternet3_erb",
                    "audio-master",
                    "https://huggingface.co/Alice-Sabrina-Ivy/deepfilternet3-onnx/resolve/main/erb_dec.onnx",
                    3_292_397,
                ),
                entry(
                    "deepfilternet3_df",
                    "audio-master",
                    "https://huggingface.co/Alice-Sabrina-Ivy/deepfilternet3-onnx/resolve/main/df_dec.onnx",
                    3_340_803,
                ),
            ],
        }
    }
}

impl ModelRegistry {
    pub fn entries(&self) -> &[ModelEntry] {
        &self.entries
    }

    /// Look up one entry by name.
    pub fn entry(&self, name: &str) -> Option<&ModelEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Names of verified entries that are NOT ready on disk (for notices).
    pub fn missing_models(&self) -> Vec<&'static str> {
        self.entries
            .iter()
            .filter(|e| e.verified && !self.is_ready(e.name))
            .map(|e| e.name)
            .collect()
    }

    #[cfg(test)]
    pub fn push_for_test(&mut self, entry: ModelEntry) {
        self.entries.push(entry);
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
        match verify_size(&path, entry.size_bytes) {
            Ok(()) => true,
            Err(_) => false,
        }
    }

    /// Stream-download a VERIFIED entry with progress + resume + atomic rename.
    /// Refuses unverified or URL-less entries with a clear error. Verifies
    /// the final size when `size_bytes` is known.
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
                "model {name:?} is not verified yet (refusing to download)"
            ));
        }
        let url = entry
            .url
            .ok_or_else(|| format!("model {name:?} has no URL yet"))?;
        if !url.starts_with("https://") {
            return Err(format!("model {name:?} URL is not https: {url}"));
        }
        let dest = Self::model_path(name)?;
        download_to_temp(url, &dest, entry.size_bytes, on_progress).await?;
        Ok(dest)
    }
}

/// Check that `path` exists and (when `expected` is `Some`) has exactly the
/// expected byte length.
pub fn verify_size(path: &Path, expected: Option<u64>) -> Result<(), String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(n) = expected {
        if meta.len() != n {
            return Err(format!(
                "{}: size mismatch (got {}, want {n})",
                path.display(),
                meta.len()
            ));
        }
    }
    if meta.len() == 0 {
        return Err(format!("{}: empty file", path.display()));
    }
    Ok(())
}

/// Stream `url` to `dest` via a `.part` temp file, then atomically rename.
/// Resumes from an existing `.part` file with `Range` when the server honors
/// it, restarts otherwise. `on_progress(downloaded_bytes, total_bytes)`.
/// When `expected_size` is `Some`, the finished file must match it exactly.
pub async fn download_to_temp(
    url: &str,
    dest: &Path,
    expected_size: Option<u64>,
    on_progress: impl Fn(u64, Option<u64>),
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| e.to_string())?;
    }
    let tmp = dest.with_extension("part");
    let resume_from = tokio::fs::metadata(&tmp)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    let client = reqwest::Client::builder()
        .build()
        .map_err(|e| format!("http client: {e}"))?;
    let mut req = client.get(url);
    if resume_from > 0 {
        req = req.header("Range", format!("bytes={resume_from}-"));
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    let resumed = status.as_u16() == 206;
    if !status.is_success() && status.as_u16() != 416 {
        return Err(format!("download failed: HTTP {status} for {url}"));
    }
    // 416 (range past EOF) with a complete file on disk: verify + rename.
    if status.as_u16() == 416 && resume_from > 0 {
        verify_size(&tmp, expected_size)?;
        tokio::fs::rename(&tmp, dest)
            .await
            .map_err(|e| e.to_string())?;
        on_progress(resume_from, expected_size.or(Some(resume_from)));
        return Ok(());
    }
    let total = resp.content_length().map(|n| {
        if resumed {
            // Content-Length of a 206 reply covers only the remainder.
            n + resume_from
        } else {
            n
        }
    });
    if let (Some(t), Some(e)) = (total, expected_size) {
        if t != e {
            return Err(format!(
                "size advertisement mismatch for {url}: server says {t}, registry says {e}"
            ));
        }
    }

    let mut file = if resumed {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&tmp)
            .await
            .map_err(|e| e.to_string())?
    } else {
        tokio::fs::File::create(&tmp)
            .await
            .map_err(|e| e.to_string())?
    };
    let mut downloaded = if resumed { resume_from } else { 0 };
    on_progress(downloaded, total.or(expected_size));
    let mut resp = resp;
    use tokio::io::AsyncWriteExt as _;
    loop {
        let chunk = resp.chunk().await.map_err(|e| e.to_string())?;
        match chunk {
            Some(bytes) => {
                file.write_all(&bytes).await.map_err(|e| e.to_string())?;
                downloaded += bytes.len() as u64;
                on_progress(downloaded, total.or(expected_size));
            }
            None => break,
        }
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    verify_size(&tmp, expected_size)?;
    tokio::fs::rename(&tmp, dest)
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_lists_expected_stages() {
        let reg = ModelRegistry::default();
        let names: Vec<_> = reg.entries().iter().map(|e| e.name).collect();
        for want in [
            "silero_vad_v5",
            "moonshine_tiny_encoder",
            "moonshine_tiny_decoder",
            "deepfilternet3_enc",
            "deepfilternet3_erb",
            "deepfilternet3_df",
            "real_esrgan_x2",
            "span_x2",
            "zero_dce_pp",
            "rvm_mobilenetv3",
            "ultraface_rfb640",
            "scrfd_2_5g",
            "depth_anything_v2_small",
            "codeformer",
            "gfpgan_v14",
        ] {
            assert!(names.contains(&want), "missing {want}");
        }
    }

    #[test]
    fn every_entry_is_verified_https_with_a_size() {
        for e in ModelRegistry::default().entries() {
            assert!(e.verified, "{} not verified", e.name);
            let url = e.url.expect("verified entry without URL");
            assert!(url.starts_with("https://"), "{}: {url}", e.name);
            assert!(
                e.size_bytes.unwrap_or(0) > 0,
                "{} has no size for verification",
                e.name
            );
        }
    }

    #[test]
    fn formerly_dropped_models_are_now_verified() {
        // Zero-DCE++, RVM MobileNetV3, SPAN x2 each had "no public ONNX"
        // notes before; all three now have verified registry entries proven
        // by real local runs (see tests/models_real.rs). Nothing may sit in
        // both lists at once.
        assert!(DROPPED_MODELS.is_empty(), "{DROPPED_MODELS:?}");
        let reg = ModelRegistry::default();
        for want in ["span_x2", "rvm_mobilenetv3", "zero_dce_pp"] {
            let e = reg.entry(want).unwrap_or_else(|| panic!("{want} must be registered"));
            assert!(e.verified, "{want} must be verified");
            assert!(e.url.unwrap().starts_with("https://"));
            assert!(e.size_bytes.unwrap_or(0) > 0);
        }
    }

    #[test]
    fn download_refuses_unverified_entries() {
        let mut reg = ModelRegistry::default();
        reg.push_for_test(ModelEntry {
            name: "unverified_probe",
            stage: "test",
            url: Some("https://example.com/x.onnx"),
            size_bytes: None,
            verified: false,
        });
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt
            .block_on(reg.download("unverified_probe", |_, _| {}))
            .expect_err("unverified download must fail");
        assert!(err.contains("not verified"), "{err}");
    }

    #[test]
    fn download_refuses_non_https() {
        let mut reg = ModelRegistry::default();
        reg.push_for_test(ModelEntry {
            name: "plain_probe",
            stage: "test",
            url: Some("http://127.0.0.1:9/x.onnx"),
            size_bytes: None,
            verified: true,
        });
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt
            .block_on(reg.download("plain_probe", |_, _| {}))
            .expect_err("non-https download must fail");
        assert!(err.contains("https"), "{err}");
    }

    #[test]
    fn model_path_lives_under_models_dir() {
        let p = ModelRegistry::model_path("probe").unwrap();
        assert!(p.ends_with("models/probe.onnx"), "{p:?}");
        assert!(p.parent().unwrap().exists());
    }

    #[test]
    fn verify_size_rejects_mismatch_and_empty() {
        let dir = std::env::temp_dir().join("lenspeak-m5-regtest");
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("sized.bin");
        std::fs::write(&f, [1u8; 16]).unwrap();
        assert!(verify_size(&f, Some(16)).is_ok());
        assert!(verify_size(&f, Some(15)).is_err());
        assert!(verify_size(&dir.join("missing.bin"), Some(1)).is_err());
        let empty = dir.join("empty.bin");
        std::fs::write(&empty, []).unwrap();
        assert!(verify_size(&empty, None).is_err());
    }

    /// Minimal hermetic HTTP server: serves `payload` once per connection,
    /// honors a single `Range: bytes=N-` header with 206, else 200.
    fn serve_range_once(payload: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://127.0.0.1:{}/file.onnx", listener.local_addr().unwrap().port());
        // Expect up to two connections (fresh + resumed test flows call once
        // each; serve two so the resume test's second fetch works).
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut sock, _)) = listener.accept() else {
                    return;
                };
                let _ = sock.set_read_timeout(Some(Duration::from_secs(10)));
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") && head.len() < 8192 {
                    match sock.read(&mut byte) {
                        Ok(1) => head.push(byte[0]),
                        _ => break,
                    }
                }
                let head = String::from_utf8_lossy(&head);
                let start: usize = head
                    .lines()
                    .find_map(|l| {
                        l.strip_prefix("Range: bytes=")
                            .or_else(|| l.strip_prefix("range: bytes="))
                            .and_then(|v| {
                                v.trim().trim_end_matches('-').parse::<usize>().ok()
                            })
                    })
                    .unwrap_or(0)
                    .min(payload.len());
                let body = &payload[start..];
                let status = if start > 0 {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}",
                        payload.len() - 1,
                        payload.len()
                    )
                } else {
                    "HTTP/1.1 200 OK".to_string()
                };
                let _ = sock.write_all(
                    format!(
                        "{status}\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                );
                let _ = sock.write_all(body);
            }
        });
        (url, handle)
    }

    fn block_on<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(f)
    }

    #[test]
    fn downloader_streams_with_progress_and_atomic_rename() {
        let payload: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let (url, server) = serve_range_once(payload.clone());
        let dir = std::env::temp_dir().join("lenspeak-m5-dltest");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("full.onnx");
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        block_on(download_to_temp(
            &url,
            &dest,
            Some(payload.len() as u64),
            move |got, total| seen2.lock().unwrap().push((got, total)),
        ))
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        assert!(!dest.with_extension("part").exists(), ".part must be renamed");
        let seen = seen.lock().unwrap();
        assert!(!seen.is_empty(), "no progress events");
        assert_eq!(seen.last().unwrap().0, payload.len() as u64);
        assert!(
            seen.iter().all(|(_, t)| *t == Some(payload.len() as u64)),
            "total must be advertised: {seen:?}"
        );
        drop(server);
    }

    #[test]
    fn downloader_resumes_partial_files() {
        let payload: Vec<u8> = (0..200_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let (url, server) = serve_range_once(payload.clone());
        let dir = std::env::temp_dir().join("lenspeak-m5-resume");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("resume.onnx");
        // Simulate an interrupted earlier fetch: first half already on disk.
        std::fs::write(dest.with_extension("part"), &payload[..100_000]).unwrap();
        block_on(download_to_temp(
            &url,
            &dest,
            Some(payload.len() as u64),
            |_, _| {},
        ))
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        drop(server);
    }

    #[test]
    fn downloader_rejects_size_mismatch() {
        let payload: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let (url, server) = serve_range_once(payload.clone());
        let dir = std::env::temp_dir().join("lenspeak-m5-badsize");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("bad.onnx");
        let err = block_on(download_to_temp(&url, &dest, Some(999_999), |_, _| {}))
            .expect_err("size mismatch must fail");
        assert!(err.contains("mismatch"), "{err}");
        drop(server);
    }

    use std::time::Duration;
}
