//! Shared ONNX model directory helpers.
//!
//! Additive M2 helper: both `speech-align` (Silero VAD, streaming ASR) and
//! `cinema-master` (M5 mastering models) resolve `<data_dir>/lenspeak/models`
//! from here so the path logic lives in exactly one place. Model binaries
//! themselves are never committed (`*.onnx` is git-ignored).

use std::path::{Path, PathBuf};

/// Candidate filenames for the Silero VAD v5 ONNX model, in probe order.
pub const SILERO_VAD_CANDIDATES: [&str; 2] =
    ["silero-vad-v5.onnx", "silero_vad_v5.onnx"];

/// Candidate filenames for the streaming ASR ONNX model, in probe order
/// (Moonshine tiny preferred, Sherpa zipformer accepted).
pub const ASR_MODEL_CANDIDATES: [&str; 3] = [
    "moonshine-tiny.onnx",
    "asr-moonshine-tiny.onnx",
    "zipformer.onnx",
];

/// `<data_dir>/lenspeak/models` (e.g. `~/.local/share/lenspeak/models`).
/// Returns `None` when the OS gives no data dir.
pub fn model_dir() -> Option<PathBuf> {
    directories::ProjectDirs::from("com", "lenspeak", "Lenspeak")
        .map(|d| d.data_dir().join("models"))
}

/// Ensure the model directory exists, creating parents as needed.
pub fn ensure_model_dir() -> Result<PathBuf, String> {
    let dir = model_dir().ok_or_else(|| "no OS data dir for model storage".to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    Ok(dir)
}

/// First existing `dir/candidate`, or `None` when no candidate is present.
/// Never touches the network; pure filesystem probing.
pub fn find_model_in(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(|c| dir.join(c))
        .find(|p| p.is_file())
}

/// First existing model file under [`model_dir`], or `None`.
pub fn find_model(candidates: &[&str]) -> Option<PathBuf> {
    model_dir().and_then(|d| find_model_in(&d, candidates))
}

/// Where to look for `candidates`, for "model missing" diagnostics.
/// Always returns at least one path (even when the dir does not exist yet).
pub fn searched_paths(candidates: &[&str]) -> Vec<PathBuf> {
    match model_dir() {
        Some(d) => candidates.iter().map(|c| d.join(c)).collect(),
        None => candidates.iter().map(PathBuf::from).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_dir_ends_with_lenspeak_models() {
        let dir = model_dir().expect("test host must provide a data dir");
        assert!(
            dir.ends_with(Path::new("lenspeak/models")),
            "unexpected model dir: {}",
            dir.display()
        );
    }

    #[test]
    fn find_model_in_empty_dir_returns_none() {
        let tmp = std::env::temp_dir().join("lenspeak_m2_model_probe_empty");
        std::fs::create_dir_all(&tmp).unwrap();
        assert_eq!(find_model_in(&tmp, &SILERO_VAD_CANDIDATES), None);
        assert_eq!(find_model_in(&tmp, &ASR_MODEL_CANDIDATES), None);
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn find_model_in_prefers_first_candidate() {
        let tmp = std::env::temp_dir().join("lenspeak_m2_model_probe_full");
        std::fs::create_dir_all(&tmp).unwrap();
        for c in SILERO_VAD_CANDIDATES {
            std::fs::write(tmp.join(c), b"fake").unwrap();
        }
        let found = find_model_in(&tmp, &SILERO_VAD_CANDIDATES).unwrap();
        assert_eq!(found, tmp.join(SILERO_VAD_CANDIDATES[0]));
        std::fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn searched_paths_cover_every_candidate() {
        let paths = searched_paths(&ASR_MODEL_CANDIDATES);
        assert_eq!(paths.len(), ASR_MODEL_CANDIDATES.len());
    }
}
