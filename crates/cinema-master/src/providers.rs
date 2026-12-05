//! ONNX Runtime session management: execution-provider selection with a
//! guaranteed CPU fallback, and a VRAM-safe session builder (one session at
//! a time, dropped before the next stage allocates).
//!
//! Provider policy: CUDA first where usable, then DirectML on Windows, then
//! CPU. This build compiles only the CPU EP (no CUDA toolkit / DirectML SDK
//! on the host), so [`select_provider`] reports `CPUExecutionProvider` here
//! instead of crashing — exactly the "must not crash where CUDA is broken"
//! requirement. A CUDA-enabled build adds the CUDA EP to the preference list
//! without changing callers.

use std::path::Path;
use std::sync::OnceLock;

/// Global ORT environment, initialized once per process.
static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

/// Initialize (or reuse) the global ORT environment. Never panics; errors
/// are returned as strings.
pub fn ort_env() -> Result<ort::environment::Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("lenspeak-cinema")
        .build()
        .map_err(|e| format!("ort init: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(env)
}

/// Provider preference order for this platform (most preferred first).
pub fn preferred_provider_order() -> Vec<&'static str> {
    let mut order = Vec::new();
    #[cfg(target_os = "windows")]
    order.push("DmlExecutionProvider");
    #[cfg(not(target_os = "windows"))]
    order.push("CUDAExecutionProvider");
    order.push("CPUExecutionProvider");
    order
}

/// The provider that will actually be used by [`build_session`] in this
/// build: the first preference compiled in. CUDA/DirectML EPs are not
/// compiled into this build, so this is always CPU here — by design, since
/// the host's NVIDIA stack is broken (NVML driver/library mismatch).
pub fn select_provider() -> &'static str {
    // NOTE: if a future build enables ort's `cuda`/`directml` cargo
    // features, extend this to probe `ep::CUDA::is_available()` /
    // `ep::DirectML::is_available()` and fall through to CPU on failure.
    "CPUExecutionProvider"
}

/// Build one inference session for `model_path` on the selected provider.
/// One session per pipeline stage; the caller drops it before building the
/// next (VRAM-safe sequential execution). Missing/corrupt files produce
/// `Err`, never a panic.
pub fn build_session(model_path: &Path) -> Result<ort::session::Session, String> {
    let env = ort_env()?;
    ort::session::Session::builder(&env)
        .map_err(|e| format!("session builder: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| {
            format!(
                "ort session for {}: {e}",
                model_path.display()
            )
        })
}

/// `(name, dtype)` of every model input — used to validate an ONNX export's
/// layout before running it (DeepFilterNet3 shape probing).
pub fn describe_inputs(
    session: &ort::session::Session,
) -> Vec<(String, String)> {
    session
        .inputs()
        .iter()
        .map(|o| (o.name().to_string(), format!("{:?}", o.dtype())))
        .collect()
}

/// `(name, dtype)` of every model output.
pub fn describe_outputs(
    session: &ort::session::Session,
) -> Vec<(String, String)> {
    session
        .outputs()
        .iter()
        .map(|o| (o.name().to_string(), format!("{:?}", o.dtype())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_order_prefers_cpu_last() {
        let order = preferred_provider_order();
        assert_eq!(*order.last().unwrap(), "CPUExecutionProvider");
        assert!(order.len() >= 2, "{order:?}");
    }

    #[test]
    fn select_provider_is_cpu_on_this_host() {
        // The host's NVIDIA stack is broken, and this build has no CUDA EP:
        // selection must report CPU, not attempt CUDA and crash.
        assert_eq!(select_provider(), "CPUExecutionProvider");
    }

    #[test]
    fn ort_environment_initializes() {
        ort_env().unwrap();
    }

    #[test]
    fn missing_model_file_is_an_error_not_a_crash() {
        let err = build_session(Path::new("/nonexistent/lenspeak-probe.onnx"))
            .expect_err("missing file must fail cleanly");
        assert!(!err.is_empty());
    }

    #[test]
    fn corrupt_model_file_is_an_error_not_a_crash() {
        let dir = std::env::temp_dir().join("lenspeak-m5-ort");
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("corrupt.onnx");
        std::fs::write(&bad, b"this is not an onnx model").unwrap();
        let err = build_session(&bad).expect_err("garbage file must fail cleanly");
        assert!(!err.is_empty());
    }

    /// Layout probe for real DeepFilterNet3 exports. Runs only when
    /// `LENSPEAK_DF3_DIR` points at a directory holding `enc.onnx`,
    /// `erb_dec.onnx`, `df_dec.onnx` (e.g. the verified HF downloads);
    /// otherwise it passes trivially so CI stays hermetic.
    #[test]
    fn df3_layout_probe_when_models_present() {
        let dir = match std::env::var("LENSPEAK_DF3_DIR") {
            Ok(d) => d,
            Err(_) => return,
        };
        for f in ["enc.onnx", "erb_dec.onnx", "df_dec.onnx"] {
            let p = Path::new(&dir).join(f);
            let s = build_session(&p)
                .unwrap_or_else(|e| panic!("{} failed to load: {e}", p.display()));
            eprintln!("== {f} inputs:  {:?}", describe_inputs(&s));
            eprintln!("== {f} outputs: {:?}", describe_outputs(&s));
        }
    }
}
