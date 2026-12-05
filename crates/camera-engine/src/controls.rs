//! UVC camera controls: capability query + spec-default application.
//!
//! Linux path uses `v4l` directly. Unsupported controls are ignored
//! gracefully (returned as per-control `Err`, never a panic, never fatal).
//! The Windows path (nokhwa/MediaFoundation) is `cfg`-gated: without the
//! MediaFoundation control surface it reports each control as unsupported
//! instead of pretending to apply it.

/// V4L2 control IDs (from `videodev2.h`; stable UVC ABI).
pub const CID_SHARPNESS: u32 = 0x0098_091b;
pub const CID_AUTO_WHITE_BALANCE: u32 = 0x0098_090c;
pub const CID_WHITE_BALANCE_TEMPERATURE: u32 = 0x0098_091a;
pub const CID_GAIN: u32 = 0x0098_0913;
pub const CID_EXPOSURE_AUTO: u32 = 0x009a_0901;
pub const CID_EXPOSURE_ABSOLUTE: u32 = 0x009a_0902;

/// `V4L2_CID_EXPOSURE_AUTO` menu values.
pub const EXPOSURE_AUTO: i64 = 0;
pub const EXPOSURE_MANUAL: i64 = 1;

/// Min/max/default/step of one control, as reported by the device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlCaps {
    pub id: u32,
    pub name: String,
    pub minimum: i64,
    pub maximum: i64,
    pub step: u64,
    pub default: i64,
}

impl ControlCaps {
    /// Clamp a desired value into `[minimum, maximum]`, snapped down to step.
    pub fn clamp(&self, want: i64) -> i64 {
        let mut v = want.clamp(self.minimum, self.maximum);
        if self.step > 1 {
            let span = v - self.minimum;
            v = self.minimum + span / self.step as i64 * self.step as i64;
        }
        v
    }
}

/// Desired UVC state. `None` means "leave the device default alone".
#[derive(Debug, Clone, Default)]
pub struct UvcSettings {
    pub sharpness: Option<i32>,
    /// `Some(true)` = automatic exposure, `Some(false)` = manual + absolute.
    pub auto_exposure: Option<bool>,
    pub exposure_absolute: Option<i32>,
    /// `Some(true)` = automatic white balance.
    pub auto_white_balance: Option<bool>,
    pub white_balance_temperature: Option<u32>,
    pub gain: Option<i32>,
}

impl UvcSettings {
    /// The spec defaults: firmware sharpness forced to 0, everything else
    /// left on automatic.
    pub fn spec_defaults() -> Self {
        Self {
            sharpness: Some(0),
            auto_exposure: Some(true),
            exposure_absolute: None,
            auto_white_balance: Some(true),
            white_balance_temperature: None,
            gain: None,
        }
    }
}

/// Query `(min, max, default)` for the six spec controls.
///
/// Each control is queried by ID directly: `v4l`'s blanket
/// `query_controls()` enumeration hits an unmapped compound control type on
/// this camera and panics inside the crate, so enumeration is avoided.
/// Absent controls are simply missing from the map (graceful). The outer
/// `Err` only fires when the device itself cannot be opened at all.
#[cfg(target_os = "linux")]
pub fn query_control_caps(
    index: usize,
) -> Result<std::collections::HashMap<u32, ControlCaps>, String> {
    use std::ffi::CStr;
    use v4l::v4l_sys::v4l2_query_ext_ctrl;
    use v4l::v4l2::vidioc::VIDIOC_QUERY_EXT_CTRL;

    const IDS: [u32; 6] = [
        CID_SHARPNESS,
        CID_AUTO_WHITE_BALANCE,
        CID_WHITE_BALANCE_TEMPERATURE,
        CID_EXPOSURE_AUTO,
        CID_EXPOSURE_ABSOLUTE,
        CID_GAIN,
    ];

    let dev = v4l::Device::new(index).map_err(|e| format!("v4l open {index}: {e}"))?;
    let mut out = std::collections::HashMap::new();
    for id in IDS {
        let mut query: v4l2_query_ext_ctrl = unsafe { std::mem::zeroed() };
        query.id = id;
        // SAFETY: QUERY_EXT_CTRL with a single ID only reads the struct.
        let rc = unsafe {
            v4l::v4l2::ioctl(
                dev.handle().fd(),
                VIDIOC_QUERY_EXT_CTRL,
                &mut query as *mut _ as *mut std::os::raw::c_void,
            )
        };
        if rc.is_err() {
            continue; // EINVAL here = control unsupported: skip gracefully.
        }
        let name = unsafe {
            CStr::from_ptr(query.name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        out.insert(
            id,
            ControlCaps {
                id,
                name,
                minimum: query.minimum,
                maximum: query.maximum,
                step: query.step as u64,
                default: query.default_value,
            },
        );
    }
    Ok(out)
}

#[cfg(not(target_os = "linux"))]
pub fn query_control_caps(
    index: usize,
) -> Result<std::collections::HashMap<u32, ControlCaps>, String> {
    let _ = index;
    Err("UVC control query is Linux-only in this build".to_string())
}

/// Apply `settings` to device `index`.
///
/// Returns one `(control_name, result)` per requested control; unsupported
/// controls come back as `Err` entries and do not abort the rest.
#[cfg(target_os = "linux")]
pub fn apply_uvc_settings(index: usize, settings: &UvcSettings) -> Vec<(String, Result<(), String>)> {
    use v4l::control::{Control, Value};

    let dev = match v4l::Device::new(index) {
        Ok(d) => d,
        Err(e) => {
            return vec![("device".to_string(), Err(format!("v4l open {index}: {e}")))];
        }
    };
    // Order matters: mode switches (auto exposure / auto WB) go first so
    // the subsequent absolute values are accepted by the firmware.
    let mut queue: Vec<(String, u32, Value)> = Vec::new();
    if let Some(auto) = settings.auto_exposure {
        queue.push((
            "exposure_auto".to_string(),
            CID_EXPOSURE_AUTO,
            Value::Integer(if auto { EXPOSURE_AUTO } else { EXPOSURE_MANUAL }),
        ));
    }
    if let Some(auto) = settings.auto_white_balance {
        queue.push((
            "white_balance_automatic".to_string(),
            CID_AUTO_WHITE_BALANCE,
            Value::Boolean(auto),
        ));
    }
    if let Some(v) = settings.exposure_absolute {
        queue.push((
            "exposure_time_absolute".to_string(),
            CID_EXPOSURE_ABSOLUTE,
            Value::Integer(i64::from(v)),
        ));
    }
    if let Some(v) = settings.white_balance_temperature {
        queue.push((
            "white_balance_temperature".to_string(),
            CID_WHITE_BALANCE_TEMPERATURE,
            Value::Integer(i64::from(v)),
        ));
    }
    if let Some(v) = settings.sharpness {
        queue.push((
            "sharpness".to_string(),
            CID_SHARPNESS,
            Value::Integer(i64::from(v)),
        ));
    }
    if let Some(v) = settings.gain {
        queue.push(("gain".to_string(), CID_GAIN, Value::Integer(i64::from(v))));
    }

    queue
        .into_iter()
        .map(|(name, id, value)| {
            let result = dev
                .set_control(Control { id, value })
                .map_err(|e| format!("{name}: {e}"));
            (name, result)
        })
        .collect()
}

/// Non-Linux builds: every requested control reports "unsupported" instead
/// of silently succeeding. The Windows MediaFoundation control surface lives
/// here when this crate is built for Windows with the nokhwa backend.
#[cfg(not(target_os = "linux"))]
pub fn apply_uvc_settings(index: usize, settings: &UvcSettings) -> Vec<(String, Result<(), String>)> {
    let _ = index;
    let mut out = Vec::new();
    let push = |out: &mut Vec<(String, Result<(), String>)>, name: &str, set: bool| {
        if set {
            out.push((
                name.to_string(),
                Err("UVC controls unsupported on this platform build".to_string()),
            ));
        }
    };
    push(&mut out, "exposure_auto", settings.auto_exposure.is_some());
    push(
        &mut out,
        "white_balance_automatic",
        settings.auto_white_balance.is_some(),
    );
    push(
        &mut out,
        "exposure_time_absolute",
        settings.exposure_absolute.is_some(),
    );
    push(
        &mut out,
        "white_balance_temperature",
        settings.white_balance_temperature.is_some(),
    );
    push(&mut out, "sharpness", settings.sharpness.is_some());
    push(&mut out, "gain", settings.gain.is_some());
    out
}

/// Apply [`UvcSettings::spec_defaults`] and report per-control results.
pub fn apply_spec_defaults(index: usize) -> Vec<(String, Result<(), String>)> {
    apply_uvc_settings(index, &UvcSettings::spec_defaults())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_respects_bounds_and_step() {
        let caps = ControlCaps {
            id: CID_WHITE_BALANCE_TEMPERATURE,
            name: "wb".to_string(),
            minimum: 2800,
            maximum: 6500,
            step: 10,
            default: 4600,
        };
        assert_eq!(caps.clamp(4603), 4600);
        assert_eq!(caps.clamp(100), 2800);
        assert_eq!(caps.clamp(99999), 6500);
        assert_eq!(caps.clamp(4600), 4600);
    }

    #[test]
    fn spec_defaults_force_sharpness_zero() {
        let s = UvcSettings::spec_defaults();
        assert_eq!(s.sharpness, Some(0));
        assert_eq!(s.auto_exposure, Some(true));
        assert_eq!(s.auto_white_balance, Some(true));
    }

    #[test]
    fn unknown_index_is_graceful_not_panic() {
        // Device 9999 cannot exist; both entry points must return errors,
        // never panic. On non-Linux this is the platform error — still Err.
        let caps = query_control_caps(9999);
        assert!(caps.is_err(), "expected Err, got {caps:?}");
        let applied = apply_uvc_settings(9999, &UvcSettings::spec_defaults());
        assert!(!applied.is_empty());
        assert!(applied.iter().all(|(_, r)| r.is_err()));
    }

    /// Live control test on the real ASUS webcam. Skips without hardware.
    /// Verifies the exact controls HOST.md promised, forces sharpness to 0
    /// (spec default), then restores the firmware default.
    #[cfg(target_os = "linux")]
    #[test]
    fn live_asus_controls_match_host_audit() {
        let caps = match query_control_caps(0) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("SKIP live_asus_controls_match_host_audit: {e}");
                return;
            }
        };
        for (id, lo, hi) in [
            (CID_SHARPNESS, 0, 100),
            (CID_WHITE_BALANCE_TEMPERATURE, 2800, 6500),
            (CID_GAIN, 0, 128),
        ] {
            let c = caps
                .get(&id)
                .unwrap_or_else(|| panic!("control {id:#x} missing; have {:?}", caps.keys()));
            eprintln!(
                "{}: min={} max={} default={} step={}",
                c.name, c.minimum, c.maximum, c.default, c.step
            );
            assert_eq!((c.minimum, c.maximum), (lo, hi), "range drift on {}", c.name);
        }
        let sharp = &caps[&CID_SHARPNESS];
        assert_eq!(sharp.default, 50, "firmware default moved");
        assert!(sharp.clamp(0) == 0, "spec sharpness=0 outside range?!");

        // Apply sharpness=0, verify via readback, restore default.
        let dev = v4l::Device::new(0).expect("open video0");
        let before = dev.control(CID_SHARPNESS).expect("read sharpness").value;
        eprintln!("sharpness before: {before:?}");
        let results = apply_uvc_settings(
            0,
            &UvcSettings {
                sharpness: Some(0),
                ..UvcSettings::default()
            },
        );
        assert!(
            results.iter().all(|(_, r)| r.is_ok()),
            "sharpness apply failed: {results:?}"
        );
        let after = dev.control(CID_SHARPNESS).expect("readback sharpness").value;
        eprintln!("sharpness after: {after:?}");
        assert_eq!(
            after,
            v4l::control::Value::Integer(0),
            "sharpness=0 did not stick"
        );
        // Restore whatever was there before the test.
        if let v4l::control::Value::Integer(v) = before {
            let _ = dev.set_control(v4l::control::Control {
                id: CID_SHARPNESS,
                value: v4l::control::Value::Integer(v),
            });
        }
        let _ = (before, after);
    }
}
