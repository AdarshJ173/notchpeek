//! TOML application config, stored via [`directories`] (not hardcoded paths).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Scroll engine choice for the notch teleprompter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ScrollEngine {
    /// Word-locked streaming ASR alignment.
    #[default]
    VoiceLockedAsr,
    /// RMS voice-energy auto-scroll at calibrated WPM, gated by VAD.
    VoiceEnergyRms,
    /// Fixed manual words-per-minute scroll.
    ManualWpm,
}

/// Voice-reactive glow colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum GlowColor {
    #[default]
    Amber,
    Blue,
    Off,
}

/// Bokeh strength for the cinema preview / post-pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Bokeh {
    #[default]
    Off,
    #[serde(rename = "f2.8")]
    F28,
    #[serde(rename = "f1.8")]
    F18,
    #[serde(rename = "f1.4")]
    F14,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotchConfig {
    pub width: u32,
    pub height: u32,
    pub x_offset: i32,
    pub y_offset: i32,
    pub font_size: f32,
    pub line_spacing: f32,
    pub glow: GlowColor,
    pub scroll_engine: ScrollEngine,
    pub manual_wpm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UvcConfig {
    pub device_index: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub lock_auto_exposure: bool,
    pub exposure_absolute: i32,
    pub lock_auto_white_balance: bool,
    pub white_balance_kelvin: u32,
    /// Firmware sharpness; PROMPT default is 0.
    pub sharpness: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LookConfig {
    pub lut_name: String,
    pub bokeh: Bokeh,
    /// Face detail recovery blend, clamped 0.0..=0.35 by validation.
    pub face_detail_recovery: f32,
    /// Film grain amount, clamped 0.0..=0.05.
    pub film_grain: f32,
    pub screen_fill_brightness: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteringConfig {
    /// true = Cinema Post-Pass, false = Instant Live.
    pub cinema_post_pass: bool,
    pub super_res_2x: bool,
    pub audio_mastering: bool,
    pub target_lufs: f32,
    pub output_dir: PathBuf,
}

/// Whole-app config persisted as TOML.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub notch: NotchConfig,
    pub uvc: UvcConfig,
    pub look: LookConfig,
    pub mastering: MasteringConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            notch: NotchConfig {
                width: 380,
                height: 120,
                x_offset: 0,
                y_offset: 0,
                font_size: 22.0,
                line_spacing: 1.4,
                glow: GlowColor::Amber,
                scroll_engine: ScrollEngine::VoiceLockedAsr,
                manual_wpm: 145.0,
            },
            uvc: UvcConfig {
                device_index: 0,
                width: 1920,
                height: 1080,
                fps: 30,
                lock_auto_exposure: false,
                exposure_absolute: 156,
                lock_auto_white_balance: false,
                white_balance_kelvin: 5600,
                sharpness: 0,
            },
            look: LookConfig {
                lut_name: "clean_natural".to_string(),
                bokeh: Bokeh::Off,
                face_detail_recovery: 0.0,
                film_grain: 0.02,
                screen_fill_brightness: 0.8,
            },
            mastering: MasteringConfig {
                cinema_post_pass: true,
                super_res_2x: false,
                audio_mastering: true,
                target_lufs: -14.0,
                output_dir: default_output_dir(),
            },
        }
    }
}

impl AppConfig {
    /// Clamp user-controlled ranges to their hard limits. Returns true if
    /// anything was changed.
    pub fn validate(&mut self) -> bool {
        let mut fixed = false;
        let cl = |v: &mut f32, lo: f32, hi: f32, fixed: &mut bool| {
            let c = v.clamp(lo, hi);
            if (*v - c).abs() > f32::EPSILON {
                *v = c;
                *fixed = true;
            }
        };
        cl(
            &mut self.look.face_detail_recovery,
            0.0,
            0.35,
            &mut fixed,
        );
        cl(&mut self.look.film_grain, 0.0, 0.05, &mut fixed);
        cl(
            &mut self.look.screen_fill_brightness,
            0.0,
            1.0,
            &mut fixed,
        );
        self.notch.width = self.notch.width.clamp(300, 460);
        fixed
    }

    /// Standard config file path: `<config_dir>/lenspeak/config.toml`.
    pub fn file_path() -> Option<PathBuf> {
        directories::ProjectDirs::from("com", "lenspeak", "Lenspeak")
            .map(|d| d.config_dir().join("config.toml"))
    }

    /// Load from disk, or fall back to defaults when missing/unparseable.
    /// The path is returned alongside so callers can save back to it.
    pub fn load_or_default() -> (Self, Option<PathBuf>) {
        let path = Self::file_path();
        let cfg = path
            .as_ref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| toml::from_str::<AppConfig>(&s).ok())
            .unwrap_or_default();
        (cfg, path)
    }

    /// Persist to `path` (parents created as needed).
    pub fn save_to(&self, path: &std::path::Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = toml::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| e.to_string())
    }
}

fn default_output_dir() -> PathBuf {
    directories::UserDirs::new()
        .map(|u| u.video_dir().unwrap_or_else(|| u.home_dir()).join("Lenspeak"))
        .unwrap_or_else(|| PathBuf::from("lenspeak_out"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_spec() {
        let cfg = AppConfig::default();
        assert_eq!((cfg.notch.width, cfg.notch.height), (380, 120));
        assert_eq!(cfg.uvc.sharpness, 0);
        assert_eq!(cfg.look.lut_name, "clean_natural");
        assert_eq!(cfg.mastering.target_lufs, -14.0);
        // Defaults are already valid: nothing needs fixing.
        assert!(cfg.is_already_valid());
    }

    #[test]
    fn toml_round_trip() {
        let cfg = AppConfig::default();
        let text = toml::to_string_pretty(&cfg).unwrap();
        let back: AppConfig = toml::from_str(&text).unwrap();
        assert_eq!(back.look.lut_name, "clean_natural");
        assert_eq!(back.mastering.target_lufs, -14.0);
    }

    #[test]
    fn validation_clamps_hard_limits() {
        let mut cfg = AppConfig::default();
        cfg.look.face_detail_recovery = 0.9;
        cfg.look.film_grain = 0.5;
        assert!(cfg.validate());
        assert_eq!(cfg.look.face_detail_recovery, 0.35);
        assert_eq!(cfg.look.film_grain, 0.05);
    }

    #[test]
    fn save_and_reload_temp_file() {
        let cfg = AppConfig::default();
        let path = std::env::temp_dir().join("lenspeak_m1_config_test.toml");
        cfg.save_to(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let back: AppConfig = toml::from_str(&text).unwrap();
        assert_eq!(back.uvc.white_balance_kelvin, 5600);
        std::fs::remove_file(&path).ok();
    }

    trait AlreadyValid {
        /// True when the config is already within all hard limits.
        fn is_already_valid(&self) -> bool;
    }
    impl AlreadyValid for AppConfig {
        fn is_already_valid(&self) -> bool {
            let mut c = self.clone();
            !c.validate()
        }
    }
}
