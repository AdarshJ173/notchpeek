//! Lenspeak Studio: 2-tab egui + wgpu app (Scripts, Camera Studio).
//!
//! State + orchestration live here; rendering widgets live in
//! [`crate::tabs`], [`crate::inspector`], and [`crate::transport`]. The
//! winit/wgpu/egui event loop is [`run`] at the bottom.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use camera_engine::capture::{CameraHandle, CaptureConfig, VideoFrame, start_capture};
use camera_engine::controls::{ControlCaps, UvcSettings, apply_uvc_settings, query_control_caps};
use camera_engine::formats::{CaptureFormat, enumerate_device_formats};
use camera_engine::preview::{GradeParams, PreviewRenderer};
use camera_engine::recorder::VideoParams;
use camera_engine::{list_cameras, parse_cube_lut};
use cinema_master::ModelRegistry;
use cinema_master::pipeline::{
    BokehMode, CinemaOptions, LutChoice, MasterJob, MasterReport, ProgressEvent, SuperRes,
};
use core_state::config::Bokeh;
use core_state::{AppConfig, EventBus, MediaClock, Script, Store};
use crossbeam_channel::Receiver;
use overlay_notch::{NotchEvent, NotchHandle, NotchRuntimeConfig, mock_script};

use crate::format::format_for_teleprompter;
use crate::orchestrator::{LaneEvent, MasterRun, TakeLane, TakeParams};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Scripts,
    Studio,
}

pub enum RecState {
    Idle,
    Recording {
        lane: TakeLane,
        /// Lane warmed up during the countdown and waiting for `Go`.
        armed: bool,
        t0: Instant,
        raw_path: PathBuf,
        script_id: Option<String>,
        paused: bool,
    },
    /// Waiting for the lane thread's `TakeDone` after a stop request.
    Stopping {
        raw_path: PathBuf,
        script_id: Option<String>,
        t0: Instant,
        master_after: bool,
    },
}

impl RecState {
    pub fn recording(&self) -> bool {
        matches!(self, RecState::Recording { .. } | RecState::Stopping { .. })
    }
}

pub struct MasterState {
    pub run: MasterRun,
    pub out_label: String,
    pub finished_path: Option<PathBuf>,
    pub raw_path: PathBuf,
    pub record_id: Option<i64>,
}

pub struct StudioApp {
    pub config: AppConfig,
    pub config_path: Option<PathBuf>,
    pub config_dirty: bool,
    pub store: Store,
    pub scripts: Vec<Script>,
    pub selected_id: Option<String>,
    pub editor_title: String,
    pub editor_body: String,
    pub search: String,
    pub delete_armed: Option<String>,
    pub loaded_id: Option<String>,
    pub loaded_title: String,
    pub tab: Tab,
    pub dark: bool,

    pub camera_index: usize,
    pub camera_names: Vec<String>,
    pub camera: Option<CameraHandle>,
    pub cam_format: Option<CaptureFormat>,
    pub cam_error: Option<String>,
    pub formats: Vec<CaptureFormat>,
    pub want_width: u32,
    pub want_height: u32,
    pub want_fps: u32,

    pub clock: Arc<MediaClock>,
    pub preview: Option<PreviewRenderer>,
    pub preview_tex: Option<egui::TextureId>,
    pub preview_size: (u32, u32),
    pub grade: GradeParams,
    pub exposure: f32,
    pub temperature_kelvin: f32,
    pub lut_name: String,
    pub custom_lut_path: Option<PathBuf>,
    pub lut_error: Option<String>,

    pub aspect_916: bool,
    pub thirds: bool,
    pub countdown_enabled: bool,
    pub keylight_on: bool,

    pub notch: Option<NotchHandle>,
    pub notch_rx: Option<Receiver<NotchEvent>>,
    pub notch_backend: String,
    pub calib_preview: bool,

    pub rec: RecState,
    pub energy: f32,
    pub dbfs: f32,
    pub speaking: bool,
    pub status_msg: String,
    pub mastering: Option<MasterState>,
    pub last_finished: Option<PathBuf>,

    pub registry: ModelRegistry,
    pub dl_progress: HashMap<String, (u64, Option<u64>)>,
    pub dl_active: HashSet<String>,
    pub dl_rx: Receiver<(String, u64, Option<u64>, bool, String)>,
    pub dl_tx: crossbeam_channel::Sender<(String, u64, Option<u64>, bool, String)>,
    pub show_models: bool,

    pub uvc_caps: HashMap<u32, ControlCaps>,
    pub uvc_error: Option<String>,
    pub frame_count: u64,
    pub fps_ema: f32,
    pub last_frame_t: Option<Instant>,
    pub last_preview_t: Instant,
    /// Lane parked here after a stop request, flushing to `TakeDone`.
    pub stopping_lane: Option<TakeLane>,
    /// Latest scroll line (1-based for display) from the take lane.
    pub take_line: usize,
    /// Encoder probe result, filled by a background thread at startup so
    /// takes start without a multi-second probe delay.
    pub encoder_ready: Arc<std::sync::Mutex<Option<camera_engine::recorder::EncoderChoice>>>,
}

impl StudioApp {
    pub fn new() -> Self {
        let (config, config_path) = AppConfig::load_or_default();
        let db_path = data_path("studio.sqlite");
        let store = Store::open(&db_path).unwrap_or_else(|_| {
            Store::open_in_memory().expect("in-memory store")
        });
        let scripts = store.list_scripts().unwrap_or_default();
        let (first_id, first_title, first_body) = scripts
            .first()
            .map(|s| (Some(s.id.clone()), s.title.clone(), s.body.clone()))
            .unwrap_or((None, "Welcome".to_string(), String::new()));
        let (dl_tx, dl_rx) = crossbeam_channel::unbounded();
        // Probe ffmpeg encoders once, off the UI thread (takes seconds).
        let encoder_ready: Arc<std::sync::Mutex<Option<camera_engine::recorder::EncoderChoice>>> =
            Arc::new(std::sync::Mutex::new(None));
        {
            let slot = Arc::clone(&encoder_ready);
            std::thread::Builder::new()
                .name("lenspeak-encoder-probe".to_string())
                .spawn(move || {
                    let choice = camera_engine::recorder::select_encoder();
                    if let Ok(mut s) = slot.lock() {
                        *s = Some(choice);
                    }
                })
                .ok();
        }
        let mut app = Self {
            lut_name: config.look.lut_name.clone(),
            exposure: 1.0,
            temperature_kelvin: 6500.0,
            countdown_enabled: true,
            dark: false,
            want_width: config.uvc.width,
            want_height: config.uvc.height,
            want_fps: config.uvc.fps,
            camera_index: config.uvc.device_index as usize,
            config,
            config_path,
            config_dirty: false,
            store,
            scripts,
            selected_id: first_id,
            editor_title: first_title,
            editor_body: first_body,
            search: String::new(),
            delete_armed: None,
            loaded_id: None,
            loaded_title: String::new(),
            tab: Tab::Scripts,
            camera_names: list_cameras(),
            camera: None,
            cam_format: None,
            cam_error: None,
            formats: Vec::new(),
            clock: Arc::new(MediaClock::new(48_000)),
            preview: None,
            preview_tex: None,
            preview_size: (0, 0),
            grade: GradeParams::default(),
            custom_lut_path: None,
            lut_error: None,
            aspect_916: false,
            thirds: true,
            keylight_on: false,
            notch: None,
            notch_rx: None,
            notch_backend: String::new(),
            calib_preview: false,
            rec: RecState::Idle,
            energy: 0.0,
            dbfs: f32::NEG_INFINITY,
            speaking: false,
            status_msg: "Ready.".to_string(),
            mastering: None,
            last_finished: None,
            registry: ModelRegistry::default(),
            dl_progress: HashMap::new(),
            dl_active: HashSet::new(),
            dl_rx,
            dl_tx,
            show_models: false,
            uvc_caps: HashMap::new(),
            uvc_error: None,
            frame_count: 0,
            fps_ema: 0.0,
            last_frame_t: None,
            last_preview_t: Instant::now(),
            stopping_lane: None,
            take_line: 0,
            encoder_ready,
        };
        app.refresh_uvc();
        app
    }

    // -- paths / config -----------------------------------------------------

    pub fn save_config(&mut self) {
        if !self.config_dirty {
            return;
        }
        self.config_dirty = false;
        let mut cfg = self.config.clone();
        cfg.validate();
        if let Some(path) = self.config_path.clone() {
            if let Err(e) = cfg.save_to(&path) {
                self.status_msg = format!("config save failed: {e}");
            }
        }
    }

    pub fn mark_dirty(&mut self) {
        self.config_dirty = true;
    }

    // -- scripts ------------------------------------------------------------

    pub fn refresh_scripts(&mut self) {
        self.scripts = self.store.list_scripts().unwrap_or_default();
    }

    pub fn filtered_scripts(&self) -> Vec<&Script> {
        let q = self.search.to_lowercase();
        self.scripts
            .iter()
            .filter(|s| {
                q.is_empty()
                    || s.title.to_lowercase().contains(&q)
                    || s.body.to_lowercase().contains(&q)
            })
            .collect()
    }

    pub fn select_script(&mut self, id: &str) {
        if let Ok(Some(s)) = self.store.get_script(id) {
            self.selected_id = Some(s.id.clone());
            self.editor_title = s.title.clone();
            self.editor_body = s.body.clone();
            self.delete_armed = None;
        }
    }

    pub fn save_editor(&mut self) {
        let title = self.editor_title.trim();
        let title = if title.is_empty() { "Untitled" } else { title };
        let body = self.editor_body.clone();
        match &self.selected_id {
            Some(id) => {
                match self.store.update_script(id, title, &body) {
                    Ok(true) => self.status_msg = "Script saved.".to_string(),
                    _ => match self.store.create_script(title, &body) {
                        Ok(s) => {
                            self.selected_id = Some(s.id.clone());
                            self.status_msg = "Script saved.".to_string();
                        }
                        Err(e) => self.status_msg = format!("save failed: {e}"),
                    },
                }
            }
            None => match self.store.create_script(title, &body) {
                Ok(s) => {
                    self.selected_id = Some(s.id.clone());
                    self.status_msg = "Script created.".to_string();
                }
                Err(e) => self.status_msg = format!("create failed: {e}"),
            },
        }
        self.refresh_scripts();
    }

    pub fn new_script(&mut self) {
        match self.store.create_script("Untitled", "") {
            Ok(s) => {
                self.selected_id = Some(s.id.clone());
                self.editor_title = s.title.clone();
                self.editor_body = String::new();
                self.refresh_scripts();
                self.status_msg = "New script.".to_string();
            }
            Err(e) => self.status_msg = format!("create failed: {e}"),
        }
    }

    pub fn duplicate_selected(&mut self) {
        let (title, body) = (format!("{} (copy)", self.editor_title), self.editor_body.clone());
        match self.store.create_script(&title, &body) {
            Ok(s) => {
                self.selected_id = Some(s.id.clone());
                self.editor_title = title;
                self.refresh_scripts();
                self.status_msg = "Duplicated.".to_string();
            }
            Err(e) => self.status_msg = format!("duplicate failed: {e}"),
        }
    }

    pub fn delete_selected(&mut self) {
        if let Some(id) = self.selected_id.clone() {
            match self.store.delete_script(&id) {
                Ok(true) => {
                    if self.loaded_id.as_deref() == Some(&id) {
                        self.loaded_id = None;
                        self.loaded_title = String::new();
                    }
                    self.selected_id = None;
                    self.editor_title = String::new();
                    self.editor_body = String::new();
                    self.refresh_scripts();
                    self.status_msg = "Script deleted.".to_string();
                }
                _ => self.status_msg = "Delete failed.".to_string(),
            }
        }
        self.delete_armed = None;
    }

    pub fn format_editor(&mut self) {
        self.editor_body = format_for_teleprompter(&self.editor_body);
        self.status_msg = "Formatted for teleprompter (no words changed).".to_string();
    }

    pub fn load_into_notch(&mut self) {
        if self.editor_body.trim().is_empty() {
            self.status_msg = "Nothing to load — the editor is empty.".to_string();
            return;
        }
        // Tokenize first (validates the alignment path), then ship lines.
        let body = self.notch_body();
        let script = speech_align::align::Script::from_text(&body, self.line_height());
        if script.is_empty() {
            self.status_msg = "No words to load.".to_string();
            return;
        }
        let lines: Vec<String> = body.lines().map(str::to_string).collect();
        self.ensure_notch();
        if let Some(n) = &self.notch {
            n.load_script(lines);
            n.show();
        }
        self.loaded_id = self.selected_id.clone();
        self.loaded_title = self.editor_title.clone();
        self.status_msg = format!("Loaded {} words into notch.", script.len());
    }

    /// The script re-wrapped into rows that fit the pill (shared by the notch
    /// renderer and the aligner so line indices agree).
    pub fn notch_body(&self) -> String {
        crate::format::wrap_for_notch(
            &self.editor_body,
            self.config.notch.width,
            self.config.notch.font_size,
        )
    }

    pub fn line_height(&self) -> f32 {
        self.config.notch.font_size * self.config.notch.line_spacing
    }

    // -- notch --------------------------------------------------------------

    pub fn ensure_notch(&mut self) {
        if self.notch.is_some() {
            return;
        }
        let bus: EventBus<NotchEvent> = EventBus::new();
        let rx = bus.subscribe();
        let handle = NotchHandle::spawn(NotchRuntimeConfig::from(&self.config), &bus);
        // EventBus is mpmc (one receiver per event); the handle's forwarder
        // owns the bus's primary receiver, so our clone sees nothing. The
        // handle's own event queue is the live one.
        let _ = rx;
        self.notch_rx = Some(handle.events().clone());
        self.notch_backend = format!("{:?}", handle.backend());
        self.notch = Some(handle);
        // Leak the bus sender side: the forwarder thread holds a clone and
        // lives as long as the process; the bus itself can drop.
        std::mem::forget(bus);
    }

    pub fn push_notch_config(&self) {
        if let Some(n) = &self.notch {
            n.update_config(NotchRuntimeConfig::from(&self.config));
        }
    }

    pub fn set_calibration(&mut self, on: bool) {
        self.calib_preview = on;
        self.ensure_notch();
        if let Some(n) = &self.notch {
            n.set_calibration(on);
            if on {
                n.load_script(mock_script());
                n.show();
                self.status_msg = "Calibration preview: live notch with mock text.".to_string();
            } else if !self.rec.recording() {
                n.hide();
            }
        }
        self.mark_dirty();
    }

    pub fn poll_notch(&mut self) {
        let events: Vec<NotchEvent> = self
            .notch_rx
            .as_ref()
            .map(|rx| rx.try_iter().collect())
            .unwrap_or_default();
        for ev in events {
            match ev {
                NotchEvent::CountdownFinished => {
                    if let RecState::Recording { lane, armed, t0, .. } = &mut self.rec {
                        if *armed {
                            lane.go();
                            *armed = false;
                            *t0 = Instant::now();
                            self.status_msg = "Recording…".to_string();
                        }
                    }
                }
                NotchEvent::CloseRequested => {
                    if let Some(n) = &self.notch {
                        n.hide();
                    }
                    self.calib_preview = false;
                    if self.rec.recording() {
                        self.abort_take();
                    }
                }
                NotchEvent::PauseToggled(p) => {
                    if let RecState::Recording { paused, lane, .. } = &mut self.rec {
                        *paused = p;
                        lane.set_paused(p);
                    }
                }
                NotchEvent::BackendReady(_) => {}
            }
        }
    }

    // -- camera -------------------------------------------------------------

    pub fn refresh_uvc(&mut self) {
        match query_control_caps(self.camera_index) {
            Ok(caps) => {
                self.uvc_caps = caps;
                self.uvc_error = None;
            }
            Err(e) => {
                self.uvc_caps.clear();
                self.uvc_error = Some(e);
            }
        }
        match enumerate_device_formats(self.camera_index) {
            Ok(mut fmts) => {
                fmts.retain(|f| f.is_supported());
                self.formats = fmts;
            }
            Err(_) => self.formats.clear(),
        }
    }

    pub fn apply_uvc(&mut self) {
        let settings = UvcSettings {
            sharpness: Some(self.config.uvc.sharpness),
            auto_exposure: Some(!self.config.uvc.lock_auto_exposure),
            exposure_absolute: if self.config.uvc.lock_auto_exposure {
                Some(self.config.uvc.exposure_absolute)
            } else {
                None
            },
            auto_white_balance: Some(!self.config.uvc.lock_auto_white_balance),
            white_balance_temperature: if self.config.uvc.lock_auto_white_balance {
                Some(self.config.uvc.white_balance_kelvin)
            } else {
                None
            },
            gain: None,
        };
        let results = apply_uvc_settings(self.camera_index, &settings);
        let failures: Vec<String> = results
            .into_iter()
            .filter_map(|(name, r)| r.err().map(|e| format!("{name}: {e}")))
            .collect();
        if failures.is_empty() {
            self.status_msg = "Camera controls applied.".to_string();
        } else {
            self.status_msg = format!("Camera controls partial: {}", failures.join("; "));
        }
        self.mark_dirty();
    }

    pub fn start_camera(&mut self) {
        self.stop_camera();
        let cfg = CaptureConfig {
            device_index: self.camera_index,
            format_override: Some(CaptureFormat {
                fourcc: *b"MJPG",
                width: self.want_width,
                height: self.want_height,
                fps: self.want_fps,
            }),
        };
        // Try the requested format; fall back to auto-negotiation.
        let handle = match start_capture(cfg, Arc::clone(&self.clock)) {
            Ok(h) => h,
            Err(e1) => match start_capture(CaptureConfig::auto(self.camera_index), Arc::clone(&self.clock)) {
                Ok(h) => {
                    self.status_msg = format!("Requested format unavailable ({e1}); auto mode.");
                    h
                }
                Err(e2) => {
                    self.cam_error = Some(format!("{e1} / {e2}"));
                    return;
                }
            },
        };
        self.cam_format = Some(handle.format());
        let fmt = handle.format();
        self.want_width = fmt.width;
        self.want_height = fmt.height;
        self.want_fps = fmt.fps;
        self.camera = Some(handle);
        self.cam_error = None;
        self.status_msg = format!(
            "Camera: {} {}x{}@{} {}",
            self.camera_names.get(self.camera_index).map(String::as_str).unwrap_or("?"),
            fmt.width,
            fmt.height,
            fmt.fps,
            fmt.fourcc_str(),
        );
    }

    pub fn stop_camera(&mut self) {
        if let Some(handle) = self.camera.take() {
            handle.stop();
        }
        self.cam_format = None;
    }

    /// Drain the camera channel to the newest frame (bounded latency).
    pub fn latest_frame(&mut self) -> Option<VideoFrame> {
        let mut newest = None;
        if let Some(cam) = &self.camera {
            for frame in cam.frames().try_iter() {
                newest = Some(frame);
            }
        }
        if newest.is_some() {
            self.frame_count += 1;
            if std::env::var("LENSPEAK_DEBUG").is_ok() && self.frame_count % 10 == 1 {
                let (w, h, fps) = self
                    .cam_format
                    .map(|f| (f.width, f.height, f.fps))
                    .unwrap_or((0, 0, 0));
                eprintln!(
                    "[lenspeak] camera frame {} {w}x{h}@{fps} fps_ema={:.1}",
                    self.frame_count, self.fps_ema,
                );
            }
            let now = Instant::now();
            if let Some(prev) = self.last_frame_t {
                let dt = now.duration_since(prev).as_secs_f32();
                if dt > 0.0 {
                    let fps = 1.0 / dt;
                    self.fps_ema = if self.fps_ema == 0.0 { fps } else { self.fps_ema * 0.9 + fps * 0.1 };
                }
            }
            self.last_frame_t = Some(now);
        }
        newest
    }

    // -- preview / LUT ------------------------------------------------------

    pub fn bundled_lut_text(name: &str) -> Option<&'static str> {
        match name {
            "clean_natural" => Some(include_str!("../../../assets/luts/clean_natural.cube")),
            "kodak_2383_warm" => Some(include_str!("../../../assets/luts/kodak_2383_warm.cube")),
            "editorial_crisp" => Some(include_str!("../../../assets/luts/editorial_crisp.cube")),
            "matte_neutral" => Some(include_str!("../../../assets/luts/matte_neutral.cube")),
            _ => None,
        }
    }

    pub fn lut_names() -> [&'static str; 4] {
        ["clean_natural", "kodak_2383_warm", "editorial_crisp", "matte_neutral"]
    }

    pub fn load_lut_text(&self) -> Result<String, String> {
        if self.lut_name == "__custom__" {
            let p = self
                .custom_lut_path
                .clone()
                .ok_or_else(|| "no custom .cube selected".to_string())?;
            std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))
        } else {
            Self::bundled_lut_text(&self.lut_name)
                .map(str::to_string)
                .ok_or_else(|| format!("unknown LUT {:?}", self.lut_name))
        }
    }

    pub fn apply_lut(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        match self.load_lut_text().and_then(|t| parse_cube_lut(&t)) {
            Ok(lut) => {
                if let Some(preview) = &mut self.preview {
                    preview.update_lut(device, queue, &lut);
                }
                self.lut_error = None;
                self.status_msg = format!("Look: {} applied.", self.lut_display());
            }
            Err(e) => {
                self.lut_error = Some(e.clone());
                self.status_msg = format!("LUT failed: {e}");
            }
        }
    }

    pub fn lut_display(&self) -> String {
        if self.lut_name == "__custom__" {
            self.custom_lut_path
                .as_ref()
                .map(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default())
                .unwrap_or_else(|| "custom.cube".to_string())
        } else {
            self.lut_name.clone()
        }
    }

    pub fn pick_custom_lut(&mut self) {
        // Minimal native picker via rfd-free approach: check a sibling file
        // dialog is out of scope — accept a path from LENSPEAK_LUT env or a
        // file dropped next to the config. Prefer a real file dialog when
        // available through xdg: use `zenity` if installed.
        let candidate = std::env::var("LENSPEAK_LUT").ok().map(PathBuf::from);
        if let Some(p) = candidate {
            self.set_custom_lut(p);
            return;
        }
        let out = std::process::Command::new("zenity")
            .args(["--file-selection", "--file-filter=*.cube"])
            .output();
        match out {
            Ok(o) if o.status.success() => {
                let p = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if !p.is_empty() {
                    self.set_custom_lut(PathBuf::from(p));
                }
            }
            _ => {
                self.lut_error = Some(
                    "Set LENSPEAK_LUT=/path/to/file.cube, then choose Custom again.".to_string(),
                );
            }
        }
    }

    fn set_custom_lut(&mut self, p: PathBuf) {
        self.custom_lut_path = Some(p);
        self.lut_name = "__custom__".to_string();
        self.mark_dirty();
    }

    pub fn ensure_preview(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut egui_wgpu::Renderer,
    ) {
        let (w, h) = self.cam_format.map(|f| (f.width, f.height)).unwrap_or((0, 0));
        if w == 0 || h == 0 {
            return;
        }
        if self.preview_size != (w, h) || self.preview.is_none() {
            let text = self.load_lut_text().unwrap_or_else(|_| {
                Self::bundled_lut_text("clean_natural").unwrap_or("").to_string()
            });
            let lut = parse_cube_lut(&text).expect("bundled LUT parses");
            match PreviewRenderer::new(device, queue, w, h, &lut) {
                Ok(p) => {
                    if let Some(id) = self.preview_tex.take() {
                        renderer.free_texture(&id);
                    }
                    let id = p.register(device, renderer);
                    self.preview = Some(p);
                    self.preview_tex = Some(id);
                    self.preview_size = (w, h);
                }
                Err(e) => self.status_msg = format!("preview init failed: {e}"),
            }
        }
    }

    // -- record flow --------------------------------------------------------

    fn take_paths(&self) -> (PathBuf, PathBuf) {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let dir = self.config.mastering.output_dir.clone();
        (
            dir.join(format!("lenspeak_{stamp}_raw.mp4")),
            dir.join(format!("lenspeak_{stamp}.wav")),
        )
    }

    pub fn toggle_record(&mut self) {
        if self.rec.recording() {
            self.stop_take(true);
        } else {
            self.start_take();
        }
    }

    pub fn start_take(&mut self) {
        if self.camera.is_none() {
            self.start_camera();
        }
        if self.camera.is_none() {
            self.status_msg = "Record aborted: no camera.".to_string();
            return;
        }
        self.ensure_notch();
        // Load the script into the notch if one is loaded/edited.
        if !self.editor_body.trim().is_empty() {
            let lines: Vec<String> = self.notch_body().lines().map(str::to_string).collect();
            if let Some(n) = &self.notch {
                n.load_script(lines);
                n.show();
            }
            if self.loaded_id.is_none() {
                self.loaded_id = self.selected_id.clone();
                self.loaded_title = self.editor_title.clone();
            }
        } else if let Some(n) = &self.notch {
            n.show();
        }
        if self.countdown_enabled {
            // Arm the lane NOW (models + ffmpeg warm up during the 3-2-1);
            // `CountdownFinished` releases it so no word is lost.
            self.begin_lane(true);
            if matches!(self.rec, RecState::Recording { .. }) {
                if let Some(n) = &self.notch {
                    n.start_countdown();
                }
                self.status_msg = "3-2-1…".to_string();
            }
        } else {
            self.begin_lane(false);
        }
    }

    fn begin_lane(&mut self, armed: bool) {
        let fmt = match self.cam_format {
            Some(f) => f,
            None => {
                self.status_msg = "Record aborted: camera not running.".to_string();
                self.rec = RecState::Idle;
                return;
            }
        };
        let (raw_path, wav_path) = self.take_paths();
        let encoder = self.encoder_ready.lock().ok().and_then(|s| s.clone());
        let params = TakeParams {
            video: VideoParams {
                width: fmt.width,
                height: fmt.height,
                fps: fmt.fps.max(1),
            },
            encoder,
            raw_path: raw_path.clone(),
            wav_path: wav_path.clone(),
            script_body: self.notch_body(),
            line_height_px: self.line_height(),
            engine: self.config.notch.scroll_engine,
            wpm: self.config.notch.manual_wpm,
            armed,
        };
        let lane = TakeLane::start(params, Arc::clone(&self.clock));
        self.rec = RecState::Recording {
            lane,
            armed,
            t0: Instant::now(),
            raw_path,
            script_id: self.loaded_id.clone(),
            paused: false,
        };
        self.status_msg =
            if armed { "3-2-1…".to_string() } else { "Recording…".to_string() };
    }

    pub fn stop_take(&mut self, master_after: bool) {
        match std::mem::replace(&mut self.rec, RecState::Idle) {
            // Cancelled while still armed (countdown): nothing was captured.
            RecState::Recording { lane, armed: true, .. } => {
                drop(lane);
                if let Some(n) = &self.notch {
                    if !self.calib_preview {
                        n.hide();
                    }
                }
                self.status_msg = "Countdown cancelled.".to_string();
            }
            RecState::Recording { lane, t0, raw_path, script_id, .. } => {
                lane.request_stop();
                // The lane thread keeps running just long enough to flush the
                // WAV + ffmpeg and emit `TakeDone`; the UI stays live while
                // `poll_lane` watches its queue (no blocking join here).
                self.stopping_lane = Some(lane);
                self.rec = RecState::Stopping {
                    raw_path,
                    script_id,
                    t0,
                    master_after,
                };
                self.status_msg = "Finalizing take…".to_string();
            }
            other => self.rec = other,
        }
    }

    pub fn abort_take(&mut self) {
        self.stop_take(false);
        if let Some(n) = &self.notch {
            n.hide();
        }
        self.status_msg = "Take aborted.".to_string();
    }

    fn finish_take(
        &mut self,
        raw_path: PathBuf,
        wav_path: PathBuf,
        script_id: Option<String>,
        t0: Instant,
        stats: camera_engine::recorder::RecordingStats,
        master_after: bool,
    ) {
        let duration_ms = t0.elapsed().as_millis() as i64;
        let record_id = self
            .store
            .insert_recording(script_id.as_deref(), &raw_path.to_string_lossy(), duration_ms)
            .map(|r| r.id)
            .ok();
        self.status_msg = format!(
            "Take saved: {} frames, {:.1}s ({} dropped video).",
            stats.frames_written,
            duration_ms as f32 / 1000.0,
            stats.frames_dropped,
        );
        if master_after && self.config.mastering.cinema_post_pass {
            self.start_mastering(raw_path, wav_path, record_id);
        } else {
            self.last_finished = Some(raw_path);
            if let Some(n) = &self.notch {
                if !self.calib_preview {
                    n.hide();
                }
            }
        }
    }

    pub fn poll_lane(&mut self) {
        // Drain events from the live or stopping lane. Events are collected
        // first so the borrow of the lane ends before handling (which needs
        // `&mut self` for notch forwarding).
        enum LaneOutcome {
            Live(LaneEvent),
            Stopping(LaneEvent),
        }
        let mut pending: Vec<LaneOutcome> = Vec::new();
        if let RecState::Recording { lane, .. } = &self.rec {
            pending.extend(lane.events().try_iter().map(LaneOutcome::Live));
        }
        let stopping_snapshot = match &self.rec {
            RecState::Stopping { raw_path, script_id, t0, master_after, .. } => Some((
                raw_path.clone(),
                script_id.clone(),
                *t0,
                *master_after,
            )),
            _ => None,
        };
        if stopping_snapshot.is_some() {
            if let Some(lane) = &self.stopping_lane {
                pending.extend(lane.events().try_iter().map(LaneOutcome::Stopping));
            }
        }
        let mut done: Option<(PathBuf, PathBuf, Option<String>, Instant, camera_engine::recorder::RecordingStats, bool)> = None;
        for ev in pending {
            match ev {
                LaneOutcome::Live(e) => self.handle_lane_event(e),
                LaneOutcome::Stopping(LaneEvent::TakeDone { stats, wav_path }) => {
                    if let Some((raw, sid, t0, ma)) = stopping_snapshot.clone() {
                        done = Some((raw, wav_path, sid, t0, stats, ma));
                    }
                }
                LaneOutcome::Stopping(other) => self.handle_lane_event(other),
            }
        }
        if let Some((raw, wav, sid, t0, stats, ma)) = done {
            // The lane already emitted its final event, so it is at (or a
            // breath past) exit: joining here is immediate and keeps the
            // writer thread lifecycle explicit instead of detached.
            let lane_drops = self
                .stopping_lane
                .take()
                .map(|lane| {
                    let d = lane.dropped_video();
                    lane.stop();
                    d
                })
                .unwrap_or(0);
            self.rec = RecState::Idle;
            self.finish_take(raw, wav, sid, t0, stats, ma);
            if lane_drops > 0 {
                self.status_msg.push_str(&format!(" ({lane_drops} preview frames dropped)"));
            }
        }
    }

    /// Forward a live engine/speed change to the running lane (if any).
    pub fn forward_engine(&self) {
        if let RecState::Recording { lane, .. } = &self.rec {
            lane.set_engine(
                self.config.notch.scroll_engine,
                self.config.notch.manual_wpm,
            );
        }
    }

    fn handle_lane_event(&mut self, ev: LaneEvent) {
        match ev {
            LaneEvent::Ready => {}
            LaneEvent::Levels { energy, dbfs, speaking } => {
                self.energy = energy;
                self.dbfs = dbfs;
                self.speaking = speaking;
                if let Some(n) = &self.notch {
                    n.set_voice_energy(energy);
                }
            }
            LaneEvent::Scroll { target_y, word_index, line_index, voice_energy, speaking } => {
                self.take_line = line_index + 1;
                self.speaking = speaking;
                if let Some(n) = &self.notch {
                    n.set_target_y(target_y);
                    n.set_active_line(word_index);
                    n.set_voice_energy(voice_energy);
                }
            }
            LaneEvent::Notice(msg) => {
                if !self.status_msg.contains(&msg) {
                    self.status_msg = msg;
                }
            }
            LaneEvent::Error(e) => {
                self.status_msg = format!("Take error: {e}");
                self.rec = RecState::Idle;
                self.stopping_lane = None;
            }
            LaneEvent::TakeDone { .. } => {}
        }
    }

    // -- mastering ----------------------------------------------------------

    pub fn cinema_options(&self) -> CinemaOptions {
        let lut = if self.lut_name == "__custom__" {
            match self.custom_lut_path.clone() {
                Some(p) => LutChoice::File(p),
                None => LutChoice::CleanNatural,
            }
        } else {
            match self.lut_name.as_str() {
                "kodak_2383_warm" => LutChoice::Kodak2383Warm,
                "editorial_crisp" => LutChoice::EditorialCrisp,
                "matte_neutral" => LutChoice::MatteNeutral,
                _ => LutChoice::CleanNatural,
            }
        };
        let bokeh = match self.config.look.bokeh {
            Bokeh::Off => BokehMode::Off,
            Bokeh::F28 => BokehMode::F28,
            Bokeh::F18 => BokehMode::F18,
            Bokeh::F14 => BokehMode::F14,
        };
        CinemaOptions {
            lut,
            bokeh,
            superres: if self.config.mastering.super_res_2x {
                SuperRes::Times2
            } else {
                SuperRes::Off
            },
            face_strength: self.config.look.face_detail_recovery,
            grain: self.config.look.film_grain,
            df3_models: None,
            target_lufs: self.config.mastering.target_lufs as f64,
            output_path: None,
        }
    }

    pub fn start_mastering(&mut self, raw_path: PathBuf, wav_path: PathBuf, record_id: Option<i64>) {
        let job = MasterJob {
            input_video: raw_path.clone(),
            input_wav: wav_path,
            options: self.cinema_options(),
        };
        self.mastering = Some(MasterState {
            run: MasterRun::start(job),
            out_label: "Stage 1/5: starting…".to_string(),
            finished_path: None,
            raw_path,
            record_id,
        });
        self.status_msg = "Mastering…".to_string();
    }

    pub fn poll_master(&mut self) {
        let mut labels: Vec<String> = Vec::new();
        let mut finished: Option<Result<MasterReport, String>> = None;
        if let Some(m) = &mut self.mastering {
            for ev in m.run.progress().try_iter() {
                labels.push(stage_label(&ev));
            }
            if let Some(last) = labels.last() {
                m.out_label = last.clone();
            }
            finished = m.run.poll_result();
        }
        if let Some(res) = finished {
            match res {
                Ok(report) => {
                    if let Some(id) = self.mastering.as_ref().and_then(|m| m.record_id) {
                        let _ = self.store.set_mastered_path(
                            id,
                            &report.output_path.to_string_lossy(),
                        );
                    }
                    self.status_msg = format!(
                        "Master ready: {} ({} frames, {:.1} LUFS).",
                        report.output_path.display(),
                        report.frames,
                        report.lufs,
                    );
                    self.last_finished = Some(report.output_path.clone());
                    if let Some(m) = &mut self.mastering {
                        m.finished_path = Some(report.output_path);
                    }
                }
                Err(e) => {
                    self.status_msg = format!("Mastering failed: {e}");
                }
            }
            if let Some(n) = &self.notch {
                if !self.calib_preview {
                    n.hide();
                }
            }
        }
    }

    // -- models -------------------------------------------------------------

    pub fn poll_downloads(&mut self) {
        for (name, got, total, done, err) in self.dl_rx.try_iter() {
            if !err.is_empty() {
                self.status_msg = format!("Download {name} failed: {err}");
                self.dl_active.remove(&name);
                continue;
            }
            if done {
                self.dl_progress.remove(&name);
                self.dl_active.remove(&name);
                self.status_msg = format!("Model {name} ready.");
            } else {
                self.dl_progress.insert(name, (got, total));
            }
        }
    }

    pub fn download_model(&mut self, name: &'static str) {
        if self.dl_active.contains(name) {
            return;
        }
        self.dl_active.insert(name.to_string());
        let tx = self.dl_tx.clone();
        std::thread::Builder::new()
            .name(format!("lenspeak-dl-{name}"))
            .spawn(move || {
                let registry = ModelRegistry::default();
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = tx.try_send((name.to_string(), 0, None, true, e.to_string()));
                        return;
                    }
                };
                let name_owned = name.to_string();
                let tx2 = tx.clone();
                let res = rt.block_on(registry.download(name, move |got, total| {
                    let _ = tx2.try_send((name_owned.clone(), got, total, false, String::new()));
                }));
                match res {
                    Ok(_) => {
                        let _ = tx.try_send((name.to_string(), 0, None, true, String::new()));
                    }
                    Err(e) => {
                        let _ = tx.try_send((name.to_string(), 0, None, true, e));
                    }
                }
            })
            .ok();
    }

    // -- shortcuts ----------------------------------------------------------

    /// Shortcut dispatch (Space pause/resume, Up/Down speed nudge, Esc
    /// abort/close per spec). The windowed loop feeds real winit events here
    /// via the egui input pass below; tests drive it with synthetic keys.
    pub fn handle_key(&mut self, key: egui::Key) {
        match key {
            egui::Key::Space => self.toggle_pause(),
            egui::Key::ArrowUp => self.nudge_wpm(10.0),
            egui::Key::ArrowDown => self.nudge_wpm(-10.0),
            egui::Key::Escape => self.esc(),
            _ => {}
        }
    }

    pub fn toggle_pause(&mut self) {
        if let RecState::Recording { paused, lane, .. } = &mut self.rec {
            let next = !*paused;
            *paused = next;
            lane.set_paused(next);
            if let Some(n) = &self.notch {
                n.send(overlay_notch::NotchCommand::SetPaused(next));
            }
            self.status_msg = if next { "Paused.".to_string() } else { "Resumed.".to_string() };
        }
    }

    pub fn nudge_wpm(&mut self, delta: f32) {
        let wpm = (self.config.notch.manual_wpm + delta).clamp(40.0, 400.0);
        self.config.notch.manual_wpm = wpm;
        self.mark_dirty();
        if let RecState::Recording { lane, .. } = &self.rec {
            lane.set_wpm(wpm);
        }
        self.status_msg = format!("Speed {wpm:.0} WPM.");
    }

    pub fn esc(&mut self) {
        if self.rec.recording() {
            self.abort_take();
        } else if let Some(n) = &self.notch {
            n.hide();
            self.calib_preview = false;
        }
    }

    // -- files --------------------------------------------------------------

    pub fn open_with(path: &PathBuf) {
        #[cfg(target_os = "linux")]
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
        #[cfg(target_os = "windows")]
        let _ = std::process::Command::new("explorer").arg(path).spawn();
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(path).spawn();
    }
}


/// Top tab strip (tabs + theme toggle + model drawer + notch backend +
/// wordmark). Shared by the windowed Runner and the --screenshot renders so
/// the screenshots show exactly what the window shows.
pub fn top_bar_ui(app: &mut StudioApp, ui: &mut egui::Ui) {
    egui::Panel::top("tabs").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut app.tab, Tab::Scripts, "Scripts");
            ui.selectable_value(&mut app.tab, Tab::Studio, "Camera Studio");
            ui.separator();
            let dark_label = if app.dark { "Light" } else { "Dark" };
            if ui.button(dark_label).clicked() {
                app.dark = !app.dark;
            }
            if ui.button("Model Manager…").clicked() {
                app.show_models = true;
            }
            if !app.notch_backend.is_empty() {
                ui.small(format!("notch: {}", app.notch_backend));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.small(egui::RichText::new("LENSPEAK").monospace().strong());
            });
        });
    });
}

fn stage_label(ev: &ProgressEvent) -> String {
    // ProgressEvent.stage_name looks like "1/5 denoise" / "audio" / "mux".
    let eta = ev.eta_secs.max(0.0).round() as u64;
    format!("Stage {} — {eta}s remaining", ev.stage_name)
}

pub(crate) fn data_path(file: &str) -> PathBuf {
    directories::ProjectDirs::from("com", "lenspeak", "Lenspeak")
        .map(|d| d.data_dir().join(file))
        .unwrap_or_else(|| PathBuf::from(file))
}

// ---------------------------------------------------------------------------
// winit / wgpu / egui event loop.
// ---------------------------------------------------------------------------

use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow};

struct Runner {
    app: StudioApp,
    ctx: egui::Context,
    window: Option<std::sync::Arc<winit::window::Window>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    egui_state: Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    rt: tokio::runtime::Runtime,
}

impl Runner {
    fn new(app: StudioApp) -> Self {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        let ctx = egui::Context::default();
        Self {
            app,
            ctx,
            window: None,
            device: None,
            queue: None,
            surface: None,
            surface_config: None,
            egui_state: None,
            egui_renderer: None,
            rt,
        }
    }

    fn init_gpu(&mut self, el: &ActiveEventLoop) {
        let window = std::sync::Arc::new(
            el.create_window(
                winit::window::WindowAttributes::default()
                    .with_title("Lenspeak Studio")
                    .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0)),
            )
            .expect("studio window"),
        );
        let instance = wgpu::Instance::new(
            wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
        );
        let surface = instance
            .create_surface(window.clone())
            .expect("wgpu surface");
        let adapter = self
            .rt
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .expect("no usable GPU adapter (Vulkan/RADV required)");
        let (device, queue) = self
            .rt
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("lenspeak studio"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                experimental_features: Default::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            }))
            .expect("GPU device");
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let size = window.inner_size();
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &surface_config);
        let egui_state =
            egui_winit::State::new(self.ctx.clone(), egui::ViewportId::ROOT, &window, None, None, None);
        let egui_renderer = egui_wgpu::Renderer::new(
            &device,
            format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                dithering: false,
                predictable_texture_filtering: false,
            },
        );
        self.window = Some(window);
        self.device = Some(device);
        self.queue = Some(queue);
        self.surface = Some(surface);
        self.surface_config = Some(surface_config);
        self.egui_state = Some(egui_state);
        self.egui_renderer = Some(egui_renderer);
        // Boot the camera so the Studio tab shows live video immediately.
        self.app.refresh_uvc();
        self.app.start_camera();
    }

    fn paint_frame(&mut self) {
        let (Some(window), Some(device), Some(queue), Some(surface), Some(state), Some(renderer)) = (
            self.window.as_ref(),
            self.device.as_ref(),
            self.queue.as_ref(),
            self.surface.as_ref(),
            self.egui_state.as_mut(),
            self.egui_renderer.as_mut(),
        ) else {
            return;
        };
        let Some(cfg) = self.surface_config.as_ref() else {
            return;
        };
        let app = &mut self.app;

        // Pumps: notch, take lane, mastering, downloads.
        app.poll_notch();
        app.poll_lane();
        app.poll_master();
        app.poll_downloads();

        // Camera → (lane) + GPU preview (throttled to ~30 Hz).
        if let Some(frame) = app.latest_frame() {
            let recording = matches!(app.rec, RecState::Recording { .. });
            if recording {
                if let RecState::Recording { lane, .. } = &app.rec {
                    lane.push_video(frame.clone());
                }
            }
            app.ensure_preview(device, queue, renderer);
            let due = app.last_preview_t.elapsed().as_millis() >= 33;
            if due {
                app.last_preview_t = Instant::now();
                if let Some(preview) = &app.preview {
                    let size_ok =
                        preview.width() == frame.width && preview.height() == frame.height;
                    if size_ok && preview.upload_rgb(queue, &frame.rgb).is_ok() {
                        let _ = preview.render(device, queue, &app.grade);
                    }
                }
            }
        } else {
            app.ensure_preview(device, queue, renderer);
        }

        let pixels_per_point = egui_winit::pixels_per_point(&self.ctx, window);
        let raw_input = state.take_egui_input(window);
        let ctx = self.ctx.clone();
        crate::theme::apply(&ctx, app.dark);
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            crate::app::top_bar_ui(app, ui);
            // Bottom transport BEFORE the tab's central panel: side
            // panels first, central last (egui layout rule).
            crate::transport::transport_ui(app, ui);
            match app.tab {
                Tab::Scripts => crate::tabs::scripts::scripts_ui(app, ui),
                Tab::Studio => crate::tabs::studio::studio_ui(app, ui, device, queue),
            }
            // Model drawer floats above everything.
            if app.show_models {
                let mut open = true;
                let c = ui.ctx().clone();
                egui::Window::new("Model Manager")
                    .open(&mut open)
                    .resizable(true)
                    .show(&c, |ui| {
                        crate::inspector::models_body(app, ui);
                    });
                if !open {
                    app.show_models = false;
                }
            }
            // Shortcuts (never while typing).
            if !ui.ctx().egui_wants_keyboard_input() {
                let mut keys = Vec::new();
                ui.ctx().input(|i| {
                    for key in [
                        egui::Key::Space,
                        egui::Key::ArrowUp,
                        egui::Key::ArrowDown,
                        egui::Key::Escape,
                    ] {
                        if i.key_pressed(key) {
                            keys.push(key);
                        }
                    }
                });
                for key in keys {
                    app.handle_key(key);
                }
            }
        });
        state.handle_platform_output(window, full_output.platform_output);
        // Drain (not just inspect) the deltas: epaint debug-asserts that a
        // dropped TexturesDelta is empty.
        let mut textures_delta = std::mem::take(&mut full_output.textures_delta);
        for (id, deltas) in textures_delta.set.drain() {
            for delta in deltas {
                renderer.update_texture(device, queue, id, &delta);
            }
        }
        let paint_jobs = ctx.tessellate(full_output.shapes, pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [cfg.width, cfg.height],
            pixels_per_point,
        };
        let bg = if app.dark {
            crate::theme::DARK_CANVAS
        } else {
            crate::theme::LIGHT_CANVAS
        };
        let clear = wgpu::Color {
            r: bg.r() as f64 / 255.0,
            g: bg.g() as f64 / 255.0,
            b: bg.b() as f64 / 255.0,
            a: 1.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lenspeak egui"),
        });
        let staging = renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen_desc);
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                surface.configure(device, cfg);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lenspeak egui pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(&mut pass.forget_lifetime(), &paint_jobs, &screen_desc);
        }
        queue.submit(staging.into_iter().chain([encoder.finish()]));
        queue.present(frame);
        for id in &textures_delta.free {
            renderer.free_texture(id);
        }
        app.save_config();
    }
}

impl ApplicationHandler for Runner {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_none() {
            self.init_gpu(el);
        }
    }

    fn window_event(
        &mut self,
        el: &ActiveEventLoop,
        _id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let consumed = if let (Some(state), Some(window)) =
            (self.egui_state.as_mut(), self.window.as_ref())
        {
            state.on_window_event(window, &event).consumed
        } else {
            false
        };
        let _ = consumed;
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let (Some(surface), Some(device), Some(cfg)) = (
                    self.surface.as_ref(),
                    self.device.as_ref(),
                    self.surface_config.as_mut(),
                ) {
                    cfg.width = size.width.max(1);
                    cfg.height = size.height.max(1);
                    surface.configure(device, cfg);
                }
            }
            WindowEvent::RedrawRequested => self.paint_frame(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

/// Launch the studio window. Never returns until the window closes.
pub fn run() {
    let app = StudioApp::new();
    let mut runner = Runner::new(app);
    let event_loop = winit::event_loop::EventLoop::new().expect("event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut runner).expect("event loop");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic-key drive of the shortcut dispatcher: Up/Down nudge the
    /// configured WPM by ±10 without touching hardware or windows.
    #[test]
    fn shortcuts_nudge_speed_without_recording() {
        let mut app = StudioApp::new();
        let before = app.config.notch.manual_wpm;
        app.handle_key(egui::Key::ArrowUp);
        assert!(
            (app.config.notch.manual_wpm - before - 10.0).abs() < f32::EPSILON,
            "Up should add 10 WPM"
        );
        app.handle_key(egui::Key::ArrowDown);
        assert!(
            (app.config.notch.manual_wpm - before).abs() < f32::EPSILON,
            "Down should undo the nudge"
        );
    }

    /// Space (pause) and Esc (abort/close) are safe no-ops when idle: no
    /// lane exists and no notch window is spawned by the dispatcher.
    #[test]
    fn esc_and_space_are_noops_when_idle() {
        let mut app = StudioApp::new();
        app.handle_key(egui::Key::Space);
        assert!(matches!(app.rec, RecState::Idle));
        app.handle_key(egui::Key::Escape);
        assert!(matches!(app.rec, RecState::Idle));
        assert!(app.notch.is_none());
    }
}
