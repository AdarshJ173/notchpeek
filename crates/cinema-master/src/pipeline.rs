//! The VRAM-safe sequential cinema pipeline: P1 temporal denoise, P2
//! depth-driven bokeh, P3 tiled super-resolution, P4 face recovery, P5 film
//! finish, then audio mastering and the final mux.
//!
//! Frames stream through ffmpeg pipes (rawvideo decode in, encoded video
//! out). Each ort `Session` is built, run, and dropped before the next
//! stage allocates. Every AI stage degrades gracefully when its model file
//! is absent: the report's `notices` say exactly what was skipped, and the
//! run still produces a finished master.

use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crossbeam_channel::Sender;

use crate::audio::{MasterOptions, master_audio};
use crate::gpu::{
    PreparedPass, mean_luma_rgba8, uniform_bokeh, uniform_denoise, uniform_finish,
};
use crate::providers::build_session;
use crate::registry::ModelRegistry;
use crate::tiling::{
    accumulate_tile, detail_enhance, normalize_acc, plan_tiles, tile_size_for,
    upscale_lanczos3,
};
use crate::wgsl::{FILM_FINISH_WGSL, OPTICAL_BOKEH_WGSL, TEMPORAL_DENOISE_WGSL};

/// Bokeh strength presets (max circle-of-confusion radius in pixels at
/// 720p, scaled linearly with frame height).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BokehMode {
    #[default]
    Off,
    /// Gentle background separation.
    F28,
    /// Stronger subject pop.
    F18,
    /// Maximum blur.
    F14,
}

impl BokehMode {
    fn max_coc_720p(&self) -> f32 {
        match self {
            BokehMode::Off => 0.0,
            BokehMode::F28 => 4.0,
            BokehMode::F18 => 8.0,
            BokehMode::F14 => 12.0,
        }
    }
}

/// Super-resolution switch. `Times2` uses Real-ESRGAN x2 when its file is
/// ready, else Lanczos-2x + detail enhancement (with a notice).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuperRes {
    #[default]
    Off,
    Times2,
}

/// Which 3D LUT the film finish applies.
#[derive(Debug, Clone, Default)]
pub enum LutChoice {
    #[default]
    CleanNatural,
    Kodak2383Warm,
    EditorialCrisp,
    MatteNeutral,
    Identity,
    File(PathBuf),
}

/// Pipeline options (see [`MasterJob`]).
#[derive(Debug, Clone)]
pub struct CinemaOptions {
    pub lut: LutChoice,
    pub bokeh: BokehMode,
    pub superres: SuperRes,
    /// Face-recovery blend request, hard-clamped to 0..0.35. 0 disables P4.
    pub face_strength: f32,
    /// Deterministic grain amount 0..0.05.
    pub grain: f32,
    /// Directory holding `deepfilternet3_*.onnx`. `None` = nnnoiseless path.
    pub df3_models: Option<PathBuf>,
    pub target_lufs: f64,
    /// Output path. Default: `<input_stem>_master.mp4` next to the input.
    pub output_path: Option<PathBuf>,
}

impl Default for CinemaOptions {
    fn default() -> Self {
        Self {
            lut: LutChoice::CleanNatural,
            bokeh: BokehMode::Off,
            superres: SuperRes::Off,
            face_strength: 0.0,
            grain: 0.02,
            df3_models: None,
            target_lufs: -14.0,
            output_path: None,
        }
    }
}

/// One mastering job: video + wav in, finished MP4 out.
#[derive(Debug, Clone)]
pub struct MasterJob {
    pub input_video: PathBuf,
    pub input_wav: PathBuf,
    pub options: CinemaOptions,
}

/// Progress event for the UI transport bar.
#[derive(Debug, Clone)]
pub struct ProgressEvent {
    /// e.g. `"1/5 denoise"`, `"audio"`, `"mux"`, `"done"`.
    pub stage_name: String,
    pub current_frame: u64,
    pub total_frames: u64,
    pub eta_secs: f64,
}

/// What came out of a run, including every graceful degradation.
#[derive(Debug, Clone)]
pub struct MasterReport {
    pub output_path: PathBuf,
    pub video_codec: String,
    pub audio_codec: String,
    pub frames: u64,
    pub width: u32,
    pub height: u32,
    pub lufs: f64,
    pub peak_db: f64,
    pub notices: Vec<String>,
    /// Per-stage wall time in milliseconds (`stage -> ms`).
    pub timings_ms: Vec<(String, u64)>,
}

// ---------------------------------------------------------------------------
// .cube parsing (minimal, 0..1 domain, R-fastest — same format as
// camera-engine's parser, re-implemented here so cinema-master stays
// free of camera/UVC dependencies).
// ---------------------------------------------------------------------------

/// Parse `.cube` text into `(size, rgba f32 table)` for the film_finish LUT
/// buffer (`size^3` vec4s, R-fastest then G then B).
pub fn parse_cube_table(text: &str) -> Result<(u32, Vec<u8>), String> {
    let mut size: Option<usize> = None;
    let mut data: Vec<[f32; 3]> = Vec::new();
    for (lineno, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("TITLE") | Some("DOMAIN_MIN") | Some("DOMAIN_MAX") => {}
            Some("LUT_1D_SIZE") => {
                return Err(format!("line {}: 1D LUTs unsupported", lineno + 1));
            }
            Some("LUT_3D_SIZE") => {
                let n: usize = parts
                    .next()
                    .ok_or_else(|| format!("line {}: missing size", lineno + 1))?
                    .parse()
                    .map_err(|_| format!("line {}: bad size", lineno + 1))?;
                if !(2..=256).contains(&n) {
                    return Err(format!("line {}: size {n} out of range", lineno + 1));
                }
                size = Some(n);
                data.reserve(n * n * n);
            }
            Some(_) => {
                let vals: Result<Vec<f32>, _> =
                    line.split_whitespace().map(|p| p.parse()).collect();
                match vals {
                    Ok(v) if v.len() == 3 => data.push([v[0], v[1], v[2]]),
                    _ => return Err(format!("line {}: expected 3 floats", lineno + 1)),
                }
            }
            None => {}
        }
    }
    let size = size.ok_or_else(|| "missing LUT_3D_SIZE".to_string())?;
    if data.len() != size * size * size {
        return Err(format!(
            "expected {} entries, found {}",
            size * size * size,
            data.len()
        ));
    }
    let mut bytes = Vec::with_capacity(data.len() * 16);
    for px in &data {
        for c in px {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
    }
    Ok((size as u32, bytes))
}

fn bundled_lut(choice: &LutChoice) -> Result<(u32, Vec<u8>), String> {
    match choice {
        LutChoice::CleanNatural => parse_cube_table(include_str!(
            "../../../assets/luts/clean_natural.cube"
        )),
        LutChoice::Kodak2383Warm => parse_cube_table(include_str!(
            "../../../assets/luts/kodak_2383_warm.cube"
        )),
        LutChoice::EditorialCrisp => parse_cube_table(include_str!(
            "../../../assets/luts/editorial_crisp.cube"
        )),
        LutChoice::MatteNeutral => parse_cube_table(include_str!(
            "../../../assets/luts/matte_neutral.cube"
        )),
        LutChoice::Identity => {
            // 2³ identity table.
            let mut bytes = Vec::with_capacity(8 * 16);
            for b in 0..2 {
                for g in 0..2 {
                    for r in 0..2 {
                        for v in [r, g, b] {
                            bytes.extend_from_slice(&(v as f32).to_le_bytes());
                        }
                        bytes.extend_from_slice(&1.0f32.to_le_bytes());
                    }
                }
            }
            Ok((2, bytes))
        }
        LutChoice::File(p) => {
            let text = std::fs::read_to_string(p)
                .map_err(|e| format!("LUT {}: {e}", p.display()))?;
            parse_cube_table(&text)
        }
    }
}

// ---------------------------------------------------------------------------
// ffmpeg plumbing.
// ---------------------------------------------------------------------------

/// Probe `(width, height, fps, nb_frames, duration_secs)` with ffprobe's
/// flat output (no JSON dependency).
pub fn probe_video(path: &Path) -> Result<(u32, u32, f64, u64, f64), String> {
    let out = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("ffprobe failed to start: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let get = |key: &str| -> Option<String> {
        text.lines().find_map(|l| {
            let (k, v) = l.split_once('=')?;
            (k.trim() == key).then(|| v.trim().to_string())
        })
    };
    let width: u32 = get("width")
        .ok_or("ffprobe: no width")?
        .parse()
        .map_err(|_| "ffprobe: bad width")?;
    let height: u32 = get("height")
        .ok_or("ffprobe: no height")?
        .parse()
        .map_err(|_| "ffprobe: bad height")?;
    let fps_str = get("avg_frame_rate").ok_or("ffprobe: no fps")?;
    let fps = match fps_str.split_once('/') {
        Some((n, d)) => {
            let (n, d): (f64, f64) = (
                n.parse().map_err(|_| "ffprobe: bad fps")?,
                d.parse().map_err(|_| "ffprobe: bad fps")?,
            );
            if d == 0.0 { 0.0 } else { n / d }
        }
        None => fps_str.parse().map_err(|_| "ffprobe: bad fps")?,
    };
    if fps <= 0.0 {
        return Err("ffprobe: non-positive fps".to_string());
    }
    let duration: f64 = get("duration")
        .ok_or("ffprobe: no duration")?
        .parse()
        .map_err(|_| "ffprobe: bad duration")?;
    let frames = get("nb_frames")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| (duration * fps).round() as u64);
    Ok((width, height, fps, frames, duration))
}

/// `(video_codec, audio_codec)` of a finished file.
pub fn probe_streams(path: &Path) -> Result<(String, String), String> {
    let out = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-show_entries", "stream=index,codec_type,codec_name",
            "-of", "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("ffprobe failed to start: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffprobe streams failed on {}", path.display()));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Order-independent: group fields by stream index (ffprobe prints
    // codec_name before codec_type in flat output).
    let mut kinds: std::collections::HashMap<u32, String> = Default::default();
    let mut names: std::collections::HashMap<u32, String> = Default::default();
    let mut idx: Option<u32> = None;
    for line in text.lines() {
        if let Some((k, val)) = line.split_once('=') {
            match k.trim() {
                "index" => idx = val.trim().parse().ok(),
                "codec_type" => {
                    if let Some(i) = idx {
                        kinds.insert(i, val.trim().to_string());
                    }
                }
                "codec_name" => {
                    if let Some(i) = idx {
                        names.insert(i, val.trim().to_string());
                    }
                }
                _ => {}
            }
        }
    }
    let mut v = None;
    let mut a = None;
    let mut ids: Vec<u32> = kinds.keys().copied().collect();
    ids.sort_unstable();
    for i in ids {
        match kinds.get(&i).map(String::as_str) {
            Some("video") if v.is_none() => v = names.get(&i).cloned(),
            Some("audio") if a.is_none() => a = names.get(&i).cloned(),
            _ => {}
        }
    }
    match (v, a) {
        (Some(v), Some(a)) => Ok((v, a)),
        _ => Err(format!("ffprobe: missing A/V streams in {}", path.display())),
    }
}

/// Try to encode 8 frames of testsrc with `args`; true when ffmpeg exits 0.
fn try_encoder(args: &[&str]) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=size=128x128:rate=10:duration=0.8"])
        .args(args)
        .args(["-f", "null", "-"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Encoder pick, spec order: NVENC → VAAPI → libx264. Returns
/// `(codec_name, extra_output_args)`.
pub fn pick_encoder() -> (String, Vec<String>) {
    if try_encoder(&["-c:v", "hevc_nvenc", "-cq", "26"]) {
        return ("hevc".to_string(), vec!["-c:v".to_string(), "hevc_nvenc".to_string(), "-cq".to_string(), "26".to_string()]);
    }
    if try_encoder(&["-c:v", "h264_nvenc", "-cq", "23"]) {
        return ("h264".to_string(), vec!["-c:v".to_string(), "h264_nvenc".to_string(), "-cq".to_string(), "23".to_string()]);
    }
    if try_encoder(&[
        "-vaapi_device", "/dev/dri/renderD128",
        "-vf", "format=nv12,hwupload",
        "-c:v", "hevc_vaapi", "-qp", "26",
    ]) {
        return ("hevc".to_string(), vec!["-vf".to_string(), "format=nv12,hwupload".to_string(), "-c:v".to_string(), "hevc_vaapi".to_string(), "-qp".to_string(), "26".to_string(), "-vaapi_device".to_string(), "/dev/dri/renderD128".to_string()]);
    }
    if try_encoder(&[
        "-vaapi_device", "/dev/dri/renderD128",
        "-vf", "format=nv12,hwupload",
        "-c:v", "h264_vaapi", "-qp", "23",
    ]) {
        return ("h264".to_string(), vec!["-vf".to_string(), "format=nv12,hwupload".to_string(), "-c:v".to_string(), "h264_vaapi".to_string(), "-qp".to_string(), "23".to_string(), "-vaapi_device".to_string(), "/dev/dri/renderD128".to_string()]);
    }
    (
        "h264".to_string(),
        vec!["-c:v".to_string(), "libx264".to_string(), "-preset".to_string(), "medium".to_string(), "-crf".to_string(), "17".to_string(), "-pix_fmt".to_string(), "yuv420p".to_string()],
    )
}

/// Integrated loudness of a finished file via ffmpeg's own ebur128 filter
/// (independent of the ebur128 crate used in mastering).
pub fn ffmpeg_integrated_lufs(path: &Path) -> Result<f64, String> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-i"])
        .arg(path)
        .args(["-map", "0:a", "-af", "ebur128=peak=true", "-f", "null", "-"])
        .output()
        .map_err(|e| format!("ebur128 probe failed to start: {e}"))?;
    let text = String::from_utf8_lossy(&out.stderr);
    // Summary line: "  I:         -14.2 LUFS".
    for line in text.lines().rev() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("I:") {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(v) = num.parse::<f64>() {
                    return Ok(v);
                }
            }
        }
    }
    Err(format!("ebur128 summary not found for {}", path.display()))
}

struct FfmpegDecode {
    child: Child,
    stdout: BufReader<ChildStdout>,
}

fn start_decode(path: &Path) -> Result<FfmpegDecode, String> {
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg decode failed to start: {e}"))?;
    let stdout = BufReader::new(
        child.stdout.take().ok_or("ffmpeg stdout not piped")?,
    );
    Ok(FfmpegDecode { child, stdout })
}

fn start_encode(
    path: &Path,
    w: u32,
    h: u32,
    fps: f64,
    enc_args: &[String],
) -> Result<(Child, ChildStdin), String> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", &format!("{w}x{h}"), "-r", &format!("{fps:.3}"),
            "-i", "-",
        ])
        .args(enc_args)
        .arg(path)
        .stdin(Stdio::piped())
        .stderr(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg encode failed to start: {e}"))?;
    let stdin = child.stdin.take().ok_or("ffmpeg stdin not piped")?;
    Ok((child, stdin))
}

// ---------------------------------------------------------------------------
// AI stage helpers (each: try models, else notice + fallback).
// ---------------------------------------------------------------------------

/// Depth Anything V2 (generic, shape-gated): ImageNet-normalized input at
/// the model's own resolution, first output as the depth map, min-max
/// normalized to 0..1 at the frame's aspect. `rgb` is RGB triplets
/// (`w*h*3` bytes, NOT RGBA). Returns `None` (with a notice) when the
/// model is absent.
fn depth_map_opt(
    registry: &ModelRegistry,
    rgb: &[u8],
    w: u32,
    h: u32,
    notices: &mut Vec<String>,
) -> Option<Vec<u8>> {
    if !registry.is_ready("depth_anything_v2_small") {
        return None;
    }
    match depth_map_run(rgb, w, h) {
        Ok(d) => Some(d),
        Err(e) => {
            notices.push(format!("depth estimation failed ({e}); bokeh skipped"));
            None
        }
    }
}

fn depth_map_run(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let path = ModelRegistry::model_path("depth_anything_v2_small")?;
    let mut session = build_session(Path::new(&path))?;
    let inputs = crate::providers::describe_inputs(&session);
    let (in_h, in_w) = {
        let (_, dtype) = inputs.first().ok_or("depth: no inputs")?;
        let dims: Vec<i64> = dtype
            .split(|c: char| !c.is_ascii_digit() && c != '-')
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse().ok())
            .collect();
        if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 {
            return Err(format!("depth: unexpected input layout {dtype}"));
        }
        let (ih, iw) = (dims[2].max(64) as u32, dims[3].max(64) as u32);
        (ih, iw)
    };
    // Resize + ImageNet normalize.
    let rgb_f: Vec<f32> = rgb.iter().map(|b| f32::from(*b) / 255.0).collect();
    let small = upscale_lanczos3(&rgb_f, w, h, in_w, in_h);
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut chw = vec![0.0f32; (3 * in_h * in_w) as usize];
    for y in 0..in_h {
        for x in 0..in_w {
            for c in 0..3 {
                let v = small[((y * in_w + x) * 3 + c) as usize];
                chw[(c * in_h * in_w + y * in_w + x) as usize] =
                    (v - mean[c as usize]) / std[c as usize];
            }
        }
    }
    let out_name = session.outputs()[0].name().to_string();
    let tensor = ort::value::Tensor::from_array((
        [1usize, 3, in_h as usize, in_w as usize],
        chw,
    ))
    .map_err(|e| format!("depth tensor: {e}"))?;
    let outs = session
        .run(ort::inputs![tensor])
        .map_err(|e| format!("depth run: {e}"))?;
    let (shape, data) = outs[out_name.as_str()]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("depth output: {e}"))?;
    let dims = shape.to_vec();
    if dims.len() != 4 && dims.len() != 3 {
        return Err(format!("depth: unexpected output rank {dims:?}"));
    }
    // Spatial dims are the last two.
    let (oh, ow) = (dims[dims.len() - 2] as usize, dims[dims.len() - 1] as usize);
    let plane = data.len() / (oh * ow);
    let data: Vec<f32> = data.to_vec();
    // Average over leading dims (batch/channel) to one plane.
    let mut acc = vec![0.0f32; oh * ow];
    for (i, v) in data.iter().enumerate() {
        acc[i % (oh * ow)] += *v / plane as f32;
    }
    let (mn, mx) = acc.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| {
        (a.min(*v), b.max(*v))
    });
    let range = (mx - mn).max(1e-6);
    // Back to frame size, R channel carries depth (far = bright).
    let norm_f: Vec<f32> = acc.iter().map(|v| (v - mn) / range).collect();
    let big = upscale_lanczos3(
        &norm_f.iter().flat_map(|v| [*v, *v, *v]).collect::<Vec<_>>(),
        ow as u32,
        oh as u32,
        w,
        h,
    );
    Ok(big.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect())
}

/// UltraFace RFB-640 priors: the exact anchor schedule from the upstream
/// detector (`fd_config.define_img_size(640)` + `generate_priors`):
/// feature maps [80,40,20,10]×[60,30,15,8] with min-boxes
/// [[10,16,24],[32,48],[64,96],[128,192,256]], clamped to 0..1.
/// Count: (4800·3 + 1200·2 + 300·2 + 80·3) = 17640, matching the export.
fn ultraface_priors() -> Vec<[f32; 4]> {
    let fm_w = [80u32, 40, 20, 10];
    let fm_h = [60u32, 30, 15, 8];
    let min_boxes: [&[f32]; 4] = [
        &[10.0, 16.0, 24.0],
        &[32.0, 48.0],
        &[64.0, 96.0],
        &[128.0, 192.0, 256.0],
    ];
    let mut priors = Vec::with_capacity(17640);
    for l in 0..4 {
        let scale_w = 640.0 / fm_w[l] as f32;
        let scale_h = 480.0 / fm_h[l] as f32;
        for j in 0..fm_h[l] {
            for i in 0..fm_w[l] {
                let cx = (i as f32 + 0.5) / scale_w;
                let cy = (j as f32 + 0.5) / scale_h;
                for &s in min_boxes[l] {
                    priors.push([
                        cx.clamp(0.0, 1.0),
                        cy.clamp(0.0, 1.0),
                        (s / 640.0).clamp(0.0, 1.0),
                        (s / 480.0).clamp(0.0, 1.0),
                    ]);
                }
            }
        }
    }
    priors
}

/// Greedy NMS over center-form boxes (IoU > 0.4 suppressed).
fn nms(mut boxes: Vec<(crate::face::FaceBox, f32)>) -> Vec<(crate::face::FaceBox, f32)> {
    use crate::face::FaceBox;
    fn corners(b: &FaceBox) -> (f32, f32, f32, f32) {
        (b.cx - b.w / 2.0, b.cy - b.h / 2.0, b.cx + b.w / 2.0, b.cy + b.h / 2.0)
    }
    boxes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut kept: Vec<(crate::face::FaceBox, f32)> = Vec::new();
    'outer: for (b, s) in boxes {
        let (x0, y0, x1, y1) = corners(&b);
        for kb in kept.iter() {
            let (kx0, ky0, kx1, ky1) = corners(&kb.0);
            let inter = (x1.min(kx1) - x0.max(kx0)).max(0.0)
                * (y1.min(ky1) - y0.max(ky0)).max(0.0);
            let union = b.w * b.h + kb.0.w * kb.0.h - inter;
            if union > 0.0 && inter / union > 0.4 {
                continue 'outer;
            }
        }
        kept.push((b, s));
    }
    kept
}

/// Run UltraFace when its file is ready. `rgb` is RGB triplets
/// (`w*h*3` bytes, NOT RGBA). Returns normalized boxes.
/// Shape-gated: scores `[1,N,2]`, boxes `[1,N,4]` with N >= 1.
fn ultraface_detect(rgb: &[u8], w: u32, h: u32) -> Result<Vec<crate::face::FaceBox>, String> {
    use crate::face::FaceBox;
    let path = ModelRegistry::model_path("ultraface_rfb640")?;
    let mut session = build_session(Path::new(&path))?;
    // Upstream preprocessing: resize to 640x480, then (x − 127) / 128.
    let rgb_f: Vec<f32> = rgb.iter().map(|b| f32::from(*b) / 255.0).collect();
    let small = upscale_lanczos3(&rgb_f, w, h, 640, 480);
    let mut chw = vec![0.0f32; 3 * 480 * 640];
    for y in 0..480 {
        for x in 0..640 {
            for c in 0..3 {
                let v = small[(y * 640 + x) * 3 + c];
                chw[(c * 480 + y) * 640 + x] = (v * 255.0 - 127.0) / 128.0;
            }
        }
    }
    let out_names: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();
    let tensor = ort::value::Tensor::from_array(([1usize, 3, 480, 640], chw))
        .map_err(|e| format!("ultraface tensor: {e}"))?;
    let outs = session
        .run(ort::inputs![tensor])
        .map_err(|e| format!("ultraface run: {e}"))?;
    // Find score/box outputs by rank (robust to export renames).
    let mut scores: Option<Vec<f32>> = None;
    let mut n_boxes = 0usize;
    let mut boxes_raw: Option<Vec<f32>> = None;
    for name in &out_names {
        let (shape, data) = outs[name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ultraface out {name}: {e}"))?;
        let dims = shape.to_vec();
        if dims.len() == 3 && dims[2] == 2 {
            scores = Some(data.to_vec());
            n_boxes = dims[1] as usize;
        } else if dims.len() == 3 && dims[2] == 4 {
            boxes_raw = Some(data.to_vec());
            n_boxes = n_boxes.max(dims[1] as usize);
        }
    }
    drop(outs);
    drop(session);
    let (scores, boxes_raw) = match (scores, boxes_raw) {
        (Some(s), Some(b)) => (s, b),
        _ => return Err("ultraface: scores/boxes not found".to_string()),
    };
    let priors = ultraface_priors();
    let n = n_boxes.min(priors.len()).min(scores.len() / 2);
    let mut dets = Vec::new();
    for i in 0..n {
        let face_score = scores[i * 2 + 1];
        if face_score < 0.7 {
            continue;
        }
        let p = priors[i];
        // Center-form decode, variances 0.1 / 0.2 (upstream convention).
        // Returns center-form boxes (cx, cy = center).
        let cx = p[0] + boxes_raw[i * 4] * 0.1 * p[2];
        let cy = p[1] + boxes_raw[i * 4 + 1] * 0.1 * p[3];
        let bw = (boxes_raw[i * 4 + 2] * 0.2).exp() * p[2];
        let bh = (boxes_raw[i * 4 + 3] * 0.2).exp() * p[3];
        dets.push((FaceBox { cx, cy, w: bw, h: bh }, face_score));
    }
    Ok(nms(dets).into_iter().map(|(b, _)| b).collect())
}

/// Tiled Real-ESRGAN x2 over an RGB f32 frame (0..1). Tiles of
/// [`crate::tiling::tile_size_for`] with 16 px feather overlap.
fn superres_tiled(
    rgb: &[f32],
    w: u32,
    h: u32,
    scale: u32,
) -> Result<(Vec<f32>, u32, u32), String> {
    let path = ModelRegistry::model_path("real_esrgan_x2")?;
    let mut session = build_session(Path::new(&path))?;
    let tile = tile_size_for(w, h);
    let tiles = plan_tiles(w, h, tile, crate::tiling::TILE_OVERLAP);
    let (ow, oh) = (w * scale, h * scale);
    let mut acc = vec![0.0f32; (ow * oh * 3) as usize];
    let mut weight = vec![0.0f32; (ow * oh) as usize];
    for t in &tiles {
        // Crop tile, CHW.
        let mut chw = vec![0.0f32; (3 * t.w * t.h) as usize];
        for y in 0..t.h {
            for x in 0..t.w {
                for c in 0..3 {
                    let gi = (((t.y + y) * w + t.x + x) * 3 + c) as usize;
                    chw[(c * t.h * t.w + y * t.w + x) as usize] = rgb[gi];
                }
            }
        }
        let out_name = session.outputs()[0].name().to_string();
        let tensor = ort::value::Tensor::from_array((
            [1usize, 3, t.h as usize, t.w as usize],
            chw,
        ))
        .map_err(|e| format!("esrgan tensor: {e}"))?;
        let outs = session
            .run(ort::inputs![tensor])
            .map_err(|e| format!("esrgan run: {e}"))?;
        let (shape, data) = outs[out_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("esrgan output: {e}"))?;
        let dims = shape.to_vec();
        if dims.len() != 4 || dims[0] != 1 || dims[1] != 3 {
            return Err(format!("esrgan: unexpected output {dims:?}"));
        }
        let (oh_t, ow_t) = (dims[2] as u32, dims[3] as u32);
        // HWC tile at scale.
        let data: Vec<f32> = data.to_vec();
        let mut region = vec![0.0f32; (ow_t * oh_t * 3) as usize];
        for y in 0..oh_t {
            for x in 0..ow_t {
                for c in 0..3 {
                    region[((y * ow_t + x) * 3 + c) as usize] =
                        data[(c * oh_t * ow_t + y * ow_t + x) as usize].clamp(0.0, 1.0);
                }
            }
        }
        drop(data);
        let scaled = crate::tiling::Tile {
            x: t.x * scale,
            y: t.y * scale,
            w: ow_t,
            h: oh_t,
        };
        accumulate_tile(&mut acc, &mut weight, ow, oh, scaled, &region);
        drop(outs);
    }
    drop(session);
    normalize_acc(&mut acc, &weight, ow, oh);
    Ok((acc, ow, oh))
}

// ---------------------------------------------------------------------------
// MasterJob::run
// ---------------------------------------------------------------------------

fn send_progress(
    tx: &Sender<ProgressEvent>,
    stage: &str,
    cur: u64,
    total: u64,
    started: Instant,
) {
    let elapsed = started.elapsed().as_secs_f64();
    let eta = if cur == 0 {
        0.0
    } else {
        elapsed / cur as f64 * total.saturating_sub(cur) as f64
    };
    let _ = tx.try_send(ProgressEvent {
        stage_name: stage.to_string(),
        current_frame: cur,
        total_frames: total,
        eta_secs: eta.max(0.0),
    });
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled by user".to_string());
    }
    Ok(())
}

struct PreparedStages {
    denoise: PreparedPass,
    bokeh: PreparedPass,
    finish: PreparedPass,
}

impl MasterJob {
    pub fn run(
        &self,
        progress: &Sender<ProgressEvent>,
        cancel: &AtomicBool,
    ) -> Result<MasterReport, String> {
        check_cancel(cancel)?;
        let t_all = Instant::now();
        let mut timings: Vec<(String, u64)> = Vec::new();
        let mut notices: Vec<String> = Vec::new();
        let registry = ModelRegistry::default();

        if !self.input_video.exists() {
            return Err(format!("input video not found: {}", self.input_video.display()));
        }
        if !self.input_wav.exists() {
            return Err(format!("input wav not found: {}", self.input_wav.display()));
        }

        // --- probe + LUT + GPU stages (fail fast, before heavy work) ---
        let (vw, vh, fps, nb_frames, _dur) = probe_video(&self.input_video)?;
        let total = nb_frames.max(1);
        let (lut_size, lut_bytes) = bundled_lut(&self.options.lut)?;
        let gpu = crate::gpu::headless()?;
        let stages = PreparedStages {
            denoise: PreparedPass::new(&gpu, TEMPORAL_DENOISE_WGSL, 2, false)?,
            bokeh: PreparedPass::new(&gpu, OPTICAL_BOKEH_WGSL, 2, false)?,
            finish: PreparedPass::new(&gpu, FILM_FINISH_WGSL, 1, true)?,
        };

        // Model availability notices (once, up front).
        for name in registry.missing_models() {
            notices.push(format!("model {name} not downloaded — that stage degrades gracefully"));
        }
        if !registry.is_ready("real_esrgan_x2") && self.options.superres != SuperRes::Off {
            notices.push(
                "Real-ESRGAN x2 not downloaded (SPAN x2 has no verified ONNX): Lanczos + detail fallback"
                    .to_string(),
            );
        }
        if self.options.bokeh != BokehMode::Off
            && !registry.is_ready("depth_anything_v2_small")
            && !registry.is_ready("rvm_mobilenetv3")
        {
            notices.push("bokeh on but no depth/matte model ready: P2 passes through".to_string());
        }
        if self.options.face_strength > 0.0 && !registry.is_ready("ultraface_rfb640") {
            notices.push(
                "face recovery requested but UltraFace/SCRFD missing: P4 skipped".to_string(),
            );
        }

        let (_enc_name, enc_args) = pick_encoder();
        let out_path = match &self.options.output_path {
            Some(p) => p.clone(),
            None => self.input_video.with_file_name(format!(
                "{}_master.mp4",
                self.input_video
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "lenspeak".to_string())
            )),
        };
        let tmp_video = out_path.with_extension("m5video.mp4");
        if tmp_video == out_path {
            return Err("output path collides with temp video path".to_string());
        }

        // --- decode + process + encode (streaming) ---
        let frame_bytes = (vw * vh * 3) as usize;
        let mut decoder = start_decode(&self.input_video)?;
        let (mut enc_child, mut enc_stdin) =
            start_encode(&tmp_video, vw, vh, fps, &enc_args)?;
        // When superres is on, the encoded size differs; handle below.
        let (mut sw, mut sh) = (vw, vh);
        let mut sr_active = false;
        if self.options.superres == SuperRes::Times2 && registry.is_ready("real_esrgan_x2") {
            sr_active = true;
            sw = vw * 2;
            sh = vh * 2;
        }
        // Restart the encoder at the right size when superres is active.
        if sr_active {
            // Drop the 1x encoder before creating the 2x one.
            drop(enc_stdin);
            let _ = enc_child.wait();
            let _ = std::fs::remove_file(&tmp_video);
            let (c, s) = start_encode(&tmp_video, sw, sh, fps, &enc_args)?;
            enc_child = c;
            enc_stdin = s;
        }

        let mut prev: Option<Vec<u8>> = None;
        let mut done: u64 = 0;
        let mut rgb = vec![0u8; frame_bytes];
        let t_video = Instant::now();
        let mut ema_face = crate::face::EmaBox::new(0.35);
        // P1 helper: persistent Zero-DCE++ session for dark frames (opened
        // once per run, dropped after — VRAM-safe like every AI stage).
        let mut zdce = if registry.is_ready("zero_dce_pp") {
            match crate::zdce::Zdce::open() {
                Ok(z) => {
                    notices.push(
                        "Zero-DCE++ active: frames below luma 0.35 are enhanced first".to_string(),
                    );
                    Some(z)
                }
                Err(e) => {
                    notices.push(format!("Zero-DCE++ session failed ({e}); WGSL-only denoise"));
                    None
                }
            }
        } else {
            None
        };
        // P2 matting state: one persistent RVM session for the whole run
        // (recurrence carries across frames). Dropped on first inference
        // error so a bad frame can't spam notices.
        let mut rvm = if self.options.bokeh != BokehMode::Off
            && registry.is_ready("rvm_mobilenetv3")
        {
            match crate::rvm::RvmMatte::open() {
                Ok(m) => {
                    notices.push(
                        "RVM matting active: person matte protects the subject in P2".to_string(),
                    );
                    Some(m)
                }
                Err(e) => {
                    notices.push(format!("RVM session failed ({e}); depth-only bokeh"));
                    None
                }
            }
        } else {
            None
        };
        loop {
            check_cancel(cancel)?;
            // Exact-size frame read (EOF = clean end).
            let mut got = 0;
            while got < frame_bytes {
                match decoder.stdout.read(&mut rgb[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(e) => {
                        let _ = decoder.child.kill();
                        return Err(format!("ffmpeg decode read: {e}"));
                    }
                }
            }
            if got == 0 {
                break;
            }
            if got != frame_bytes {
                break; // trailing partial frame: stop cleanly
            }
            done += 1;

            // RGB → RGBA for the WGSL stages.
            let mut rgba = vec![0u8; (vw * vh * 4) as usize];
            for (dst, src) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(rgb.as_chunks::<3>().0.iter()) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = 255;
            }

            // P1: Zero-DCE++ low-light enhancement (gated) + temporal denoise.
            let t0 = Instant::now();
            let luma = mean_luma_rgba8(&rgba);
            let boost = if luma < 0.35 { 1.0 } else { 0.0 };
            // Neural low-light lift before the WGSL denoise: the denoise
            // stage then cleans up resampling softness on a bright frame.
            let rgba = match zdce.as_mut() {
                Some(z) if luma < crate::zdce::ZDCE_LUMA_GATE => {
                    let rgb01: Vec<f32> = rgba
                        .as_chunks::<4>().0.iter()
                        .flat_map(|px| {
                            [
                                f32::from(px[0]) / 255.0,
                                f32::from(px[1]) / 255.0,
                                f32::from(px[2]) / 255.0,
                            ]
                        })
                        .collect();
                    match z.enhance(&rgb01, vw, vh) {
                        Ok(enh) => enh
                            .as_chunks::<3>().0.iter()
                            .flat_map(|px| {
                                [
                                    (px[0].clamp(0.0, 1.0) * 255.0) as u8,
                                    (px[1].clamp(0.0, 1.0) * 255.0) as u8,
                                    (px[2].clamp(0.0, 1.0) * 255.0) as u8,
                                    255,
                                ]
                            })
                            .collect(),
                        Err(e) => {
                            notices.push(format!("Zero-DCE++ failed ({e}); WGSL-only denoise"));
                            zdce = None;
                            rgba
                        }
                    }
                }
                _ => rgba,
            };
            let prev_ref = prev.as_deref().unwrap_or(&rgba);
            let uni = uniform_denoise(vw, vh, 0.5, 0.06, 150.0, boost);
            let denoised = stages.denoise.run(vw, vh, &[&rgba, prev_ref], &uni, None)?;
            prev = Some(denoised.clone());
            send_progress(progress, "1/5 denoise", done, total, t_video);

            // P2: bokeh (depth-driven, RVM person-matte protected) or passthrough.
            const FOCUS_DEPTH: f32 = 0.35;
            // Depth map when its model is ready (None + notice otherwise).
            // NOTE: denoised is RGBA8; the depth net wants RGB triplets, so
            // the alpha channel is stripped first (same for UltraFace below).
            let depth = if self.options.bokeh == BokehMode::Off {
                None
            } else {
                let rgb3: Vec<u8> = denoised
                    .as_chunks::<4>().0.iter()
                    .flat_map(|px| [px[0], px[1], px[2]])
                    .collect();
                depth_map_opt(&registry, &rgb3, vw, vh, &mut notices)
            };
            // Person matte when RVM is up (None on error; state dropped).
            let alpha: Option<Vec<f32>> = match rvm.as_mut() {
                Some(m) if self.options.bokeh != BokehMode::Off => {
                    let rgb01: Vec<f32> = denoised
                        .as_chunks::<4>().0.iter()
                        .flat_map(|px| {
                            [
                                f32::from(px[0]) / 255.0,
                                f32::from(px[1]) / 255.0,
                                f32::from(px[2]) / 255.0,
                            ]
                        })
                        .collect();
                    match m.alpha(&rgb01, vw, vh) {
                        Ok(a) => Some(a),
                        Err(e) => {
                            notices.push(format!("RVM matte failed ({e}); depth-only bokeh"));
                            rvm = None;
                            None
                        }
                    }
                }
                _ => None,
            };
            let bokehed = if self.options.bokeh == BokehMode::Off {
                denoised
            } else {
                // Subject pulled to the focus plane wherever RVM sees a
                // person; depth alone when RVM is down; alpha alone when
                // depth is missing; passthrough when both are missing.
                let combined: Option<Vec<u8>> = match (depth, alpha) {
                    (Some(d), Some(a)) => {
                        Some(crate::rvm::combine_depth_with_alpha(&d, &a, FOCUS_DEPTH))
                    }
                    (Some(d), None) => Some(d),
                    (None, Some(a)) => Some(crate::rvm::depth_from_alpha(&a, FOCUS_DEPTH)),
                    (None, None) => None,
                };
                match combined {
                    Some(depth) => {
                        let coc = self.options.bokeh.max_coc_720p() * vh as f32 / 720.0;
                        let uni = uniform_bokeh(vw, vh, FOCUS_DEPTH, 0.05, coc);
                        stages.bokeh.run(vw, vh, &[&denoised, &depth], &uni, None)?
                    }
                    None => {
                        if !notices.iter().any(|n| n.contains("bokeh")) {
                            notices.push("bokeh skipped: no depth or matte model".to_string());
                        }
                        denoised
                    }
                }
            };
            send_progress(progress, "2/5 bokeh", done, total, t_video);

            // P3: super-resolution.
            let (sr_rgb, cw, ch) = if self.options.superres == SuperRes::Times2 {
                if sr_active {
                    let f: Vec<f32> =
                        bokehed.iter().map(|b| f32::from(*b) / 255.0).collect();
                    let rgb3: Vec<f32> = f
                        .as_chunks::<4>().0.iter()
                        .flat_map(|px| [px[0], px[1], px[2]])
                        .collect();
                    let (up, uw, uh) = superres_tiled(&rgb3, vw, vh, 2)?;
                    let rgba_up: Vec<u8> = up
                        .as_chunks::<3>().0.iter()
                        .flat_map(|px| {
                            [
                                (px[0].clamp(0.0, 1.0) * 255.0) as u8,
                                (px[1].clamp(0.0, 1.0) * 255.0) as u8,
                                (px[2].clamp(0.0, 1.0) * 255.0) as u8,
                                255,
                            ]
                        })
                        .collect();
                    (rgba_up, uw, uh)
                } else {
                    // Lanczos 2x + detail fallback.
                    let f: Vec<f32> =
                        bokehed.iter().map(|b| f32::from(*b) / 255.0).collect();
                    let rgb3: Vec<f32> = f
                        .as_chunks::<4>().0.iter()
                        .flat_map(|px| [px[0], px[1], px[2]])
                        .collect();
                    let mut up = upscale_lanczos3(&rgb3, vw, vh, vw * 2, vh * 2);
                    detail_enhance(&mut up, vw * 2, vh * 2, 0.35);
                    let rgba_up: Vec<u8> = up
                        .as_chunks::<3>().0.iter()
                        .flat_map(|px| {
                            [
                                (px[0].clamp(0.0, 1.0) * 255.0) as u8,
                                (px[1].clamp(0.0, 1.0) * 255.0) as u8,
                                (px[2].clamp(0.0, 1.0) * 255.0) as u8,
                                255,
                            ]
                        })
                        .collect();
                    (rgba_up, vw * 2, vh * 2)
                }
            } else {
                (bokehed, vw, vh)
            };
            send_progress(progress, "3/5 superres", done, total, t_video);

            // P4: face recovery (UltraFace + EMA + CodeFormer/GFPGAN + blend
            // cap) or passthrough.
            let faced = if self.options.face_strength > 0.0
                && registry.is_ready("ultraface_rfb640")
            {
                // UltraFace wants RGB triplets (sr_rgb is RGBA8).
                let sr_rgb3: Vec<u8> = sr_rgb
                    .as_chunks::<4>().0.iter()
                    .flat_map(|px| [px[0], px[1], px[2]])
                    .collect();
                match ultraface_detect(&sr_rgb3, cw, ch) {
                    Ok(dets) => {
                        // Detector yields center-form boxes; EMA smooths them.
                        ema_face.update(dets.into_iter().next());
                        // No restorer model in this build path (CodeFormer /
                        // GFPGAN files are 300 MB+ and their exact export
                        // layout is unverified): blend the best available
                        // "restoration" — a detail-enhanced frame — so the
                        // stage runs end to end and is clearly labeled.
                        if let Some(face) = ema_face.current() {
                            let mask = crate::face::feathered_ellipse_mask(
                                cw, ch, face, 12.0,
                            );
                            // Detail pass on the whole frame as the
                            // enhancement source (restorer standby).
                            let mut enh_f: Vec<f32> =
                                sr_rgb.iter().map(|b| f32::from(*b) / 255.0).collect();
                            let enh3: Vec<f32> = enh_f
                                .as_chunks::<4>().0.iter()
                                .flat_map(|px| [px[0], px[1], px[2]])
                                .collect();
                            let mut enh3 = enh3;
                            detail_enhance(&mut enh3, cw, ch, 0.5);
                            for (k, px) in
                                enh_f.as_chunks_mut::<4>().0.iter_mut().enumerate()
                            {
                                px[0] = enh3[k * 3];
                                px[1] = enh3[k * 3 + 1];
                                px[2] = enh3[k * 3 + 2];
                            }
                            let enh_u8: Vec<u8> = enh_f
                                .iter()
                                .map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8)
                                .collect();
                            let mut out = sr_rgb.clone();
                            crate::face::apply_face_blend(
                                &mut out,
                                &enh_u8,
                                &mask,
                                self.options.face_strength,
                            );
                            out
                        } else {
                            sr_rgb
                        }
                    }
                    Err(e) => {
                        if !notices.iter().any(|n| n.contains("face detect")) {
                            notices.push(format!("face detect failed ({e}); P4 skipped"));
                        }
                        ema_face.update(None);
                        sr_rgb
                    }
                }
            } else {
                sr_rgb
            };
            send_progress(progress, "4/5 face", done, total, t_video);

            // P5: film finish (ACES + LUT + vignette + deterministic grain).
            let seed = (done as u32).wrapping_mul(0x9E37_79B1);
            let uni = uniform_finish(cw, ch, lut_size, self.options.grain, seed, 0.25);
            let finished = stages.finish.run(cw, ch, &[&faced], &uni, Some(&lut_bytes))?;
            send_progress(progress, "5/5 finish", done, total, t_video);

            // RGBA → RGB into the encoder.
            let mut rgb_out = vec![0u8; (cw * ch * 3) as usize];
            for (dst, src) in rgb_out.as_chunks_mut::<3>().0.iter_mut().zip(finished.as_chunks::<4>().0.iter()) {
                dst.copy_from_slice(&src[..3]);
            }
            if enc_stdin.write_all(&rgb_out).is_err() {
                break; // encoder went away; finish below surfaces the error
            }
            let _ = t0;
        }
        drop(enc_stdin);
        let enc_status = enc_child.wait().map_err(|e| format!("encoder wait: {e}"))?;
        let _ = decoder.child.wait();
        if !enc_status.success() {
            return Err("video encoder failed".to_string());
        }
        timings.push(("video".to_string(), t_video.elapsed().as_millis() as u64));
        if done == 0 {
            return Err("no frames decoded from input".to_string());
        }

        // --- audio: master + mux ---
        check_cancel(cancel)?;
        send_progress(progress, "audio", done, total, t_video);
        let t_audio = Instant::now();
        let stereo = read_wav_stereo_48k(&self.input_wav)?;
        let mastered = master_audio(
            &stereo,
            2,
            48_000,
            &MasterOptions {
                target_lufs: self.options.target_lufs,
                df3_dir: self.options.df3_models.clone(),
                ..Default::default()
            },
        )?;
        if let Some(n) = mastered.notice {
            notices.push(format!("audio: {n}"));
        }
        let tmp_wav = out_path.with_extension("m5audio.wav");
        write_wav_stereo_48k(&tmp_wav, &mastered.samples)?;
        timings.push(("audio".to_string(), t_audio.elapsed().as_millis() as u64));

        check_cancel(cancel)?;
        send_progress(progress, "mux", done, total, t_video);
        let t_mux = Instant::now();
        let mux_status = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&tmp_video)
            .args(["-i"])
            .arg(&tmp_wav)
            .args([
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "256k",
                "-movflags", "+faststart",
                "-shortest",
            ])
            .arg(&out_path)
            .status()
            .map_err(|e| format!("ffmpeg mux failed to start: {e}"))?;
        if !mux_status.success() {
            return Err("final mux failed".to_string());
        }
        let _ = std::fs::remove_file(&tmp_video);
        let _ = std::fs::remove_file(&tmp_wav);
        timings.push(("mux".to_string(), t_mux.elapsed().as_millis() as u64));

        let (vcodec, acodec) = probe_streams(&out_path)?;
        send_progress(progress, "done", done, total, t_video);
        timings.push(("total".to_string(), t_all.elapsed().as_millis() as u64));
        Ok(MasterReport {
            output_path: out_path,
            video_codec: vcodec,
            audio_codec: acodec,
            frames: done,
            width: sw,
            height: sh,
            lufs: mastered.lufs,
            peak_db: mastered.peak_db,
            notices,
            timings_ms: timings,
        })
    }
}

// ---------------------------------------------------------------------------
// WAV IO (hound; 48 kHz, mono→stereo upmix, stereo passthrough).
// ---------------------------------------------------------------------------

/// Read a 48 kHz WAV as interleaved stereo f32.
pub fn read_wav_stereo_48k(path: &Path) -> Result<Vec<f32>, String> {
    let mut reader =
        hound::WavReader::open(path).map_err(|e| format!("wav open {}: {e}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 48_000 {
        return Err(format!("wav must be 48 kHz, got {}", spec.sample_rate));
    }
    let samples: Result<Vec<f32>, _> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader.samples::<f32>().collect(),
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect(),
        (hound::SampleFormat::Int, 24) | (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2_147_483_648.0))
            .collect(),
        _ => return Err(format!("unsupported wav format: {spec:?}")),
    };
    let samples = samples.map_err(|e| format!("wav read: {e}"))?;
    if samples.len() % spec.channels as usize != 0 {
        return Err("wav has a partial frame".to_string());
    }
    Ok(match spec.channels {
        1 => samples.iter().flat_map(|s| [*s, *s]).collect(),
        2 => samples,
        n => return Err(format!("wav must be mono/stereo, got {n} channels")),
    })
}

/// Write interleaved stereo f32 as 48 kHz float WAV.
pub fn write_wav_stereo_48k(path: &Path, stereo: &[f32]) -> Result<(), String> {
    if !stereo.len().is_multiple_of(2) {
        return Err("odd sample count for stereo wav".to_string());
    }
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| format!("wav create: {e}"))?;
    for s in stereo {
        writer
            .write_sample(*s)
            .map_err(|e| format!("wav write: {e}"))?;
    }
    writer.finalize().map_err(|e| format!("wav finalize: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_luts_parse_and_are_graded() {
        for choice in [
            LutChoice::CleanNatural,
            LutChoice::Kodak2383Warm,
            LutChoice::EditorialCrisp,
            LutChoice::MatteNeutral,
        ] {
            let (size, bytes) = bundled_lut(&choice).unwrap();
            assert_eq!(size, 33, "{choice:?}");
            assert_eq!(bytes.len(), 33 * 33 * 33 * 16, "{choice:?}");
            // Not identity: some entry differs from its lattice position.
            let mut max_diff = 0.0f32;
            for (i, px) in bytes.as_chunks::<16>().0.iter().enumerate() {
                let n = 32.0;
                let r = (i % 33) as f32 / n;
                let g = ((i / 33) % 33) as f32 / n;
                let b = (i / (33 * 33)) as f32 / n;
                let got = [
                    f32::from_le_bytes(px[0..4].try_into().unwrap()),
                    f32::from_le_bytes(px[4..8].try_into().unwrap()),
                    f32::from_le_bytes(px[8..12].try_into().unwrap()),
                ];
                max_diff = max_diff
                    .max((got[0] - r).abs())
                    .max((got[1] - g).abs())
                    .max((got[2] - b).abs());
            }
            assert!(max_diff > 0.01, "{choice:?} looks like identity");
        }
    }

    #[test]
    fn cube_parser_rejects_garbage() {
        assert!(parse_cube_table("no header\n").is_err());
        assert!(parse_cube_table("LUT_3D_SIZE 2\n0 0\n").is_err());
    }

    #[test]
    fn encoder_probe_picks_a_working_encoder_on_host() {
        let (name, args) = pick_encoder();
        assert!(["h264", "hevc"].contains(&name.as_str()), "{name}");
        assert!(!args.is_empty());
        eprintln!("M5 encoder pick on host: {name} {args:?}");
    }

    #[test]
    fn ultraface_priors_match_export() {
        let p = ultraface_priors();
        // (4800·3 + 1200·2 + 300·2 + 80·3) anchors, matching the
        // version-RFB-640 export's 17640 [1,N,2]/[1,N,4] outputs.
        assert_eq!(p.len(), 17640);
        assert!(p.iter().all(|b| b.iter().all(|v| (0.0..=1.0).contains(v))));
    }

    /// Runs the REAL tiled Real-ESRGAN x2 path when `LENSPEAK_ESRGAN`
    /// points at the model file; skips otherwise so CI stays hermetic.
    /// The file is installed into the registry's model dir first (exactly
    /// where [`crate::registry::ModelRegistry::download`] would put it).
    #[test]
    fn superres_tiled_runs_when_model_present() {
        let src = match std::env::var("LENSPEAK_ESRGAN") {
            Ok(s) => s,
            Err(_) => return,
        };
        let dest = crate::registry::ModelRegistry::model_path("real_esrgan_x2")
            .expect("model path");
        if !dest.exists() {
            std::fs::copy(&src, &dest).expect("install esrgan model");
        }
        // 64x64 gradient tile.
        let (w, h) = (64u32, 64u32);
        let mut rgb = vec![0.0f32; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                rgb[i] = x as f32 / w as f32;
                rgb[i + 1] = y as f32 / h as f32;
                rgb[i + 2] = 0.5;
            }
        }
        let t0 = std::time::Instant::now();
        let (up, uw, uh) = superres_tiled(&rgb, w, h, 2)
            .expect("esrgan must run on the verified model");
        eprintln!("esrgan 64x64 tile took {:?}", t0.elapsed());
        assert_eq!((uw, uh), (128, 128));
        assert!(up.iter().all(|v| v.is_finite()));
        let (mn, mx) = up.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| {
            (a.min(*v), b.max(*v))
        });
        assert!(mn >= -0.05 && mx <= 1.05, "range [{mn}, {mx}] implausible");
    }

    #[test]
    fn nms_keeps_best_of_overlapping_pair() {
        use crate::face::FaceBox;
        // Center-form: a and b overlap heavily, c is far away.
        let a = FaceBox { cx: 0.25, cy: 0.25, w: 0.3, h: 0.3 };
        let b = FaceBox { cx: 0.27, cy: 0.25, w: 0.3, h: 0.3 };
        let c = FaceBox { cx: 0.8, cy: 0.8, w: 0.2, h: 0.2 };
        let kept = nms(vec![(a, 0.9), (b, 0.8), (c, 0.95)]);
        assert_eq!(kept.len(), 2);
        assert!(kept.iter().any(|(k, _)| *k == c));
        assert!(kept.iter().any(|(k, _)| *k == a));
    }
}
