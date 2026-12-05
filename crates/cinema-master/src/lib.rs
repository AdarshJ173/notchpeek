//! Cinema mastering: VRAM-safe sequential pipeline (temporal denoise, bokeh,
//! super-resolution, face recovery, film finish), film-grade audio mastering
//! to −14 LUFS, a verified model registry with resumable downloads, and a
//! naga-validated + headless-GPU-tested WGSL stage set.
//!
//! Every AI stage degrades gracefully when its model is missing (see
//! [`pipeline`]): the crate works fully out of the box with zero models.

pub mod audio;
pub mod df3;
pub mod face;
pub mod gpu;
pub mod pipeline;
pub mod providers;
pub mod registry;
pub mod restore;
pub mod rvm;
pub mod span;
pub mod tiling;
pub mod wgsl;
pub mod zdce;

pub use audio::{
    MasterOptions, MasteredAudio, SoftKneeCompressor, db_to_linear, denoise_silence_frame,
    highpass_80hz, integrated_lufs_stereo, master_audio, meter_48k_stereo, nn_denoise_channel,
    peaking_eq, rms_dbfs, spectral_gate, synthetic_noisy_speech_secs, true_peak_db,
};
pub use face::{
    EmaBox, FaceBox, MAX_FACE_BLEND, apply_face_blend, clamp_blend, feathered_ellipse_mask,
    iou, nms, ultraface_detect, ultraface_priors,
};
pub use gpu::{
    PreparedPass, headless, mean_luma_rgba8, residual_variance, run_compute_rgba8,
    uniform_bokeh, uniform_bytes, uniform_denoise, uniform_finish, uniform_mixed,
};
pub use rvm::{
    RvmMatte, combine_depth_with_alpha, depth_from_alpha, depth_to_rgba, rec_shapes,
    working_res,
};
pub use providers::{
    build_session, describe_inputs, describe_outputs, ort_env, preferred_provider_order,
    select_provider,
};
pub use pipeline::{
    BokehMode, CinemaOptions, LutChoice, MasterJob, MasterReport, ProgressEvent, SuperRes,
    ffmpeg_integrated_lufs, parse_cube_table, pick_encoder, probe_streams, probe_video,
    read_wav_stereo_48k, write_wav_stereo_48k,
};
pub use span::{NeuralSr, SrBackend, pick_backend, pick_backend_from};
pub use tiling::{
    TILE_OVERLAP, Tile, accumulate_tile, detail_enhance, normalize_acc, plan_tiles,
    tile_size_for, upscale_lanczos3,
};
pub use registry::{ModelEntry, ModelRegistry};
pub use restore::{
    CODEFORMER_W, FACE_SIZE, RESTORE_EVERY_N, RESTORE_IOU_MIN, CropRect, FaceRestorer,
    RestorerKind, check_crop, crop_512, face_crop_rect, paste_crop, pick_restorer,
    pick_restorer_from,
};
pub use zdce::{ZDCE_LUMA_GATE, Zdce};
pub use wgsl::{
    FILM_FINISH_WGSL, OPTICAL_BOKEH_WGSL, TEMPORAL_DENOISE_WGSL, parse_wgsl, validate_wgsl,
};
