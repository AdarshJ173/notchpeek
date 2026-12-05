//! TEMPORARY probe: run real Silero VAD + Moonshine tiny ONNX models.
//! Deleted before the final commit; used to learn exact tensor names/shapes.
//! Usage: probe_real vad | enc | dec

use std::path::PathBuf;

fn scratch() -> PathBuf {
    PathBuf::from("/home/aaj7/scratch-m2b")
}

fn read_wav_f32(path: &std::path::Path) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).unwrap();
    let spec = r.spec();
    assert_eq!(spec.sample_rate, 16000, "want 16k: {spec:?}");
    assert_eq!(spec.channels, 1, "want mono: {spec:?}");
    r.samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.0)
        .collect()
}

fn main() {
    let dir = scratch();
    let which = std::env::args().nth(1).unwrap_or_else(|| "vad".to_string());

    if which == "vad" {
        speech_align::init_ort_environment().unwrap();
        let path = dir.join("silero_vad_v5.onnx");
        println!("== VAD ==");
        let wav = read_wav_f32(&dir.join("test_sentence_16k.wav"));
        let silence = [0.0f32; 512];
        let mut noise = [0.0f32; 512];
        let mut x: u32 = 0x12345678;
        for s in noise.iter_mut() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *s = ((x >> 8) as f32 / 8388608.0) * 0.05;
        }
        // Use the real crate runner (exercises the actual load path).
        let mut vad =
            speech_align::SileroVad::load(&path, speech_align::VadConfig::default()).unwrap();
        let d_sil = vad.process_frame(&silence).unwrap();
        println!(
            "  silence: prob={:.4} speaking={}",
            d_sil.probability, d_sil.speaking
        );
        let d_noise = vad.process_frame(&noise).unwrap();
        println!(
            "  noise:   prob={:.4} speaking={}",
            d_noise.probability, d_noise.speaking
        );
        let mut max_p = 0.0f32;
        let mut ever_speak = false;
        for chunk in wav.chunks_exact(512) {
            let mut f = [0.0f32; 512];
            f.copy_from_slice(chunk);
            let d = vad.process_frame(&f).unwrap();
            max_p = max_p.max(d.probability);
            ever_speak |= d.speaking;
        }
        println!("  speech:  max_prob={max_p:.4} ever_speaking={ever_speak}");
    }

    if which == "enc" {
        println!("== Moonshine encoder ==");
        let env = ort::init().with_name("probe").build().unwrap();
        let path = dir.join("moonshine_tiny_encoder.onnx");
        let mut session = probe_session(&env, &path);
        for i in session.inputs() {
            println!("  in: {}", i.name().to_string());
        }
        let wav = read_wav_f32(&dir.join("test_sentence_16k.wav"));
        let input =
            ort::value::Tensor::<f32>::from_array(([1usize, wav.len()], wav.clone())).unwrap();
        let t0 = std::time::Instant::now();
        let outputs = session.run(ort::inputs!["input_values" => input]).unwrap();
        let dt = t0.elapsed();
        let (shape, data) = outputs["last_hidden_state"]
            .try_extract_tensor::<f32>()
            .unwrap();
        println!("  in_len={} out_shape={shape:?} time={dt:?}", wav.len());
        println!("  out[0..4]={:?}", &data[..4]);
    }
}

fn probe_session(
    env: &ort::environment::Environment,
    path: &std::path::Path,
) -> ort::session::Session {
    ort::session::Session::builder(env)
        .unwrap()
        .with_intra_threads(1)
        .unwrap()
        .commit_from_file(path)
        .unwrap()
}
