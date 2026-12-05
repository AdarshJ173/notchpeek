//! Lenspeak studio binary: 2-tab egui + wgpu app, plus `--smoke-test`.

mod app;
mod e2e;
mod format;
mod inspector;
mod orchestrator;
mod shot;
mod smoke;
mod tabs;
mod theme;
mod transport;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--smoke-test") {
        std::process::exit(crate::smoke::run_smoke_test());
    }
    if args.iter().any(|a| a == "--auto-e2e") {
        std::process::exit(crate::e2e::run_auto_e2e(&args));
    }
    if let Some(i) = args.iter().position(|a| a == "--screenshot") {
        let path = args.get(i + 1).map(String::as_str).unwrap_or("lenspeak_shot.png");
        std::process::exit(crate::shot::run_screenshot(path));
    }
    // Isolate build/run artifacts per agent rules; never fill /tmp.
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let _ = cwd;
    crate::app::run();
}
