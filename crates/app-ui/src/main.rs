//! Lenspeak studio binary: 2-tab egui + wgpu app, plus `--smoke-test`.

mod app;
mod format;
mod inspector;
mod orchestrator;
mod smoke;
mod tabs;
mod theme;
mod transport;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--smoke-test") {
        std::process::exit(crate::smoke::run_smoke_test());
    }
    // Isolate build/run artifacts per agent rules; never fill /tmp.
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let _ = cwd;
    crate::app::run();
}
