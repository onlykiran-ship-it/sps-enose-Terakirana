//! E-NOSE SIGNAL LAB V2.0 — Native Rust Desktop GUI Entrypoint (Non-Blocking Startup).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod components;
mod icons;
mod protocol;
mod theme;
mod views;
mod worker_client;

use app::ENoseLabApp;

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let tour_dir = args
        .windows(2)
        .find(|w| w[0] == "--verify-tour")
        .map(|w| std::path::PathBuf::from(&w[1]));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("E-NOSE SIGNAL LAB V2.0 — Multi-Dataset DSP Workstation (ITS)")
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([1200.0, 700.0]),
        ..Default::default()
    };

    eframe::run_native(
        "E-NOSE SIGNAL LAB V2.0",
        options,
        Box::new(move |cc| Ok(Box::new(ENoseLabApp::new(cc, tour_dir)))),
    )
}
