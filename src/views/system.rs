//! Views 13 Validation Center and 14 Export Results.

use egui::{RichText, Ui};

use crate::app::{ENoseLabApp, PendingAction};
use crate::components::{card_frame, pastel_card, section_title, status_badge};
use crate::theme::{
    PASTEL_BLUE, PASTEL_BLUE_BORDER, PASTEL_MINT, PASTEL_MINT_BORDER, PASTEL_ROSE,
    PASTEL_ROSE_BORDER, TEXT_MUTED, TEXT_NAVY,
};

pub fn render_validation(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    section_title(
        ui,
        "13 Validation Center — Benchmark Matematis & Matriks Kapabilitas",
        "Uji silang algoritma DSP terhadap NumPy/SciPy + verifikasi penjagaan kapabilitas 8 dataset",
    );

    ui.horizontal(|ui| {
        if ui.button("Jalankan Full Validation Suite").clicked() {
            pending.push(PendingAction::RunValidationCenter);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.val_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Klik 'Jalankan Full Validation Suite' untuk menguji seluruh rumus DSP & guard kapabilitas.").color(TEXT_MUTED));
        });
        return;
    };

    let val = res.get("validation").unwrap_or(res);
    let all_passed = val.get("all_passed").and_then(|v| v.as_bool()).unwrap_or(false);
    let n_passed = val.get("n_passed").and_then(|v| v.as_u64()).unwrap_or(0);
    let n_total = val.get("n_total").and_then(|v| v.as_u64()).unwrap_or(0);

    ui.columns(2, |cols| {
        pastel_card(
            &mut cols[0],
            if all_passed { PASTEL_MINT } else { PASTEL_ROSE },
            if all_passed { PASTEL_MINT_BORDER } else { PASTEL_ROSE_BORDER },
            "Status Validasi Global",
            if all_passed { "ALL PASSED" } else { "ATTENTION" },
            &format!("{}/{} pemeriksaan lulus", n_passed, n_total),
        );
        pastel_card(
            &mut cols[1],
            PASTEL_BLUE,
            PASTEL_BLUE_BORDER,
            "Referensi Komputasi",
            "NumPy / SciPy",
            "Konvolusi, DFT/FFT, Parseval, FIR/IIR, GroupKFold",
        );
    });
    ui.add_space(8.0);

    if let Some(benchmarks) = val.get("benchmarks").and_then(|v| v.as_array()) {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("1. Benchmark Matematis DSP vs NumPy / SciPy").strong().color(TEXT_NAVY));
            ui.add_space(4.0);
            egui::Grid::new("val_bench_tbl").striped(true).spacing([14.0, 5.0]).show(ui, |ui| {
                for h in ["Benchmark", "Kategori", "Max Error", "Toleransi", "Detail", "Status"] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for b in benchmarks {
                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("-");
                    let cat = b.get("category").and_then(|v| v.as_str()).unwrap_or("-");
                    let err = b.get("max_error").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let tol = b.get("tolerance").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let det = b.get("detail").and_then(|v| v.as_str()).unwrap_or("-");
                    let ok = b.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
                    ui.label(name);
                    ui.label(cat);
                    ui.label(format!("{:.2e}", err));
                    ui.label(format!("{:.1e}", tol));
                    ui.label(det);
                    status_badge(ui, if ok { "PASS" } else { "FAIL" }, ok);
                    ui.end_row();
                }
            });
        });
    }

    ui.add_space(8.0);
    if let Some(caps) = val.get("capability_checks").and_then(|v| v.as_array()) {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("2. Verifikasi Matriks Kapabilitas 8 Dataset").strong().color(TEXT_NAVY));
            ui.add_space(4.0);
            egui::Grid::new("val_cap_tbl").striped(true).spacing([14.0, 5.0]).show(ui, |ui| {
                for h in ["Dataset", "Sumbu", "Satuan Freq", "Restricted", "Status"] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for c in caps {
                    let dn = c.get("display_name").and_then(|v| v.as_str()).unwrap_or("-");
                    let ax = c.get("axis_type").and_then(|v| v.as_str()).unwrap_or("-");
                    let fu = c.get("frequency_unit").and_then(|v| v.as_str()).unwrap_or("-");
                    let rm = c.get("restricted_mode").and_then(|v| v.as_bool()).unwrap_or(false);
                    let ok = c.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
                    ui.label(dn);
                    ui.label(ax);
                    ui.label(fu);
                    ui.label(if rm { "GENERIC DSP ONLY" } else { "-" });
                    status_badge(ui, if ok { "PASS" } else { "FAIL" }, ok);
                    ui.end_row();
                }
            });
        });
    }
}

pub fn render_export(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("14 Export Results — {}", cap.display_name),
        "Ekspor terverifikasi di disk: PNG 300 DPI latar putih, SVG vektor, Raw/Cleaned/Processed/Residual CSV, Features CSV, & Summary JSON",
    );

    card_frame().show(ui, |ui| {
        ui.label(RichText::new("Pilih Format Ekspor ke Disk (C:/ENose_Signal_Lab_2026/exports/)").strong().color(TEXT_NAVY));
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut app.exp_png, "PNG 300 DPI (Latar Putih)");
            ui.checkbox(&mut app.exp_svg, "SVG Vektor");
            ui.checkbox(&mut app.exp_sig_csv, "Raw/Cleaned/Filtered/Residual CSV");
            ui.checkbox(&mut app.exp_feat_csv, "Features CSV");
            ui.checkbox(&mut app.exp_json, "Summary JSON");
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("Prefix Nama Berkas (opsional):");
            ui.text_edit_singleline(&mut app.exp_prefix);
            if ui.button("Ekspor & Verifikasi ke Disk").clicked() {
                pending.push(PendingAction::RunExport);
            }
        });
    });

    ui.add_space(8.0);
    if let Some(res) = app.exp_result.as_ref() {
        let exp = res.get("export").unwrap_or(res);
        let all_ok = exp.get("all_verified").and_then(|v| v.as_bool()).unwrap_or(false);
        let out_dir = exp.get("output_dir").and_then(|v| v.as_str()).unwrap_or("-");

        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Direktori Ekspor: {}", out_dir)).strong().color(TEXT_NAVY));
                status_badge(ui, if all_ok { "VERIFIED ON DISK" } else { "PARTIAL" }, all_ok);
            });
            ui.add_space(6.0);
            if let Some(files) = exp.get("files").and_then(|v| v.as_array()) {
                egui::Grid::new("exp_files_tbl").striped(true).spacing([14.0, 5.0]).show(ui, |ui| {
                    for h in ["Jenis", "Nama Berkas", "Ukuran (Bytes)", "Status", "Path"] {
                        ui.label(RichText::new(h).strong());
                    }
                    ui.end_row();
                    for f in files {
                        let kind = f.get("kind").and_then(|v| v.as_str()).unwrap_or("-");
                        let fnm = f.get("filename").and_then(|v| v.as_str()).unwrap_or("-");
                        let sz = f.get("size_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                        let ver = f.get("verified").and_then(|v| v.as_bool()).unwrap_or(false);
                        let path = f.get("path").and_then(|v| v.as_str()).unwrap_or("-");
                        ui.label(kind);
                        ui.label(RichText::new(fnm).strong());
                        ui.label(format!("{}", sz));
                        status_badge(ui, if ver { "VERIFIED" } else { "MISSING" }, ver);
                        ui.add(egui::Label::new(RichText::new(path).size(10.5).color(TEXT_MUTED)).wrap());
                        ui.end_row();
                    }
                });
            }
        });
    }
}
