//! Views 04 Signal Operations, 05 Convolution Lab, and 06 Digital Filter Lab (benchmark centerpiece).

use egui::{RichText, Ui};

use crate::app::{ENoseLabApp, PendingAction};
use crate::components::{
    card_frame, extract_f64_vec, extract_opt_f64_vec, guard_banner, make_line, pastel_card,
    scientific_plot, section_title, to_opt_plot_points, to_plot_points,
};
use crate::theme::{
    PASTEL_BLUE, PASTEL_BLUE_BORDER, PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER, PASTEL_MINT,
    PASTEL_MINT_BORDER, STATUS_OK, TEXT_MUTED, TEXT_NAVY, TRACE_CLEANED, TRACE_FILTERED,
    TRACE_FREQ_RESP, TRACE_OUTLIER, TRACE_RAW, TRACE_RESIDUAL, TRACE_SPECTRUM,
};

pub fn render_operations(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("04 Signal Operations — {}", cap.display_name),
        "Operasi aljabar sinyal (+, -, *, bobot), turunan beda hingga, matched filter, dan kompensasi orde-1",
    );

    ui.horizontal(|ui| {
        if ui.button("Jalankan Operasi Sinyal").clicked() {
            pending.push(PendingAction::RunSignalOperation);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.op_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Pilih operasi di Inspector kanan lalu klik 'Jalankan Operasi Sinyal'.").color(TEXT_MUTED));
        });
        return;
    };

    let op = res.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let output = extract_f64_vec(res, "output");

    if op == "cross_correlate" {
        let lags = extract_f64_vec(res, "lags");
        let peak_lag = res.get("peak_lag").and_then(|v| v.as_i64()).unwrap_or(0);
        let peak_val = res.get("peak_value").and_then(|v| v.as_f64()).unwrap_or(0.0);
        card_frame().show(ui, |ui| {
            ui.label(RichText::new(format!("Matched Filter Cross-Correlation | Peak Lag = {} sampel | Peak r = {:.4}", peak_lag, peak_val)).strong().color(TEXT_NAVY));
            scientific_plot("op_corr_plot", 300.0, "Lag (samples)", "Normalized r_xy", None).show(ui, |plot_ui| {
                plot_ui.line(make_line("r_xy[lag]", to_plot_points(&lags, &output), TRACE_SPECTRUM, 1.8));
            });
        });
    } else {
        let xs = extract_f64_vec(res, "axis_values");
        let x1 = extract_f64_vec(res, "x1");
        let x2 = extract_f64_vec(res, "x2");
        card_frame().show(ui, |ui| {
            scientific_plot("op_main_plot", 300.0, &cap.axis_label, "Amplitude", None).show(ui, |plot_ui| {
                plot_ui.line(make_line("Input 1 (Cleaned)", to_plot_points(&xs, &x1), TRACE_CLEANED, 1.4));
                if !x2.is_empty() && matches!(op, "add" | "sub" | "mul" | "weighted") {
                    plot_ui.line(make_line("Input 2 (Cleaned)", to_plot_points(&xs, &x2), TRACE_RAW, 1.2));
                }
                plot_ui.line(make_line(&format!("Output ({})", op), to_plot_points(&xs, &output), TRACE_FILTERED, 2.0));
            });
        });
    }
}

pub fn render_convolution(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("05 Convolution Lab — {}", cap.display_name),
        "Konvolusi langsung shift-and-add (full / same / valid), efek tepi, delay kernel, dan spektrum |H(f)|",
    );

    ui.horizontal(|ui| {
        if ui.button("Jalankan Konvolusi").clicked() {
            pending.push(PendingAction::RunConvolution);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.conv_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Atur kernel, mode, dan boundary di Inspector lalu klik 'Jalankan Konvolusi'.").color(TEXT_MUTED));
        });
        return;
    };

    let xs = extract_f64_vec(res, "axis_values");
    let cleaned = extract_f64_vec(res, "cleaned");
    let convolved = extract_f64_vec(res, "convolved");
    let kernel = extract_f64_vec(res, "kernel");
    let delay = res.get("delay_samples").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let mode = res.get("mode").and_then(|v| v.as_str()).unwrap_or("same");
    let boundary = res.get("boundary").and_then(|v| v.as_str()).unwrap_or("odd_sym");

    // For mode=full or mode=valid, build index axis matching convolved length
    let y_xs: Vec<f64> = if convolved.len() == xs.len() {
        xs.clone()
    } else {
        (0..convolved.len()).map(|i| i as f64).collect()
    };

    card_frame().show(ui, |ui| {
        ui.label(RichText::new(format!("Mode={} | Boundary={} | Kernel Len M={} | Delay=(M-1)/2={:.1} sampel", mode, boundary, kernel.len(), delay)).strong().color(TEXT_NAVY));
        scientific_plot("conv_sig_plot", 260.0, &cap.axis_label, "Amplitude", None).show(ui, |plot_ui| {
            if convolved.len() == xs.len() {
                plot_ui.line(make_line("Cleaned Input", to_plot_points(&xs, &cleaned), TRACE_CLEANED, 1.3));
            }
            plot_ui.line(make_line("Convolved y[n]", to_plot_points(&y_xs, &convolved), TRACE_FILTERED, 1.9));
        });
    });

    ui.add_space(8.0);
    ui.columns(2, |cols| {
        card_frame().show(&mut cols[0], |ui| {
            let k_xs: Vec<f64> = (0..kernel.len()).map(|i| i as f64).collect();
            scientific_plot("conv_ker_plot", 190.0, "Tap k", "h[k]", None).show(ui, |plot_ui| {
                plot_ui.line(make_line("Kernel h[k]", to_plot_points(&k_xs, &kernel), TRACE_SPECTRUM, 2.0));
            });
        });
        card_frame().show(&mut cols[1], |ui| {
            if let Some(fr) = res.get("freq_response").filter(|v| !v.is_null()) {
                let freqs = extract_f64_vec(fr, "freqs");
                let mag_db = extract_f64_vec(fr, "mag_db");
                let f_unit = fr.get("freq_unit").and_then(|v| v.as_str()).unwrap_or(&cap.frequency_unit);
                scientific_plot("conv_hf_plot", 190.0, &format!("Frequency ({})", f_unit), "|H(f)| (dB)", None).show(ui, |plot_ui| {
                    plot_ui.line(make_line("|H(f)| (dB)", to_plot_points(&freqs, &mag_db), TRACE_FREQ_RESP, 1.8));
                });
            } else {
                ui.label(RichText::new("Respons |H(f)| tidak tersedia pada sumbu asinkron.").color(TEXT_MUTED));
            }
        });
    });
}

pub fn render_filter_lab(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("06 Digital Filter Lab (Benchmark Utama) — {}", cap.display_name),
        "Perbandingan Raw/Cleaned vs Filtered, Residual tersinkronisasi X-axis, Diagnostik LTI |H(f)| / Non-LTI, & Rekomendasi Adaptif",
    );

    if !cap.supports_time_hz_filters {
        guard_banner(
            ui,
            false,
            "Guard Frekuensi Hz Aktif: ",
            "Dataset ini tidak memiliki sumbu waktu Hz terverifikasi; filter FIR/Butterworth berbasis Hz dinonaktifkan. Gunakan filter smoothing atau non-linear.",
        );
        ui.add_space(6.0);
    }

    ui.horizontal(|ui| {
        if ui.button("Jalankan Filter & Diagnostik").clicked() {
            pending.push(PendingAction::RunFilterLab);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.flt_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Atur jenis & parameter filter di Inspector kanan, lalu klik 'Jalankan Filter & Diagnostik'.").color(TEXT_MUTED));
        });
        return;
    };

    let diag = res.get("diagnostics");
    let roughness = diag.and_then(|d| d.get("roughness_ratio")).and_then(|v| v.as_f64()).unwrap_or(1.0);
    let peak_shift = diag.and_then(|d| d.get("peak_shift_samples")).and_then(|v| v.as_i64()).unwrap_or(0);
    let peak_chg = diag.and_then(|d| d.get("peak_amplitude_change_pct")).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let auc_chg = diag.and_then(|d| d.get("auc_change_pct")).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let res_rmse = diag.and_then(|d| d.get("residual_rmse")).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let exec_ms = diag.and_then(|d| d.get("execution_time_ms")).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let is_lti = diag.and_then(|d| d.get("is_lti")).and_then(|v| v.as_bool()).unwrap_or(true);
    let non_lti_warn = diag.and_then(|d| d.get("non_lti_warning")).and_then(|v| v.as_str());

    // 3 Pastel Summary Cards
    ui.columns(3, |cols| {
        pastel_card(
            &mut cols[0],
            PASTEL_BLUE,
            PASTEL_BLUE_BORDER,
            "Reduksi Roughness & RMSE",
            &format!("{:.3}x", roughness),
            &format!("RMSE = {:.4} | {:.2} ms", res_rmse, exec_ms),
        );
        pastel_card(
            &mut cols[1],
            PASTEL_MINT,
            PASTEL_MINT_BORDER,
            "Pelestarian Puncak & AUC",
            &format!("{:+.2}%", peak_amp_fmt(peak_chg)),
            &format!("AUC {:+.2}% | Shift {} smp", auc_chg, peak_shift),
        );
        pastel_card(
            &mut cols[2],
            PASTEL_LAVENDER,
            PASTEL_LAVENDER_BORDER,
            "Klasifikasi Sistem Filter",
            if is_lti { "LTI Linear" } else { "Non-LTI" },
            if is_lti { "Memiliki H(f), fase & group delay" } else { "Non-linear: deviasi lokal |x-y|" },
        );
    });
    ui.add_space(8.0);

    let xs = extract_f64_vec(res, "axis_values");
    let raw = extract_f64_vec(res, "raw");
    let cleaned = extract_f64_vec(res, "cleaned");
    let filtered = extract_f64_vec(res, "filtered");
    let residual = extract_f64_vec(res, "residual");
    let local_dev = extract_f64_vec(res, "local_deviation");

    // Plot 1 & 2 with Synchronized X-Axis ("filter_sync_x")
    card_frame().show(ui, |ui| {
        ui.label(RichText::new("Perbandingan Raw / Cleaned vs Filtered (Zoom/Pan X Tersinkronisasi dengan Residual)").strong().color(TEXT_NAVY));
        scientific_plot("flt_main_plot", 230.0, &cap.axis_label, "Amplitude", Some("filter_sync_x")).show(ui, |plot_ui| {
            plot_ui.line(make_line("Raw", to_plot_points(&xs, &raw), TRACE_RAW, 1.1));
            plot_ui.line(make_line("Cleaned", to_plot_points(&xs, &cleaned), TRACE_CLEANED, 1.3));
            plot_ui.line(make_line("Filtered", to_plot_points(&xs, &filtered), TRACE_FILTERED, 2.0));
        });
        ui.add_space(6.0);
        scientific_plot("flt_residual_plot", 145.0, &cap.axis_label, "Residual r[n]", Some("filter_sync_x")).show(ui, |plot_ui| {
            plot_ui.line(make_line("Residual (Cleaned - Filtered)", to_plot_points(&xs, &residual), TRACE_RESIDUAL, 1.3));
        });
    });

    ui.add_space(8.0);

    // Plot 3: LTI |H(f)| + Group Delay OR Non-LTI Warning + |x - y|
    card_frame().show(ui, |ui| {
        if let Some(warn) = non_lti_warn {
            guard_banner(ui, false, "Peringatan Ilmiah Non-LTI: ", warn);
            ui.add_space(6.0);
        }
        if is_lti {
            if let Some(fr) = diag.and_then(|d| d.get("freq_response")).filter(|v| !v.is_null()) {
                let freqs = extract_f64_vec(fr, "freqs");
                let mag_db = extract_f64_vec(fr, "mag_db");
                let gd = extract_opt_f64_vec(fr, "group_delay_samples");
                ui.columns(2, |cols| {
                    scientific_plot("flt_hf_mag", 180.0, &format!("Frequency ({})", cap.frequency_unit), "|H(f)| (dB)", None).show(&mut cols[0], |plot_ui| {
                        plot_ui.line(make_line("|H(f)| (dB)", to_plot_points(&freqs, &mag_db), TRACE_FREQ_RESP, 1.8));
                    });
                    scientific_plot("flt_hf_gd", 180.0, &format!("Frequency ({})", cap.frequency_unit), "Group Delay (smp)", None).show(&mut cols[1], |plot_ui| {
                        plot_ui.line(make_line("Group Delay", to_opt_plot_points(&freqs, &gd), TRACE_SPECTRUM, 1.8));
                    });
                });
            }
        } else {
            scientific_plot("flt_nonlti_dev", 180.0, &cap.axis_label, "|x_cleaned - y_filtered|", None).show(ui, |plot_ui| {
                plot_ui.line(make_line("Deviasi Lokal |x - y|", to_plot_points(&xs, &local_dev), TRACE_OUTLIER, 1.5));
            });
        }
    });

    ui.add_space(8.0);

    // Adaptive Filter Comparison & Recommendation Table
    if let Some(recs) = res.get("recommendations").and_then(|v| v.as_array()) {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Adaptive Filter Comparison & Recommendation (Pelestarian Puncak/AUC vs Reduksi Roughness)").strong().color(TEXT_NAVY));
            ui.add_space(4.0);
            egui::Grid::new("flt_rec_tbl").striped(true).spacing([12.0, 5.0]).show(ui, |ui| {
                for h in ["Rank", "Filter", "Skor", "Roughness", "Peak Δ%", "AUC Δ%", "Shift", "RMSE", "Aksi"] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for (idx, r) in recs.iter().enumerate() {
                    let fname = r.get("filter_name").and_then(|v| v.as_str()).unwrap_or("-");
                    let score = r.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let rr = r.get("roughness_ratio").and_then(|v| v.as_f64()).unwrap_or(1.0);
                    let pk = r.get("peak_amplitude_change_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let auc = r.get("auc_change_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let sh = r.get("peak_shift_samples").and_then(|v| v.as_i64()).unwrap_or(0);
                    let rmse = r.get("residual_rmse").and_then(|v| v.as_f64()).unwrap_or(0.0);

                    ui.label(format!("#{}", idx + 1));
                    ui.label(RichText::new(fname).strong().color(if idx == 0 { STATUS_OK } else { TEXT_NAVY }));
                    ui.label(format!("{:.1}", score));
                    ui.label(format!("{:.3}", rr));
                    ui.label(format!("{:+.2}%", pk));
                    ui.label(format!("{:+.2}%", auc));
                    ui.label(format!("{}", sh));
                    ui.label(format!("{:.4}", rmse));
                    if ui.small_button("Terapkan").clicked() {
                        app.flt_name = fname.to_string();
                        pending.push(PendingAction::RunFilterLab);
                    }
                    ui.end_row();
                }
            });
        });
    }
}

fn peak_amp_fmt(v: f64) -> f64 {
    v
}
