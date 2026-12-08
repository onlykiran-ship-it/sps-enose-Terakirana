//! Views 01 Overview, 02 Dataset Explorer, and 03 Data Quality.

use egui::{Color32, RichText, Stroke, Ui};
use egui_plot::VLine;

use crate::app::{ENoseLabApp, PendingAction};
use crate::components::{
    card_frame, extract_f64_vec, guard_banner, make_line, pastel_card, scientific_plot,
    section_title, status_badge, to_plot_points,
};
use crate::icons::ModuleId;
use crate::theme::{
    ACCENT_MAGENTA, CARD_RADIUS, PASTEL_AMBER, PASTEL_AMBER_BORDER, PASTEL_BLUE,
    PASTEL_BLUE_BORDER, PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER, PASTEL_MINT, PASTEL_MINT_BORDER,
    PASTEL_ROSE, PASTEL_ROSE_BORDER, TEXT_MUTED, TEXT_NAVY, TRACE_CLEANED, TRACE_FILTERED,
    TRACE_OUTLIER, TRACE_RAW, TRACE_RESIDUAL, TRACE_SPECTRUM,
};

pub fn render_overview(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    section_title(
        ui,
        "01 Overview — Multi-Dataset E-Nose DSP Workstation",
        "Arsitektur 4-Tahap Ketat: Raw Audit -> Signal Cleaning -> Digital Filtering -> Spectral/Feature/ML",
    );

    // Interactive DSP Pipeline Flowchart
    card_frame().show(ui, |ui| {
        ui.label(RichText::new("Alur Pengolahan Sinyal Wajib: y[n] = (c * h)[n] + d[n] + v[n] + s[n]").strong().color(TEXT_NAVY));
        ui.add_space(6.0);
        let stages = [
            ("1. Raw Ingestion", "Audit file, sumbu & provenansi", ModuleId::Explorer, PASTEL_BLUE, PASTEL_BLUE_BORDER),
            ("2. Signal Cleaning", "NaN / -5000 / Spike / Baseline", ModuleId::Quality, PASTEL_MINT, PASTEL_MINT_BORDER),
            ("3. Digital Filtering", "LTI / Non-LTI & |H(f)|", ModuleId::FilterLab, PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER),
            ("4. Spectral & ML", "FFT/STFT, PCA, Drift, GroupKFold", ModuleId::Modeling, PASTEL_AMBER, PASTEL_AMBER_BORDER),
        ];
        ui.columns(4, |cols| {
            for (idx, (title, sub, target_mod, fill, border)) in stages.iter().enumerate() {
                egui::Frame::new()
                    .fill(*fill)
                    .corner_radius(CARD_RADIUS)
                    .stroke(Stroke::new(1.0_f32, *border))
                    .inner_margin(egui::Margin::same(8))
                    .show(&mut cols[idx], |ui| {
                        ui.set_min_width(ui.available_width());
                        if ui.link(RichText::new(*title).strong().color(TEXT_NAVY)).clicked() {
                            app.active_module = *target_mod;
                        }
                        ui.label(RichText::new(*sub).size(11.0).color(TEXT_MUTED));
                    });
            }
        });
    });

    ui.add_space(10.0);

    // 8 Pastel Dataset Cards
    let total_recs: u64 = app
        .inventory_data
        .as_ref()
        .and_then(|inv| inv.get("total_recordings"))
        .and_then(|v| v.as_u64())
        .unwrap_or(1689);
    egui::Sides::new().show(
        ui,
        |ui| {
            ui.label(
                RichText::new(format!("8 Dataset Laboratorium ({} Rekaman Teraudit)", total_recs))
                    .size(14.5)
                    .strong()
                    .color(TEXT_NAVY),
            );
        },
        |ui| {
            if ui.button("Refresh Live Inventory").clicked() {
                pending.push(PendingAction::FetchInventory(true));
            }
        },
    );
    ui.add_space(6.0);

    let inv_datasets = app
        .inventory_data
        .as_ref()
        .and_then(|v| v.get("datasets"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let caps = app.capabilities.clone();
    for pair in caps.chunks(2) {
        ui.columns(2, |cols| {
            for (col_idx, cap) in pair.iter().enumerate() {
                let global_i = caps.iter().position(|c| c.dataset_id == cap.dataset_id).unwrap_or(col_idx);
                let is_active = cap.dataset_id == app.active_dataset_id;
                let (fill, border) = match global_i % 4 {
                    0 => (PASTEL_BLUE, PASTEL_BLUE_BORDER),
                    1 => (PASTEL_MINT, PASTEL_MINT_BORDER),
                    2 => (PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER),
                    _ => (PASTEL_AMBER, PASTEL_AMBER_BORDER),
                };
                let stroke = if is_active {
                    Stroke::new(2.2_f32, ACCENT_MAGENTA)
                } else {
                    Stroke::new(1.0_f32, border)
                };

                let inv_entry = inv_datasets
                    .iter()
                    .find(|d| d.get("dataset_id").and_then(|x| x.as_str()) == Some(&cap.dataset_id));
                let n_recs = inv_entry
                    .and_then(|d| d.get("n_recordings"))
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                let n_inv = inv_entry
                    .and_then(|d| d.get("total_invalid_points"))
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);

                egui::Frame::new()
                    .fill(fill)
                    .corner_radius(CARD_RADIUS)
                    .stroke(stroke)
                    .inner_margin(egui::Margin::same(12))
                    .show(&mut cols[col_idx], |ui| {
                        ui.set_min_width(ui.available_width());
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui.label(RichText::new(&cap.display_name).size(13.5).strong().color(TEXT_NAVY));
                            },
                            |ui| {
                                if is_active {
                                    status_badge(ui, "AKTIF", true);
                                } else if ui.small_button("Pilih Dataset").clicked() {
                                    pending.push(PendingAction::SelectDataset(cap.dataset_id.clone()));
                                }
                            },
                        );
                        ui.add_space(3.0);
                        ui.label(RichText::new(&cap.short_description).size(11.5).color(TEXT_MUTED));
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Rekaman: {}", n_recs)).size(11.0).strong().color(TEXT_NAVY));
                            ui.label("|");
                            ui.label(RichText::new(format!("Sumbu: {} ({})", cap.axis_type, cap.axis_unit)).size(11.0).color(TEXT_MUTED));
                            ui.label("|");
                            ui.label(RichText::new(format!("Freq: {}", cap.frequency_unit)).size(11.0).color(TEXT_MUTED));
                            if n_inv > 0 {
                                ui.label("|");
                                ui.label(RichText::new(format!("Invalid: {}", n_inv)).size(11.0).strong().color(TRACE_OUTLIER));
                            }
                            if cap.restricted_mode {
                                ui.label("|");
                                ui.label(RichText::new("RESTRICTED DSP").size(11.0).strong().color(TRACE_OUTLIER));
                            }
                        });
                    });
            }
        });
        ui.add_space(8.0);
    }
}

pub fn render_explorer(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("02 Dataset Explorer — {}", cap.display_name),
        "Eksplorasi multikanal, tampilan bertumpuk (stacked), penanda fase, dan tabel nilai mentah",
    );

    if let Some(note) = &cap.label_conflict_note {
        guard_banner(ui, false, "Catatan Konflik Metadata S000..S100: ", note);
        ui.add_space(6.0);
    }
    if cap.restricted_mode {
        guard_banner(
            ui,
            true,
            "RESTRICTED ACADEMIC MODE: ",
            cap.restriction_reason.as_deref().unwrap_or("Generic waveform DSP only."),
        );
        ui.add_space(6.0);
    }

    // Recording Filter + Controls
    card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("Filter Rekaman:");
            ui.text_edit_singleline(&mut app.recording_search);
            ui.checkbox(&mut app.explorer_stacked, "Stacked View");
            ui.checkbox(&mut app.explorer_show_phases, "Phase Markers");
            if ui.button("Muat Detail Rekaman").clicked() {
                pending.push(PendingAction::FetchRecordingDetail);
            }
        });
        ui.add_space(4.0);
        let q = app.recording_search.to_lowercase();
        let filtered: Vec<(usize, String)> = app
            .recordings
            .iter()
            .enumerate()
            .filter(|(_, r)| q.is_empty() || r.recording_id.to_lowercase().contains(&q))
            .take(40)
            .map(|(idx, r)| (idx, format!("{} [{} | N={}]", r.recording_id, r.label.as_deref().unwrap_or("-"), r.n_samples)))
            .collect();
        egui::ScrollArea::horizontal().show(ui, |ui| {
            ui.horizontal(|ui| {
                for (idx, txt) in filtered.iter().take(18) {
                    let sel = *idx == app.selected_recording_idx;
                    if ui.selectable_label(sel, txt).clicked() {
                        app.selected_recording_idx = *idx;
                        pending.push(PendingAction::FetchRecordingDetail);
                    }
                }
            });
        });
    });

    ui.add_space(8.0);

    let Some(detail) = app.recording_detail.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Memuat atau klik 'Muat Detail Rekaman' untuk menampilkan kurva multikanal.").color(TEXT_MUTED));
        });
        return;
    };

    let xs = extract_f64_vec(detail, "axis_values");
    let gas_traces = detail.get("gas_traces").and_then(|v| v.as_object());
    let phases = detail
        .get("recording")
        .and_then(|r| r.get("phases"))
        .and_then(|p| p.as_array())
        .cloned()
        .unwrap_or_default();

    let trace_colors = [
        TRACE_SPECTRUM,
        TRACE_FILTERED,
        TRACE_CLEANED,
        TRACE_RESIDUAL,
        TRACE_RAW,
        Color32::from_rgb(0x7C, 0x3A, 0xED),
        Color32::from_rgb(0x0D, 0x94, 0x88),
        Color32::from_rgb(0xDB, 0x27, 0x77),
    ];

    if let Some(traces) = gas_traces {
        card_frame().show(ui, |ui| {
            if app.explorer_stacked {
                for (c_i, (ch_name, arr_val)) in traces.iter().take(6).enumerate() {
                    let ys: Vec<f64> = arr_val
                        .as_array()
                        .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect())
                        .unwrap_or_default();
                    let col = trace_colors[c_i % trace_colors.len()];
                    scientific_plot(
                        &format!("exp_stk_{}", ch_name),
                        120.0,
                        &cap.axis_label,
                        ch_name,
                        Some("explorer_sync"),
                    )
                    .show(ui, |plot_ui| {
                        plot_ui.line(make_line(ch_name, to_plot_points(&xs, &ys), col, 1.5));
                    });
                }
            } else {
                scientific_plot("exp_overlay", 340.0, &cap.axis_label, "Raw Sensor Response", None).show(ui, |plot_ui| {
                    for (c_i, (ch_name, arr_val)) in traces.iter().enumerate() {
                        let ys: Vec<f64> = arr_val
                            .as_array()
                            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect())
                            .unwrap_or_default();
                        let col = trace_colors[c_i % trace_colors.len()];
                        plot_ui.line(make_line(ch_name, to_plot_points(&xs, &ys), col, 1.4));
                    }
                    if app.explorer_show_phases {
                        for ph in &phases {
                            if let (Some(name), Some(s_i)) = (
                                ph.get("name").and_then(|v| v.as_str()),
                                ph.get("start_idx").and_then(|v| v.as_u64()),
                            ) {
                                if let Some(&x_val) = xs.get(s_i as usize) {
                                    plot_ui.vline(VLine::new(x_val).name(format!("phase_{}", name)));
                                }
                            }
                        }
                    }
                });
            }
        });

        ui.add_space(8.0);
        // Raw sample table (first 30 rows, first 6 channels)
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Pratinjau Data Mentah (30 Baris Pertama — Read-Only)").strong().color(TEXT_NAVY));
            ui.add_space(4.0);
            let ch_names: Vec<String> = traces.keys().take(6).cloned().collect();
            egui::ScrollArea::both().max_height(210.0).show(ui, |ui| {
                egui::Grid::new("raw_preview_tbl").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new("Idx").strong());
                    ui.label(RichText::new(&cap.axis_label).strong());
                    for cn in &ch_names {
                        ui.label(RichText::new(cn).strong());
                    }
                    ui.end_row();
                    for (row_i, &x_val) in xs.iter().enumerate().take(30) {
                        ui.label(format!("{}", row_i));
                        ui.label(format!("{:.3}", x_val));
                        for cn in &ch_names {
                            let val_str = traces
                                .get(cn)
                                .and_then(|v| v.as_array())
                                .and_then(|a| a.get(row_i))
                                .and_then(|x| x.as_f64())
                                .map(|v| format!("{:.4}", v))
                                .unwrap_or_else(|| "NaN/Err".to_string());
                            ui.label(val_str);
                        }
                        ui.end_row();
                    }
                });
            });
        });
    }
}

pub fn render_quality(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("03 Data Quality & Stage 2 Cleaning — {}", cap.display_name),
        "Audit NaN, -5000, duplikat sample-and-hold, kanal quasi-constant, keteraturan dt, & hasil Cleaning sebelum Filter",
    );

    ui.horizontal(|ui| {
        if ui.button("Jalankan Stage 2 Cleaning pada Kanal Aktif").clicked() {
            pending.push(PendingAction::RunCleaning);
        }
    });
    ui.add_space(6.0);

    // Summary KPIs from recording audit
    if let Some(detail) = app.recording_detail.as_ref() {
        if let Some(audit) = detail.get("recording").and_then(|r| r.get("audit")) {
            let n_inv = audit.get("n_invalid_total").and_then(|v| v.as_u64()).unwrap_or(0);
            let n_err = audit.get("n_error_code_total").and_then(|v| v.as_u64()).unwrap_or(0);
            let n_spk = audit.get("n_spikes_total").and_then(|v| v.as_u64()).unwrap_or(0);
            let sh_pct = audit.get("sample_and_hold_pct").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let dt_reg = audit.get("dt_regular").and_then(|v| v.as_bool()).unwrap_or(false);
            let dt_med = audit.get("dt_median").and_then(|v| v.as_f64());

            ui.columns(3, |cols| {
                pastel_card(
                    &mut cols[0],
                    if n_inv > 0 { PASTEL_ROSE } else { PASTEL_MINT },
                    if n_inv > 0 { PASTEL_ROSE_BORDER } else { PASTEL_MINT_BORDER },
                    "Titik Rusak / -5000",
                    &format!("{} (err={})", n_inv, n_err),
                    "Audit non-destruktif mentah",
                );
                pastel_card(
                    &mut cols[1],
                    PASTEL_AMBER,
                    PASTEL_AMBER_BORDER,
                    "Outlier / Spikes (MAD)",
                    &format!("{}", n_spk),
                    "Ditekan sebelum filter linear",
                );
                pastel_card(
                    &mut cols[2],
                    PASTEL_BLUE,
                    PASTEL_BLUE_BORDER,
                    "Keteraturan Sampling",
                    if dt_reg { "Reguler" } else { "Asinkron" },
                    &format!(
                        "dt_med={} | S&H={:.1}%",
                        dt_med.map(|d| format!("{:.3}", d)).unwrap_or_else(|| "N/A".into()),
                        sh_pct
                    ),
                );
            });
            ui.add_space(8.0);
        }
    }

    // Raw vs Cleaned plot + CleaningReport
    if let Some(cln) = app.cleaning_result.as_ref() {
        let xs = extract_f64_vec(cln, "axis_values");
        let raw = extract_f64_vec(cln, "raw");
        let cleaned = extract_f64_vec(cln, "cleaned");
        let rep = cln.get("report");

        card_frame().show(ui, |ui| {
            scientific_plot("quality_clean_plot", 260.0, &cap.axis_label, "Amplitude", None).show(ui, |plot_ui| {
                plot_ui.line(make_line("Raw", to_plot_points(&xs, &raw), TRACE_RAW, 1.3));
                plot_ui.line(make_line("Cleaned", to_plot_points(&xs, &cleaned), TRACE_CLEANED, 1.8));
            });
            if let Some(r) = rep {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!(
                        "Status: {} | n_invalid={} | n_spikes={} | n_corrected={} | quasi_constant={}",
                        r.get("status").and_then(|v| v.as_str()).unwrap_or("-"),
                        r.get("n_invalid").and_then(|v| v.as_u64()).unwrap_or(0),
                        r.get("n_spikes").and_then(|v| v.as_u64()).unwrap_or(0),
                        r.get("n_corrected").and_then(|v| v.as_u64()).unwrap_or(0),
                        r.get("is_quasi_constant").and_then(|v| v.as_bool()).unwrap_or(false),
                    )).strong().color(TEXT_NAVY));
                });
            }
        });
        ui.add_space(8.0);
    }

    // Per-channel Quality Audit table
    if let Some(detail) = app.recording_detail.as_ref() {
        if let Some(ch_audits) = detail
            .get("recording")
            .and_then(|r| r.get("audit"))
            .and_then(|a| a.get("channel_audits"))
            .and_then(|v| v.as_array())
        {
            card_frame().show(ui, |ui| {
                ui.label(RichText::new("Audit Kualitas Per Kanal").strong().color(TEXT_NAVY));
                ui.add_space(4.0);
                egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                    egui::Grid::new("ch_audit_tbl").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
                        for h in ["Kanal", "Jenis", "Status", "NaN/Inf", "-5000", "Spikes", "Quasi-Const", "S&H %"] {
                            ui.label(RichText::new(h).strong());
                        }
                        ui.end_row();
                        for ca in ch_audits {
                            ui.label(ca.get("channel_name").and_then(|v| v.as_str()).unwrap_or("-"));
                            ui.label(ca.get("kind").and_then(|v| v.as_str()).unwrap_or("-"));
                            ui.label(ca.get("status").and_then(|v| v.as_str()).unwrap_or("-"));
                            let nan_inf = ca.get("n_nan").and_then(|v| v.as_u64()).unwrap_or(0)
                                + ca.get("n_inf").and_then(|v| v.as_u64()).unwrap_or(0);
                            ui.label(format!("{}", nan_inf));
                            ui.label(format!("{}", ca.get("n_error_code").and_then(|v| v.as_u64()).unwrap_or(0)));
                            ui.label(format!("{}", ca.get("n_spikes").and_then(|v| v.as_u64()).unwrap_or(0)));
                            ui.label(format!("{}", ca.get("is_quasi_constant").and_then(|v| v.as_bool()).unwrap_or(false)));
                            let sh = ca.get("repeat_pair_fraction").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
                            ui.label(format!("{:.1}%", sh));
                            ui.end_row();
                        }
                    });
                });
            });
        }
    }
}
