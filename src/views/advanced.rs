//! Views 10 Dataset-Specific, 11 Drift Compensation, and 12 Classification & Regression.

use egui::{Color32, RichText, Ui};
use egui_plot::{Bar, BarChart, Corner, Legend, Plot, PlotPoints};

use crate::app::{ENoseLabApp, PendingAction};
use crate::components::{
    card_frame, extract_f64_vec, guard_banner, make_line, make_scatter, pastel_card,
    scientific_plot, section_title, to_plot_points,
};
use crate::theme::{
    PASTEL_BLUE, PASTEL_BLUE_BORDER, PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER, PASTEL_MINT,
    PASTEL_MINT_BORDER, STATUS_OK, TEXT_MUTED, TEXT_NAVY, TRACE_FILTERED,
    TRACE_OUTLIER, TRACE_RESIDUAL, TRACE_SPECTRUM,
};

pub fn render_dataset_specific(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("10 Dataset-Specific Diagnostics — {}", cap.display_name),
        "Diagnostik fisik/kimia unik sesuai karakteristik instrumen dataset aktif",
    );

    if let Some(note) = &cap.label_conflict_note {
        guard_banner(ui, false, "Catatan Konflik Label S000..S100: ", note);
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

    ui.horizontal(|ui| {
        if ui.button("Muat Diagnostik Dataset-Spesifik").clicked() {
            pending.push(PendingAction::RunDatasetSpecific);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.ds_spec_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Klik 'Muat Diagnostik Dataset-Spesifik' untuk melihat profil khusus dataset.").color(TEXT_MUTED));
        });
        return;
    };

    let title = res.get("title").and_then(|v| v.as_str()).unwrap_or("Diagnostic");
    let x_lbl = res.get("x_label").and_then(|v| v.as_str()).unwrap_or(&cap.axis_label);
    let y_lbl = res.get("y_label").and_then(|v| v.as_str()).unwrap_or("Value");
    let xs = extract_f64_vec(res, "x");
    let ys = extract_f64_vec(res, "y");

    card_frame().show(ui, |ui| {
        ui.label(RichText::new(title).strong().color(TEXT_NAVY));
        if let Some(cats) = res.get("categories").and_then(|v| v.as_array()) {
            let bars: Vec<Bar> = ys
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let lbl = cats.get(i).and_then(|c| c.as_str()).unwrap_or("-");
                    Bar::new(i as f64, *v).name(lbl)
                })
                .collect();
            Plot::new("ds_spec_bar")
                .height(270.0)
                .x_axis_label(x_lbl)
                .y_axis_label(y_lbl)
                .show(ui, |plot_ui| {
                    plot_ui.bar_chart(BarChart::new(bars).name(y_lbl).color(TRACE_FILTERED));
                });
        } else {
            scientific_plot("ds_spec_line", 270.0, x_lbl, y_lbl, None).show(ui, |plot_ui| {
                plot_ui.line(make_line(y_lbl, to_plot_points(&xs, &ys), TRACE_SPECTRUM, 1.8));
            });
        }

        if let Some(details) = res.get("details") {
            ui.add_space(6.0);
            ui.label(RichText::new(format!("Metadata Diagnostik: {}", details)).size(11.5).color(TEXT_MUTED));
        }
    });
}

pub fn render_drift(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("11 Cross-Batch Drift Compensation — {}", cap.display_name),
        "Khusus dataset Calibration: Silhouette Coefficient ranking antar Batch 1 vs Batch 2 & kompensasi drift terkalibrasi tanpa kebocoran",
    );

    if !cap.supports_drift_compensation {
        guard_banner(
            ui,
            false,
            "Khusus Dataset 07 Calibration: ",
            "Cross-batch drift compensation hanya berlaku pada dataset 'calibration' (Batch 1 Des 2021 vs Batch 2 Apr 2022). Pilih dataset 07 di Header.",
        );
        return;
    }

    ui.horizontal(|ui| {
        if ui.button("Jalankan Silhouette & Drift Compensation").clicked() {
            pending.push(PendingAction::RunDriftCompensation);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.drift_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Pilih metode (affine/additive/ratio) di Inspector kanan lalu klik 'Jalankan Silhouette & Drift Compensation'.").color(TEXT_MUTED));
        });
        return;
    };

    let cal_chems = res
        .get("calibration_chemicals_used")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(", "))
        .unwrap_or_default();
    let n_eval = res.get("n_eval").and_then(|v| v.as_u64()).unwrap_or(0);
    let method = res.get("method").and_then(|v| v.as_str()).unwrap_or("-");

    ui.columns(2, |cols| {
        pastel_card(&mut cols[0], PASTEL_BLUE, PASTEL_BLUE_BORDER, "Metode Kalibrasi", method, "Dikalibrasi khusus pada subset kalibrasi");
        pastel_card(&mut cols[1], PASTEL_MINT, PASTEL_MINT_BORDER, "Sampel Evaluasi Held-Out", &format!("{}", n_eval), &format!("Acuan: {}", cal_chems));
    });
    ui.add_space(8.0);

    // Before vs After Scatter
    let b_pc1 = extract_f64_vec(res, "before_pc1");
    let b_pc2 = extract_f64_vec(res, "before_pc2");
    let a_pc1 = extract_f64_vec(res, "after_pc1");
    let a_pc2 = extract_f64_vec(res, "after_pc2");
    let batches: Vec<String> = res
        .get("eval_batches")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(|x| x.as_str().unwrap_or("-").to_string()).collect())
        .unwrap_or_default();

    ui.columns(2, |cols| {
        for (idx, (title, p1, p2)) in [
            ("Before Drift Compensation (Held-Out)", &b_pc1, &b_pc2),
            ("After Drift Compensation (Held-Out)", &a_pc1, &a_pc2),
        ]
        .iter()
        .enumerate()
        {
            card_frame().show(&mut cols[idx], |ui| {
                ui.label(RichText::new(*title).strong().color(TEXT_NAVY));
                let mut b1_pts = Vec::new();
                let mut b2_pts = Vec::new();
                for i in 0..p1.len().min(p2.len()) {
                    if batches.get(i).map(|s| s == "batch_1").unwrap_or(false) {
                        b1_pts.push([p1[i], p2[i]]);
                    } else {
                        b2_pts.push([p1[i], p2[i]]);
                    }
                }
                Plot::new(format!("drift_pca_{}", idx))
                    .height(240.0)
                    .x_axis_label("PC1")
                    .y_axis_label("PC2")
                    .legend(Legend::default().position(Corner::RightTop))
                    .show(ui, |plot_ui| {
                        plot_ui.points(make_scatter("Batch 1 (Dec 2021)", PlotPoints::new(b1_pts), TRACE_SPECTRUM, 4.0));
                        plot_ui.points(make_scatter("Batch 2 (Apr 2022)", PlotPoints::new(b2_pts), TRACE_RESIDUAL, 4.0));
                    });
            });
        }
    });

    // Silhouette Ranking Table
    if let Some(ranking) = res.get("silhouette").and_then(|s| s.get("ranking")).and_then(|v| v.as_array()) {
        ui.add_space(8.0);
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Silhouette Coefficient Ranking (Batch 1 vs Batch 2 — Nilai Kecil = Stabil untuk Kalibrasi)").strong().color(TEXT_NAVY));
            ui.add_space(4.0);
            egui::Grid::new("sil_rank_tbl").striped(true).spacing([16.0, 4.0]).show(ui, |ui| {
                for h in ["Rank", "Chemical", "Silhouette", "Batch 1", "Batch 2", "Status Drift"] {
                    ui.label(RichText::new(h).strong());
                }
                ui.end_row();
                for (i, r) in ranking.iter().enumerate() {
                    let chem = r.get("chemical").and_then(|v| v.as_str()).unwrap_or("-");
                    let sil = r.get("silhouette").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let n1 = r.get("n_batch_1").and_then(|v| v.as_u64()).unwrap_or(0);
                    let n2 = r.get("n_batch_2").and_then(|v| v.as_u64()).unwrap_or(0);
                    let sev = r.get("drift_severity").and_then(|v| v.as_str()).unwrap_or("-");
                    ui.label(format!("#{}", i + 1));
                    ui.label(RichText::new(chem).strong());
                    ui.label(format!("{:.4}", sil));
                    ui.label(format!("{}", n1));
                    ui.label(format!("{}", n2));
                    ui.label(RichText::new(sev).color(if sil < 0.15 { STATUS_OK } else { TRACE_OUTLIER }));
                    ui.end_row();
                }
            });
        });
    }
}

pub fn render_modeling(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("12 Classification & Regression (Anti-Leakage GroupKFold) — {}", cap.display_name),
        "Evaluasi LDA / k-NN / Ridge wajib memakai GroupKFold + Pipeline StandardScaler + Permutation Sanity Baseline",
    );

    if cap.restricted_mode || (!cap.supports_classification && !cap.supports_regression) {
        guard_banner(
            ui,
            true,
            "KLASIFIKASI & REGRESI DIBLOKIR: ",
            cap.restriction_reason
                .as_deref()
                .unwrap_or("Dataset ini tidak mendukung pemodelan supervised."),
        );
        return;
    }

    ui.horizontal(|ui| {
        if ui.button("Jalankan Evaluasi GroupKFold").clicked() {
            pending.push(PendingAction::RunMlEval);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.ml_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Pilih tugas (classification/regression) & model di Inspector kanan lalu klik 'Jalankan Evaluasi GroupKFold'.").color(TEXT_MUTED));
        });
        return;
    };

    let task = res.get("task").and_then(|v| v.as_str()).unwrap_or("classification");
    let inner = res.get("result").unwrap_or(res);

    if task == "regression" {
        let r2 = inner.get("r2").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let rmse = inner.get("rmse").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let mae = inner.get("mae").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let perm_r2 = inner.get("permutation_baseline_r2").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let cv_s = inner.get("cv_strategy").and_then(|v| v.as_str()).unwrap_or("GroupKFold");

        ui.columns(3, |cols| {
            pastel_card(&mut cols[0], PASTEL_BLUE, PASTEL_BLUE_BORDER, "R2 (GroupKFold)", &format!("{:.4}", r2), cv_s);
            pastel_card(&mut cols[1], PASTEL_MINT, PASTEL_MINT_BORDER, "RMSE & MAE", &format!("{:.3}", rmse), &format!("MAE = {:.3}", mae));
            pastel_card(&mut cols[2], PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER, "Permutation Baseline", &format!("{:.3}", perm_r2), "Sanity check acak");
        });
        ui.add_space(8.0);

        let y_true = extract_f64_vec(inner, "y_true");
        let y_pred = extract_f64_vec(inner, "y_pred");
        let min_v = y_true.iter().chain(y_pred.iter()).copied().fold(f64::INFINITY, f64::min);
        let max_v = y_true.iter().chain(y_pred.iter()).copied().fold(f64::NEG_INFINITY, f64::max);

        card_frame().show(ui, |ui| {
            scientific_plot("ml_reg_scatter", 290.0, "True Value", "Predicted Value", None).show(ui, |plot_ui| {
                plot_ui.points(make_scatter("Predictions", to_plot_points(&y_true, &y_pred), TRACE_SPECTRUM, 4.5));
                if min_v.is_finite() && max_v.is_finite() {
                    plot_ui.line(make_line("Ideal y=x", PlotPoints::new(vec![[min_v, min_v], [max_v, max_v]]), TRACE_FILTERED, 1.4));
                }
            });
        });
    } else {
        let acc = inner.get("accuracy_mean").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let acc_std = inner.get("accuracy_std").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let f1 = inner.get("f1_macro_mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let perm = inner.get("permutation_baseline_accuracy").and_then(|v| v.as_f64()).unwrap_or(0.0) * 100.0;
        let cv_s = inner.get("cv_strategy").and_then(|v| v.as_str()).unwrap_or("GroupKFold");

        ui.columns(3, |cols| {
            pastel_card(&mut cols[0], PASTEL_BLUE, PASTEL_BLUE_BORDER, "Akurasi GroupKFold", &format!("{:.1}% ± {:.1}%", acc, acc_std), cv_s);
            pastel_card(&mut cols[1], PASTEL_MINT, PASTEL_MINT_BORDER, "Macro F1-Score", &format!("{:.4}", f1), inner.get("model").and_then(|v| v.as_str()).unwrap_or("-"));
            pastel_card(&mut cols[2], PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER, "Permutation Baseline", &format!("{:.1}%", perm), "Acak label (anti-leakage check)");
        });
        ui.add_space(8.0);

        if let (Some(classes), Some(cm)) = (
            inner.get("class_names").and_then(|v| v.as_array()),
            inner.get("confusion_matrix").and_then(|v| v.as_array()),
        ) {
            card_frame().show(ui, |ui| {
                ui.label(RichText::new("Confusion Matrix (Out-of-Fold GroupKFold)").strong().color(TEXT_NAVY));
                ui.add_space(4.0);
                egui::ScrollArea::both().max_height(280.0).show(ui, |ui| {
                    egui::Grid::new("ml_cm_tbl").spacing([8.0, 6.0]).show(ui, |ui| {
                        ui.label(RichText::new("True \\ Pred").strong());
                        for c in classes {
                            ui.label(RichText::new(c.as_str().unwrap_or("-")).strong());
                        }
                        ui.end_row();
                        for (r_i, row_val) in cm.iter().enumerate() {
                            let r_lbl = classes.get(r_i).and_then(|c| c.as_str()).unwrap_or("-");
                            ui.label(RichText::new(r_lbl).strong());
                            if let Some(row_arr) = row_val.as_array() {
                                for (c_i, cell_v) in row_arr.iter().enumerate() {
                                    let cnt = cell_v.as_u64().unwrap_or(0);
                                    let bg = if r_i == c_i {
                                        Color32::from_rgb(0xF3, 0xE5, 0xF5)
                                    } else if cnt > 0 {
                                        Color32::from_rgb(0xFF, 0xE4, 0xEC)
                                    } else {
                                        Color32::from_rgb(0xFC, 0xF8, 0xFD)
                                    };
                                    egui::Frame::new()
                                        .fill(bg)
                                        .corner_radius(egui::CornerRadius::same(4))
                                        .inner_margin(egui::Margin::symmetric(10, 4))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new(format!("{}", cnt)).strong().color(TEXT_NAVY));
                                        });
                                }
                            }
                            ui.end_row();
                        }
                    });
                });
            });
        }
    }
}
