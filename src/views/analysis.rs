//! Views 07 Frequency Analysis, 08 Feature Analysis, and 09 PCA Visualization.

use egui::{Color32, Pos2, Rect, RichText, Ui, Vec2};
use egui_plot::{Bar, BarChart, Corner, Legend, Plot};

use crate::app::{ENoseLabApp, PendingAction};
use crate::components::{
    card_frame, extract_f64_vec, guard_banner, make_line, make_scatter, pastel_card,
    scientific_plot, section_title, to_plot_points,
};
use crate::theme::{
    viridis_color, PASTEL_BLUE, PASTEL_BLUE_BORDER, PASTEL_LAVENDER, PASTEL_LAVENDER_BORDER,
    PASTEL_MINT, PASTEL_MINT_BORDER, STATUS_ERR, STATUS_OK, TEXT_MUTED, TEXT_NAVY,
    TRACE_FILTERED, TRACE_FREQ_RESP, TRACE_RESIDUAL, TRACE_SPECTRUM,
};

pub fn render_frequency(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("07 Frequency & Time-Frequency Analysis — {}", cap.display_name),
        "FFT berjendela, Welch PSD, STFT Spectrogram (Viridis), pemisahan resolusi fisik vs zero-padding, & Parseval",
    );

    if !cap.supports_fft {
        guard_banner(
            ui,
            true,
            "FFT / PSD / STFT DIBLOKIR: ",
            cap.restriction_reason
                .as_deref()
                .unwrap_or("Aliran asinkron/multi-rate tanpa sampling teratur."),
        );
        return;
    }

    if !cap.supports_stft {
        guard_banner(
            ui,
            false,
            "STFT Dinonaktifkan: ",
            cap.restriction_reason
                .as_deref()
                .unwrap_or("Sumbu bukan waktu atau terlalu pendek untuk STFT."),
        );
        ui.add_space(6.0);
    }

    ui.horizontal(|ui| {
        if ui.button("Hitung FFT, Welch PSD & STFT").clicked() {
            pending.push(PendingAction::RunSpectral);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.spec_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Atur jendela, NFFT, dan segmen Welch di Inspector lalu klik 'Hitung FFT, Welch PSD & STFT'.").color(TEXT_MUTED));
        });
        return;
    };

    let f_unit = res.get("freq_unit").and_then(|v| v.as_str()).unwrap_or(&cap.frequency_unit);
    if let Some(fft) = res.get("fft") {
        let df_phys = fft.get("df_physical").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let df_grid = fft.get("df_grid").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let n_data = fft.get("n_data").and_then(|v| v.as_u64()).unwrap_or(0);
        let nfft = fft.get("nfft").and_then(|v| v.as_u64()).unwrap_or(0);
        let dom_f = fft.get("dominant_freq").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let pars = fft.get("parseval");
        let pars_ok = pars.and_then(|p| p.get("passed")).and_then(|v| v.as_bool()).unwrap_or(false);
        let pars_err = pars.and_then(|p| p.get("rel_error")).and_then(|v| v.as_f64()).unwrap_or(0.0);

        ui.columns(3, |cols| {
            pastel_card(
                &mut cols[0],
                PASTEL_BLUE,
                PASTEL_BLUE_BORDER,
                "Physical Resolution (df)",
                &format!("{:.6} {}", df_phys, f_unit),
                &format!("fs / N_data (N={}) — asli fisik", n_data),
            );
            pastel_card(
                &mut cols[1],
                PASTEL_LAVENDER,
                PASTEL_LAVENDER_BORDER,
                "Grid Spacing (Zero-Pad)",
                &format!("{:.6} {}", df_grid, f_unit),
                &format!("fs / NFFT (NFFT={}) — interpolasi grid", nfft),
            );
            pastel_card(
                &mut cols[2],
                PASTEL_MINT,
                PASTEL_MINT_BORDER,
                "Teorema Energi Parseval",
                if pars_ok { "PASS" } else { "CHECK" },
                &format!("Err={:.2e} | Peak={:.4} {}", pars_err, dom_f, f_unit),
            );
        });
        ui.add_space(8.0);

        let freqs = extract_f64_vec(fft, "freqs");
        let mag_db = extract_f64_vec(fft, "magnitude_db");
        let welch = res.get("welch");
        let w_freqs = welch.map(|w| extract_f64_vec(w, "freqs")).unwrap_or_default();
        let w_db = welch.map(|w| extract_f64_vec(w, "psd_db")).unwrap_or_default();

        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                scientific_plot("spec_fft_plot", 250.0, &format!("Frequency ({})", f_unit), "Magnitude (dB)", None).show(ui, |plot_ui| {
                    plot_ui.line(make_line("FFT |X(f)| (dB)", to_plot_points(&freqs, &mag_db), TRACE_SPECTRUM, 1.7));
                });
            });
            card_frame().show(&mut cols[1], |ui| {
                scientific_plot("spec_welch_plot", 250.0, &format!("Frequency ({})", f_unit), "Welch PSD (dB)", None).show(ui, |plot_ui| {
                    plot_ui.line(make_line("Welch PSD (dB)", to_plot_points(&w_freqs, &w_db), TRACE_FREQ_RESP, 1.8));
                });
            });
        });
    }

    // STFT Viridis Spectrogram
    if let Some(stft) = res.get("stft").filter(|v| !v.is_null()) {
        ui.add_space(8.0);
        if let Some(mat_rows) = stft.get("magnitude_db").and_then(|v| v.as_array()) {
            let n_freqs = mat_rows.len();
            let n_times = mat_rows.first().and_then(|r| r.as_array()).map(|a| a.len()).unwrap_or(0);
            if n_freqs > 0 && n_times > 0 {
                let mut z_vals = Vec::with_capacity(n_freqs * n_times);
                let mut z_min = f64::INFINITY;
                let mut z_max = f64::NEG_INFINITY;
                for r in mat_rows {
                    if let Some(arr) = r.as_array() {
                        for v in arr {
                            let val = v.as_f64().unwrap_or(-120.0);
                            z_min = z_min.min(val);
                            z_max = z_max.max(val);
                            z_vals.push(val);
                        }
                    }
                }
                let span = (z_max - z_min).max(1e-6);

                card_frame().show(ui, |ui| {
                    egui::Sides::new().show(
                        ui,
                        |ui| {
                            ui.label(RichText::new("STFT Spectrogram (Colormap Viridis, dB)").strong().color(TEXT_NAVY));
                        },
                        |ui| {
                            ui.label(RichText::new(format!("Range: [{:.1}, {:.1}] dB", z_min, z_max)).size(11.5).color(TEXT_MUTED));
                        },
                    );
                    ui.add_space(4.0);
                    let desired = Vec2::new(ui.available_width().max(320.0), 190.0);
                    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
                    let painter = ui.painter();
                    let cw = rect.width() / n_times as f32;
                    let ch = rect.height() / n_freqs as f32;
                    for r_i in 0..n_freqs {
                        let y_top = rect.bottom() - (r_i as f32 + 1.0) * ch;
                        for c_i in 0..n_times {
                            let val = z_vals[r_i * n_times + c_i];
                            let norm = ((val - z_min) / span) as f32;
                            let cell = Rect::from_min_size(Pos2::new(rect.left() + c_i as f32 * cw, y_top), Vec2::new(cw + 0.6, ch + 0.6));
                            painter.rect_filled(cell, 0.0, viridis_color(norm));
                        }
                    }
                });
            }
        }
    }
}

pub fn render_features(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("08 Feature Analysis — {}", cap.display_name),
        "Ekstraksi fitur domain waktu/tegangan & spektral; fusi fitur asinkron sample_id + label untuk dataset Fruit",
    );

    ui.horizontal(|ui| {
        if ui.button("Ekstrak Fitur Kanal & Dataset").clicked() {
            pending.push(PendingAction::RunFeatures);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.feat_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Klik 'Ekstrak Fitur Kanal & Dataset' untuk menghitung vektor fitur.").color(TEXT_MUTED));
        });
        return;
    };

    let shape = res
        .get("dataset_feature_shape")
        .and_then(|v| v.as_array())
        .map(|a| format!("{} sampel x {} fitur", a.first().and_then(|x| x.as_u64()).unwrap_or(0), a.get(1).and_then(|x| x.as_u64()).unwrap_or(0)))
        .unwrap_or_else(|| "-".to_string());
    let fusion_mode = res.get("fusion_mode").and_then(|v| v.as_str()).unwrap_or("synchronized_series");

    ui.columns(2, |cols| {
        pastel_card(&mut cols[0], PASTEL_BLUE, PASTEL_BLUE_BORDER, "Matriks Fitur Dataset", &shape, fusion_mode);
        pastel_card(
            &mut cols[1],
            PASTEL_MINT,
            PASTEL_MINT_BORDER,
            "Kanal Aktif",
            &app.selected_channel_name,
            res.get("recording_id").and_then(|v| v.as_str()).unwrap_or("-"),
        );
    });
    ui.add_space(8.0);

    if let Some(ch_feats) = res.get("channel_features").and_then(|v| v.as_object()) {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Fitur Terekstrak pada Kanal Aktif").strong().color(TEXT_NAVY));
            ui.add_space(4.0);
            egui::Grid::new("ch_feats_tbl").striped(true).spacing([18.0, 5.0]).show(ui, |ui| {
                ui.label(RichText::new("Nama Fitur").strong());
                ui.label(RichText::new("Nilai").strong());
                ui.end_row();
                for (k, v) in ch_feats {
                    ui.label(k);
                    ui.label(format!("{:.6}", v.as_f64().unwrap_or(0.0)));
                    ui.end_row();
                }
            });
        });
    }
}

pub fn render_pca(ui: &mut Ui, app: &mut ENoseLabApp, pending: &mut Vec<PendingAction>) {
    let cap = app.active_capability();
    section_title(
        ui,
        &format!("09 PCA Visualization — {}", cap.display_name),
        "StandardScaler + SVD: Explained Variance (Scree), PC1 vs PC2 Score Plot, & Top Feature Loadings",
    );

    if cap.restricted_mode {
        guard_banner(
            ui,
            false,
            "Mode Terbatas Tanpa Label Kelas: ",
            "Explosives hanya menampilkan proyeksi sebaran generik tanpa pewarnaan kelas atau deteksi target.",
        );
        ui.add_space(6.0);
    }

    ui.horizontal(|ui| {
        if ui.button("Hitung PCA Dataset").clicked() {
            pending.push(PendingAction::RunPca);
        }
    });
    ui.add_space(6.0);

    let Some(res) = app.pca_result.as_ref() else {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Klik 'Hitung PCA Dataset' untuk memproyeksikan fitur ke ruang komponen utama.").color(TEXT_MUTED));
        });
        return;
    };

    let evr = extract_f64_vec(res, "explained_variance_ratio");
    let pc1 = extract_f64_vec(res, "scores_pc1");
    let pc2 = extract_f64_vec(res, "scores_pc2");
    let labels: Vec<String> = res
        .get("labels")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(|x| x.as_str().unwrap_or("Unlabeled").to_string()).collect())
        .unwrap_or_default();

    let pc1_pct = evr.first().copied().unwrap_or(0.0) * 100.0;
    let pc2_pct = evr.get(1).copied().unwrap_or(0.0) * 100.0;

    ui.columns(2, |cols| {
        card_frame().show(&mut cols[0], |ui| {
            ui.label(RichText::new("Scree Plot (Explained Variance Ratio)").strong().color(TEXT_NAVY));
            let bars: Vec<Bar> = evr
                .iter()
                .enumerate()
                .map(|(i, v)| Bar::new((i + 1) as f64, v * 100.0).name(format!("PC{}", i + 1)))
                .collect();
            Plot::new("pca_scree_plot")
                .height(250.0)
                .x_axis_label("Principal Component")
                .y_axis_label("Explained Variance (%)")
                .show(ui, |plot_ui| {
                    plot_ui.bar_chart(BarChart::new(bars).name("Explained Variance").color(TRACE_SPECTRUM));
                });
        });

        card_frame().show(&mut cols[1], |ui| {
            ui.label(RichText::new("PC1 vs PC2 Score Plot").strong().color(TEXT_NAVY));
            let palette = [
                TRACE_SPECTRUM,
                TRACE_FILTERED,
                TRACE_RESIDUAL,
                TRACE_FREQ_RESP,
                STATUS_ERR,
                STATUS_OK,
                Color32::from_rgb(0xD9, 0x77, 0x06),
            ];
            let mut groups: std::collections::BTreeMap<String, Vec<[f64; 2]>> = std::collections::BTreeMap::new();
            for i in 0..pc1.len().min(pc2.len()) {
                let lbl = labels.get(i).cloned().unwrap_or_else(|| "Sample".into());
                groups.entry(lbl).or_default().push([pc1[i], pc2[i]]);
            }
            Plot::new("pca_scatter_plot")
                .height(250.0)
                .x_axis_label(format!("PC1 ({:.1}%)", pc1_pct))
                .y_axis_label(format!("PC2 ({:.1}%)", pc2_pct))
                .legend(Legend::default().position(Corner::RightTop))
                .show(ui, |plot_ui| {
                    for (g_i, (lbl, pts)) in groups.into_iter().enumerate() {
                        let col = palette[g_i % palette.len()];
                        plot_ui.points(make_scatter(&lbl, egui_plot::PlotPoints::new(pts), col, 4.0));
                    }
                });
        });
    });

    ui.add_space(8.0);
    if let Some(top_loadings) = res.get("top_loadings").and_then(|v| v.as_array()) {
        card_frame().show(ui, |ui| {
            ui.label(RichText::new("Top Feature Loadings").strong().color(TEXT_NAVY));
            ui.columns(top_loadings.len().clamp(1, 3), |cols| {
                for (i, pc_obj) in top_loadings.iter().take(3).enumerate() {
                    let pc_name = pc_obj.get("pc").and_then(|v| v.as_str()).unwrap_or("PC");
                    cols[i].label(RichText::new(pc_name).strong().color(TRACE_SPECTRUM));
                    if let Some(feats) = pc_obj.get("features").and_then(|v| v.as_array()) {
                        for f in feats.iter().take(6) {
                            let fnm = f.get("name").and_then(|v| v.as_str()).unwrap_or("-");
                            let ld = f.get("loading").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            cols[i].label(format!("{}: {:+.4}", fnm, ld));
                        }
                    }
                }
            });
        });
    }
}
