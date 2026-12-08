//! Custom crisp vector icons painted via egui::Painter (header waveform logo + 14 modules).

use egui::{Color32, Pos2, Rect, Stroke, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleId {
    Overview = 0,
    Explorer = 1,
    Quality = 2,
    Operations = 3,
    Convolution = 4,
    FilterLab = 5,
    Frequency = 6,
    Features = 7,
    Pca = 8,
    DatasetSpecific = 9,
    Drift = 10,
    Modeling = 11,
    Validation = 12,
    Export = 13,
}

impl ModuleId {
    pub const ALL: [ModuleId; 14] = [
        ModuleId::Overview,
        ModuleId::Explorer,
        ModuleId::Quality,
        ModuleId::Operations,
        ModuleId::Convolution,
        ModuleId::FilterLab,
        ModuleId::Frequency,
        ModuleId::Features,
        ModuleId::Pca,
        ModuleId::DatasetSpecific,
        ModuleId::Drift,
        ModuleId::Modeling,
        ModuleId::Validation,
        ModuleId::Export,
    ];

    pub fn number(self) -> &'static str {
        match self {
            ModuleId::Overview => "01",
            ModuleId::Explorer => "02",
            ModuleId::Quality => "03",
            ModuleId::Operations => "04",
            ModuleId::Convolution => "05",
            ModuleId::FilterLab => "06",
            ModuleId::Frequency => "07",
            ModuleId::Features => "08",
            ModuleId::Pca => "09",
            ModuleId::DatasetSpecific => "10",
            ModuleId::Drift => "11",
            ModuleId::Modeling => "12",
            ModuleId::Validation => "13",
            ModuleId::Export => "14",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            ModuleId::Overview => "Overview",
            ModuleId::Explorer => "Dataset Explorer",
            ModuleId::Quality => "Data Quality",
            ModuleId::Operations => "Signal Operations",
            ModuleId::Convolution => "Convolution Lab",
            ModuleId::FilterLab => "Digital Filter Lab",
            ModuleId::Frequency => "Frequency Analysis",
            ModuleId::Features => "Feature Analysis",
            ModuleId::Pca => "PCA Visualization",
            ModuleId::DatasetSpecific => "Dataset-Specific",
            ModuleId::Drift => "Drift Compensation",
            ModuleId::Modeling => "Classification & Reg.",
            ModuleId::Validation => "Validation Center",
            ModuleId::Export => "Export Results",
        }
    }
}

/// Paint header E-Nose waveform logo inside a crisp rounded square badge.
pub fn paint_header_logo(ui: &mut egui::Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(size), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 8.0, Color32::from_rgba_unmultiplied(255, 255, 255, 38));
    p.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 130)),
        egui::StrokeKind::Inside,
    );

    let r = rect.shrink(5.0);
    let pts = [
        Pos2::new(r.left(), r.center().y + 2.0),
        Pos2::new(r.left() + r.width() * 0.22, r.center().y + 2.0),
        Pos2::new(r.left() + r.width() * 0.36, r.top() + 2.0),
        Pos2::new(r.left() + r.width() * 0.54, r.bottom() - 2.0),
        Pos2::new(r.left() + r.width() * 0.72, r.center().y - 3.0),
        Pos2::new(r.right(), r.center().y),
    ];
    p.add(egui::Shape::line(pts.to_vec(), Stroke::new(2.0_f32, Color32::WHITE)));
}

/// Paint consistent 16x16 vector icon for each of the 14 sidebar modules.
pub fn paint_module_icon(painter: &egui::Painter, rect: Rect, module: ModuleId, color: Color32) {
    let r = rect.shrink(2.0);
    let s = Stroke::new(1.5_f32, color);
    let thin = Stroke::new(1.2_f32, color);

    match module {
        ModuleId::Overview => {
            // 2x2 grid
            let hw = r.width() * 0.42;
            let hh = r.height() * 0.42;
            for dx in [0.0, r.width() - hw] {
                for dy in [0.0, r.height() - hh] {
                    let b = Rect::from_min_size(Pos2::new(r.left() + dx, r.top() + dy), Vec2::new(hw, hh));
                    painter.rect_stroke(b, 1.5, thin, egui::StrokeKind::Inside);
                }
            }
        }
        ModuleId::Explorer => {
            // Stacked traces
            let y1 = r.top() + r.height() * 0.28;
            let y2 = r.top() + r.height() * 0.72;
            painter.line_segment([Pos2::new(r.left(), y1), Pos2::new(r.right(), y1)], s);
            painter.line_segment([Pos2::new(r.left(), y2), Pos2::new(r.right(), y2)], s);
            painter.circle_filled(Pos2::new(r.center().x, y1), 2.2, color);
        }
        ModuleId::Quality => {
            // Shield / check circle
            painter.circle_stroke(r.center(), r.width() * 0.45, thin);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(r.left() + r.width() * 0.26, r.center().y),
                    Pos2::new(r.left() + r.width() * 0.45, r.bottom() - r.height() * 0.25),
                    Pos2::new(r.right() - r.width() * 0.22, r.top() + r.height() * 0.28),
                ],
                s,
            ));
        }
        ModuleId::Operations => {
            // Plus / minus cross
            painter.line_segment([Pos2::new(r.center().x, r.top() + 1.0), Pos2::new(r.center().x, r.bottom() - 1.0)], s);
            painter.line_segment([Pos2::new(r.left() + 1.0, r.center().y), Pos2::new(r.right() - 1.0, r.center().y)], s);
        }
        ModuleId::Convolution => {
            // Bell / kernel pulse
            let pts = vec![
                Pos2::new(r.left(), r.bottom() - 1.0),
                Pos2::new(r.left() + r.width() * 0.25, r.bottom() - 1.0),
                Pos2::new(r.center().x, r.top() + 1.0),
                Pos2::new(r.right() - r.width() * 0.25, r.bottom() - 1.0),
                Pos2::new(r.right(), r.bottom() - 1.0),
            ];
            painter.add(egui::Shape::line(pts, s));
        }
        ModuleId::FilterLab => {
            // Smooth wave
            let pts = vec![
                Pos2::new(r.left(), r.center().y),
                Pos2::new(r.left() + r.width() * 0.28, r.top() + 2.0),
                Pos2::new(r.left() + r.width() * 0.68, r.bottom() - 2.0),
                Pos2::new(r.right(), r.center().y),
            ];
            painter.add(egui::Shape::line(pts, s));
        }
        ModuleId::Frequency => {
            // Vertical spectrum bars
            for (i, frac) in [0.4, 0.9, 0.6, 0.3].iter().enumerate() {
                let x = r.left() + (i as f32 + 0.5) * (r.width() / 4.0);
                let top_y = r.bottom() - r.height() * frac;
                painter.line_segment([Pos2::new(x, r.bottom()), Pos2::new(x, top_y)], Stroke::new(2.0_f32, color));
            }
        }
        ModuleId::Features => {
            // Sliders / table lines
            for i in 0..3 {
                let y = r.top() + (i as f32 + 0.5) * (r.height() / 3.0);
                painter.line_segment([Pos2::new(r.left(), y), Pos2::new(r.right(), y)], thin);
                let cx = r.left() + r.width() * (0.25 + 0.25 * i as f32);
                painter.circle_filled(Pos2::new(cx, y), 2.0, color);
            }
        }
        ModuleId::Pca => {
            // Axes + scatter dots
            painter.line_segment([Pos2::new(r.left(), r.bottom()), Pos2::new(r.right(), r.bottom())], thin);
            painter.line_segment([Pos2::new(r.left(), r.top()), Pos2::new(r.left(), r.bottom())], thin);
            painter.circle_filled(Pos2::new(r.left() + r.width() * 0.35, r.top() + r.height() * 0.35), 2.0, color);
            painter.circle_filled(Pos2::new(r.left() + r.width() * 0.72, r.top() + r.height() * 0.55), 2.0, color);
            painter.circle_filled(Pos2::new(r.left() + r.width() * 0.58, r.top() + r.height() * 0.25), 2.0, color);
        }
        ModuleId::DatasetSpecific => {
            // Diamond / prism
            let pts = vec![
                Pos2::new(r.center().x, r.top()),
                Pos2::new(r.right(), r.center().y),
                Pos2::new(r.center().x, r.bottom()),
                Pos2::new(r.left(), r.center().y),
                Pos2::new(r.center().x, r.top()),
            ];
            painter.add(egui::Shape::line(pts, s));
        }
        ModuleId::Drift => {
            // Two shifted arrows
            painter.line_segment([Pos2::new(r.left(), r.top() + r.height() * 0.3), Pos2::new(r.right(), r.top() + r.height() * 0.3)], s);
            painter.line_segment([Pos2::new(r.right() - 3.5, r.top() + r.height() * 0.3 - 3.0), Pos2::new(r.right(), r.top() + r.height() * 0.3)], thin);
            painter.line_segment([Pos2::new(r.left(), r.top() + r.height() * 0.7), Pos2::new(r.right(), r.top() + r.height() * 0.7)], s);
        }
        ModuleId::Modeling => {
            // Decision boundary diagonal + nodes
            painter.line_segment([Pos2::new(r.left(), r.bottom()), Pos2::new(r.right(), r.top())], s);
            painter.circle_filled(Pos2::new(r.left() + 3.0, r.top() + 3.0), 2.2, color);
            painter.circle_stroke(Pos2::new(r.right() - 3.0, r.bottom() - 3.0), 2.2, thin);
        }
        ModuleId::Validation => {
            // Double check / benchmark gauge
            painter.rect_stroke(r, 2.0, thin, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(r.left() + 3.0, r.center().y), Pos2::new(r.center().x, r.bottom() - 3.0)], s);
            painter.line_segment([Pos2::new(r.center().x, r.bottom() - 3.0), Pos2::new(r.right() - 2.5, r.top() + 3.0)], s);
        }
        ModuleId::Export => {
            // Tray + up/down export arrow
            painter.line_segment([Pos2::new(r.center().x, r.top() + 1.0), Pos2::new(r.center().x, r.bottom() - 4.0)], s);
            painter.line_segment([Pos2::new(r.center().x - 3.5, r.top() + 4.5), Pos2::new(r.center().x, r.top() + 1.0)], s);
            painter.line_segment([Pos2::new(r.center().x + 3.5, r.top() + 4.5), Pos2::new(r.center().x, r.top() + 1.0)], s);
            painter.line_segment([Pos2::new(r.left() + 1.0, r.bottom() - 1.5), Pos2::new(r.right() - 1.0, r.bottom() - 1.5)], s);
        }
    }
}
