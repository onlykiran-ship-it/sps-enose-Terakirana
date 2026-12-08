//! Light Scientific Purple-Pink Workstation theme palette & WCAG AA contrast utilities.

use egui::{Color32, CornerRadius, Margin, Mesh, Pos2, Rect, Stroke, Vec2, Visuals};

// Core Light Scientific Purple-Pink Surfaces
pub const HEADER_START: Color32 = Color32::from_rgb(0x6A, 0x11, 0xCB); // #6A11CB
pub const HEADER_MID: Color32 = Color32::from_rgb(0xB7, 0x21, 0xFF); // #B721FF
pub const HEADER_END: Color32 = Color32::from_rgb(0xFF, 0x4E, 0x9B); // #FF4E9B
pub const ACCENT_MAGENTA: Color32 = Color32::from_rgb(0x8E, 0x24, 0xAA); // #8E24AA (active menu accent)

pub const SIDEBAR_BG: Color32 = Color32::from_rgb(0xF8, 0xEF, 0xFB); // #F8EFFB (Soft Lavender-Pink)
pub const WORKSPACE_BG: Color32 = Color32::from_rgb(0xFC, 0xF8, 0xFD); // #FCF8FD
pub const INSPECTOR_BG: Color32 = Color32::from_rgb(0xFD, 0xFB, 0xFE);
pub const CARD_BG: Color32 = Color32::WHITE; // #FFFFFF
pub const CARD_BORDER: Color32 = Color32::from_rgb(0xE6, 0xD5, 0xEE);
pub const SUBTLE_SURFACE: Color32 = Color32::from_rgb(0xF4, 0xE9, 0xF8);

// Pastel Summary Card Fills (Harmonious Lavender / Orchid / Plum / Peach)
pub const PASTEL_BLUE: Color32 = Color32::from_rgb(0xF3, 0xEC, 0xFF);
pub const PASTEL_BLUE_BORDER: Color32 = Color32::from_rgb(0xD8, 0xC2, 0xFA);
pub const PASTEL_MINT: Color32 = Color32::from_rgb(0xFC, 0xEC, 0xF6);
pub const PASTEL_MINT_BORDER: Color32 = Color32::from_rgb(0xF5, 0xC2, 0xE2);
pub const PASTEL_LAVENDER: Color32 = Color32::from_rgb(0xF5, 0xE8, 0xFA);
pub const PASTEL_LAVENDER_BORDER: Color32 = Color32::from_rgb(0xDF, 0xB9, 0xEE);
pub const PASTEL_AMBER: Color32 = Color32::from_rgb(0xFF, 0xF0, 0xEC);
pub const PASTEL_AMBER_BORDER: Color32 = Color32::from_rgb(0xF9, 0xCF, 0xC3);
pub const PASTEL_ROSE: Color32 = Color32::from_rgb(0xFF, 0xE8, 0xEF);
pub const PASTEL_ROSE_BORDER: Color32 = Color32::from_rgb(0xF9, 0xB8, 0xCB);

// Typography (WCAG AA >= 4.5:1 on white/pastel/sidebar)
pub const TEXT_NAVY: Color32 = Color32::from_rgb(0x23, 0x11, 0x38); // #231138 (Deep dark plum-purple)
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x5A, 0x3E, 0x73); // #5A3E73 (~7.1:1 on #F8EFFB)
pub const TEXT_ON_HEADER: Color32 = Color32::WHITE;

// Consistent Scientific Trace Palette (Purple-Pink-Plum)
pub const TRACE_RAW: Color32 = Color32::from_rgb(0x7C, 0x6F, 0x8E); // Muted gray-purple
pub const TRACE_CLEANED: Color32 = Color32::from_rgb(0xA8, 0x55, 0xF7); // Light violet-purple
pub const TRACE_FILTERED: Color32 = Color32::from_rgb(0xE1, 0x1D, 0x74); // Bright magenta-pink
pub const TRACE_RESIDUAL: Color32 = Color32::from_rgb(0xF0, 0x64, 0x49); // Soft coral-orange
pub const TRACE_SPECTRUM: Color32 = Color32::from_rgb(0x6A, 0x11, 0xCB); // Electric purple
pub const TRACE_FREQ_RESP: Color32 = Color32::from_rgb(0x8E, 0x24, 0xAA); // Rich plum-magenta
pub const TRACE_OUTLIER: Color32 = Color32::from_rgb(0xD9, 0x04, 0x29); // Crimson-red

// Semantic Status Colors (accessible on light surfaces)
pub const STATUS_OK: Color32 = Color32::from_rgb(0x6A, 0x1B, 0x9A); // Deep purple >= 7:1
pub const STATUS_OK_PILL: Color32 = Color32::from_rgb(0x10, 0xB9, 0x81);
pub const STATUS_WARN: Color32 = Color32::from_rgb(0x9A, 0x34, 0x12);
pub const STATUS_ERR: Color32 = Color32::from_rgb(0xB9, 0x1C, 0x1C);

pub const CARD_RADIUS: CornerRadius = CornerRadius::same(12);
pub const PILL_RADIUS: CornerRadius = CornerRadius::same(8);

pub fn apply_light_scientific_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::light();
    visuals.panel_fill = WORKSPACE_BG;
    visuals.window_fill = CARD_BG;
    visuals.extreme_bg_color = Color32::WHITE;
    visuals.faint_bg_color = SUBTLE_SURFACE;
    visuals.override_text_color = Some(TEXT_NAVY);
    visuals.widgets.noninteractive.bg_fill = CARD_BG;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_NAVY);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, CARD_BORDER);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0xF5, 0xEB, 0xF8);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_NAVY);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, CARD_BORDER);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0xEC, 0xD8, 0xF5);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2_f32, TEXT_NAVY);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.2_f32, ACCENT_MAGENTA);
    visuals.widgets.active.bg_fill = Color32::from_rgb(0xE2, 0xC4, 0xF0);
    visuals.widgets.active.fg_stroke = Stroke::new(1.2_f32, TEXT_NAVY);
    visuals.selection.bg_fill = Color32::from_rgb(0xE8, 0xCE, 0xF5);
    visuals.selection.stroke = Stroke::new(1.2_f32, ACCENT_MAGENTA);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.window_margin = Margin::same(10);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    ctx.set_style(style);
}

/// Paint horizontal 3-stop header gradient (#6A11CB -> #B721FF -> #FF4E9B).
pub fn paint_header_gradient(painter: &egui::Painter, rect: Rect) {
    let mut mesh = Mesh::default();
    let mid_x = rect.center().x;
    let x0 = rect.left();
    let x2 = rect.right();
    let y0 = rect.top();
    let y1 = rect.bottom();

    mesh.colored_vertex(Pos2::new(x0, y0), HEADER_START);
    mesh.colored_vertex(Pos2::new(x0, y1), HEADER_START);
    mesh.colored_vertex(Pos2::new(mid_x, y0), HEADER_MID);
    mesh.colored_vertex(Pos2::new(mid_x, y1), HEADER_MID);
    mesh.colored_vertex(Pos2::new(x2, y0), HEADER_END);
    mesh.colored_vertex(Pos2::new(x2, y1), HEADER_END);

    // Left quad (0,1,3,2)
    mesh.add_triangle(0, 1, 3);
    mesh.add_triangle(0, 3, 2);
    // Right quad (2,3,5,4)
    mesh.add_triangle(2, 3, 5);
    mesh.add_triangle(2, 5, 4);

    painter.add(egui::Shape::mesh(mesh));
}

/// Relative luminance per WCAG 2.1 for contrast verification.
#[cfg(test)]
pub fn relative_luminance(c: Color32) -> f64 {
    fn channel(v: u8) -> f64 {
        let s = f64::from(v) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
}

#[cfg(test)]
pub fn contrast_ratio(fg: Color32, bg: Color32) -> f64 {
    let l1 = relative_luminance(fg);
    let l2 = relative_luminance(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

/// Viridis-like perceptual colormap lookup for STFT spectrogram rendering (t in [0, 1]).
pub fn viridis_color(t: f32) -> Color32 {
    let u = t.clamp(0.0, 1.0);
    // 5-stop Viridis approximation
    const STOPS: [(f32, [f32; 3]); 5] = [
        (0.00, [68.0, 1.0, 84.0]),
        (0.25, [59.0, 82.0, 139.0]),
        (0.50, [33.0, 145.0, 140.0]),
        (0.75, [94.0, 201.0, 98.0]),
        (1.00, [253.0, 231.0, 37.0]),
    ];
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if u <= t1 {
            let f = (u - t0) / (t1 - t0).max(1e-6);
            return Color32::from_rgb(
                (c0[0] + f * (c1[0] - c0[0])) as u8,
                (c0[1] + f * (c1[1] - c0[1])) as u8,
                (c0[2] + f * (c1[2] - c0[2])) as u8,
            );
        }
    }
    Color32::from_rgb(253, 231, 37)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wcag_aa_contrast_verified() {
        let pairs = [
            (TEXT_NAVY, CARD_BG),
            (TEXT_NAVY, WORKSPACE_BG),
            (TEXT_NAVY, SIDEBAR_BG),
            (TEXT_NAVY, PASTEL_BLUE),
            (TEXT_NAVY, PASTEL_MINT),
            (TEXT_NAVY, PASTEL_LAVENDER),
            (TEXT_NAVY, PASTEL_AMBER),
            (TEXT_NAVY, PASTEL_ROSE),
            (TEXT_MUTED, CARD_BG),
            (TEXT_MUTED, WORKSPACE_BG),
            (TEXT_MUTED, SIDEBAR_BG),
            (STATUS_OK, CARD_BG),
            (STATUS_ERR, CARD_BG),
        ];
        for (fg, bg) in pairs {
            let ratio = contrast_ratio(fg, bg);
            assert!(
                ratio >= 4.5,
                "WCAG AA contrast failed for {:?} on {:?}: {:.2}",
                fg,
                bg,
                ratio
            );
        }
    }
}
