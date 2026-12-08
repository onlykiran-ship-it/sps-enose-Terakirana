//! Reusable Light Scientific UI components (cards, pastel KPI tiles, guard banners, plots).

use egui::{Color32, RichText, Stroke, Ui};
use egui_plot::{Corner, Legend, Line, Plot, PlotPoints, Points};
use serde_json::Value;

use crate::theme::{
    CARD_BG, CARD_BORDER, CARD_RADIUS, PASTEL_AMBER, PASTEL_AMBER_BORDER, PASTEL_ROSE,
    PASTEL_ROSE_BORDER, PILL_RADIUS, STATUS_ERR, STATUS_OK, STATUS_WARN, TEXT_MUTED, TEXT_NAVY,
};

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD_BG)
        .corner_radius(CARD_RADIUS)
        .stroke(Stroke::new(1.0_f32, CARD_BORDER))
        .inner_margin(egui::Margin::same(14))
}

pub fn pastel_card(
    ui: &mut Ui,
    fill: Color32,
    border: Color32,
    title: &str,
    value: &str,
    subtitle: &str,
) {
    egui::Frame::new()
        .fill(fill)
        .corner_radius(CARD_RADIUS)
        .stroke(Stroke::new(1.0_f32, border))
        .inner_margin(egui::Margin::same(11))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.vertical(|ui| {
                ui.add(egui::Label::new(RichText::new(title).size(11.5).color(TEXT_MUTED).strong()).wrap());
                ui.add_space(2.0);
                ui.add(egui::Label::new(RichText::new(value).size(18.0).color(TEXT_NAVY).strong()).wrap());
                ui.add_space(2.0);
                ui.add(egui::Label::new(RichText::new(subtitle).size(10.5).color(TEXT_MUTED)).wrap());
            });
        });
}

pub fn guard_banner(ui: &mut Ui, is_restricted: bool, title: &str, message: &str) {
    let (fill, border, accent) = if is_restricted {
        (PASTEL_ROSE, PASTEL_ROSE_BORDER, STATUS_ERR)
    } else {
        (PASTEL_AMBER, PASTEL_AMBER_BORDER, STATUS_WARN)
    };
    egui::Frame::new()
        .fill(fill)
        .corner_radius(PILL_RADIUS)
        .stroke(Stroke::new(1.0_f32, border))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(title).strong().color(accent));
                ui.label(RichText::new(message).color(TEXT_NAVY));
            });
        });
}

pub fn section_title(ui: &mut Ui, title: &str, subtitle: &str) {
    ui.label(RichText::new(title).size(18.0).strong().color(TEXT_NAVY));
    if !subtitle.is_empty() {
        ui.label(RichText::new(subtitle).size(12.0).color(TEXT_MUTED));
    }
    ui.add_space(6.0);
}

pub fn kv_row(ui: &mut Ui, key: &str, val: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(key).size(12.0).color(TEXT_MUTED));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(val).size(12.0).strong().color(TEXT_NAVY));
        });
    });
}

pub fn status_badge(ui: &mut Ui, label: &str, ok: bool) {
    let (bg, fg) = if ok {
        (Color32::from_rgb(0xF3, 0xE5, 0xF5), STATUS_OK)
    } else {
        (PASTEL_ROSE, STATUS_ERR)
    };
    egui::Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius_pill())
        .inner_margin(egui::Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(label).size(11.0).strong().color(fg));
        });
}

#[allow(non_snake_case)]
const fn CornerRadius_pill() -> egui::CornerRadius {
    egui::CornerRadius::same(6)
}

pub fn extract_f64_vec(val: &Value, key: &str) -> Vec<f64> {
    val.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect())
        .unwrap_or_default()
}

pub fn extract_opt_f64_vec(val: &Value, key: &str) -> Vec<Option<f64>> {
    val.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(|x| x.as_f64()).collect())
        .unwrap_or_default()
}

pub fn to_plot_points(xs: &[f64], ys: &[f64]) -> PlotPoints<'static> {
    let pts: Vec<[f64; 2]> = xs
        .iter()
        .zip(ys.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| [*x, *y])
        .collect();
    PlotPoints::new(pts)
}

pub fn to_opt_plot_points(xs: &[f64], ys: &[Option<f64>]) -> PlotPoints<'static> {
    let pts: Vec<[f64; 2]> = xs
        .iter()
        .zip(ys.iter())
        .filter_map(|(x, oy)| oy.filter(|y| x.is_finite() && y.is_finite()).map(|y| [*x, y]))
        .collect();
    PlotPoints::new(pts)
}

pub fn scientific_plot<'a>(
    id: &str,
    height: f32,
    x_label: &str,
    y_label: &str,
    link_x_group: Option<&'static str>,
) -> Plot<'a> {
    let mut plot = Plot::new(id)
        .height(height)
        .x_axis_label(x_label)
        .y_axis_label(y_label)
        .legend(Legend::default().position(Corner::RightTop))
        .show_axes(true)
        .show_grid(true);
    if let Some(group) = link_x_group {
        plot = plot.link_axis(group, [true, false]);
    }
    plot
}

pub fn make_line(name: &str, pts: PlotPoints<'static>, color: Color32, width: f32) -> Line<'static> {
    Line::new(pts).name(name.to_string()).color(color).width(width)
}

pub fn make_scatter(name: &str, pts: PlotPoints<'static>, color: Color32, radius: f32) -> Points<'static> {
    Points::new(pts).name(name.to_string()).color(color).radius(radius)
}
