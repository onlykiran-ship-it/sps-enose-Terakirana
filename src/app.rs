//! Main eframe::App state machine, 5-region Light Scientific layout, and async worker orchestration.

use std::collections::HashMap;
use egui::{Color32, RichText, Stroke, Ui, Vec2};
use serde_json::{json, Value};

use crate::components::{card_frame, kv_row, status_badge};
use crate::icons::{paint_header_logo, paint_module_icon, ModuleId};
use crate::protocol::{is_response_fresh, DatasetCapability, RecordingSummary, WorkerResponse};
use crate::theme::{
    apply_light_scientific_theme, paint_header_gradient, CARD_BORDER, INSPECTOR_BG, PASTEL_ROSE,
    PASTEL_ROSE_BORDER, PILL_RADIUS, SIDEBAR_BG, STATUS_ERR, STATUS_OK_PILL, TEXT_MUTED, TEXT_NAVY,
    TEXT_ON_HEADER, WORKSPACE_BG,
};
use crate::views;
use crate::worker_client::{PythonWorkerClient, WorkerEvent};

#[derive(Debug, Clone)]
pub enum PendingAction {
    FetchInventory(bool),
    SelectDataset(String),
    FetchRecordingDetail,
    RunCleaning,
    RunSignalOperation,
    RunConvolution,
    RunFilterLab,
    RunSpectral,
    RunFeatures,
    RunPca,
    RunDatasetSpecific,
    RunDriftCompensation,
    RunMlEval,
    RunValidationCenter,
    RunExport,
}

pub struct ENoseLabApp {
    worker: PythonWorkerClient,
    bootstrap_sent: bool,
    pub worker_connected: bool,
    pub python_exe: String,
    pub worker_state: String,
    pub last_error: Option<String>,
    pub dataset_generation: u64,
    in_flight: HashMap<u64, String>,

    // Global Metadata & Selection
    pub capabilities: Vec<DatasetCapability>,
    pub inventory_data: Option<Value>,
    pub active_dataset_id: String,
    pub recordings: Vec<RecordingSummary>,
    pub recording_search: String,
    pub selected_recording_idx: usize,
    pub selected_channel_name: String,
    pub secondary_channel_name: String,

    // Layout State
    pub active_module: ModuleId,
    pub sidebar_open: bool,
    pub inspector_open: bool,

    // Explorer Options
    pub explorer_stacked: bool,
    pub explorer_show_phases: bool,
    pub recording_detail: Option<Value>,

    // Stage 2 Cleaning Params & Result
    pub cleaning_baseline_mode: String,
    pub cleaning_detrend: bool,
    pub cleaning_remove_spikes: bool,
    pub cleaning_spike_sigma: f64,
    pub cleaning_long_policy: String,
    pub cleaning_result: Option<Value>,

    // 04 Signal Operations Params & Result
    pub op_kind: String,
    pub op_w1: f64,
    pub op_w2: f64,
    pub op_tau: f64,
    pub op_tpl_len: usize,
    pub op_allow_unit_mismatch: bool,
    pub op_result: Option<Value>,

    // 05 Convolution Params & Result
    pub conv_kernel: String,
    pub conv_size: usize,
    pub conv_sigma: f64,
    pub conv_polyorder: usize,
    pub conv_mode: String,
    pub conv_boundary: String,
    pub conv_result: Option<Value>,

    // 06 Digital Filter Lab Params & Result
    pub flt_name: String,
    pub flt_size: usize,
    pub flt_sigma: f64,
    pub flt_polyorder: usize,
    pub flt_n_sigma: f64,
    pub flt_trim_frac: f64,
    pub flt_cutoff: f64,
    pub flt_cutoff_hi: f64,
    pub flt_order: usize,
    pub flt_numtaps: usize,
    pub flt_zero_phase: bool,
    pub flt_result: Option<Value>,

    // 07 Frequency Params & Result
    pub spec_window: String,
    pub spec_nfft: usize,
    pub spec_nperseg: usize,
    pub spec_overlap: f64,
    pub spec_result: Option<Value>,

    // 08 Features
    pub feat_max_recs: usize,
    pub feat_result: Option<Value>,

    // 09 PCA
    pub pca_n_comp: usize,
    pub pca_max_recs: usize,
    pub pca_result: Option<Value>,

    // 10 Dataset-Specific
    pub ds_spec_result: Option<Value>,

    // 11 Drift Compensation
    pub drift_method: String,
    pub drift_result: Option<Value>,

    // 12 Classification & Regression
    pub ml_task: String,
    pub ml_model: String,
    pub ml_k: usize,
    pub ml_alpha: f64,
    pub ml_target_key: String,
    pub ml_result: Option<Value>,

    // 13 Validation Center
    pub val_result: Option<Value>,

    // 14 Export
    pub exp_png: bool,
    pub exp_svg: bool,
    pub exp_sig_csv: bool,
    pub exp_feat_csv: bool,
    pub exp_json: bool,
    pub exp_prefix: String,
    pub exp_result: Option<Value>,

    // Optional automated verification tour (--verify-tour <dir>)
    tour_dir: Option<std::path::PathBuf>,
    tour_step: usize,
    tour_wait_frames: usize,
    tour_screenshot_pending: Option<String>,
}

impl ENoseLabApp {
    pub fn new(cc: &eframe::CreationContext<'_>, tour_dir: Option<std::path::PathBuf>) -> Self {
        apply_light_scientific_theme(&cc.egui_ctx);
        let worker = PythonWorkerClient::spawn_async(cc.egui_ctx.clone());

        Self {
            worker,
            bootstrap_sent: false,
            worker_connected: false,
            python_exe: String::new(),
            worker_state: "Connecting to Python DSP Engine...".to_string(),
            last_error: None,
            dataset_generation: 1,
            in_flight: HashMap::new(),

            capabilities: default_placeholder_capabilities(),
            inventory_data: None,
            active_dataset_id: "beef".to_string(),
            recordings: Vec::new(),
            recording_search: String::new(),
            selected_recording_idx: 0,
            selected_channel_name: "MQ135".to_string(),
            secondary_channel_name: "MQ136".to_string(),

            active_module: ModuleId::Overview,
            sidebar_open: true,
            inspector_open: true,

            explorer_stacked: false,
            explorer_show_phases: true,
            recording_detail: None,

            cleaning_baseline_mode: "none".to_string(),
            cleaning_detrend: false,
            cleaning_remove_spikes: true,
            cleaning_spike_sigma: 5.0,
            cleaning_long_policy: "reconstruct_warn".to_string(),
            cleaning_result: None,

            op_kind: "sub".to_string(),
            op_w1: 0.5,
            op_w2: 0.5,
            op_tau: 10.0,
            op_tpl_len: 60,
            op_allow_unit_mismatch: false,
            op_result: None,

            conv_kernel: "gaussian".to_string(),
            conv_size: 11,
            conv_sigma: 2.0,
            conv_polyorder: 2,
            conv_mode: "same".to_string(),
            conv_boundary: "odd_sym".to_string(),
            conv_result: None,

            flt_name: "savgol".to_string(),
            flt_size: 11,
            flt_sigma: 2.0,
            flt_polyorder: 2,
            flt_n_sigma: 3.0,
            flt_trim_frac: 0.2,
            flt_cutoff: 0.002,
            flt_cutoff_hi: 0.006,
            flt_order: 4,
            flt_numtaps: 31,
            flt_zero_phase: true,
            flt_result: None,

            spec_window: "hann".to_string(),
            spec_nfft: 1024,
            spec_nperseg: 128,
            spec_overlap: 0.5,
            spec_result: None,

            feat_max_recs: 60,
            feat_result: None,

            pca_n_comp: 5,
            pca_max_recs: 120,
            pca_result: None,

            ds_spec_result: None,

            drift_method: "affine".to_string(),
            drift_result: None,

            ml_task: "classification".to_string(),
            ml_model: "lda".to_string(),
            ml_k: 5,
            ml_alpha: 1.0,
            ml_target_key: "Gas A".to_string(),
            ml_result: None,

            val_result: None,

            exp_png: true,
            exp_svg: true,
            exp_sig_csv: true,
            exp_feat_csv: true,
            exp_json: true,
            exp_prefix: String::new(),
            exp_result: None,

            tour_dir,
            tour_step: 0,
            tour_wait_frames: 0,
            tour_screenshot_pending: None,
        }
    }

    pub fn active_capability(&self) -> DatasetCapability {
        self.capabilities
            .iter()
            .find(|c| c.dataset_id == self.active_dataset_id)
            .cloned()
            .unwrap_or_else(|| DatasetCapability {
                dataset_id: self.active_dataset_id.clone(),
                display_name: self.active_dataset_id.clone(),
                axis_label: "Axis".to_string(),
                axis_unit: "unit".to_string(),
                frequency_unit: "Hz".to_string(),
                ..Default::default()
            })
    }

    pub fn active_recording_id(&self) -> Option<String> {
        self.recordings
            .get(self.selected_recording_idx)
            .map(|r| r.recording_id.clone())
    }

    fn clear_dataset_scoped_results(&mut self) {
        self.recording_detail = None;
        self.cleaning_result = None;
        self.op_result = None;
        self.conv_result = None;
        self.flt_result = None;
        self.spec_result = None;
        self.feat_result = None;
        self.pca_result = None;
        self.ds_spec_result = None;
        self.drift_result = None;
        self.ml_result = None;
        self.exp_result = None;
    }

    fn send_cmd(&mut self, command: &str, params: Value) {
        let req_id = self.worker.send(self.dataset_generation, command, params);
        self.in_flight.insert(req_id, command.to_string());
        self.worker_state = format!("Running {}...", command);
    }

    fn dispatch_action(&mut self, action: PendingAction) {
        self.last_error = None;
        match action {
            PendingAction::FetchInventory(force) => {
                self.send_cmd("get_inventory", json!({ "force_recompute": force }));
            }
            PendingAction::SelectDataset(ds_id) => {
                self.dataset_generation += 1;
                self.active_dataset_id = ds_id.clone();
                self.selected_recording_idx = 0;
                self.recordings.clear();
                self.clear_dataset_scoped_results();

                // Set sensible default cutoff & ML task per dataset
                let cap = self.active_capability();
                if let Some(fs) = cap.nominal_fs {
                    self.flt_cutoff = (fs * 0.12).max(1e-5);
                    self.flt_cutoff_hi = (fs * 0.35).max(self.flt_cutoff * 1.5);
                }
                if !cap.supports_time_hz_filters && self.flt_name.starts_with("fir_") || (!cap.supports_time_hz_filters && self.flt_name.starts_with("butterworth_")) {
                    self.flt_name = "savgol".to_string();
                }
                if ds_id == "nh3_h2" {
                    self.ml_task = "regression".to_string();
                    self.ml_target_key = "Gas A".to_string();
                } else if ds_id == "beef" {
                    self.ml_task = "regression".to_string();
                    self.ml_target_key = "TVC".to_string();
                } else {
                    self.ml_task = "classification".to_string();
                }

                self.send_cmd(
                    "select_dataset",
                    json!({ "dataset_id": ds_id, "dataset_generation": self.dataset_generation }),
                );
            }
            PendingAction::FetchRecordingDetail => {
                self.send_cmd(
                    "get_recording_detail",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                    }),
                );
            }
            PendingAction::RunCleaning => {
                self.send_cmd(
                    "run_cleaning",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_name": self.selected_channel_name,
                        "baseline_mode": self.cleaning_baseline_mode,
                        "detrend": self.cleaning_detrend,
                        "remove_spikes": self.cleaning_remove_spikes,
                        "spike_sigma": self.cleaning_spike_sigma,
                        "long_saturation_policy": self.cleaning_long_policy,
                    }),
                );
            }
            PendingAction::RunSignalOperation => {
                self.send_cmd(
                    "run_signal_operation",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_1": self.selected_channel_name,
                        "channel_2": self.secondary_channel_name,
                        "op": self.op_kind,
                        "w1": self.op_w1,
                        "w2": self.op_w2,
                        "tau": self.op_tau,
                        "template_len": self.op_tpl_len,
                        "allow_unit_mismatch": self.op_allow_unit_mismatch,
                    }),
                );
            }
            PendingAction::RunConvolution => {
                self.send_cmd(
                    "run_convolution",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_name": self.selected_channel_name,
                        "kernel_kind": self.conv_kernel,
                        "size": self.conv_size,
                        "sigma": self.conv_sigma,
                        "polyorder": self.conv_polyorder,
                        "mode": self.conv_mode,
                        "boundary": self.conv_boundary,
                    }),
                );
            }
            PendingAction::RunFilterLab => {
                let cutoff_val = if self.flt_name.ends_with("bandpass") {
                    json!([self.flt_cutoff, self.flt_cutoff_hi.max(self.flt_cutoff * 1.2)])
                } else {
                    json!(self.flt_cutoff)
                };
                self.send_cmd(
                    "run_filter_lab",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_name": self.selected_channel_name,
                        "baseline_mode": self.cleaning_baseline_mode,
                        "detrend": self.cleaning_detrend,
                        "remove_spikes": self.cleaning_remove_spikes,
                        "filter_name": self.flt_name,
                        "size": self.flt_size,
                        "sigma": self.flt_sigma,
                        "polyorder": self.flt_polyorder,
                        "n_sigma": self.flt_n_sigma,
                        "trim_frac": self.flt_trim_frac,
                        "cutoff": cutoff_val,
                        "order": self.flt_order,
                        "numtaps": self.flt_numtaps,
                        "zero_phase": self.flt_zero_phase,
                        "include_recommendations": true,
                    }),
                );
            }
            PendingAction::RunSpectral => {
                self.send_cmd(
                    "run_spectral",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_name": self.selected_channel_name,
                        "window": self.spec_window,
                        "nfft": self.spec_nfft,
                        "nperseg": self.spec_nperseg,
                        "overlap_frac": self.spec_overlap,
                        "include_stft": true,
                    }),
                );
            }
            PendingAction::RunFeatures => {
                self.send_cmd(
                    "run_features",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_name": self.selected_channel_name,
                        "max_recordings": self.feat_max_recs,
                    }),
                );
            }
            PendingAction::RunPca => {
                self.send_cmd(
                    "run_pca",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "n_components": self.pca_n_comp,
                        "max_recordings": self.pca_max_recs,
                    }),
                );
            }
            PendingAction::RunDatasetSpecific => {
                self.send_cmd(
                    "run_dataset_specific",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                    }),
                );
            }
            PendingAction::RunDriftCompensation => {
                self.send_cmd(
                    "run_drift_compensation",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "method": self.drift_method,
                    }),
                );
            }
            PendingAction::RunMlEval => {
                self.send_cmd(
                    "run_ml_eval",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "task": self.ml_task,
                        "model": self.ml_model,
                        "k_neighbors": self.ml_k,
                        "alpha": self.ml_alpha,
                        "target_key": self.ml_target_key,
                    }),
                );
            }
            PendingAction::RunValidationCenter => {
                self.send_cmd("run_validation_center", json!({}));
            }
            PendingAction::RunExport => {
                let prefix_opt = if self.exp_prefix.trim().is_empty() {
                    Value::Null
                } else {
                    Value::String(self.exp_prefix.trim().to_string())
                };
                self.send_cmd(
                    "export_results",
                    json!({
                        "dataset_id": self.active_dataset_id,
                        "recording_id": self.active_recording_id(),
                        "recording_index": self.selected_recording_idx,
                        "channel_name": self.selected_channel_name,
                        "filter_name": self.flt_name,
                        "filter_params": { "size": self.flt_size, "polyorder": self.flt_polyorder, "zero_phase": self.flt_zero_phase },
                        "include_png": self.exp_png,
                        "include_svg": self.exp_svg,
                        "include_signals_csv": self.exp_sig_csv,
                        "include_features_csv": self.exp_feat_csv,
                        "include_summary_json": self.exp_json,
                        "prefix": prefix_opt,
                    }),
                );
            }
        }
    }

    fn poll_worker_events(&mut self, pending: &mut Vec<PendingAction>) {
        let mut events = Vec::new();
        while let Some(ev) = self.worker.try_recv() {
            events.push(ev);
        }

        for ev in events {
            match ev {
                WorkerEvent::Connected { python_exe } => {
                    self.worker_connected = true;
                    self.python_exe = python_exe;
                    self.worker_state = "Backend connected".to_string();
                    if !self.bootstrap_sent {
                        self.bootstrap_sent = true;
                        self.send_cmd("ping", json!({}));
                        self.send_cmd("get_capabilities", json!({}));
                        self.send_cmd("get_inventory", json!({}));
                        self.send_cmd(
                            "select_dataset",
                            json!({
                                "dataset_id": self.active_dataset_id,
                                "dataset_generation": self.dataset_generation,
                            }),
                        );
                    }
                }
                WorkerEvent::Disconnected(msg) => {
                    self.worker_connected = false;
                    self.worker_state = "Disconnected".to_string();
                    self.last_error = Some(msg);
                    self.in_flight.clear();
                }
                WorkerEvent::Response(resp) => {
                    let cmd = resp
                        .request_id
                        .and_then(|id| self.in_flight.remove(&id))
                        .unwrap_or_default();
                    self.handle_worker_response(&cmd, resp, pending);
                    if self.in_flight.is_empty() && self.worker_connected {
                        self.worker_state = "Idle".to_string();
                    }
                }
            }
        }
    }

    fn handle_worker_response(
        &mut self,
        cmd: &str,
        resp: WorkerResponse,
        pending: &mut Vec<PendingAction>,
    ) {
        let dataset_scoped = !matches!(cmd, "ping" | "get_capabilities" | "get_inventory" | "run_validation_center");
        if dataset_scoped && !is_response_fresh(&resp, self.dataset_generation) {
            return;
        }

        if !resp.ok {
            let code = resp.error_code.as_deref().unwrap_or("ERROR");
            let err = resp.error.as_deref().unwrap_or("Unknown worker error");
            self.last_error = Some(format!("[{}] {}", code, err));
            return;
        }

        match cmd {
            "get_capabilities" => {
                if let Some(arr) = resp.payload.get("capabilities").cloned() {
                    if let Ok(caps) = serde_json::from_value::<Vec<DatasetCapability>>(arr) {
                        self.capabilities = caps;
                    }
                }
            }
            "get_inventory" => {
                if let Some(inv) = resp.payload.get("inventory").cloned() {
                    self.inventory_data = Some(inv);
                }
            }
            "select_dataset" => {
                if let Some(recs_val) = resp.payload.get("recordings").cloned() {
                    if let Ok(recs) = serde_json::from_value::<Vec<RecordingSummary>>(recs_val) {
                        self.recordings = recs;
                        if let Some(first) = self.recordings.first() {
                            if let Some(ch0) = first.gas_channels.first() {
                                self.selected_channel_name = ch0.clone();
                            }
                            self.secondary_channel_name = first
                                .gas_channels
                                .get(1)
                                .cloned()
                                .unwrap_or_else(|| self.selected_channel_name.clone());
                        }
                        pending.push(PendingAction::FetchRecordingDetail);
                        pending.push(PendingAction::RunFilterLab);
                    }
                }
            }
            "get_recording_detail" => self.recording_detail = Some(resp.payload),
            "run_cleaning" => self.cleaning_result = Some(resp.payload),
            "run_signal_operation" => self.op_result = Some(resp.payload),
            "run_convolution" => self.conv_result = Some(resp.payload),
            "run_filter_lab" => self.flt_result = Some(resp.payload),
            "run_spectral" => self.spec_result = Some(resp.payload),
            "run_features" => self.feat_result = Some(resp.payload),
            "run_pca" => self.pca_result = Some(resp.payload),
            "run_dataset_specific" => self.ds_spec_result = Some(resp.payload),
            "run_drift_compensation" => self.drift_result = Some(resp.payload),
            "run_ml_eval" => self.ml_result = Some(resp.payload),
            "run_validation_center" => self.val_result = Some(resp.payload),
            "export_results" => self.exp_result = Some(resp.payload),
            _ => {}
        }
    }

    fn render_top_header(&mut self, ctx: &egui::Context, pending: &mut Vec<PendingAction>) {
        egui::TopBottomPanel::top("top_gradient_header")
            .exact_height(58.0)
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(10, 8)))
            .show(ctx, |ui| {
                let panel_rect = ui.max_rect().expand2(Vec2::new(10.0, 8.0));
                paint_header_gradient(ui.painter(), panel_rect);

                let cur_cap = self.active_capability();
                let worker_connected = self.worker_connected;
                let mut insp_open = self.inspector_open;
                let mut toggle_sidebar = false;
                let mut toggle_inspector = false;
                let mut chosen_ds = self.active_dataset_id.clone();
                let mut chosen_rec = self.selected_recording_idx;
                let mut chosen_ch = self.selected_channel_name.clone();
                let rec_label = self
                    .recordings
                    .get(self.selected_recording_idx)
                    .map(|r| r.recording_id.clone())
                    .unwrap_or_else(|| "Loading...".to_string());
                let cur_rec_channels = self.recordings.get(self.selected_recording_idx).cloned();
                let caps = &self.capabilities;

                egui::Sides::new().show(
                    ui,
                    |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .button(RichText::new(if self.sidebar_open { "<<" } else { ">>" }).color(TEXT_NAVY).strong())
                                .on_hover_text("Toggle Left Sidebar")
                                .clicked()
                            {
                                toggle_sidebar = true;
                            }

                            paint_header_logo(ui, 32.0);
                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("E-NOSE SIGNAL LAB").size(15.0).strong().color(TEXT_ON_HEADER));
                                    egui::Frame::new()
                                        .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 45))
                                        .corner_radius(egui::CornerRadius::same(6))
                                        .inner_margin(egui::Margin::symmetric(6, 1))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new("V2.0").size(10.5).strong().color(TEXT_ON_HEADER));
                                        });
                                });
                                ui.label(RichText::new("ITS Instrumentation • DSP Workstation").size(10.0).color(Color32::from_rgb(248, 232, 255)));
                            });

                            ui.add_space(8.0);

                            egui::ComboBox::from_id_salt("hdr_ds_combo")
                                .width(185.0)
                                .selected_text(RichText::new(&cur_cap.display_name).color(TEXT_NAVY).strong())
                                .show_ui(ui, |ui| {
                                    for cap in caps {
                                        ui.selectable_value(&mut chosen_ds, cap.dataset_id.clone(), &cap.display_name);
                                    }
                                });

                            egui::ComboBox::from_id_salt("hdr_rec_combo")
                                .width(175.0)
                                .selected_text(RichText::new(&rec_label).color(TEXT_NAVY))
                                .show_ui(ui, |ui| {
                                    for (idx, r) in self.recordings.iter().enumerate().take(120) {
                                        ui.selectable_value(&mut chosen_rec, idx, &r.recording_id);
                                    }
                                });

                            if let Some(rec) = cur_rec_channels.as_ref() {
                                egui::ComboBox::from_id_salt("hdr_ch_combo")
                                    .width(95.0)
                                    .selected_text(RichText::new(&chosen_ch).color(TEXT_NAVY))
                                    .show_ui(ui, |ui| {
                                        for ch in &rec.gas_channels {
                                            ui.selectable_value(&mut chosen_ch, ch.clone(), ch);
                                        }
                                        for ch in &rec.env_channels {
                                            ui.selectable_value(&mut chosen_ch, ch.clone(), format!("{} (env)", ch));
                                        }
                                    });
                            }
                        });
                    },
                    |ui| {
                        ui.horizontal(|ui| {
                            let (pill_bg, dot_col, status_txt) = if worker_connected {
                                (Color32::from_rgb(0xF8, 0xEF, 0xFB), STATUS_OK_PILL, "Backend connected")
                            } else {
                                (PASTEL_ROSE, STATUS_ERR, "Connecting...")
                            };
                            egui::Frame::new()
                                .fill(pill_bg)
                                .corner_radius(egui::CornerRadius::same(10))
                                .inner_margin(egui::Margin::symmetric(8, 4))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                                        ui.painter().circle_filled(dot_rect.center(), 4.0, dot_col);
                                        ui.label(RichText::new(status_txt).size(11.0).strong().color(TEXT_NAVY));
                                    });
                                });

                            if ui
                                .button(RichText::new(if insp_open { "Inspector >>" } else { "<< Inspector" }).color(TEXT_NAVY).strong())
                                .clicked()
                            {
                                toggle_inspector = true;
                                insp_open = !insp_open;
                            }
                        });
                    },
                );

                if toggle_sidebar {
                    self.sidebar_open = !self.sidebar_open;
                }
                if toggle_inspector {
                    self.inspector_open = !self.inspector_open;
                }
                if chosen_ds != self.active_dataset_id {
                    pending.push(PendingAction::SelectDataset(chosen_ds));
                }
                if chosen_rec != self.selected_recording_idx {
                    self.selected_recording_idx = chosen_rec;
                    pending.push(PendingAction::FetchRecordingDetail);
                    pending.push(PendingAction::RunFilterLab);
                }
                if chosen_ch != self.selected_channel_name {
                    self.selected_channel_name = chosen_ch;
                    pending.push(PendingAction::RunFilterLab);
                }
            });
    }

    fn render_left_sidebar(&mut self, ctx: &egui::Context, pending: &mut Vec<PendingAction>) {
        if !self.sidebar_open {
            return;
        }
        egui::SidePanel::left("left_sidebar")
            .resizable(false)
            .exact_width(218.0)
            .frame(
                egui::Frame::new()
                    .fill(SIDEBAR_BG)
                    .stroke(Stroke::new(1.0_f32, CARD_BORDER))
                    .inner_margin(egui::Margin::symmetric(10, 10)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new("MODUL LABORATORIUM").size(10.5).strong().color(TEXT_MUTED));
                ui.add_space(4.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for module in ModuleId::ALL {
                        let active = self.active_module == module;
                        let fill = if active { Color32::WHITE } else { Color32::TRANSPARENT };
                        let stroke = if active {
                            Stroke::new(1.4_f32, crate::theme::ACCENT_MAGENTA)
                        } else {
                            Stroke::NONE
                        };
                        let resp = egui::Frame::new()
                            .fill(fill)
                            .corner_radius(PILL_RADIUS)
                            .stroke(stroke)
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), egui::Sense::hover());
                                    let icon_col = if active { crate::theme::ACCENT_MAGENTA } else { TEXT_MUTED };
                                    paint_module_icon(ui.painter(), icon_rect, module, icon_col);
                                    ui.label(
                                        RichText::new(format!("{}  {}", module.number(), module.title()))
                                            .size(12.5)
                                            .strong()
                                            .color(if active { crate::theme::ACCENT_MAGENTA } else { TEXT_MUTED }),
                                    );
                                });
                            });
                        if resp.response.interact(egui::Sense::click()).clicked() {
                            self.active_module = module;
                            // Auto-fetch when entering certain views for the first time
                            match module {
                                ModuleId::Explorer | ModuleId::Quality if self.recording_detail.is_none() => {
                                    pending.push(PendingAction::FetchRecordingDetail);
                                }
                                ModuleId::Validation if self.val_result.is_none() => {
                                    pending.push(PendingAction::RunValidationCenter);
                                }
                                ModuleId::DatasetSpecific if self.ds_spec_result.is_none() => {
                                    pending.push(PendingAction::RunDatasetSpecific);
                                }
                                _ => {}
                            }
                        }
                        ui.add_space(2.0);
                    }
                });
            });
    }

    fn render_right_inspector(&mut self, ctx: &egui::Context, pending: &mut Vec<PendingAction>) {
        if !self.inspector_open {
            return;
        }
        let cap = self.active_capability();
        egui::SidePanel::right("right_inspector")
            .resizable(true)
            .default_width(275.0)
            .min_width(240.0)
            .frame(
                egui::Frame::new()
                    .fill(INSPECTOR_BG)
                    .stroke(Stroke::new(1.0_f32, CARD_BORDER))
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(RichText::new("INSPECTOR PARAMETER").size(11.0).strong().color(TEXT_MUTED));
                    ui.add_space(4.0);

                    card_frame().show(ui, |ui| {
                        self.render_inspector_controls(ui, &cap, pending);
                    });

                    ui.add_space(10.0);
                    ui.label(RichText::new("SIGNAL METRICS (PYTHON)").size(11.0).strong().color(TEXT_MUTED));
                    ui.add_space(4.0);
                    card_frame().show(ui, |ui| {
                        self.render_inspector_metrics(ui);
                    });
                });
            });
    }

    fn render_inspector_controls(
        &mut self,
        ui: &mut Ui,
        cap: &DatasetCapability,
        pending: &mut Vec<PendingAction>,
    ) {
        // Stage 2 Cleaning shared controls
        ui.label(RichText::new("Stage 2: Cleaning & Baseline").strong().color(TEXT_NAVY));
        egui::ComboBox::from_id_salt("insp_base")
            .selected_text(&self.cleaning_baseline_mode)
            .show_ui(ui, |ui| {
                for m in ["none", "difference", "relative", "zscore"] {
                    ui.selectable_value(&mut self.cleaning_baseline_mode, m.to_string(), m);
                }
            });
        ui.checkbox(&mut self.cleaning_remove_spikes, "Hampel Spike Removal");
        ui.checkbox(&mut self.cleaning_detrend, "Linear Detrend");
        ui.separator();

        match self.active_module {
            ModuleId::Operations => {
                ui.label(RichText::new("Operasi Sinyal").strong().color(TEXT_NAVY));
                egui::ComboBox::from_id_salt("insp_op_kind")
                    .selected_text(&self.op_kind)
                    .show_ui(ui, |ui| {
                        for op in ["add", "sub", "mul", "weighted", "diff", "derivative_central", "cross_correlate", "first_order_inverse"] {
                            ui.selectable_value(&mut self.op_kind, op.to_string(), op);
                        }
                    });
                if let Some(rec) = self.recordings.get(self.selected_recording_idx) {
                    egui::ComboBox::from_id_salt("insp_op_ch2")
                        .selected_text(&self.secondary_channel_name)
                        .show_ui(ui, |ui| {
                            for ch in &rec.gas_channels {
                                ui.selectable_value(&mut self.secondary_channel_name, ch.clone(), ch);
                            }
                        });
                }
                if self.op_kind == "weighted" {
                    ui.add(egui::Slider::new(&mut self.op_w1, -2.0..=2.0).text("w1"));
                    ui.add(egui::Slider::new(&mut self.op_w2, -2.0..=2.0).text("w2"));
                } else if self.op_kind == "first_order_inverse" {
                    ui.add(egui::Slider::new(&mut self.op_tau, 0.5..=120.0).text("tau"));
                }
                if ui.button("Jalankan Operasi").clicked() {
                    pending.push(PendingAction::RunSignalOperation);
                }
            }
            ModuleId::Convolution => {
                ui.label(RichText::new("Kernel Konvolusi").strong().color(TEXT_NAVY));
                egui::ComboBox::from_id_salt("insp_conv_k")
                    .selected_text(&self.conv_kernel)
                    .show_ui(ui, |ui| {
                        for k in ["moving_average", "gaussian", "savgol_smooth", "savgol_deriv", "central_diff", "first_order_exp"] {
                            ui.selectable_value(&mut self.conv_kernel, k.to_string(), k);
                        }
                    });
                ui.add(egui::Slider::new(&mut self.conv_size, 3..=51).text("Size M"));
                ui.add(egui::Slider::new(&mut self.conv_sigma, 0.5..=12.0).text("Sigma"));
                egui::ComboBox::from_id_salt("insp_conv_mode")
                    .selected_text(&self.conv_mode)
                    .show_ui(ui, |ui| {
                        for m in ["same", "full", "valid"] {
                            ui.selectable_value(&mut self.conv_mode, m.to_string(), m);
                        }
                    });
                egui::ComboBox::from_id_salt("insp_conv_bnd")
                    .selected_text(&self.conv_boundary)
                    .show_ui(ui, |ui| {
                        for b in ["odd_sym", "reflect", "edge", "zero"] {
                            ui.selectable_value(&mut self.conv_boundary, b.to_string(), b);
                        }
                    });
                if ui.button("Jalankan Konvolusi").clicked() {
                    pending.push(PendingAction::RunConvolution);
                }
            }
            ModuleId::FilterLab => {
                ui.label(RichText::new("Stage 3: Digital Filter").strong().color(TEXT_NAVY));
                egui::ComboBox::from_id_salt("insp_flt_name")
                    .selected_text(&self.flt_name)
                    .show_ui(ui, |ui| {
                        let mut choices = vec![
                            "savgol", "gaussian", "moving_average", "detrend",
                            "median", "hampel", "trimmed_mean",
                        ];
                        if cap.supports_time_hz_filters {
                            choices.extend([
                                "fir_lowpass", "fir_highpass", "fir_bandpass",
                                "butterworth_lowpass", "butterworth_highpass", "butterworth_bandpass",
                            ]);
                        }
                        for c in choices {
                            ui.selectable_value(&mut self.flt_name, c.to_string(), c);
                        }
                    });
                if matches!(self.flt_name.as_str(), "savgol" | "gaussian" | "moving_average" | "median" | "hampel" | "trimmed_mean") {
                    ui.add(egui::Slider::new(&mut self.flt_size, 3..=45).text("Window"));
                }
                if self.flt_name == "gaussian" {
                    ui.add(egui::Slider::new(&mut self.flt_sigma, 0.5..=12.0).text("Sigma"));
                }
                if self.flt_name == "savgol" {
                    ui.add(egui::Slider::new(&mut self.flt_polyorder, 1..=5).text("Polyorder"));
                }
                if self.flt_name == "hampel" {
                    ui.add(egui::Slider::new(&mut self.flt_n_sigma, 1.5..=6.0).text("n_sigma"));
                }
                if self.flt_name.starts_with("fir_") || self.flt_name.starts_with("butterworth_") {
                    let nyq = cap.nominal_fs.map(|fs| fs * 0.49).unwrap_or(0.49);
                    ui.add(egui::Slider::new(&mut self.flt_cutoff, (nyq * 0.01)..=nyq).text("fc (Hz)"));
                    if self.flt_name.ends_with("bandpass") {
                        ui.add(egui::Slider::new(&mut self.flt_cutoff_hi, (nyq * 0.02)..=nyq).text("fc_hi (Hz)"));
                    }
                    if self.flt_name.starts_with("butterworth_") {
                        ui.add(egui::Slider::new(&mut self.flt_order, 1..=6).text("Order"));
                    } else {
                        ui.add(egui::Slider::new(&mut self.flt_numtaps, 9..=101).text("Taps"));
                    }
                    ui.checkbox(&mut self.flt_zero_phase, "Zero-Phase (sosfiltfilt)");
                }
                if ui.button("Terapkan Filter").clicked() {
                    pending.push(PendingAction::RunFilterLab);
                }
            }
            ModuleId::Frequency => {
                ui.label(RichText::new("Parameter Spektral").strong().color(TEXT_NAVY));
                egui::ComboBox::from_id_salt("insp_spec_w")
                    .selected_text(&self.spec_window)
                    .show_ui(ui, |ui| {
                        for w in ["hann", "hamming", "blackman", "rectangular"] {
                            ui.selectable_value(&mut self.spec_window, w.to_string(), w);
                        }
                    });
                ui.add(egui::Slider::new(&mut self.spec_nfft, 64..=8192).text("NFFT"));
                ui.add(egui::Slider::new(&mut self.spec_nperseg, 16..=512).text("Welch seg"));
                ui.add(egui::Slider::new(&mut self.spec_overlap, 0.0..=0.875).text("Overlap"));
                if ui.add_enabled(cap.supports_fft, egui::Button::new("Hitung Spektrum")).clicked() {
                    pending.push(PendingAction::RunSpectral);
                }
            }
            ModuleId::Drift => {
                ui.label(RichText::new("Metode Kompensasi Drift").strong().color(TEXT_NAVY));
                egui::ComboBox::from_id_salt("insp_drift_m")
                    .selected_text(&self.drift_method)
                    .show_ui(ui, |ui| {
                        for m in ["affine", "additive", "ratio"] {
                            ui.selectable_value(&mut self.drift_method, m.to_string(), m);
                        }
                    });
                if ui.add_enabled(cap.supports_drift_compensation, egui::Button::new("Jalankan Kompensasi")).clicked() {
                    pending.push(PendingAction::RunDriftCompensation);
                }
            }
            ModuleId::Modeling => {
                ui.label(RichText::new("Pemodelan GroupKFold").strong().color(TEXT_NAVY));
                egui::ComboBox::from_id_salt("insp_ml_task")
                    .selected_text(&self.ml_task)
                    .show_ui(ui, |ui| {
                        if cap.supports_classification {
                            ui.selectable_value(&mut self.ml_task, "classification".to_string(), "classification");
                        }
                        if cap.supports_regression {
                            ui.selectable_value(&mut self.ml_task, "regression".to_string(), "regression");
                        }
                    });
                if self.ml_task == "classification" {
                    egui::ComboBox::from_id_salt("insp_ml_mod")
                        .selected_text(&self.ml_model)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.ml_model, "lda".to_string(), "lda");
                            ui.selectable_value(&mut self.ml_model, "knn".to_string(), "knn");
                        });
                    if self.ml_model == "knn" {
                        ui.add(egui::Slider::new(&mut self.ml_k, 1..=15).text("k-neighbors"));
                    }
                } else {
                    ui.add(egui::Slider::new(&mut self.ml_alpha, 0.01..=100.0).logarithmic(true).text("Ridge alpha"));
                    if self.active_dataset_id == "nh3_h2" {
                        egui::ComboBox::from_id_salt("insp_ml_tgt")
                            .selected_text(&self.ml_target_key)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.ml_target_key, "Gas A".to_string(), "Gas A (NH3)");
                                ui.selectable_value(&mut self.ml_target_key, "Gas B".to_string(), "Gas B (H2)");
                            });
                    }
                }
                if ui
                    .add_enabled(
                        cap.supports_classification || cap.supports_regression,
                        egui::Button::new("Jalankan GroupKFold"),
                    )
                    .clicked()
                {
                    pending.push(PendingAction::RunMlEval);
                }
            }
            _ => {
                ui.label(RichText::new("Aksi Cepat Pipeline").strong().color(TEXT_NAVY));
                if ui.button("Jalankan Stage 2 Cleaning").clicked() {
                    pending.push(PendingAction::RunCleaning);
                }
                if ui.button("Jalankan Filter Lab").clicked() {
                    pending.push(PendingAction::RunFilterLab);
                }
            }
        }
    }

    fn render_inspector_metrics(&self, ui: &mut Ui) {
        if let Some(diag) = self.flt_result.as_ref().and_then(|r| r.get("diagnostics")) {
            let fmt = |k: &str| {
                diag.get(k)
                    .and_then(|v| v.as_f64())
                    .map(|x| format!("{:.4}", x))
                    .unwrap_or_else(|| "-".into())
            };
            kv_row(ui, "Filter", diag.get("filter_name").and_then(|v| v.as_str()).unwrap_or("-"));
            kv_row(ui, "RMS Raw", &fmt("rms_raw"));
            kv_row(ui, "RMS Filtered", &fmt("rms_filtered"));
            kv_row(ui, "Baseline Std", &fmt("baseline_std"));
            kv_row(ui, "Roughness Ratio", &fmt("roughness_ratio"));
            kv_row(ui, "Residual RMSE", &fmt("residual_rmse"));
            kv_row(
                ui,
                "Peak Shift",
                &format!("{} smp", diag.get("peak_shift_samples").and_then(|v| v.as_i64()).unwrap_or(0)),
            );
            kv_row(ui, "Peak Amp Δ%", &format!("{}%", fmt("peak_amplitude_change_pct")));
            kv_row(ui, "AUC Δ%", &format!("{}%", fmt("auc_change_pct")));
            kv_row(ui, "Exec Time", &format!("{} ms", fmt("execution_time_ms")));
        } else {
            ui.label(RichText::new("Jalankan Filter Lab untuk menampilkan metrik kuantitatif real-time.").size(11.5).color(TEXT_MUTED));
        }

        if let Some(rep) = self
            .flt_result
            .as_ref()
            .and_then(|r| r.get("cleaning_report"))
            .or_else(|| self.cleaning_result.as_ref().and_then(|r| r.get("report")))
        {
            ui.separator();
            ui.label(RichText::new("Audit Cleaning").size(11.0).strong().color(TEXT_NAVY));
            kv_row(
                ui,
                "Invalid / Spikes",
                &format!(
                    "{} / {}",
                    rep.get("n_invalid").and_then(|v| v.as_u64()).unwrap_or(0),
                    rep.get("n_spikes").and_then(|v| v.as_u64()).unwrap_or(0)
                ),
            );
            kv_row(
                ui,
                "Titik Dikoreksi",
                &format!("{}", rep.get("n_corrected").and_then(|v| v.as_u64()).unwrap_or(0)),
            );
        }
    }

    fn render_bottom_status_bar(&self, ctx: &egui::Context) {
        let cap = self.active_capability();
        egui::TopBottomPanel::bottom("bottom_status_bar")
            .exact_height(28.0)
            .frame(
                egui::Frame::new()
                    .fill(SIDEBAR_BG)
                    .stroke(Stroke::new(1.0_f32, CARD_BORDER))
                    .inner_margin(egui::Margin::symmetric(12, 4)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Engine: Python DSP + Rust egui").size(11.5).strong().color(TEXT_NAVY));
                    ui.label("|");
                    ui.label(RichText::new(format!("Dataset: {}", cap.display_name)).size(11.5).color(TEXT_NAVY));
                    ui.label("|");
                    ui.label(RichText::new(format!("Kanal: {} ({})", self.selected_channel_name, cap.axis_unit)).size(11.5).color(TEXT_MUTED));
                    ui.label("|");
                    ui.label(
                        RichText::new(format!(
                            "Rekaman: {}",
                            self.active_recording_id().as_deref().unwrap_or("-")
                        ))
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        status_badge(
                            ui,
                            &format!("{} | gen={}", self.worker_state, self.dataset_generation),
                            self.worker_connected,
                        );
                    });
                });
            });
    }
}

impl eframe::App for ENoseLabApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut pending: Vec<PendingAction> = Vec::new();
        self.poll_worker_events(&mut pending);

        self.render_top_header(ctx, &mut pending);
        self.render_bottom_status_bar(ctx);
        self.render_left_sidebar(ctx, &mut pending);
        self.render_right_inspector(ctx, &mut pending);

        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(WORKSPACE_BG)
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                if let Some(err_msg) = self.last_error.clone() {
                    egui::Frame::new()
                        .fill(PASTEL_ROSE)
                        .corner_radius(PILL_RADIUS)
                        .stroke(Stroke::new(1.0_f32, PASTEL_ROSE_BORDER))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&err_msg).strong().color(STATUS_ERR));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("Tutup").clicked() {
                                        self.last_error = None;
                                    }
                                });
                            });
                        });
                    ui.add_space(8.0);
                }

                egui::ScrollArea::vertical().show(ui, |ui| match self.active_module {
                    ModuleId::Overview => views::overview::render_overview(ui, self, &mut pending),
                    ModuleId::Explorer => views::overview::render_explorer(ui, self, &mut pending),
                    ModuleId::Quality => views::overview::render_quality(ui, self, &mut pending),
                    ModuleId::Operations => views::signal_lab::render_operations(ui, self, &mut pending),
                    ModuleId::Convolution => views::signal_lab::render_convolution(ui, self, &mut pending),
                    ModuleId::FilterLab => views::signal_lab::render_filter_lab(ui, self, &mut pending),
                    ModuleId::Frequency => views::analysis::render_frequency(ui, self, &mut pending),
                    ModuleId::Features => views::analysis::render_features(ui, self, &mut pending),
                    ModuleId::Pca => views::analysis::render_pca(ui, self, &mut pending),
                    ModuleId::DatasetSpecific => views::advanced::render_dataset_specific(ui, self, &mut pending),
                    ModuleId::Drift => views::advanced::render_drift(ui, self, &mut pending),
                    ModuleId::Modeling => views::advanced::render_modeling(ui, self, &mut pending),
                    ModuleId::Validation => views::system::render_validation(ui, self, &mut pending),
                    ModuleId::Export => views::system::render_export(ui, self, &mut pending),
                });
            });

        for act in pending {
            self.dispatch_action(act);
        }

        self.step_verify_tour(ctx);
    }
}

impl ENoseLabApp {
    fn step_verify_tour(&mut self, ctx: &egui::Context) {
        let Some(out_dir) = self.tour_dir.clone() else {
            return;
        };

        // Check for captured screenshot event from previous frame
        if let Some(fname) = self.tour_screenshot_pending.take() {
            let captured = ctx.input(|i| {
                i.raw.events.iter().find_map(|ev| {
                    if let egui::Event::Screenshot { image, .. } = ev {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(img) = captured {
                let _ = std::fs::create_dir_all(&out_dir);
                let path = out_dir.join(&fname);
                let _ = image::save_buffer(
                    &path,
                    img.as_raw(),
                    img.width() as u32,
                    img.height() as u32,
                    image::ColorType::Rgba8,
                );
                self.tour_step += 1;
                self.tour_wait_frames = 0;
            } else {
                // Keep waiting for screenshot event
                self.tour_screenshot_pending = Some(fname);
                ctx.request_repaint();
                return;
            }
        }

        // Wait until worker is connected and idle before advancing tour step
        if !self.worker_connected || !self.in_flight.is_empty() || self.recordings.is_empty() {
            ctx.request_repaint();
            return;
        }

        if self.tour_wait_frames == 0 {
            match self.tour_step {
                0 => {
                    self.active_module = ModuleId::Overview;
                }
                1 => {
                    self.active_module = ModuleId::Explorer;
                }
                2 => {
                    self.active_module = ModuleId::FilterLab;
                    self.flt_name = "butterworth_lowpass".to_string();
                    self.dispatch_action(PendingAction::RunFilterLab);
                }
                3 => {
                    self.active_module = ModuleId::Frequency;
                    self.dispatch_action(PendingAction::SelectDataset("polymer".into()));
                }
                4 => {
                    self.dispatch_action(PendingAction::RunSpectral);
                }
                5 => {
                    self.active_module = ModuleId::DatasetSpecific;
                    self.dispatch_action(PendingAction::SelectDataset("staircase".into()));
                }
                6 => {
                    self.dispatch_action(PendingAction::RunDatasetSpecific);
                }
                7 => {
                    self.active_module = ModuleId::Drift;
                    self.dispatch_action(PendingAction::SelectDataset("calibration".into()));
                }
                8 => {
                    self.dispatch_action(PendingAction::RunDriftCompensation);
                }
                9 => {
                    self.active_module = ModuleId::Quality;
                    self.dispatch_action(PendingAction::RunCleaning);
                }
                10 => {
                    self.active_module = ModuleId::Modeling;
                    self.dispatch_action(PendingAction::SelectDataset("nh3_h2".into()));
                }
                11 => {
                    self.dispatch_action(PendingAction::RunMlEval);
                }
                12 => {
                    self.active_module = ModuleId::Pca;
                    self.dispatch_action(PendingAction::SelectDataset("pork".into()));
                }
                13 => {
                    self.dispatch_action(PendingAction::RunPca);
                }
                14 => {
                    self.active_module = ModuleId::Modeling;
                    self.dispatch_action(PendingAction::SelectDataset("explosives".into()));
                }
                15 => {
                    self.active_module = ModuleId::Frequency;
                    self.dispatch_action(PendingAction::SelectDataset("fruit".into()));
                }
                16 => {
                    self.active_module = ModuleId::Validation;
                    self.dispatch_action(PendingAction::RunValidationCenter);
                }
                17 => {
                    self.active_module = ModuleId::Export;
                    self.exp_prefix = "tour_verified_export".to_string();
                    self.dispatch_action(PendingAction::RunExport);
                }
                _ => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    return;
                }
            }
            self.tour_wait_frames = 1;
            ctx.request_repaint();
            return;
        }

        self.tour_wait_frames += 1;
        if self.tour_wait_frames < 5 {
            ctx.request_repaint();
            return;
        }

        let snap_name = match self.tour_step {
            0 => Some("01_overview.png"),
            1 => Some("02_explorer_beef.png"),
            2 => Some("06_filter_lab_beef.png"),
            4 => Some("07_frequency_polymer.png"),
            6 => Some("10_specific_staircase.png"),
            8 => Some("11_drift_calibration.png"),
            9 => Some("03_quality_calibration.png"),
            11 => Some("12_modeling_nh3_h2.png"),
            13 => Some("09_pca_pork.png"),
            14 => Some("12_modeling_explosives_blocked.png"),
            15 => Some("07_frequency_fruit_blocked.png"),
            16 => Some("13_validation_center.png"),
            17 => Some("14_export_results.png"),
            _ => None,
        };

        if let Some(fname) = snap_name {
            self.tour_screenshot_pending = Some(fname.to_string());
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        } else {
            self.tour_step += 1;
            self.tour_wait_frames = 0;
        }
        ctx.request_repaint();
    }
}

fn default_placeholder_capabilities() -> Vec<DatasetCapability> {
    let items = [
        ("beef", 1, "01 Beef Cuts Spoilage", "time", "Time (s)", "s", "Hz"),
        ("pork", 2, "02 Pork Adulteration", "time", "Time (s)", "s", "Hz"),
        ("nh3_h2", 3, "03 NH3-H2 Mixture", "sample_index", "Sample Index", "sample", "cycles/sample"),
        ("explosives", 4, "04 Mixed Explosives (Restricted DSP)", "time", "Time (s)", "s", "Hz"),
        ("polymer", 5, "05 Polymer Vapor IDA Arrays", "time", "Time (s)", "s", "Hz"),
        ("staircase", 6, "06 Staircase Thermal Mod.", "heater_voltage", "Heater Voltage (V)", "V", "cycles/V"),
        ("calibration", 7, "07 Calibration Chemicals", "time", "Time (s)", "s", "Hz"),
        ("fruit", 8, "08 Fruits & Vegetables", "timestamp_async", "Elapsed Time (s, async)", "s", "blocked"),
    ];
    items
        .into_iter()
        .map(|(id, idx, name, ax, ax_lbl, unit, f_unit)| DatasetCapability {
            dataset_id: id.to_string(),
            order_index: idx,
            display_name: name.to_string(),
            short_description: "Connecting to Python backend...".to_string(),
            axis_type: ax.to_string(),
            axis_label: ax_lbl.to_string(),
            axis_unit: unit.to_string(),
            frequency_unit: f_unit.to_string(),
            supports_time_hz_filters: matches!(id, "beef" | "pork" | "explosives" | "polymer" | "calibration"),
            supports_fft: id != "fruit",
            supports_stft: !matches!(id, "staircase" | "fruit"),
            supports_classification: !matches!(id, "explosives" | "polymer"),
            supports_regression: matches!(id, "beef" | "nh3_h2"),
            supports_drift_compensation: id == "calibration",
            restricted_mode: id == "explosives",
            ..Default::default()
        })
        .collect()
}
