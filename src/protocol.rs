//! JSON protocol types for persistent stdin/stdout communication with Python DSP worker.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct WorkerRequest {
    pub request_id: u64,
    pub dataset_generation: u64,
    pub command: String,
    pub params: Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerResponse {
    pub ok: bool,
    pub request_id: Option<u64>,
    pub dataset_generation: Option<u64>,
    #[serde(default)]
    pub stale: bool,
    pub error_code: Option<String>,
    pub error: Option<String>,
    #[serde(flatten)]
    pub payload: Value,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct DatasetCapability {
    pub dataset_id: String,
    pub order_index: u32,
    pub display_name: String,
    pub short_description: String,
    pub axis_type: String,
    pub axis_label: String,
    pub axis_unit: String,
    pub frequency_unit: String,
    pub nominal_dt: Option<f64>,
    pub nominal_fs: Option<f64>,
    pub is_regular_sampling: bool,
    pub has_valid_nyquist: bool,
    pub supports_time_hz_filters: bool,
    pub supports_fft: bool,
    pub supports_stft: bool,
    pub supports_derivative_dt: bool,
    pub supports_derivative_dv: bool,
    pub supports_classification: bool,
    pub supports_regression: bool,
    pub supports_target_detection: bool,
    pub supports_drift_compensation: bool,
    pub restricted_mode: bool,
    pub restriction_reason: Option<String>,
    pub label_conflict_note: Option<String>,
    pub feature_alignment_mode: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct RecordingSummary {
    pub recording_id: String,
    pub label: Option<String>,
    pub label_code: Option<String>,
    pub n_samples: usize,
    pub n_invalid: usize,
    pub n_spikes: usize,
    pub has_warnings: bool,
    pub has_excluded: bool,
    pub gas_channels: Vec<String>,
    pub env_channels: Vec<String>,
}

/// Guard helper verifying if an incoming response belongs to the currently active dataset generation.
pub fn is_response_fresh(resp: &WorkerResponse, active_generation: u64) -> bool {
    if resp.stale {
        return false;
    }
    match resp.dataset_generation {
        Some(gen_val) => gen_val >= active_generation,
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_guard_rejects_stale_responses() {
        let stale_resp = WorkerResponse {
            ok: true,
            request_id: Some(10),
            dataset_generation: Some(2),
            stale: false,
            error_code: None,
            error: None,
            payload: Value::Null,
        };
        assert!(!is_response_fresh(&stale_resp, 3));
        assert!(is_response_fresh(&stale_resp, 2));

        let flagged_stale = WorkerResponse {
            ok: false,
            request_id: Some(11),
            dataset_generation: Some(3),
            stale: true,
            error_code: Some("STALE_GENERATION".into()),
            error: Some("stale".into()),
            payload: Value::Null,
        };
        assert!(!is_response_fresh(&flagged_stale, 3));
    }
}
