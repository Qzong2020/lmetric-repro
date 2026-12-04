//! Versioned local-port parameters. Defaults preserve the archived baselines.
//! These are parameterization hooks, not an Ascend hardware calibration.
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::OnceLock};

/// Local, explicitly versioned interpretation of paper §5.2. Window length,
/// class depth, hit gate and recovery are engineering choices, not author defaults.
#[cfg(feature = "lmetric-hotspot-q")]
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LmetricHotspotConfig {
    pub schema_version: u32,
    pub profile_id: String,
    pub window_seconds: u64,
    pub prefix_tokens: usize,
    pub min_hit_ratio: f64,
    pub max_window_requests: usize,
}

#[cfg(feature = "lmetric-hotspot-q")]
impl Default for LmetricHotspotConfig {
    fn default() -> Self {
        Self { schema_version: 1, profile_id: "paper-two-phase-local-v1".into(),
            window_seconds: 60, prefix_tokens: 1024, min_hit_ratio: 0.5,
            max_window_requests: 100_000 }
    }
}

#[cfg(feature = "lmetric-hotspot-q")]
impl LmetricHotspotConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.profile_id.trim().is_empty() {
            return Err("invalid hotspot schema_version or profile_id".into());
        }
        if !(1..=86400).contains(&self.window_seconds)
            || !(1..=131072).contains(&self.prefix_tokens)
            || !(1..=10_000_000).contains(&self.max_window_requests)
            || !self.min_hit_ratio.is_finite() || !(0.0..=1.0).contains(&self.min_hit_ratio) {
            return Err("hotspot window/prefix/capacity/hit ratio out of bounds".into());
        }
        if self.profile_id == "paper-two-phase-local-v1" && self != &Self::default() {
            return Err("modified hotspot parameters require a different profile_id".into());
        }
        Ok(())
    }
    pub fn validate_block_size(&self, block_size: usize) -> Result<(), String> {
        self.validate()?;
        if block_size == 0 || self.prefix_tokens % block_size != 0 {
            return Err("hotspot prefix_tokens must be a positive multiple of kvcache_block_size".into());
        }
        Ok(())
    }
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config: Self = serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        config.validate()?;
        Ok(config)
    }
}

#[cfg(feature = "lmetric-hotspot-q")]
static LMETRIC_HOTSPOT: OnceLock<LmetricHotspotConfig> = OnceLock::new();
#[cfg(feature = "lmetric-hotspot-q")]
pub fn init_lmetric_hotspot(config: LmetricHotspotConfig) -> Result<(), String> {
    config.validate()?;
    LMETRIC_HOTSPOT.set(config).map_err(|_| "hotspot configuration already initialized".into())
}
#[cfg(feature = "lmetric-hotspot-q")]
pub(crate) fn lmetric_hotspot_config() -> LmetricHotspotConfig {
    LMETRIC_HOTSPOT.get().cloned().unwrap_or_default()
}

/// The available prefill formulas are legacy GPU proxies, not NPU profiles.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum LegacyPrefillModel { A800, V100, A6000 }

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PrebleCostConfig {
    pub schema_version: u32,
    pub profile_id: String,
    pub prefill_model: LegacyPrefillModel,
    /// Scales the legacy formula only; this does not change its shape.
    pub prefill_scale: f64,
    pub decode_seconds_per_token: f64,
    /// Fixed estimate available at admission, never a future actual length.
    pub expected_output_tokens: usize,
}

impl Default for PrebleCostConfig {
    fn default() -> Self {
        Self { schema_version: 1, profile_id: "legacy-a800".into(),
            prefill_model: LegacyPrefillModel::A800, prefill_scale: 1.0,
            decode_seconds_per_token: 0.15, expected_output_tokens: 45 }
    }
}

impl PrebleCostConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 { return Err("unsupported Preble schema_version".into()); }
        if self.profile_id.trim().is_empty() { return Err("profile_id must not be empty".into()); }
        positive_finite("prefill_scale", self.prefill_scale)?;
        positive_finite("decode_seconds_per_token", self.decode_seconds_per_token)?;
        if self.expected_output_tokens == 0 || self.expected_output_tokens > u32::MAX as usize {
            return Err("expected_output_tokens must be in 1..=u32::MAX".into());
        }
        if !(self.decode_seconds_per_token * self.expected_output_tokens as f64).is_finite() {
            return Err("expected decode cost overflows".into());
        }
        // Keep the compatibility identity truthful. Alternate values need a new ID.
        if self.profile_id == "legacy-a800" && self != &Self::default() {
            return Err("modified parameters require a different profile_id".into());
        }
        Ok(())
    }
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: Self = serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        value.validate()?;
        Ok(value)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DynamoCostConfig {
    pub upstream_version: String,
    pub upstream_commit: String,
    pub schema_version: u32,
    pub profile_id: String,
    pub overlap_weight: f64,
}
impl Default for DynamoCostConfig {
    fn default() -> Self {
        Self { schema_version: 2, profile_id: "dynamo-v1.1.0-aggregated-default".into(), overlap_weight: 1.0,
            upstream_version: "1.1.0".into(), upstream_commit: "0dd5374474c497f3dacc4fabdbac5c6f275e5acb".into() }
    }
}
impl DynamoCostConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 2 { return Err("unsupported Dynamo schema_version; v1.1.0 requires schema 2".into()); }
        if self.upstream_version != "1.1.0" || self.upstream_commit != "0dd5374474c497f3dacc4fabdbac5c6f275e5acb" {
            return Err("Dynamo upstream provenance mismatch".into());
        }
        if self.profile_id.trim().is_empty() { return Err("profile_id must not be empty".into()); }
        if !self.overlap_weight.is_finite() || self.overlap_weight < 0.0 {
            return Err("overlap_weight must be finite and >= 0".into());
        }
        if self.profile_id == "legacy-weight-1" { return Err("legacy identity is incompatible with v1.1.0".into()); }
        if self.profile_id == "dynamo-v1.1.0-aggregated-default" && self != &Self::default() {
            return Err("modified parameters require a different profile_id".into());
        }
        Ok(())
    }
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: Self = serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        value.validate()?;
        Ok(value)
    }
}

fn positive_finite(name: &str, value: f64) -> Result<(), String> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("{name} must be finite and > 0"));
    }
    Ok(())
}

#[cfg(feature = "preble-q")]
static PREBLE_COST: OnceLock<PrebleCostConfig> = OnceLock::new();
#[cfg(feature = "preble-q")]
pub fn init_preble_cost(config: PrebleCostConfig) -> Result<(), String> {
    config.validate()?;
    PREBLE_COST.set(config).map_err(|_| "Preble cost configuration already initialized".into())
}
#[cfg(feature = "preble-q")]
pub(crate) fn preble_cost_config() -> PrebleCostConfig {
    PREBLE_COST.get().cloned().unwrap_or_default()
}

#[cfg(any(feature = "dynamo-q", feature = "dynamo-po-q"))]
static DYNAMO_COST: OnceLock<DynamoCostConfig> = OnceLock::new();
#[cfg(any(feature = "dynamo-q", feature = "dynamo-po-q"))]
pub fn init_dynamo_cost(config: DynamoCostConfig) -> Result<(), String> {
    config.validate()?;
    DYNAMO_COST.set(config).map_err(|_| "Dynamo cost configuration already initialized".into())
}
#[cfg(any(feature = "dynamo-q", feature = "dynamo-po-q"))]
pub(crate) fn dynamo_overlap_weight() -> f64 {
    DYNAMO_COST.get().map_or(1.0, |c| c.overlap_weight)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_round_trip_and_strict_schema() {
        for value in [serde_json::to_value(PrebleCostConfig::default()).unwrap(),
                      serde_json::to_value(DynamoCostConfig::default()).unwrap()] {
            let mut malformed = value.clone(); malformed["misspelled_parameter"] = 1.into();
            if value.get("prefill_model").is_some() {
                assert!(serde_json::from_value::<PrebleCostConfig>(malformed).is_err());
                assert_eq!(serde_json::from_value::<PrebleCostConfig>(value).unwrap(), PrebleCostConfig::default());
            } else {
                assert!(serde_json::from_value::<DynamoCostConfig>(malformed).is_err());
                assert_eq!(serde_json::from_value::<DynamoCostConfig>(value).unwrap(), DynamoCostConfig::default());
            }
        }
        assert!(serde_json::from_str::<PrebleCostConfig>("{}").is_err());
    }
    #[test]
    fn reject_invalid_numeric_parameters_and_versions() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0] {
            let mut p = PrebleCostConfig::default(); p.profile_id = "test".into();
            p.prefill_scale = x; assert!(p.validate().is_err());
            p.prefill_scale = 1.0; p.decode_seconds_per_token = x; assert!(p.validate().is_err());
            let d = DynamoCostConfig { profile_id: "test".into(), overlap_weight: x, ..Default::default() };
            assert_eq!(d.validate().is_err(), x != 0.0);
        }
        let mut p = PrebleCostConfig::default(); p.schema_version = 2; assert!(p.validate().is_err());
        p.schema_version = 1; p.expected_output_tokens = 0; assert!(p.validate().is_err());
        let mut d = DynamoCostConfig::default(); d.schema_version = 1; assert!(d.validate().is_err());
    }
    #[test]
    fn reject_changed_legacy_identity_and_decode_overflow() {
        let mut p = PrebleCostConfig::default(); p.expected_output_tokens = 64;
        assert!(p.validate().is_err()); p.profile_id = "development-not-calibrated".into();
        assert!(p.validate().is_ok());
        p.decode_seconds_per_token = f64::MAX; assert!(p.validate().is_err());
        let mut d = DynamoCostConfig::default(); d.overlap_weight = 2.0;
        assert!(d.validate().is_err()); d.profile_id = "development-weight-2".into();
        assert!(d.validate().is_ok());
    }
    #[test]
    fn load_requires_file_and_valid_json() {
        let dir = tempfile::tempdir().unwrap(); let path = dir.path().join("profile.json");
        assert!(PrebleCostConfig::from_path(&path).is_err());
        std::fs::write(&path, "not json").unwrap(); assert!(DynamoCostConfig::from_path(&path).is_err());
        std::fs::write(&path, serde_json::to_vec(&PrebleCostConfig::default()).unwrap()).unwrap();
        assert_eq!(PrebleCostConfig::from_path(&path).unwrap(), PrebleCostConfig::default());
    }
}
