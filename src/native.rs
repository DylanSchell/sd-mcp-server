//! Native stable-diffusion.cpp parameters, exposed to MCP clients and
//! embedded in requests via the `<sd_cpp_extra_args>{...}</sd_cpp_extra_args>`
//! prompt extension.
//!
//! The sdcpp request schema (which `sd_cpp_extra_args` follows) accepts a wide
//! set of keys; we model the ones that matter for image generation and pass
//! any additional per-model defaults through untouched.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Native generation parameters that can be set by an MCP client.
///
/// `Option` fields are only serialized when present. Unknown fields are
/// preserved via `extra`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NativeParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// Denoising strength for edits / img2img.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_skip: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_params: Option<SampleParams>,
    /// LoRA list: `[{ "path": ..., "multiplier": ... }]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<Lora>>,
    /// Any additional sdcpp keys the user wants to pass through.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// Sampling parameters (the `sample_params` object).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampleParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_method: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flow_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shifted_timestep: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance: Option<Guidance>,
}

/// Guidance parameters (the `guidance` object).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Guidance {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub txt_cfg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub img_cfg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distilled_guidance: Option<f64>,
}

/// A single LoRA entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lora {
    pub path: String,
    #[serde(default = "default_lora_multiplier")]
    pub multiplier: f64,
}

fn default_lora_multiplier() -> f64 {
    1.0
}

impl NativeParams {
    /// Render this to the sdcpp extra-args JSON string.
    pub fn to_extra_args_json(&self) -> Option<String> {
        let value = serde_json::to_value(self).ok()?;
        // Drop nulls / empty objects so the block stays minimal.
        let value = prune(value);
        let obj = value.as_object()?;
        if obj.is_empty() {
            return None;
        }
        serde_json::to_string(&value).ok()
    }

    /// Merge per-model `native_defaults` (a JSON object from config) beneath
    /// this request's params. Request values win over defaults; defaults win
    /// over nothing.
    pub fn merge_defaults(self, defaults: &Value) -> Self {
        if let Value::Object(defaults_map) = defaults {
            let mut this = serde_json::to_value(&self).unwrap_or_else(|_| json!({}));
            if let Value::Object(this_map) = &mut this {
                deep_merge(defaults_map, this_map);
            }
            if let Ok(merged) = serde_json::from_value(this) {
                return merged;
            }
        }
        self
    }
}

/// Deep-merge `overrides` into `base`, recursively. `overrides` wins.
fn deep_merge(base: &serde_json::Map<String, Value>, overrides: &mut serde_json::Map<String, Value>) {
    for (key, base_val) in base {
        match (overrides.get_mut(key), base_val) {
            (Some(Value::Object(override_obj)), Value::Object(base_obj)) => {
                deep_merge(base_obj, override_obj);
            }
            (Some(_), _) => { /* override already set, keep it */ }
            (None, _) => {
                overrides.insert(key.clone(), base_val.clone());
            }
        }
    }
}

/// Recursively remove `null` values and empty containers from a JSON value.
fn prune(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                let v = prune(v);
                if !v.is_null() && !is_empty_container(&v) {
                    out.insert(k, v);
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(prune).collect()),
        other => other,
    }
}

fn is_empty_container(v: &Value) -> bool {
    match v {
        Value::Object(m) => m.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    }
}

/// Wrap a prompt with the `sd_cpp_extra_args` block if native params are set.
pub fn embed_extra_args(prompt: &str, extra_args: Option<&str>) -> String {
    match extra_args {
        Some(args) if !args.is_empty() => {
            format!("{prompt} <sd_cpp_extra_args>{args}</sd_cpp_extra_args>")
        }
        _ => prompt.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeds_extra_args() {
        let n = NativeParams {
            negative_prompt: Some("blurry".into()),
            seed: Some(42),
            sample_params: Some(SampleParams {
                sample_steps: Some(20),
                sample_method: Some("euler".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let args = n.to_extra_args_json().unwrap();
        assert!(args.contains("\"seed\":42"));
        assert!(args.contains("\"negative_prompt\":\"blurry\""));
        let prompt = embed_extra_args("a cat", Some(&args));
        assert!(prompt.starts_with("a cat <sd_cpp_extra_args>"));
        assert!(prompt.ends_with("</sd_cpp_extra_args>"));
    }

    #[test]
    fn merge_defaults_prefers_request() {
        let defaults = json!({
            "sample_params": {"sample_steps": 30, "sample_method": "euler"},
            "clip_skip": 2
        });
        let req = NativeParams {
            sample_params: Some(SampleParams {
                sample_steps: Some(20),
                ..Default::default()
            }),
            ..Default::default()
        };
        let merged = req.merge_defaults(&defaults);
        let v = serde_json::to_value(&merged).unwrap();
        // Request's sample_steps wins; default sample_method fills in.
        assert_eq!(v["sample_params"]["sample_steps"], 20);
        assert_eq!(v["sample_params"]["sample_method"], "euler");
        assert_eq!(v["clip_skip"], 2);
    }
}
