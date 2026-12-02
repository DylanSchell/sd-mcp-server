//! Configuration for the MCP server, loaded from a YAML file.
//!
//! The server is a proxy between MCP clients (LLM harnesses) and a
//! stable-diffusion.cpp backend exposed through an OpenAI-compatible front
//! door (llama-swap). Routing is by `model`: the request body carries a
//! `model` field that llama-swap uses to route to the correct sd.cpp instance.

use std::{collections::HashMap, path::PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::native::Lora;

/// Top-level configuration.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    /// Base URL of the OpenAI-compatible front door (llama-swap).
    /// e.g. `http://llama-swap:8080`
    #[serde(default)]
    pub base_url: String,

    /// Optional API key sent as a Bearer token to the front door.
    #[serde(default)]
    pub api_key: Option<String>,

    /// Directory where generated images are written (and served from).
    #[serde(default = "default_output_dir")]
    pub output_dir: PathBuf,

    /// Public base URL used to construct asset URLs returned to clients.
    /// e.g. `http://sd-mcp:8080`
    #[serde(default)]
    pub asset_base_url: String,

    /// URL path prefix under which the asset server serves generated images.
    #[serde(default = "default_asset_prefix")]
    pub asset_prefix: String,

    /// Model used when a tool call omits `model`.
    #[serde(default)]
    pub default_model: String,

    /// HTTP timeout (seconds) for upstream image generation requests.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,

    /// The image models this server can route to.
    #[serde(default)]
    pub models: Vec<ModelConfig>,

    /// Number of images to generate when a tool call omits `n`.
    #[serde(default = "default_n")]
    pub default_n: u32,

    /// Seconds that a per-model LoRA listing (discovered via
    /// `GET /sdapi/v1/loras`) stays cached. `0` disables caching so every
    /// `list_loras` call re-queries the backend.
    #[serde(default = "default_lora_cache_ttl_secs")]
    pub lora_cache_ttl_secs: u64,

    /// Allowed `Host` header values for the MCP endpoint. Requests with a Host
    /// not in this list get a 403. Entries may be hostnames or `host:port`
    /// authorities (e.g. `omv.schell.io`, `omv.schell.io:8084`).
    /// An **empty list disables the check** and allows any Host — useful behind
    /// a reverse proxy that rewrites the Host header.
    #[serde(default = "default_allowed_hosts")]
    pub allowed_hosts: Vec<String>,
}

fn default_output_dir() -> PathBuf {
    PathBuf::from("/data/outputs")
}
fn default_asset_prefix() -> String {
    "/assets".to_string()
}
fn default_timeout_secs() -> u64 {
    600
}
fn default_n() -> u32 {
    1
}
fn default_lora_cache_ttl_secs() -> u64 {
    60
}
fn default_allowed_hosts() -> Vec<String> {
    vec!["localhost".into(), "127.0.0.1".into(), "0.0.0.0".into(), "[::1]".into()]
}

/// Per-model configuration.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ModelConfig {
    /// Canonical model id sent to llama-swap (and used to route).
    pub name: String,

    /// Alternate names clients may use; resolved to `name`.
    #[serde(default)]
    pub aliases: Vec<String>,

    /// Whether this model supports image editing (`/v1/images/edits`).
    #[serde(default)]
    pub supports_edit: bool,

    /// Default `WIDTHxHEIGHT` when a tool call omits `size`.
    #[serde(default)]
    pub default_size: Option<String>,

    /// Default output format (`png`, `jpeg`, `webp`) when omitted.
    #[serde(default)]
    pub default_format: Option<String>,

    /// Default native sd.cpp parameters, embedded via `sd_cpp_extra_args`.
    /// Any key from the sdcpp request schema is accepted.
    #[serde(default)]
    pub native_defaults: Value,

    /// Optional human-readable description surfaced in tool schemas.
    #[serde(default)]
    pub description: Option<String>,

    /// Directory the backend loads LoRAs from (its `--lora-model-dir`).
    ///
    /// `GET /sdapi/v1/loras` reports LoRA paths *relative* to this directory,
    /// but sd-server resolves relative paths against its own working directory
    /// and rejects the ones it cannot reach with `file model read denied`.
    /// Setting `lora_dir` lets this server rewrite relative paths — both
    /// discovered and configured ones — to the absolute form sd-server accepts.
    #[serde(default)]
    pub lora_dir: Option<String>,

    /// LoRAs applied to every generation on this model. An explicit `lora`
    /// argument in a tool call **replaces** these; `lora: []` means "none".
    /// Paths may be absolute or relative to `lora_dir`.
    #[serde(default)]
    pub default_loras: Vec<Lora>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            api_key: None,
            output_dir: default_output_dir(),
            asset_base_url: String::new(),
            asset_prefix: default_asset_prefix(),
            default_model: String::new(),
            timeout_secs: default_timeout_secs(),
            models: Vec::new(),
            default_n: default_n(),
            lora_cache_ttl_secs: default_lora_cache_ttl_secs(),
            allowed_hosts: default_allowed_hosts(),
        }
    }
}

impl Config {
    /// Load configuration from a YAML file path.
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        let config: Config = serde_yaml::from_str(&raw)
            .with_context(|| format!("failed to parse config file {}", path.display()))?;
        config.validate()?;
        Ok(config)
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(!self.base_url.is_empty(), "`base_url` is required");
        anyhow::ensure!(!self.models.is_empty(), "at least one model is required");
        for m in &self.models {
            anyhow::ensure!(!m.name.is_empty(), "a model entry is missing `name`");
        }
        // Every model name must be unique (aliases may overlap names, which is
        // fine, but two canonical names with the same id is a config error).
        let mut seen = HashMap::new();
        for m in &self.models {
            if seen.insert(m.name.clone(), ()).is_some() {
                anyhow::bail!("duplicate model name `{}`", m.name);
            }
            // Relative LoRA paths only reach sd-server if we can absolutize
            // them, which needs `lora_dir`. Warn instead of failing so existing
            // setups (where a relative path happens to resolve) keep working.
            if m.lora_dir.is_none()
                && m.default_loras
                    .iter()
                    .any(|l| !l.path.starts_with('/') && !native_lora_is_absolute(&l.path))
            {
                tracing::warn!(
                    model = %m.name,
                    "model has relative `default_loras` but no `lora_dir`; \
                     sd-server may reject them with `file model read denied`"
                );
            }
        }
        Ok(())
    }

    /// Build a lookup from every accepted name (canonical + aliases) to the
    /// canonical model name.
    pub fn model_aliases(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for m in &self.models {
            map.insert(m.name.clone(), m.name.clone());
            for a in &m.aliases {
                map.insert(a.clone(), m.name.clone());
            }
        }
        map
    }

    /// Resolve a requested model name (canonical or alias) to its
    /// [`ModelConfig`]. Returns `None` if unknown.
    pub fn resolve_model(&self, requested: &str) -> Option<&ModelConfig> {
        let aliases = self.model_aliases();
        let canonical = aliases.get(requested)?;
        self.models.iter().find(|m| &m.name == canonical)
    }

    /// The model used when `requested` is absent: the configured
    /// `default_model` if set, else the first configured model.
    pub fn default_model(&self) -> Option<&ModelConfig> {
        if self.default_model.is_empty() {
            return self.models.first();
        }
        self.resolve_model(&self.default_model)
    }
}

/// True for Windows drive-letter / UNC LoRA paths (see
/// [`crate::native::resolve_lora_path`], which owns the canonical rule).
fn native_lora_is_absolute(path: &str) -> bool {
    let bytes = path.as_bytes();
    path.starts_with("\\\\")
        || (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_by_alias() {
        let c = Config {
            base_url: "http://x".into(),
            default_model: "qwen-image-2.1-turbo".into(),
            models: vec![ModelConfig {
                name: "qwen-image-2.1-turbo".into(),
                aliases: vec!["dall-e-3".into()],
                supports_edit: true,
                native_defaults: Value::Null,
                description: None,
                ..Default::default()
            }],
            ..Config::default()
        };
        assert_eq!(
            c.resolve_model("dall-e-3").unwrap().name,
            "qwen-image-2.1-turbo"
        );
        assert_eq!(c.default_model().unwrap().name, "qwen-image-2.1-turbo");
        assert!(c.resolve_model("nope").is_none());
    }

    #[test]
    fn lora_config_defaults_when_absent() {
        let yaml = "\
base_url: http://x
models:
  - name: m1
";
        let c: Config = serde_yaml::from_str(yaml).unwrap();
        assert!(c.models[0].lora_dir.is_none());
        assert!(c.models[0].default_loras.is_empty());
        assert_eq!(c.lora_cache_ttl_secs, 60);
    }

    #[test]
    fn lora_config_parses() {
        let yaml = "\
base_url: http://x
lora_cache_ttl_secs: 300
models:
  - name: m1
    lora_dir: /data/loras
    default_loras:
      - path: style.safetensors
        multiplier: 0.7
      - path: /abs/faces.safetensors
";
        let c: Config = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(c.lora_cache_ttl_secs, 300);
        assert_eq!(c.models[0].lora_dir.as_deref(), Some("/data/loras"));
        assert_eq!(c.models[0].default_loras.len(), 2);
        assert_eq!(c.models[0].default_loras[0].multiplier, 0.7);
        // multiplier defaults to 1.0 when omitted.
        assert_eq!(c.models[0].default_loras[1].multiplier, 1.0);
    }
}
