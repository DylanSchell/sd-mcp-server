//! OpenAI-compatible HTTP client for the stable-diffusion.cpp backend.
//!
//! Talks to a single front door (llama-swap) which routes by `model`. The
//! two endpoints used are:
//!   - `POST /v1/images/generations`  (text-to-image, JSON body)
//!   - `POST /v1/images/edits`        (image edit, multipart form)
//!
//! Responses carry `data[].b64_json`. This client returns the raw base64 to
//! the caller, which decodes and writes the bytes to the asset store; it never
//! embeds base64 into MCP responses.
//!
//! Beyond the two generation endpoints, llama-swap proxies exactly one
//! discovery endpoint for sd.cpp backends — `GET /sdapi/v1/loras?model=<id>` —
//! which is how available LoRAs are reported (`list_loras`).

use std::time::Duration;

use anyhow::{Context, Result};
use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;

/// The `data` array item from an OpenAI image response.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageDataItem {
    #[serde(default)]
    pub b64_json: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
}

/// Response body from `/v1/images/generations` or `/v1/images/edits`.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageResponse {
    #[serde(default)]
    pub output_format: Option<String>,
    #[serde(default)]
    pub data: Vec<ImageDataItem>,
}

/// One LoRA as reported by `GET /sdapi/v1/loras`.
///
/// `path` is relative to the backend's LoRA directory and must usually be
/// absolutized (see [`crate::native::resolve_lora_path`]) before it can be sent
/// back in a generation request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraInfo {
    /// Display name derived from the file stem.
    #[serde(default)]
    pub name: String,
    /// Selection id to send in structured LoRA requests.
    #[serde(default)]
    pub path: String,
    /// Human-readable relative (or disambiguating absolute) path. Display only.
    #[serde(default)]
    pub display_path: Option<String>,
}

/// Client for the OpenAI-compatible front door.
#[derive(Debug, Clone)]
pub struct SdClient {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl SdClient {
    /// Build a client from the given config.
    pub fn new(config: &Config) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs))
            .connect_timeout(Duration::from_secs(15))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            client,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            api_key: config.api_key.clone(),
        })
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(key) = &self.api_key {
            req.bearer_auth(key)
        } else {
            req
        }
    }

    /// POST `/v1/images/generations` (text-to-image).
    pub async fn generate(&self, body: &GenerationRequest) -> Result<ImageResponse> {
        let resp = self
            .auth(self.client.post(self.endpoint("/v1/images/generations")))
            .json(body)
            .send()
            .await
            .context("request to /v1/images/generations failed")?;
        self.parse_response(resp).await
    }

    /// POST `/v1/images/edits` (image edit). `images` are the source image
    /// bytes; `mask` is optional.
    pub async fn edit(&self, req: &EditRequest) -> Result<ImageResponse> {
        let mut form = reqwest::multipart::Form::new();
        for (i, bytes) in req.images.iter().enumerate() {
            let part = reqwest::multipart::Part::bytes(bytes.clone())
                .file_name(format!("image{}.png", i))
                .mime_str("image/png")
                .context("invalid mime")?;
            // The backend accepts both `image[]` and legacy `image`; use the
            // plural form for multiple, the singular for exactly one.
            if req.images.len() == 1 {
                form = form.part("image", part);
            } else {
                form = form.part("image[]", part);
            }
        }
        if let Some(mask) = &req.mask {
            let part = reqwest::multipart::Part::bytes(mask.clone())
                .file_name("mask.png")
                .mime_str("image/png")
                .context("invalid mask mime")?;
            form = form.part("mask", part);
        }

        form = form
            .text("prompt", req.prompt.clone())
            .text("model", req.model.clone())
            .text("n", req.n.to_string());
        if let Some(size) = &req.size {
            form = form.text("size", size.clone());
        }
        if let Some(format) = &req.output_format {
            form = form.text("output_format", format.clone());
        }
        if let Some(compression) = req.output_compression {
            form = form.text("output_compression", compression.to_string());
        }

        let resp = self
            .auth(self.client.post(self.endpoint("/v1/images/edits")))
            .multipart(form)
            .send()
            .await
            .context("request to /v1/images/edits failed")?;
        self.parse_response(resp).await
    }

    /// GET `/sdapi/v1/loras?model=<model>` — LoRA discovery for an sd.cpp model.
    ///
    /// llama-swap routes this like an inference request: if the model is not
    /// resident it is **loaded** to answer, and models llama-swap does not know
    /// answer 404 `no router for requested model`. Callers should therefore keep
    /// this off the `tools/list` path and cache the result.
    pub async fn list_loras(&self, model: &str) -> Result<Vec<LoraInfo>> {
        let url = format!(
            "{}/sdapi/v1/loras?model={}",
            self.base_url,
            url::form_urlencoded::byte_serialize(model.as_bytes()).collect::<String>()
        );
        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .with_context(|| format!("request to {url} failed"))?;

        let status = resp.status();
        let body = resp.bytes().await.context("failed to read lora response body")?;
        if !status.is_success() {
            // The caller names the model, so keep the model out of the message
            // to avoid "discovery for `x` failed for `x`"-style doubling.
            anyhow::bail!("HTTP {status}: {}", extract_error(&body));
        }
        // A backend started without a LoRA directory answers an empty body or
        // bare `null`; both mean "none available".
        if body.iter().all(u8::is_ascii_whitespace) {
            return Ok(Vec::new());
        }
        let parsed: Value = serde_json::from_slice(&body)
            .with_context(|| format!("failed to parse lora list: {}", extract_error(&body)))?;
        if parsed.is_null() {
            return Ok(Vec::new());
        }
        let loras: Vec<LoraInfo> =
            serde_json::from_value(parsed).context("lora list is not an array")?;
        Ok(loras)
    }

    /// Parse a response, surfacing backend error messages.
    async fn parse_response(&self, resp: reqwest::Response) -> Result<ImageResponse> {
        let status = resp.status();
        let body = resp.bytes().await.context("failed to read response body")?;
        if !status.is_success() {
            let msg = extract_error(&body);
            anyhow::bail!("upstream returned HTTP {status}: {msg}");
        }
        let parsed: ImageResponse =
            serde_json::from_slice(&body).context("failed to parse image response")?;
        Ok(parsed)
    }

    /// Decode a base64 string to raw bytes.
    pub fn decode_b64(s: &str) -> Result<Vec<u8>> {
        BASE64
            .decode(s.trim())
            .context("failed to decode base64 image data")
    }
}

fn extract_error(body: &[u8]) -> String {
    if let Ok(v) = serde_json::from_slice::<Value>(body) {
        if let Some(err) = v.get("error") {
            if let Some(s) = err.as_str() {
                return s.to_string();
            }
            if let Some(m) = err.get("message").and_then(|m| m.as_str()) {
                return m.to_string();
            }
        }
        if let Some(msg) = v.get("message").and_then(|m| m.as_str()) {
            return msg.to_string();
        }
    }
    String::from_utf8_lossy(body).to_string()
}

/// Body for `/v1/images/generations`.
#[derive(Debug, Clone, Serialize, Default)]
pub struct GenerationRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u32>,
}

/// Body for `/v1/images/edits`.
#[derive(Debug, Clone)]
pub struct EditRequest {
    pub prompt: String,
    pub model: String,
    pub images: Vec<Vec<u8>>,
    pub mask: Option<Vec<u8>>,
    pub n: u32,
    pub size: Option<String>,
    pub output_format: Option<String>,
    pub output_compression: Option<u32>,
}
