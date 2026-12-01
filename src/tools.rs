//! MCP tool definitions and dispatch.
//!
//! Three tools are exposed:
//!   - `generate_image`  — text-to-image (`/v1/images/generations`)
//!   - `edit_image`      — image edit / img2img (`/v1/images/edits`)
//!   - `list_models`     — list the image models this server can route to
//!
//! Results carry asset **URLs** (served by the HTTP asset server) and MCP
//! resource links for the full-resolution image, plus an inline JPEG preview
//! (`image` content block, full resolution) so terminal-rendering clients
//! can show a preview without the model ingesting the full base64 payload.

use std::sync::Arc;

use anyhow::{Context, Result};
use rmcp::model::{CallToolResult, ContentBlock, ImageContent, Resource, TextContent, Tool};
use serde_json::{Value, json};

use crate::{
    assets::AssetStore,
    client::{EditRequest, GenerationRequest, SdClient},
    config::Config,
    native::{self, NativeParams},
};

/// The MCP tools this server exposes.
pub const TOOL_GENERATE: &str = "generate_image";
pub const TOOL_EDIT: &str = "edit_image";
pub const TOOL_LIST_MODELS: &str = "list_models";

/// Shared state available to tool handlers.
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub config: Config,
    pub client: SdClient,
    pub assets: AssetStore,
}

/// Build all tool definitions.
pub fn tools(ctx: &ToolContext) -> Vec<Tool> {
    vec![
        Tool::new(TOOL_GENERATE, "Generate an image from a text prompt.", schema(generate_schema(ctx))),
        Tool::new(TOOL_EDIT, "Edit an existing image using a prompt and optional mask.", schema(edit_schema(ctx))),
        Tool::new(TOOL_LIST_MODELS, "List the image models this server can route to.", schema(list_models_schema())),
    ]
}

/// Convert a JSON `Value` object into the `Arc<JsonObject>` that `Tool` wants.
fn schema(value: Value) -> Arc<serde_json::Map<String, Value>> {
    match value {
        Value::Object(map) => Arc::new(map),
        other => Arc::new(
            serde_json::from_value(other)
                .unwrap_or_else(|_| serde_json::Map::new()),
        ),
    }
}

/// Dispatch a `tools/call` for `name` with `args`.
pub async fn call_tool(ctx: &ToolContext, name: &str, args: Value) -> Result<CallToolResult> {
    match name {
        TOOL_GENERATE => handle_generate(ctx, args).await,
        TOOL_EDIT => handle_edit(ctx, args).await,
        TOOL_LIST_MODELS => handle_list_models(ctx, args),
        other => anyhow::bail!("unknown tool `{other}`"),
    }
}

// ---------------------------------------------------------------------------
// Tool schemas
// ---------------------------------------------------------------------------

fn generate_schema(ctx: &ToolContext) -> Value {
    json!({
        "type": "object",
        "properties": {
            "prompt": { "type": "string", "description": "The text prompt describing the image." },
            "model": model_property(&ctx.config),
            "size": { "type": "string", "description": "Image size as WIDTHxHEIGHT, e.g. \"1024x1024\"." },
            "n": { "type": "integer", "description": "Number of images to generate.", "minimum": 1, "maximum": 8 },
            "output_format": { "type": "string", "enum": ["png", "jpeg", "webp"], "description": "Output image format." },
            "output_compression": { "type": "integer", "minimum": 0, "maximum": 100, "description": "Compression level for jpeg/webp." },
            "negative_prompt": { "type": "string", "description": "Things to avoid in the image." },
            "seed": { "type": "integer", "description": "Random seed for reproducible output." },
            "steps": { "type": "integer", "description": "Number of sampling steps.", "minimum": 1 },
            "cfg_scale": { "type": "number", "description": "Classifier-free guidance scale." },
            "sampler": { "type": "string", "description": "Sampling method, e.g. \"euler\", \"dpm++2m_sde\"." },
            "scheduler": { "type": "string", "description": "Scheduler, e.g. \"karras\"." },
            "lora": {
                "type": "array",
                "description": "LoRA adapters to apply.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "LoRA file path or name." },
                        "multiplier": { "type": "number", "description": "LoRA strength." }
                    },
                    "required": ["path"]
                }
            }
        },
        "required": ["prompt"]
    })
}

fn edit_schema(ctx: &ToolContext) -> Value {
    json!({
        "type": "object",
        "properties": {
            "prompt": { "type": "string", "description": "The edit instruction / new description." },
            "model": model_property(&ctx.config),
            "image": {
                "type": "string",
                "description": "Source image. Either an http(s) URL (e.g. a URL returned by generate_image) or a data URI."
            },
            "mask": {
                "type": "string",
                "description": "Optional inpainting mask as an http(s) URL or data URI. White areas are edited."
            },
            "size": { "type": "string", "description": "Image size as WIDTHxHEIGHT, e.g. \"1024x1024\"." },
            "n": { "type": "integer", "description": "Number of images to generate.", "minimum": 1, "maximum": 8 },
            "output_format": { "type": "string", "enum": ["png", "jpeg", "webp"], "description": "Output image format." },
            "output_compression": { "type": "integer", "minimum": 0, "maximum": 100, "description": "Compression level for jpeg/webp." },
            "negative_prompt": { "type": "string", "description": "Things to avoid in the image." },
            "seed": { "type": "integer", "description": "Random seed for reproducible output." },
            "steps": { "type": "integer", "description": "Number of sampling steps.", "minimum": 1 },
            "cfg_scale": { "type": "number", "description": "Classifier-free guidance scale." },
            "sampler": { "type": "string", "description": "Sampling method, e.g. \"euler\", \"dpm++2m_sde\"." },
            "scheduler": { "type": "string", "description": "Scheduler, e.g. \"karras\"." },
            "strength": { "type": "number", "description": "Denoising strength (0=keep, 1=full regen). Default per model." },
            "lora": {
                "type": "array",
                "description": "LoRA adapters to apply.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "LoRA file path or name." },
                        "multiplier": { "type": "number", "description": "LoRA strength." }
                    },
                    "required": ["path"]
                }
            }
        },
        "required": ["prompt", "image"]
    })
}

fn list_models_schema() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    })
}

fn model_property(config: &Config) -> Value {
    // Build an enum of all accepted names (canonical + aliases) so the LLM
    // picks a valid route.
    let mut choices: Vec<String> = Vec::new();
    for m in &config.models {
        choices.push(m.name.clone());
        for a in &m.aliases {
            if !choices.contains(a) {
                choices.push(a.clone());
            }
        }
    }
    json!({
        "type": "string",
        "enum": choices,
        "description": "The image model to use."
    })
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn handle_generate(ctx: &ToolContext, args: Value) -> Result<CallToolResult> {
    let prompt = req_string(&args, "prompt")?;
    let model_name = resolve_model(ctx, &args)?;
    let model = ctx.config.resolve_model(&model_name).context("unresolved model")?;

    let native = build_native(&args, None)?.merge_defaults(&model.native_defaults);
    let extra_args = native.to_extra_args_json();
    let final_prompt = native::embed_extra_args(&prompt, extra_args.as_deref());

    let request = GenerationRequest {
        prompt: final_prompt,
        model: Some(model_name.clone()),
        n: Some(arg_u32(&args, "n").unwrap_or(ctx.config.default_n)),
        size: arg_string(&args, "size").or_else(|| model.default_size.clone()),
        output_format: arg_string(&args, "output_format").or_else(|| model.default_format.clone()),
        output_compression: arg_u32(&args, "output_compression"),
    };

    let resp = ctx.client.generate(&request).await?;
    Ok(result_from_images(ctx, &resp, &prompt).await)
}

async fn handle_edit(ctx: &ToolContext, args: Value) -> Result<CallToolResult> {
    let prompt = req_string(&args, "prompt")?;
    let image_ref = req_string(&args, "image")?;
    let model_name = resolve_model(ctx, &args)?;
    let model = ctx.config.resolve_model(&model_name).context("unresolved model")?;
    if !model.supports_edit {
        return Ok(error_result(format!(
            "model `{model_name}` does not support image editing"
        )));
    }

    let image_bytes = fetch_image(&image_ref).await?;
    let mask_bytes = match arg_string(&args, "mask") {
        Some(m) => Some(fetch_image(&m).await?),
        None => None,
    };

    let native = build_native(&args, arg_f64(&args, "strength"))?.merge_defaults(&model.native_defaults);
    let extra_args = native.to_extra_args_json();
    let final_prompt = native::embed_extra_args(&prompt, extra_args.as_deref());

    let request = EditRequest {
        prompt: final_prompt,
        model: model_name.clone(),
        images: vec![image_bytes],
        mask: mask_bytes,
        n: arg_u32(&args, "n").unwrap_or(ctx.config.default_n),
        size: arg_string(&args, "size").or_else(|| model.default_size.clone()),
        output_format: arg_string(&args, "output_format").or_else(|| model.default_format.clone()),
        output_compression: arg_u32(&args, "output_compression"),
    };

    let resp = ctx.client.edit(&request).await?;
    Ok(result_from_images(ctx, &resp, &prompt).await)
}

fn handle_list_models(ctx: &ToolContext, _args: Value) -> Result<CallToolResult> {
    let mut lines = Vec::new();
    for m in &ctx.config.models {
        let edit = if m.supports_edit { "edit" } else { "txt2img" };
        let desc = m.description.as_deref().unwrap_or("");
        let aliases = if m.aliases.is_empty() {
            String::new()
        } else {
            format!(" (aliases: {})", m.aliases.join(", "))
        };
        lines.push(format!("- {} [{}]{}{}", m.name, edit, aliases, if desc.is_empty() { String::new() } else { format!(" — {desc}") }));
    }
    let body = if lines.is_empty() {
        "No image models configured.".to_string()
    } else {
        format!("Available image models:\n{}", lines.join("\n"))
    };
    Ok(CallToolResult::success(vec![ContentBlock::Text(
        TextContent::new(body),
    )]))
}

// ---------------------------------------------------------------------------
// Response assembly
// ---------------------------------------------------------------------------

/// Turn a backend image response into an MCP result.
///
/// For each image it:
///   - writes the full-resolution image to the asset store (returned as a
///     resource link + markdown-embedded URL in the text summary), and
///   - attaches an inline `image` content block (a JPEG re-encode at the
///     image's full resolution) so terminal-rendering clients can show the
///     image without fetching the URL. JPEG keeps the base64 payload smaller
///     than the original PNG.
///
/// The summary text block carries the raw prompt that produced the images
/// plus a markdown inline-embed link (`![…](url)`) per asset, so clients that
/// render markdown but not image content blocks can still display the result.
/// The full image is always available by URL; the preview is an inline copy.
async fn result_from_images(ctx: &ToolContext, resp: &crate::client::ImageResponse, prompt: &str) -> CallToolResult {
    let format = resp.output_format.clone().unwrap_or_else(|| "png".to_string());
    let mut contents: Vec<ContentBlock> = Vec::new();
    let mut links: Vec<Resource> = Vec::new();
    let mut previews: Vec<Vec<u8>> = Vec::new();

    for (idx, item) in resp.data.iter().enumerate() {
        // Prefer b64_json; fall back to a url if the backend returned one.
        let bytes = if let Some(b64) = &item.b64_json {
            match SdClient::decode_b64(b64) {
                Ok(b) => b,
                Err(e) => return error_result(format!("failed to decode image {idx}: {e}")),
            }
        } else if let Some(url) = &item.url {
            match reqwest::get(url).await {
                Ok(resp) => match resp.bytes().await {
                    Ok(b) => b.to_vec(),
                    Err(e) => return error_result(format!("failed to fetch image url {idx}: {e}")),
                },
                Err(e) => return error_result(format!("failed to fetch image url {idx}: {e}")),
            }
        } else {
            return error_result(format!("image {idx} had no data"));
        };

        // Build the inline preview (full-resolution JPEG) before we move `bytes`.
        match crate::thumbnail::make_preview(&bytes) {
            Ok((preview, _w, _h)) => previews.push(preview),
            Err(e) => {
                tracing::warn!(index = idx, "failed to build preview: {e}");
            }
        }

        let ext = if format == "jpeg" { "jpg" } else { &format };
        match ctx.assets.store(&bytes, ext).await {
            Ok(asset) => {
                let mime = format!("image/{}", if format == "jpeg" { "jpeg" } else { &format });
                links.push(
                    Resource::new(asset.url.clone(), asset.filename.clone())
                        .with_description(format!("Generated image {}", idx + 1))
                        .with_mime_type(mime),
                );
            }
            Err(e) => return error_result(format!("failed to store image {idx}: {e}")),
        }
    }

    let url_list: Vec<String> = links.iter().map(|r| r.uri.as_str().to_string()).collect();

    // One summary text block: header, the raw prompt, then a markdown
    // inline-embed link per image so markdown-rendering clients can show the
    // result without parsing the image content blocks.
    let mut summary = format!("Generated {} image(s) in {}.", url_list.len(), format);
    if !prompt.trim().is_empty() {
        summary.push_str(&format!("\nPrompt: {prompt}"));
    }
    for (idx, url) in url_list.iter().enumerate() {
        summary.push_str(&format!("\n![Generated image {}]({url})", idx + 1));
    }
    contents.push(ContentBlock::Text(TextContent::new(summary)));

    // Attach resource links so clients can fetch the images by URI.
    for r in links {
        contents.push(ContentBlock::ResourceLink(r));
    }

    // Attach inline JPEG previews so terminal-rendering clients can show the
    // image. They are full-resolution JPEGs and kept last so text/links come first.
    for thumb in previews {
        let data = base64_encode(&thumb);
        contents.push(ContentBlock::Image(ImageContent::new(data, "image/jpeg")));
    }

    CallToolResult::success(contents)
}

fn error_result(message: String) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::Text(TextContent::new(message))])
}

/// Base64-encode bytes (for inline image content blocks).
fn base64_encode(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

// ---------------------------------------------------------------------------
// Args helpers
// ---------------------------------------------------------------------------

fn req_string(args: &Value, key: &str) -> Result<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("missing required argument `{key}`"))
}

fn arg_string(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty())
}

fn arg_u32(args: &Value, key: &str) -> Option<u32> {
    args.get(key).and_then(Value::as_u64).map(|v| v as u32)
}

fn arg_f64(args: &Value, key: &str) -> Option<f64> {
    args.get(key).and_then(Value::as_f64)
}

/// Resolve the requested model (or config default) to a canonical name,
/// validating that it exists.
fn resolve_model(ctx: &ToolContext, args: &Value) -> Result<String> {
    let requested = arg_string(args, "model");
    let canonical = match requested {
        Some(r) => ctx
            .config
            .resolve_model(&r)
            .map(|m| m.name.clone())
            .with_context(|| format!("unknown model `{r}`"))?,
        None => ctx
            .config
            .default_model()
            .map(|m| m.name.clone())
            .context("no default model configured")?,
    };
    Ok(canonical)
}

/// Build native params from tool args, applying per-model defaults and an
/// optional explicit strength (for edits).
fn build_native(args: &Value, explicit_strength: Option<f64>) -> Result<NativeParams> {
    let mut native = NativeParams {
        negative_prompt: arg_string(args, "negative_prompt"),
        seed: args.get("seed").and_then(Value::as_i64),
        strength: explicit_strength.or_else(|| arg_f64(args, "strength")),
        ..Default::default()
    };

    let mut sample = native::SampleParams {
        sample_steps: arg_u32(args, "steps"),
        sample_method: arg_string(args, "sampler"),
        scheduler: arg_string(args, "scheduler"),
        ..Default::default()
    };
    if let Some(cfg) = arg_f64(args, "cfg_scale") {
        sample.guidance = Some(native::Guidance {
            txt_cfg: Some(cfg),
            ..Default::default()
        });
    }
    if !sample_is_empty(&sample) {
        native.sample_params = Some(sample);
    }

    if let Some(loras) = args.get("lora").and_then(Value::as_array) {
        let mut list = Vec::new();
        for l in loras {
            let path = l.get("path").and_then(Value::as_str).unwrap_or("");
            let multiplier = l.get("multiplier").and_then(Value::as_f64).unwrap_or(1.0);
            list.push(native::Lora {
                path: path.to_string(),
                multiplier,
            });
        }
        if !list.is_empty() {
            native.lora = Some(list);
        }
    }

    Ok(native)
}

fn sample_is_empty(s: &native::SampleParams) -> bool {
    s.sample_steps.is_none()
        && s.sample_method.is_none()
        && s.scheduler.is_none()
        && s.eta.is_none()
        && s.flow_shift.is_none()
        && s.shifted_timestep.is_none()
        && s.guidance.is_none()
}

/// Fetch image bytes from an http(s) URL or a data URI.
async fn fetch_image(reference: &str) -> Result<Vec<u8>> {
    if let Some(rest) = reference.strip_prefix("data:") {
        // data:[<mime>][;base64],<data>
        let comma = rest.find(',').context("malformed data URI")?;
        let meta = &rest[..comma];
        let data = &rest[comma + 1..];
        if meta.contains(";base64") || meta.is_empty() {
            SdClient::decode_b64(data)
        } else {
            Ok(data.as_bytes().to_vec())
        }
    } else if reference.starts_with("http://") || reference.starts_with("https://") {
        let resp = reqwest::get(reference).await.context("failed to fetch source image")?;
        if !resp.status().is_success() {
            anyhow::bail!("failed to fetch source image: HTTP {}", resp.status());
        }
        Ok(resp.bytes().await.context("failed to read source image")?.to_vec())
    } else {
        anyhow::bail!("image must be an http(s) URL or a data URI")
    }
}
