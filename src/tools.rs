//! MCP tool definitions and dispatch.
//!
//! Four tools are exposed:
//!   - `generate_image`  — text-to-image (`/v1/images/generations`)
//!   - `edit_image`      — image edit / img2img (`/v1/images/edits`)
//!   - `list_models`     — list the image models this server can route to
//!   - `list_loras`      — list the LoRAs a model can load (`/sdapi/v1/loras`)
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
    client::{EditRequest, GenerationRequest, LoraInfo, SdClient},
    config::{Config, ModelConfig},
    loras::LoraCache,
    native::{self, NativeParams},
};

/// The MCP tools this server exposes.
pub const TOOL_GENERATE: &str = "generate_image";
pub const TOOL_EDIT: &str = "edit_image";
pub const TOOL_LIST_MODELS: &str = "list_models";
pub const TOOL_LIST_LORAS: &str = "list_loras";

/// Shared state available to tool handlers.
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub config: Config,
    pub client: SdClient,
    pub assets: AssetStore,
    /// TTL cache of discovered LoRA listings, shared across MCP sessions.
    pub loras: Arc<LoraCache>,
}

/// Build all tool definitions.
pub fn tools(ctx: &ToolContext) -> Vec<Tool> {
    vec![
        Tool::new(TOOL_GENERATE, "Generate an image from a text prompt.", schema(generate_schema(ctx))),
        Tool::new(TOOL_EDIT, "Edit an existing image using a prompt and optional mask.", schema(edit_schema(ctx))),
        Tool::new(TOOL_LIST_MODELS, "List the image models this server can route to.", schema(list_models_schema())),
        Tool::new(
            TOOL_LIST_LORAS,
            "List the LoRAs available to a model, with the exact `path` values to pass in the `lora` argument.",
            schema(list_loras_schema(&ctx.config)),
        ),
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
        TOOL_LIST_LORAS => handle_list_loras(ctx, args).await,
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
            "lora": lora_property()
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
            "lora": lora_property()
        },
        "required": ["prompt", "image"]
    })
}

/// The `lora` argument shared by both generation tools.
///
/// LoRAs are the one native control a client cannot guess: the usable `path`
/// values come from `list_loras`, and each model may carry configured defaults.
/// The description carries that contract because the schema cannot express it.
fn lora_property() -> Value {
    json!({
        "type": "array",
        "description": concat!(
            "LoRA adapters to apply. Omit this argument to use the model's configured ",
            "default LoRAs; a non-empty array replaces them and an empty array means none. ",
            "Call list_loras to see which adapters a model offers and the exact `path` ",
            "values to use. Relative paths resolve against the model's configured LoRA ",
            "directory; absolute paths are used as sent.",
        ),
        "items": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "LoRA file path or name, exactly as reported by list_loras."
                },
                "multiplier": { "type": "number", "description": "LoRA strength (default 1.0)." },
                "is_high_noise": {
                    "type": "boolean",
                    "description": "Apply only to the high-noise stage of a two-stage model."
                }
            },
            "required": ["path"]
        }
    })
}

fn list_models_schema() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    })
}

fn list_loras_schema(config: &Config) -> Value {
    json!({
        "type": "object",
        "properties": {
            "model": model_property(config),
            "refresh": {
                "type": "boolean",
                "description": "Skip the cached listing and ask the backend again (default false)."
            }
        },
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

    let native = build_native(&args, None, model)?.merge_defaults(&model.native_defaults);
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

    let native = build_native(&args, arg_f64(&args, "strength"), model)?.merge_defaults(&model.native_defaults);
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
        // Naming the default LoRAs here means a client learns they exist
        // without paying a discovery round-trip (which loads the model).
        let loras = if m.default_loras.is_empty() {
            String::new()
        } else {
            let names: Vec<String> = m
                .default_loras
                .iter()
                .map(|l| format!("{} ({})", file_stem(&l.path), l.multiplier))
                .collect();
            format!(" [default loras: {}]", names.join(", "))
        };
        lines.push(format!(
            "- {} [{}]{}{}{}",
            m.name,
            edit,
            aliases,
            loras,
            if desc.is_empty() { String::new() } else { format!(" — {desc}") }
        ));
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

/// Report the LoRAs a model can load.
///
/// Discovery is a live `GET /sdapi/v1/loras`, which llama-swap routes like an
/// inference request — a model that is not resident gets loaded to answer. That
/// is why this is its own tool rather than part of `list_models` or
/// `tools/list`, and why results are cached (`refresh: true` bypasses the
/// cache).
///
/// A model the front door does not route (404 `no router for requested model`)
/// is reported as a discovery failure alongside the configured defaults rather
/// than as a tool error, so the listing stays useful during model bring-up.
async fn handle_list_loras(ctx: &ToolContext, args: Value) -> Result<CallToolResult> {
    let model_name = resolve_model(ctx, &args)?;
    let model = ctx.config.resolve_model(&model_name).context("unresolved model")?;
    let refresh = args.get("refresh").and_then(Value::as_bool).unwrap_or(false);

    if refresh {
        ctx.loras.remove(&model_name);
    }

    let mut from_cache = false;
    let mut discovery_error: Option<String> = None;
    let discovered: Option<Vec<LoraInfo>> = match (!refresh).then(|| ctx.loras.get(&model_name)).flatten() {
        Some(cached) => {
            from_cache = true;
            Some(cached)
        }
        None => match ctx.client.list_loras(&model_name).await {
            Ok(list) => {
                ctx.loras.put(&model_name, &list);
                Some(list)
            }
            Err(e) => {
                tracing::warn!(model = %model_name, "LoRA discovery failed: {e}");
                discovery_error = Some(e.to_string());
                None
            }
        },
    };

    let cache_note = from_cache.then(|| {
        format!(
            "Listing came from this server's cache ({}s freshness window); pass refresh:true to re-query.",
            ctx.loras.ttl().as_secs()
        )
    });
    let body = format_loras(
        &model_name,
        model,
        discovered.as_deref(),
        cache_note.as_deref(),
        discovery_error.as_deref(),
    );
    Ok(CallToolResult::success(vec![ContentBlock::Text(
        TextContent::new(body),
    )]))
}

/// Render a LoRA listing for a tool response. Paths are shown in the exact
/// form this server will send them, so a client can copy them verbatim.
fn format_loras(
    model_name: &str,
    model: &ModelConfig,
    discovered: Option<&[LoraInfo]>,
    cache_note: Option<&str>,
    error: Option<&str>,
) -> String {
    let mut lines: Vec<String> = Vec::new();

    match discovered {
        Some([]) => lines.push(format!("No LoRAs are available to `{model_name}`.")),
        Some(loras) => {
            let mut sorted: Vec<&LoraInfo> = loras.iter().collect();
            sorted.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
            lines.push(format!("LoRAs available to `{model_name}` ({}):", sorted.len()));
            for l in sorted {
                let display = if l.name.trim().is_empty() {
                    file_stem(&l.path).to_string()
                } else {
                    l.name.clone()
                };
                let path = native::resolve_lora_path(model.lora_dir.as_deref(), &l.path);
                lines.push(format!("- {display}\n    path: {path}"));
            }
            lines.push(String::new());
            lines.push(
                "Apply one with `lora: [{\"path\": \"<path>\", \"multiplier\": 1.0}]`.".to_string(),
            );
        }
        None => lines.push(format!(
            "Live LoRA discovery for `{model_name}` failed: {}",
            error.unwrap_or("unknown error")
        )),
    }

    if model.default_loras.is_empty() {
        lines.push(format!(
            "`{model_name}` has no configured default LoRAs, so nothing is applied unless requested."
        ));
    } else {
        let names: Vec<String> = model
            .default_loras
            .iter()
            .map(|l| format!("{} ({})", file_stem(&l.path), l.multiplier))
            .collect();
        lines.push(format!(
            "Applied automatically to every generation on this model unless the call supplies `lora`: {}",
            names.join(", ")
        ));
    }

    if let Some(dir) = model.lora_dir.as_deref().filter(|d| !d.trim().is_empty()) {
        lines.push(format!("Relative LoRA paths resolve against `{dir}`."));
    }
    if let Some(note) = cache_note {
        lines.push(note.to_string());
    }
    lines.join("\n")
}

/// File stem of a path, for compact display (`/a/b-c.safetensors` -> `b-c`).
fn file_stem(path: &str) -> &str {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    file.rsplit_once('.').map(|(head, _)| head).unwrap_or(file)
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
fn build_native(args: &Value, explicit_strength: Option<f64>, model: &ModelConfig) -> Result<NativeParams> {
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

    native.lora = collect_loras(args, model);

    Ok(native)
}

/// Resolve the LoRA list for a request.
///
/// An explicit `lora` argument **replaces** the model's `default_loras` (it is
/// not merged — the caller is taking control), and `lora: []` means "none".
/// Every path — from the request or from config — is absolutized against the
/// model's `lora_dir`, because sd-server rejects the relative paths its own
/// discovery endpoint reports.
fn collect_loras(args: &Value, model: &ModelConfig) -> Option<Vec<native::Lora>> {
    let resolve = |path: &str| native::resolve_lora_path(model.lora_dir.as_deref(), path);

    let requested = args.get("lora").and_then(Value::as_array).map(|items| {
        items
            .iter()
            .filter_map(|l| {
                let path = l.get("path").and_then(Value::as_str).unwrap_or("");
                if path.trim().is_empty() {
                    return None;
                }
                Some(native::Lora {
                    path: resolve(path),
                    multiplier: l.get("multiplier").and_then(Value::as_f64).unwrap_or(1.0),
                    is_high_noise: l.get("is_high_noise").and_then(Value::as_bool),
                })
            })
            .collect::<Vec<_>>()
    });

    match requested {
        // Supplied (including an empty array): the request decides.
        Some(list) => (!list.is_empty()).then_some(list),
        None => {
            if model.default_loras.is_empty() {
                return None;
            }
            Some(
                model
                    .default_loras
                    .iter()
                    .map(|d| native::Lora {
                        path: resolve(&d.path),
                        multiplier: d.multiplier,
                        is_high_noise: d.is_high_noise,
                    })
                    .collect(),
            )
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model(dir: Option<&str>, defaults: &[(&str, f64)]) -> ModelConfig {
        ModelConfig {
            name: "m".into(),
            lora_dir: dir.map(str::to_string),
            default_loras: defaults
                .iter()
                .map(|(path, m)| native::Lora {
                    path: (*path).to_string(),
                    multiplier: *m,
                    is_high_noise: None,
                })
                .collect(),
            ..Default::default()
        }
    }

    fn paths(loras: &[native::Lora]) -> Vec<String> {
        loras.iter().map(|l| l.path.clone()).collect()
    }

    #[test]
    fn omitted_lora_uses_model_defaults_absolutized() {
        let m = model(Some("/loras"), &[("style.safetensors", 0.7)]);
        let got = collect_loras(&json!({}), &m).expect("defaults apply");
        assert_eq!(paths(&got), vec!["/loras/style.safetensors"]);
        assert_eq!(got[0].multiplier, 0.7);
    }

    #[test]
    fn request_lora_replaces_defaults() {
        let m = model(Some("/loras"), &[("style.safetensors", 0.7)]);
        let args = json!({"lora": [{"path": "/other/face.safetensors", "multiplier": 0.3}]});
        let got = collect_loras(&args, &m).expect("request list applies");
        assert_eq!(paths(&got), vec!["/other/face.safetensors"]);
        assert_eq!(got[0].multiplier, 0.3);
    }

    #[test]
    fn empty_request_lora_means_none() {
        let m = model(Some("/loras"), &[("style.safetensors", 0.7)]);
        assert!(collect_loras(&json!({"lora": []}), &m).is_none());
        // Entries with a blank path are dropped, leaving nothing behind.
        assert!(collect_loras(&json!({"lora": [{"path": "  "}]}), &m).is_none());
    }

    #[test]
    fn request_lora_paths_resolve_against_lora_dir() {
        let m = model(Some("/loras/"), &[("style.safetensors", 1.0)]);
        let args = json!({"lora": [{"path": "rel.safetensors"}, {"path": "/abs/x.safetensors"}]});
        let got = collect_loras(&args, &m).unwrap();
        assert_eq!(
            paths(&got),
            vec!["/loras/rel.safetensors", "/abs/x.safetensors"]
        );
    }

    #[test]
    fn no_defaults_and_no_lora_dir_yields_no_loras() {
        let m = model(None, &[]);
        assert!(collect_loras(&json!({}), &m).is_none());
        // Without a lora_dir a relative request path passes through untouched.
        let args = json!({"lora": [{"path": "rel.safetensors"}]});
        assert_eq!(paths(&collect_loras(&args, &m).unwrap()), vec!["rel.safetensors"]);
    }

    #[test]
    fn is_high_noise_round_trips_from_args_and_defaults() {
        let args = json!({"lora": [{"path": "/a.safetensors", "is_high_noise": true}]});
        let got = collect_loras(&args, &model(None, &[])).unwrap();
        assert_eq!(got[0].is_high_noise, Some(true));

        let mut m = model(Some("/loras"), &[("d.safetensors", 1.0)]);
        m.default_loras[0].is_high_noise = Some(false);
        let got = collect_loras(&json!({}), &m).unwrap();
        assert_eq!(got[0].is_high_noise, Some(false));
    }

    #[test]
    fn file_stem_display_names() {
        assert_eq!(file_stem("/a/b-c.safetensors"), "b-c");
        assert_eq!(file_stem(r"C:\loras\b-c.safetensors"), "b-c");
        assert_eq!(file_stem("a.b.safetensors"), "a.b");
        assert_eq!(file_stem("no_extension"), "no_extension");
    }
}
