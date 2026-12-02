//! Integration tests exercising the MCP server against a mock
//! OpenAI-compatible backend. These run without a live llama-swap.
//!
//! A mock backend serves `/v1/images/generations`, `/v1/images/edits` and
//! `/sdapi/v1/loras`, returning a tiny valid PNG. The MCP server is started
//! over streamable HTTP on an ephemeral port; tests drive it with raw JSON-RPC
//! over HTTP.

use axum::{
    Router,
    extract::{Multipart, Query},
    routing::{get, post},
};
use http::StatusCode;
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use sd_mcp_server::{
    assets::AssetStore,
    client::SdClient,
    config::Config,
    loras::LoraCache,
    native::Lora,
    server::SdMcpServer,
    tools::ToolContext,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tower_http::services::ServeDir;

/// A valid small PNG used as the mock backend's output. Generated at runtime
/// so every decoder (including the thumbnail path) accepts it.
fn mock_png() -> Vec<u8> {
    use image::ImageEncoder;
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([120, 160, 220]));
    let mut png = Vec::new();
    image::codecs::png::PngEncoder::new(&mut png)
        .write_image(img.as_raw(), 64, 64, image::ExtendedColorType::Rgb8)
        .unwrap();
    png
}

fn b64(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Extract the URL from a markdown inline-embed link of the form
/// `![alt](url)`, returning the first one found in `text`.
fn markdown_image_url(text: &str) -> Option<String> {
    let start = text.find("![")? + 2;
    let open = text[start..].find("](")? + start;
    let close = text[open + 2..].find(')')? + open + 2;
    Some(text[open + 2..close].to_string())
}

/// A mock backend recording the last generation / edit request body.
#[derive(Clone, Default)]
struct MockBackend {
    last_generation_prompt: Arc<Mutex<Option<String>>>,
    last_edit_prompt: Arc<Mutex<Option<String>>>,
    /// How many LoRA discovery requests arrived, and for which model. Used to
    /// prove the TTL cache suppresses repeat upstream calls.
    lora_requests: Arc<AtomicUsize>,
    last_lora_model: Arc<Mutex<Option<String>>>,
    /// When true, LoRA discovery fails the way llama-swap fails for a model it
    /// does not route (HTTP 404, `no router for requested model`).
    loras_unroutable: bool,
}

impl MockBackend {
    fn router(self) -> Router {
        let gen_state = self.clone();
        let edit_state = self.clone();
        let lora_state = self.clone();
        Router::new()
            .route("/v1/images/generations", post(move |body: axum::body::Bytes| {
                let s = gen_state.clone();
                async move {
                    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    *s.last_generation_prompt.lock().unwrap() =
                        v.get("prompt").and_then(|p| p.as_str()).map(|s| s.to_string());
                    let resp = json!({
                        "created": 123,
                        "output_format": "png",
                        "data": [{"b64_json": b64(&mock_png())}]
                    });
                    (StatusCode::OK, axum::Json(resp))
                }
            }))
            .route("/v1/images/edits", post(move |mut multipart: Multipart| {
                let s = edit_state.clone();
                async move {
                    let mut prompt = None;
                    while let Ok(Some(field)) = multipart.next_field().await {
                        if field.name() == Some("prompt") {
                            prompt = field.text().await.ok();
                        }
                    }
                    *s.last_edit_prompt.lock().unwrap() = prompt;
                    let resp = json!({
                        "created": 456,
                        "output_format": "png",
                        "data": [{"b64_json": b64(&mock_png())}]
                    });
                    (StatusCode::OK, axum::Json(resp))
                }
            }))
            .route(
                "/sdapi/v1/loras",
                get(move |Query(q): Query<HashMap<String, String>>| {
                    let s = lora_state.clone();
                    async move {
                        s.lora_requests.fetch_add(1, Ordering::SeqCst);
                        *s.last_lora_model.lock().unwrap() = q.get("model").cloned();
                        let (status, body) = if s.loras_unroutable {
                            (
                                StatusCode::NOT_FOUND,
                                json!({"error": {"message": "no router for requested model"}}),
                            )
                        } else {
                            // Relative paths, exactly like a real backend: the
                            // server under test must absolutize them.
                            (
                                StatusCode::OK,
                                json!([
                                    {"name": "Style A", "path": "style_a.safetensors", "display_path": "style_a.safetensors"},
                                    {"name": "Face B", "path": "nested/face_b.safetensors", "display_path": "nested/face_b.safetensors"}
                                ]),
                            )
                        };
                        (status, axum::Json(body))
                    }
                }),
            )
            .route("/health", get(|| async { "ok" }))
    }
}

/// Build an MCP server + asset store rooted in a temp dir.
fn make_context(temp: &std::path::Path) -> ToolContext {
    let config = Config {
        base_url: "http://127.0.0.1:9".to_string(), // replaced by mock addr
        output_dir: temp.join("outputs"),
        asset_base_url: "http://127.0.0.1:9".to_string(),
        asset_prefix: "/assets".to_string(),
        default_model: "qwen-image-2.1-turbo".to_string(),
        models: vec![
            sd_mcp_server::config::ModelConfig {
                name: "qwen-image-2.1-turbo".to_string(),
                aliases: vec!["dall-e-3".to_string()],
                supports_edit: true,
                default_size: Some("512x512".to_string()),
                default_format: Some("png".to_string()),
                native_defaults: json!({"sample_params": {"sample_steps": 8}}),
                description: None,
                lora_dir: Some("/data/loras/qwen".to_string()),
                default_loras: vec![Lora {
                    path: "style_a.safetensors".to_string(),
                    multiplier: 0.7,
                    is_high_noise: None,
                }],
            },
            sd_mcp_server::config::ModelConfig {
                name: "z-image-turbo".to_string(),
                aliases: vec![],
                supports_edit: false,
                default_size: None,
                default_format: None,
                native_defaults: Value::Null,
                description: None,
                ..Default::default()
            },
        ],
        ..Config::default()
    };
    let client = SdClient::new(&config).expect("client");
    let assets = AssetStore::new(
        config.output_dir.clone(),
        config.asset_base_url.clone(),
        config.asset_prefix.clone(),
    )
    .expect("asset store");
    ToolContext {
        config,
        client,
        assets,
        loras: Arc::new(LoraCache::new(Duration::from_secs(60))),
    }
}

/// Start the mock backend and return its base URL.
async fn start_mock() -> (MockBackend, String) {
    start_mock_with(MockBackend::default()).await
}

/// Start a specifically configured mock backend and return its base URL.
async fn start_mock_with(backend: MockBackend) -> (MockBackend, String) {
    let router = backend.clone().router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    (backend, format!("http://{}", addr))
}

/// Start the MCP server and return its base URL. The asset base URL is set
/// to the MCP server itself so returned asset URLs are fetchable.
async fn start_mcp(temp: &std::path::Path, upstream: &str) -> String {
    let mut config = make_context(temp);
    config.config.base_url = upstream.to_string();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let mcp_base = format!("http://{}", addr);

    // asset_base_url points at the MCP server itself so URLs are fetchable.
    config.config.asset_base_url = mcp_base.clone();
    let ctx = ToolContext {
        config: config.config.clone(),
        client: SdClient::new(&config.config).unwrap(),
        assets: AssetStore::new(
            config.config.output_dir.clone(),
            config.config.asset_base_url.clone(),
            config.config.asset_prefix.clone(),
        )
        .unwrap(),
        loras: config.loras.clone(),
    };
    let mcp_service: StreamableHttpService<SdMcpServer, LocalSessionManager> =
        StreamableHttpService::new(
            {
                let ctx = ctx.clone();
                move || Ok(SdMcpServer::new(ctx.clone()))
            },
            Default::default(),
            StreamableHttpServerConfig::default()
                .with_json_response(true)
                .with_legacy_session_mode(false),
        );

    let asset_dir = ctx.assets.output_dir().to_path_buf();
    let router = Router::new()
        .nest_service("/mcp", mcp_service)
        .nest_service("/assets", ServeDir::new(asset_dir))
        .route("/health", get(|| async { "ok" }));

    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    mcp_base
}

/// Send one JSON-RPC request over streamable HTTP and return the result JSON.
async fn rpc(base: &str, request: Value) -> Value {
    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{base}/mcp"))
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .json(&request)
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let body = resp.bytes().await.unwrap();
    assert!(status.is_success(), "HTTP {status}: {}", String::from_utf8_lossy(&body));
    let text = String::from_utf8_lossy(&body);
    // Streamable HTTP may return SSE lines; parse the first JSON object.
    let json_str = text
        .lines()
        .find(|l| l.trim_start().starts_with('{'))
        .unwrap_or(&text);
    serde_json::from_str(json_str.trim_start_matches("data: ")).unwrap()
}

#[tokio::test]
async fn initialize_and_list_tools() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    let init = rpc(&base, json!({
        "jsonrpc":"2.0","id":1,"method":"initialize",
        "params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"1"}}
    })).await;
    assert!(init["result"]["capabilities"]["tools"].is_object());

    let list = rpc(&base, json!({
        "jsonrpc":"2.0","id":2,"method":"tools/list","params":{}
    })).await;
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"generate_image"));
    assert!(names.contains(&"edit_image"));
    assert!(names.contains(&"list_models"));
    assert!(names.contains(&"list_loras"));
    drop(mock);
}

#[tokio::test]
async fn generate_image_end_to_end() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    let call = rpc(&base, json!({
        "jsonrpc":"2.0","id":3,"method":"tools/call",
        "params":{"name":"generate_image","arguments":{"prompt":"a cat","model":"qwen-image-2.1-turbo"}}
    })).await;
    assert_eq!(call["result"]["isError"], false, "{call}");

    let text = call["result"]["content"][0]["text"].as_str().unwrap().to_string();
    assert!(text.contains("Generated 1 image(s)"), "{text}");
    // The prompt is echoed back in the summary text block.
    assert!(text.contains("Prompt: a cat"), "{text}");
    // A markdown inline-embed link is present; extract the URL from it.
    let url = markdown_image_url(&text).expect("expected a markdown image embed");

    // The asset must be fetchable from the MCP server.
    let client = reqwest::Client::new();
    let img = client.get(&url).send().await.unwrap();
    assert!(img.status().is_success());
    let bytes = img.bytes().await.unwrap();
    assert_eq!(bytes.as_ref(), mock_png().as_slice());

    // An inline image block (full-resolution JPEG preview) should be present
    // for terminal previews.
    let inline = call["result"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["type"] == "image");
    let inline = inline.expect("expected an inline image block");
    assert_eq!(inline["mimeType"], "image/jpeg");
    let b64 = inline["data"].as_str().unwrap();
    // Decode and confirm it is a JPEG (magic bytes).
    use base64::Engine;
    let decoded = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
    assert_eq!(&decoded[..2], &[0xff, 0xd8]);

    // The backend received the prompt (with native defaults embedded).
    let prompt = mock.last_generation_prompt.lock().unwrap().clone().unwrap();
    assert!(prompt.contains("a cat"), "{prompt}");
    assert!(prompt.contains("sample_steps"), "{prompt}");
    drop(mock);
}

#[tokio::test]
async fn edit_image_end_to_end() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    // First generate a source image to get a real asset URL.
    let gen = rpc(&base, json!({
        "jsonrpc":"2.0","id":4,"method":"tools/call",
        "params":{"name":"generate_image","arguments":{"prompt":"a cat","model":"qwen-image-2.1-turbo"}}
    })).await;
    let src_url = markdown_image_url(gen["result"]["content"][0]["text"].as_str().unwrap())
        .expect("expected a markdown image embed");

    // Now edit it, passing the asset URL as the source image.
    let edit = rpc(&base, json!({
        "jsonrpc":"2.0","id":5,"method":"tools/call",
        "params":{"name":"edit_image","arguments":{
            "prompt":"make it a dog","model":"qwen-image-2.1-turbo","image": src_url
        }}
    })).await;
    assert_eq!(edit["result"]["isError"], false, "{edit}");

    let text = edit["result"]["content"][0]["text"].as_str().unwrap().to_string();
    assert!(text.contains("Generated 1 image(s)"), "{text}");
    // The edit prompt is echoed back.
    assert!(text.contains("Prompt: make it a dog"), "{text}");
    let out_url = markdown_image_url(&text).expect("expected a markdown image embed");

    let client = reqwest::Client::new();
    let img = client.get(&out_url).send().await.unwrap();
    assert!(img.status().is_success());

    // Backend received the edit prompt.
    let prompt = mock.last_edit_prompt.lock().unwrap().clone().unwrap();
    assert!(prompt.contains("make it a dog"), "{prompt}");
    drop(mock);
}

#[tokio::test]
async fn edit_rejected_for_non_edit_model() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    let edit = rpc(&base, json!({
        "jsonrpc":"2.0","id":6,"method":"tools/call",
        "params":{"name":"edit_image","arguments":{
            "prompt":"x","model":"z-image-turbo","image":"http://example.com/a.png"
        }}
    })).await;
    assert_eq!(edit["result"]["isError"], true, "{edit}");
    let text = edit["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("does not support image editing"), "{text}");
    drop(mock);
}

#[tokio::test]
async fn list_models_tool() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    let call = rpc(&base, json!({
        "jsonrpc":"2.0","id":7,"method":"tools/call",
        "params":{"name":"list_models","arguments":{}}
    })).await;
    assert_eq!(call["result"]["isError"], false, "{call}");
    let text = call["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("qwen-image-2.1-turbo"), "{text}");
    assert!(text.contains("z-image-turbo"), "{text}");
    // Default LoRAs are advertised here so a client learns they exist without
    // paying a discovery round-trip.
    assert!(text.contains("default loras: style_a (0.7)"), "{text}");
    drop(mock);
}

#[tokio::test]
async fn list_loras_reports_absolute_paths_and_caches() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    let call = rpc(&base, json!({
        "jsonrpc":"2.0","id":8,"method":"tools/call",
        "params":{"name":"list_loras","arguments":{"model":"qwen-image-2.1-turbo"}}
    })).await;
    assert_eq!(call["result"]["isError"], false, "{call}");
    let text = call["result"]["content"][0]["text"].as_str().unwrap().to_string();

    // Reported names, and paths absolutized against the model's lora_dir —
    // sd-server rejects the relative form the backend actually returns.
    assert!(text.contains("Style A"), "{text}");
    assert!(
        text.contains("path: /data/loras/qwen/style_a.safetensors"),
        "{text}"
    );
    assert!(
        text.contains("path: /data/loras/qwen/nested/face_b.safetensors"),
        "{text}"
    );
    // The configured defaults are called out.
    assert!(text.contains("style_a (0.7)"), "{text}");
    assert_eq!(mock.last_lora_model.lock().unwrap().as_deref(), Some("qwen-image-2.1-turbo"));
    assert_eq!(mock.lora_requests.load(Ordering::SeqCst), 1);

    // A second call is served from the cache.
    let again = rpc(&base, json!({
        "jsonrpc":"2.0","id":9,"method":"tools/call",
        "params":{"name":"list_loras","arguments":{"model":"qwen-image-2.1-turbo"}}
    })).await;
    assert_eq!(again["result"]["isError"], false, "{again}");
    assert!(
        again["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("cache"),
        "{}",
        again
    );
    assert_eq!(mock.lora_requests.load(Ordering::SeqCst), 1, "cached call must not hit upstream");

    // refresh:true bypasses the cache.
    let refreshed = rpc(&base, json!({
        "jsonrpc":"2.0","id":10,"method":"tools/call",
        "params":{"name":"list_loras","arguments":{"model":"qwen-image-2.1-turbo","refresh":true}}
    })).await;
    assert_eq!(refreshed["result"]["isError"], false, "{refreshed}");
    assert_eq!(mock.lora_requests.load(Ordering::SeqCst), 2, "refresh must hit upstream");

    drop(mock);
}

#[tokio::test]
async fn list_loras_falls_back_to_config_when_model_is_unroutable() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock_with(MockBackend {
        loras_unroutable: true,
        ..Default::default()
    })
    .await;
    let base = start_mcp(temp.path(), &mock_url).await;

    // A 404 from the front door is reported, not raised: the tool still tells
    // the client what it can use.
    let call = rpc(&base, json!({
        "jsonrpc":"2.0","id":11,"method":"tools/call",
        "params":{"name":"list_loras","arguments":{"model":"qwen-image-2.1-turbo"}}
    })).await;
    assert_eq!(call["result"]["isError"], false, "{call}");
    let text = call["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("discovery"), "{text}");
    assert!(text.contains("no router for requested model"), "{text}");
    assert!(text.contains("style_a (0.7)"), "{text}");
    drop(mock);
}

#[tokio::test]
async fn generate_applies_default_loras_and_request_replaces_them() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    // No `lora` argument: the model's default_loras apply, absolutized.
    rpc(&base, json!({
        "jsonrpc":"2.0","id":12,"method":"tools/call",
        "params":{"name":"generate_image","arguments":{"prompt":"bare","model":"qwen-image-2.1-turbo"}}
    })).await;
    let prompt = mock.last_generation_prompt.lock().unwrap().clone().unwrap();
    assert!(
        prompt.contains(r#""path":"/data/loras/qwen/style_a.safetensors""#),
        "{prompt}"
    );
    assert!(prompt.contains("0.7"), "{prompt}");

    // Explicit `lora` replaces the defaults rather than adding to them.
    rpc(&base, json!({
        "jsonrpc":"2.0","id":13,"method":"tools/call",
        "params":{"name":"generate_image","arguments":{
            "prompt":"chosen","model":"qwen-image-2.1-turbo",
            "lora":[{"path":"/abs/chosen.safetensors","multiplier":0.25}]
        }}
    })).await;
    let prompt = mock.last_generation_prompt.lock().unwrap().clone().unwrap();
    assert!(prompt.contains("/abs/chosen.safetensors"), "{prompt}");
    assert!(!prompt.contains("style_a"), "defaults must not leak in: {prompt}");

    drop(mock);
}

#[tokio::test]
async fn generate_image_edit_shares_lora_handling() {
    let temp = tempfile::tempdir().unwrap();
    let (mock, mock_url) = start_mock().await;
    let base = start_mcp(temp.path(), &mock_url).await;

    let gen = rpc(&base, json!({
        "jsonrpc":"2.0","id":14,"method":"tools/call",
        "params":{"name":"generate_image","arguments":{"prompt":"src","model":"qwen-image-2.1-turbo"}}
    })).await;
    let src_url = markdown_image_url(gen["result"]["content"][0]["text"].as_str().unwrap())
        .expect("expected a markdown image embed");

    // An edit that opts out of LoRAs entirely must send none, even though the
    // model declares defaults.
    let edit = rpc(&base, json!({
        "jsonrpc":"2.0","id":15,"method":"tools/call",
        "params":{"name":"edit_image","arguments":{
            "prompt":"plain pass","model":"qwen-image-2.1-turbo","image":src_url,"lora":[]
        }}
    })).await;
    assert_eq!(edit["result"]["isError"], false, "{edit}");
    let prompt = mock.last_edit_prompt.lock().unwrap().clone().unwrap();
    assert!(!prompt.contains("\"lora\""), "lora: [] must send no LoRAs: {prompt}");

    // Without `lora`, the edit gets the defaults like any other request.
    rpc(&base, json!({
        "jsonrpc":"2.0","id":16,"method":"tools/call",
        "params":{"name":"edit_image","arguments":{
            "prompt":"with loras","model":"qwen-image-2.1-turbo","image":src_url
        }}
    })).await;
    let prompt = mock.last_edit_prompt.lock().unwrap().clone().unwrap();
    assert!(prompt.contains("/data/loras/qwen/style_a.safetensors"), "{prompt}");

    drop(mock);
}


