//! sd-mcp-server: an MCP proxy between MCP clients and stable-diffusion.cpp.
//!
//! Exposes two HTTP surfaces on one port:
//!   - `/mcp`      — the MCP streamable HTTP endpoint
//!   - `/assets/*` — static serving of generated images
//!
//! Configuration is loaded from a YAML file (path via `--config` or the
//! `SD_MCP_CONFIG` env var).

use sd_mcp_server::{
    assets::AssetStore,
    client::SdClient,
    config::Config,
    loras::LoraCache,
    server::SdMcpServer,
    tools::ToolContext,
};

use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use clap::Parser;
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use tokio_util::sync::CancellationToken;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use tracing::info;

/// Command-line arguments.
#[derive(Parser, Debug)]
#[command(author, version, about = "MCP proxy for stable-diffusion.cpp via OpenAI-compatible endpoints")]
struct Args {
    /// Path to the YAML config file.
    #[arg(long, env = "SD_MCP_CONFIG", default_value = "/data/config.yaml")]
    config: PathBuf,

    /// Bind address (overrides config if set).
    #[arg(long, env = "SD_MCP_BIND")]
    bind: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "sd_mcp_server=info,tower_http=info".into()),
        )
        .init();

    let args = Args::parse();
    let config = Config::load(&args.config)?;
    info!(base_url = %config.base_url, models = config.models.len(), "loaded config");
    // Take these before `config` is moved into the tool context.
    let allowed_hosts = config.allowed_hosts.clone();
    let lora_cache_ttl = Duration::from_secs(config.lora_cache_ttl_secs);

    let client = SdClient::new(&config)?;
    let assets = AssetStore::new(
        config.output_dir.clone(),
        config.asset_base_url.clone(),
        config.asset_prefix.clone(),
    )?;
    let ctx = ToolContext {
        config,
        client,
        assets,
        // Shared across sessions so LoRA discovery is paid once per TTL, not
        // once per MCP client.
        loras: Arc::new(LoraCache::new(lora_cache_ttl)),
    };

    let bind_addr: SocketAddr = match args.bind {
        Some(b) => b.parse().context("invalid --bind address")?,
        None => "0.0.0.0:8080".parse().expect("valid default bind"),
    };

    let cancellation = CancellationToken::new();
    let mcp_config = StreamableHttpServerConfig::default()
        .with_json_response(true)
        .with_legacy_session_mode(false)
        .with_cancellation_token(cancellation.clone());
    // An empty `allowed_hosts` disables Host validation (any Host accepted).
    let mcp_config = if allowed_hosts.is_empty() {
        mcp_config.disable_allowed_hosts()
    } else {
        info!(hosts = ?allowed_hosts, "allowed hosts");
        mcp_config.with_allowed_hosts(allowed_hosts)
    };

    // The MCP service factory creates a fresh server per session.
    let mcp_service: StreamableHttpService<SdMcpServer, LocalSessionManager> =
        StreamableHttpService::new(
            {
                let ctx = ctx.clone();
                move || Ok(SdMcpServer::new(ctx.clone()))
            },
            Default::default(),
            mcp_config,
        );

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    // Asset server rooted at the output dir. ServeDir handles path traversal.
    let asset_dir = ctx.assets.output_dir().to_path_buf();
    let asset_prefix = ctx.assets.asset_prefix().to_string();
    let serve_dir = ServeDir::new(asset_dir);

    let router = axum::Router::new()
        .nest_service("/mcp", mcp_service)
        .nest_service(&asset_prefix, serve_dir)
        .route("/health", axum::routing::get(health))
        .layer(cors);

    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("failed to bind {bind_addr}"))?;
    info!(addr = %bind_addr, "listening");

    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            cancellation.cancelled_owned().await;
        })
        .await
        .context("HTTP server error")?;

    Ok(())
}

async fn health() -> &'static str {
    "ok"
}
