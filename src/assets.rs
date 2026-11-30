//! Asset store: writes generated image bytes to disk and exposes them over
//! HTTP. The MCP tools return asset URLs (never base64) so the LLM context
//! stays clean.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// Persists generated images under a configurable directory and derives
/// public URLs for them.
#[derive(Debug, Clone)]
pub struct AssetStore {
    output_dir: PathBuf,
    asset_base_url: String,
    asset_prefix: String,
}

impl AssetStore {
    /// Create a store rooted at `output_dir`.
    pub fn new(output_dir: PathBuf, asset_base_url: String, asset_prefix: String) -> Result<Self> {
        std::fs::create_dir_all(&output_dir)
            .with_context(|| format!("failed to create output dir {}", output_dir.display()))?;
        Ok(Self {
            output_dir,
            asset_base_url: asset_base_url.trim_end_matches('/').to_string(),
            asset_prefix: normalize_prefix(&asset_prefix),
        })
    }

    /// Write image bytes with an auto-generated unique filename, returning the
    /// public URL.
    pub async fn store(&self, bytes: &[u8], extension: &str) -> Result<StoredAsset> {
        let ext = normalize_extension(extension);
        let filename = format!("{}.{}", uuid::Uuid::new_v4(), ext);
        let path = self.output_dir.join(&filename);
        tokio::fs::write(&path, bytes)
            .await
            .with_context(|| format!("failed to write asset {}", path.display()))?;
        let url = self.public_url(&filename);
        Ok(StoredAsset { filename, url })
    }

    /// The public URL for a stored filename.
    pub fn public_url(&self, filename: &str) -> String {
        if self.asset_base_url.is_empty() {
            // No public base configured; return a relative URL that clients can
            // resolve against wherever the MCP server is reachable.
            format!("{}/{}", self.asset_prefix, filename)
        } else {
            format!("{}{}/{}", self.asset_base_url, self.asset_prefix, filename)
        }
    }

    /// The directory that the HTTP asset server should serve.
    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// The URL path prefix under which assets are served.
    pub fn asset_prefix(&self) -> &str {
        &self.asset_prefix
    }
}

/// A stored asset.
#[derive(Debug, Clone)]
pub struct StoredAsset {
    pub filename: String,
    pub url: String,
}

fn normalize_prefix(prefix: &str) -> String {
    let trimmed = prefix.trim();
    if trimmed.is_empty() {
        "/assets".to_string()
    } else if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

fn normalize_extension(ext: &str) -> &str {
    match ext {
        "jpeg" | "jpg" => "jpg",
        "webp" => "webp",
        _ => "png",
    }
}
