//! sd-mcp-server: an MCP proxy between MCP clients and stable-diffusion.cpp.
//!
//! Exposes two HTTP surfaces on one port:
//!   - `/mcp`      — the MCP streamable HTTP endpoint
//!   - `/assets/*` — static serving of generated images
//!
//! The crate is structured as a library so integration tests can drive the
//! server against a mock OpenAI-compatible backend.

pub mod assets;
pub mod client;
pub mod config;
pub mod loras;
pub mod native;
pub mod server;
pub mod thumbnail;
pub mod tools;
