//! The MCP `ServerHandler` implementation, wiring tools to the HTTP backend.

use std::sync::Arc;

use rmcp::{
    ErrorData as McpError,
    RoleServer,
    ServerHandler,
    model::{
        CallToolResponse, ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig,
        Tool,
    },
    service::RequestContext,
};

use crate::tools::{ToolContext, call_tool, tools};

/// The MCP server that proxies image generation/editing to sd.cpp.
#[derive(Debug, Clone)]
pub struct SdMcpServer {
    ctx: Arc<ToolContext>,
}

impl SdMcpServer {
    /// Create a new server from a shared tool context.
    pub fn new(ctx: ToolContext) -> Self {
        Self {
            ctx: Arc::new(ctx),
        }
    }

    fn tool_list(&self) -> Vec<Tool> {
        tools(&self.ctx)
    }

    fn find_tool(&self, name: &str) -> Option<Tool> {
        self.tool_list().into_iter().find(|t| t.name == name)
    }
}

impl ServerHandler for SdMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions(
                "Generate and edit images via a stable-diffusion.cpp backend. \
                 Results return asset URLs (never base64) that clients can fetch. \
                 Each model may offer LoRA adapters: call list_loras to see their \
                 `path` values, and omit the `lora` argument to use a model's \
                 configured defaults.",
            )
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.find_tool(name)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult {
            tools: self.tool_list(),
            ..Default::default()
        })
    }

    fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> impl std::future::Future<Output = Result<CallToolResponse, McpError>> + Send + '_ {
        let name = request.name.to_string();
        let args = serde_json::Value::Object(request.arguments.unwrap_or_default());
        let ctx = self.ctx.clone();
        async move {
            match call_tool(&ctx, &name, args).await {
                Ok(result) => Ok(CallToolResponse::Complete(result)),
                Err(e) => Ok(CallToolResponse::Complete(
                    rmcp::model::CallToolResult::error(vec![rmcp::model::ContentBlock::text(
                        format!("{name}: {e}"),
                    )]),
                )),
            }
        }
    }
}
