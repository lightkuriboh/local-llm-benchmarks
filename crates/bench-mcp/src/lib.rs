pub mod client;
pub mod server;

pub use client::{McpClient, McpToolDescriptor};
pub use server::{run_stdio_mcp_server, McpBenchmarkBackend};
