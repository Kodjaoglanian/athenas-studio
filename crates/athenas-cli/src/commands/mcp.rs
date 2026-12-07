use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use athenas_core::AppConfig;
use athenas_server::mcp::{handle_mcp_request, JsonRpcRequest, JsonRpcResponse, McpContext};

/// Run Athenas Studio as an MCP (Model Context Protocol) server over stdio.
///
/// All protocol messages use newline-delimited JSON-RPC 2.0 on stdin/stdout;
/// diagnostic logs are written strictly to stderr.
pub async fn run(url: Option<String>, api_key: Option<String>) -> anyhow::Result<()> {
    let config = AppConfig::load().unwrap_or_default();

    let base_url = url.unwrap_or_else(|| {
        let host = if config.server.default_host == "0.0.0.0"
            || config.server.default_host == "::"
            || config.server.default_host.is_empty()
        {
            "127.0.0.1"
        } else {
            config.server.default_host.as_str()
        };
        format!("http://{}:{}", host, config.server.default_port)
    });

    let resolved_key = api_key
        .or_else(|| std::env::var("ATHENAS_API_KEY").ok())
        .or_else(read_saved_tui_api_key);

    let client = reqwest::Client::builder()
        .read_timeout(std::time::Duration::from_secs(600))
        .connect_timeout(std::time::Duration::from_secs(5))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let ctx = McpContext::Remote {
        base_url,
        api_key: resolved_key,
        client,
    };

    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = match serde_json::from_str::<JsonRpcRequest>(trimmed) {
            Ok(req) => handle_mcp_request(req, &ctx).await,
            Err(e) => Some(JsonRpcResponse::err(
                serde_json::Value::Null,
                -32700,
                format!("Parse error: {}", e),
            )),
        };

        if let Some(resp) = response {
            let encoded = serde_json::to_string(&resp)?;
            stdout.write_all(encoded.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
    }

    Ok(())
}

fn read_saved_tui_api_key() -> Option<String> {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()?;
    let path = std::path::PathBuf::from(home)
        .join(".athenas")
        .join("tui_key.json");
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).ok()?;
    parsed
        .get("key")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
}
