//! Model Context Protocol (MCP) JSON-RPC 2.0 server implementation.
//!
//! Shared by both:
//! - Streamable HTTP transport (`POST /mcp` and `POST /v1/mcp` in `athenas-server`)
//! - Stdio transport (`athenas mcp` in `athenas-cli`)
//!
//! Exposes Athenas Studio's hardware telemetry, local model registry,
//! memory estimator, live server model lifecycle (load/unload/default),
//! per-model profiles, and local inference (`chat_completion`) as standard
//! MCP tools, resources, and prompts.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use athenas_core::{
    AppConfig, HardwareDetector, InferenceConfig, ModelProfile, ModelProfileStore, ModelRegistry,
};
use athenas_inference::{BackendFactory, ChatMessage, ChatRequest, ModelLoadConfig};

use crate::model_manager::SharedModelManager;

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Clone, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    pub jsonrpc: Option<String>,
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcResponse {
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// Execution context for MCP requests: either in-process inside `athenas-server`
/// (HTTP `/mcp`) or remote over HTTP + local disk (`athenas mcp` stdio).
pub enum McpContext {
    InProcess {
        model_manager: SharedModelManager,
        inference_defaults: InferenceConfig,
        auto_install_deps: bool,
    },
    Remote {
        base_url: String,
        api_key: Option<String>,
        client: reqwest::Client,
    },
}

/// Handle a single MCP JSON-RPC 2.0 request.
/// Returns `None` for notifications (messages without an `id`, such as
/// `notifications/initialized`).
pub async fn handle_mcp_request(req: JsonRpcRequest, ctx: &McpContext) -> Option<JsonRpcResponse> {
    // Notifications have no `id` and must not receive a JSON-RPC response.
    if req.method.starts_with("notifications/") || req.id.is_none() {
        return None;
    }
    let id = req.id.unwrap_or(Value::Null);

    match req.method.as_str() {
        "initialize" => Some(JsonRpcResponse::ok(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "prompts": {},
                },
                "serverInfo": {
                    "name": "athenas-studio",
                    "version": env!("CARGO_PKG_VERSION"),
                },
            }),
        )),
        "ping" => Some(JsonRpcResponse::ok(id, json!({}))),
        "tools/list" => Some(JsonRpcResponse::ok(id, json!({ "tools": list_tools() }))),
        "tools/call" => {
            let params = req.params.unwrap_or_else(|| json!({}));
            let name = match params.get("name").and_then(|v| v.as_str()) {
                Some(n) => n,
                None => {
                    return Some(JsonRpcResponse::err(
                        id,
                        -32602,
                        "Missing required 'name' parameter in tools/call",
                    ));
                }
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let (text, is_error) = match execute_tool(name, &args, ctx).await {
                Ok(val) => {
                    let pretty =
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    (pretty, false)
                }
                Err(msg) => (msg, true),
            };
            Some(JsonRpcResponse::ok(
                id,
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_error,
                }),
            ))
        }
        "resources/list" => Some(JsonRpcResponse::ok(
            id,
            json!({ "resources": list_resources() }),
        )),
        "resources/read" => {
            let params = req.params.unwrap_or_else(|| json!({}));
            let uri = match params.get("uri").and_then(|v| v.as_str()) {
                Some(u) => u,
                None => {
                    return Some(JsonRpcResponse::err(
                        id,
                        -32602,
                        "Missing required 'uri' parameter in resources/read",
                    ));
                }
            };
            match read_resource(uri, ctx).await {
                Ok(val) => {
                    let text =
                        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
                    Some(JsonRpcResponse::ok(
                        id,
                        json!({
                            "contents": [{
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": text,
                            }]
                        }),
                    ))
                }
                Err(msg) => Some(JsonRpcResponse::err(id, -32602, msg)),
            }
        }
        "prompts/list" => Some(JsonRpcResponse::ok(
            id,
            json!({ "prompts": list_prompts() }),
        )),
        "prompts/get" => {
            let params = req.params.unwrap_or_else(|| json!({}));
            let name = match params.get("name").and_then(|v| v.as_str()) {
                Some(n) => n,
                None => {
                    return Some(JsonRpcResponse::err(
                        id,
                        -32602,
                        "Missing required 'name' parameter in prompts/get",
                    ));
                }
            };
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match get_prompt(name, &args) {
                Some(prompt_val) => Some(JsonRpcResponse::ok(id, prompt_val)),
                None => Some(JsonRpcResponse::err(
                    id,
                    -32602,
                    format!("Unknown prompt: {}", name),
                )),
            }
        }
        other => Some(JsonRpcResponse::err(
            id,
            -32601,
            format!("Method not found: {}", other),
        )),
    }
}

pub fn list_tools() -> Vec<Value> {
    vec![
        json!({
            "name": "get_hardware_info",
            "description": "Detect local CPU threads, available/total RAM, GPUs (including unified APU VRAM+GTT memory), and available GPU backends (CUDA, ROCm, Vulkan, Metal).",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "list_local_models",
            "description": "List all downloaded local models (GGUF and ONNX) in Athenas Studio's models directory with size, architecture, quantization, and file path.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "estimate_model_memory",
            "description": "Estimate RAM and VRAM footprint for loading a local model with given context_size and gpu_layers, and check whether it fits in available hardware memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_path": {
                        "type": "string",
                        "description": "Absolute path or local model name/ID"
                    },
                    "context_size": {
                        "type": "integer",
                        "description": "Context window in tokens (default: 4096)"
                    },
                    "gpu_layers": {
                        "type": "integer",
                        "description": "GPU layers to offload (-1 = all, 0 = CPU only; default: -1)"
                    }
                },
                "required": ["model_path"]
            }
        }),
        json!({
            "name": "get_server_status",
            "description": "Inspect running Athenas API server status, loaded models, default model ID, and active backends.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }),
        json!({
            "name": "load_model",
            "description": "Load a local model into the Athenas API server at runtime.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_path": {
                        "type": "string",
                        "description": "Path to a local GGUF/ONNX model file"
                    },
                    "gpu_layers": {
                        "type": "integer",
                        "description": "Optional GPU layers override (-1 = all)"
                    },
                    "context_size": {
                        "type": "integer",
                        "description": "Optional context size override"
                    },
                    "set_default": {
                        "type": "boolean",
                        "description": "Set newly loaded model as the default model"
                    },
                    "force": {
                        "type": "boolean",
                        "description": "Bypass pre-flight RAM check"
                    }
                },
                "required": ["model_path"]
            }
        }),
        json!({
            "name": "unload_model",
            "description": "Unload a currently loaded model from the Athenas API server by model_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "ID of the loaded model to unload"
                    }
                },
                "required": ["model_id"]
            }
        }),
        json!({
            "name": "set_default_model",
            "description": "Set which loaded model handles requests that omit the 'model' field.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "ID of the loaded model to set as default"
                    }
                },
                "required": ["model_id"]
            }
        }),
        json!({
            "name": "get_model_profile",
            "description": "Read the persisted per-model profile (~/.athenas/profiles/<id>.toml) and effective resolved settings for a model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "Model ID, filename, or path"
                    }
                },
                "required": ["model_id"]
            }
        }),
        json!({
            "name": "update_model_profile",
            "description": "Update per-model settings (sampling & reasoning_enabled hot-apply immediately; load/allocation params such as context_size, kv_cache_type, load_mode, lazy_mode, spec_mode, moe_offload, moe_cpu_layers, moe_cache_mib, moe_cache_cpu_share apply on next reload).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": {
                        "type": "string",
                        "description": "Model ID, filename, or path"
                    },
                    "patch": {
                        "type": "object",
                        "description": "Partial ModelProfile JSON object (e.g. temperature, context_size, kv_cache_type, load_mode, lazy_mode, spec_mode, moe_offload, moe_cpu_layers, moe_cache_mib)"
                    }
                },
                "required": ["model_id", "patch"]
            }
        }),
        json!({
            "name": "chat_completion",
            "description": "Run a chat completion against a locally loaded model in Athenas Studio (useful for delegating local subtasks).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "User prompt to send to the local model"
                    },
                    "system": {
                        "type": "string",
                        "description": "Optional system prompt"
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional loaded model ID (defaults to server default model)"
                    },
                    "temperature": {
                        "type": "number",
                        "description": "Optional sampling temperature"
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": "Optional max tokens to generate"
                    }
                },
                "required": ["prompt"]
            }
        }),
    ]
}

pub fn list_resources() -> Vec<Value> {
    vec![
        json!({
            "uri": "athenas://hardware",
            "name": "Local Hardware Info",
            "description": "Live snapshot of CPU, RAM, GPUs, and unified VRAM+GTT memory.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "athenas://config",
            "name": "Athenas Configuration",
            "description": "Current ~/.athenas/config.toml (sanitized, secrets omitted).",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "athenas://models/local",
            "name": "Local Model Registry",
            "description": "All GGUF/ONNX models downloaded in ~/.athenas/models.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "athenas://models/loaded",
            "name": "Loaded Server Models",
            "description": "Models currently loaded in the running Athenas API server.",
            "mimeType": "application/json"
        }),
    ]
}

pub fn list_prompts() -> Vec<Value> {
    vec![
        json!({
            "name": "optimize_model_for_hardware",
            "description": "Inspect local hardware and a target model, then recommend optimal kv_cache_type, load_mode, lazy_mode, moe_offload, context_size, and spec_mode settings.",
            "arguments": [
                {
                    "name": "model_name",
                    "description": "Optional model name or path to optimize",
                    "required": false
                }
            ]
        }),
        json!({
            "name": "diagnose_performance",
            "description": "Check hardware, loaded models, and profiles to diagnose slow inference or OOM issues on the local Athenas server.",
            "arguments": []
        }),
    ]
}

fn get_prompt(name: &str, args: &Value) -> Option<Value> {
    match name {
        "optimize_model_for_hardware" => {
            let model_hint = args
                .get("model_name")
                .and_then(|v| v.as_str())
                .unwrap_or("the largest local model");
            Some(json!({
                "description": "Optimize Athenas Studio inference settings for local hardware",
                "messages": [{
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": format!(
                            "Call `get_hardware_info` and `list_local_models`, then call `estimate_model_memory` for {}. \
                             Recommend concrete settings (`context_size`, `kv_cache_type`, `load_mode`, `lazy_mode`, \
                             `moe_offload`, `moe_cpu_layers`, `moe_cache_mib`, `spec_mode`) and offer to apply them \
                             via `update_model_profile`.",
                            model_hint
                        )
                    }
                }]
            }))
        }
        "diagnose_performance" => Some(json!({
            "description": "Diagnose local LLM speed and memory usage in Athenas Studio",
            "messages": [{
                "role": "user",
                "content": {
                    "type": "text",
                    "text": "Call `get_hardware_info` and `get_server_status`, inspect the active model's profile with \
                             `get_model_profile`, and identify any bottlenecks (CPU fallback, oversized context, \
                             unquantized KV cache, or missing MoE/NVMe settings)."
                }
            }]
        })),
        _ => None,
    }
}

async fn read_resource(uri: &str, ctx: &McpContext) -> Result<Value, String> {
    match uri {
        "athenas://hardware" => execute_tool("get_hardware_info", &json!({}), ctx).await,
        "athenas://models/local" => execute_tool("list_local_models", &json!({}), ctx).await,
        "athenas://models/loaded" => execute_tool("get_server_status", &json!({}), ctx).await,
        "athenas://config" => {
            let mut cfg = AppConfig::load().unwrap_or_default();
            // Never leak secrets over MCP
            cfg.huggingface.token = None;
            serde_json::to_value(&cfg).map_err(|e| format!("Failed to serialize config: {}", e))
        }
        other => Err(format!("Unknown resource URI: {}", other)),
    }
}

fn apply_remote_auth(
    builder: reqwest::RequestBuilder,
    api_key: &Option<String>,
) -> reqwest::RequestBuilder {
    if let Some(ref key) = api_key {
        if !key.is_empty() {
            return builder.header("Authorization", format!("Bearer {}", key));
        }
    }
    builder
}

async fn execute_tool(name: &str, args: &Value, ctx: &McpContext) -> Result<Value, String> {
    match name {
        "get_hardware_info" => {
            let hw = tokio::task::spawn_blocking(HardwareDetector::detect)
                .await
                .map_err(|e| format!("Hardware detection task failed: {}", e))?
                .map_err(|e| format!("Hardware detection failed: {}", e))?;
            serde_json::to_value(&hw).map_err(|e| format!("Serialization error: {}", e))
        }
        "list_local_models" => {
            let cfg = AppConfig::load().unwrap_or_default();
            let models = tokio::task::spawn_blocking(move || {
                let registry = ModelRegistry::new(cfg.paths.models_dir);
                registry.list_local_models()
            })
            .await
            .map_err(|e| format!("Registry task failed: {}", e))?
            .map_err(|e| format!("Failed to list local models: {}", e))?;

            let items: Vec<Value> = models
                .into_iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "name": m.name,
                        "format": m.format.to_string(),
                        "file_path": m.file_path.to_string_lossy(),
                        "size_mb": m.file_size_bytes / (1024 * 1024),
                        "architecture": m.architecture,
                        "quantization": m.quantization,
                        "context_length": m.context_length,
                    })
                })
                .collect();
            Ok(json!({ "models": items, "count": items.len() }))
        }
        "estimate_model_memory" => {
            let requested = args
                .get("model_path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'model_path'".to_string())?
                .to_string();
            let context_size = args
                .get("context_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(4096) as u32;
            let gpu_layers = args
                .get("gpu_layers")
                .and_then(|v| v.as_i64())
                .unwrap_or(-1) as i32;

            tokio::task::spawn_blocking(move || {
                let hw = HardwareDetector::detect()
                    .map_err(|e| format!("Hardware detection failed: {}", e))?;
                let path = std::path::Path::new(&requested);
                let size_bytes = if path.exists() {
                    if path.is_dir() {
                        athenas_core::dir_size(&path.to_path_buf())
                    } else {
                        std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
                    }
                } else {
                    let cfg = AppConfig::load().unwrap_or_default();
                    let registry = ModelRegistry::new(cfg.paths.models_dir);
                    let local = registry.list_local_models().unwrap_or_default();
                    local
                        .into_iter()
                        .find(|m| {
                            m.name.eq_ignore_ascii_case(&requested)
                                || m.id.eq_ignore_ascii_case(&requested)
                                || m.file_path
                                    .to_string_lossy()
                                    .eq_ignore_ascii_case(&requested)
                        })
                        .map(|m| m.file_size_bytes)
                        .ok_or_else(|| format!("Model not found: {}", requested))?
                };
                let size_mb = size_bytes / (1024 * 1024);
                let est =
                    athenas_core::estimate_model_memory(size_mb, context_size, gpu_layers, &hw);
                let shortfall = est.shortfall(&hw).map(|(res, need, avail)| {
                    json!({
                        "resource": res,
                        "needed_mb": need,
                        "available_mb": avail,
                    })
                });
                Ok(json!({
                    "model_size_mb": size_mb,
                    "context_size": context_size,
                    "gpu_layers": gpu_layers,
                    "estimated_ram_mb": est.ram_mb,
                    "estimated_vram_mb": est.vram_mb,
                    "fits": est.fits(&hw),
                    "shortfall": shortfall,
                    "ram_available_mb": hw.memory_available_mb,
                    "ram_total_mb": hw.memory_total_mb,
                }))
            })
            .await
            .map_err(|e| format!("Estimation task failed: {}", e))?
        }
        "get_server_status" => match ctx {
            McpContext::InProcess { model_manager, .. } => {
                let mgr = model_manager.lock().await;
                let default_id = mgr.default_id().map(String::from);
                let models: Vec<Value> = mgr
                    .list()
                    .into_iter()
                    .map(|m| {
                        json!({
                            "id": m.id,
                            "name": m.model_info.name,
                            "backend": m.backend_name,
                            "context_size": m.model_info.context_size,
                            "gpu_layers": m.model_info.gpu_layers,
                            "is_default": default_id.as_deref() == Some(m.id.as_str()),
                        })
                    })
                    .collect();
                Ok(json!({
                    "running": true,
                    "default_model": default_id,
                    "loaded_count": models.len(),
                    "models": models,
                }))
            }
            McpContext::Remote {
                base_url,
                api_key,
                client,
            } => {
                let url = format!("{}/v1/health", base_url.trim_end_matches('/'));
                let resp = apply_remote_auth(client.get(&url), api_key)
                    .send()
                    .await
                    .map_err(|e| {
                        format!(
                            "Athenas server not reachable at {} ({}). Start it with `athenas serve` or TUI [4] Server.",
                            base_url, e
                        )
                    })?;
                let status = resp.status();
                let body: Value = resp
                    .json()
                    .await
                    .map_err(|e| format!("Invalid JSON from server ({}): {}", status, e))?;
                Ok(body)
            }
        },
        "load_model" => {
            let model_path = args
                .get("model_path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'model_path'".to_string())?
                .to_string();
            let gpu_layers = args
                .get("gpu_layers")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32);
            let context_size = args
                .get("context_size")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            let set_default = args
                .get("set_default")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let force = args.get("force").and_then(|v| v.as_bool()).unwrap_or(false);

            match ctx {
                McpContext::InProcess {
                    model_manager,
                    auto_install_deps,
                    ..
                } => {
                    let app_cfg = AppConfig::load().unwrap_or_default();
                    let profile_path = model_path.clone();
                    let profile = tokio::task::spawn_blocking(move || {
                        ModelProfileStore::default_store().load(&profile_path)
                    })
                    .await
                    .unwrap_or_default();
                    let mut load_cfg =
                        ModelLoadConfig::from_profile(model_path.clone(), &app_cfg, &profile);
                    if let Some(gl) = gpu_layers {
                        load_cfg.gpu_layers = gl;
                    }
                    if let Some(cs) = context_size {
                        load_cfg.context_size = cs;
                    }
                    load_cfg.auto_install_deps = *auto_install_deps;

                    let hw = tokio::task::spawn_blocking(HardwareDetector::detect)
                        .await
                        .map_err(|e| format!("Hardware detect failed: {}", e))?
                        .map_err(|e| format!("Hardware detect failed: {}", e))?;

                    let mut backend = BackendFactory::create_for_model(
                        app_cfg.inference.default_backend,
                        &hw,
                        &model_path,
                    )
                    .map_err(|e| format!("Failed to create backend: {}", e))?;
                    backend
                        .load_model(load_cfg.clone())
                        .await
                        .map_err(|e| format!("Failed to load model: {}", e))?;

                    let mut mgr = model_manager.lock().await;
                    let id = mgr.add_with_config(backend, Some(load_cfg), profile);
                    if set_default {
                        let _ = mgr.set_default(&id);
                    }
                    Ok(json!({
                        "status": "loaded",
                        "model_id": id,
                        "is_default": mgr.default_id() == Some(id.as_str()),
                    }))
                }
                McpContext::Remote {
                    base_url,
                    api_key,
                    client,
                } => {
                    let url = format!("{}/v1/models/load", base_url.trim_end_matches('/'));
                    let mut payload = json!({
                        "model_path": model_path,
                        "set_default": set_default,
                        "force": force,
                    });
                    if let Some(gl) = gpu_layers {
                        payload["gpu_layers"] = json!(gl);
                    }
                    if let Some(cs) = context_size {
                        payload["context_size"] = json!(cs);
                    }
                    let resp = apply_remote_auth(client.post(&url).json(&payload), api_key)
                        .send()
                        .await
                        .map_err(|e| format!("Failed to call /v1/models/load: {}", e))?;
                    let status = resp.status();
                    let body: Value = resp
                        .json()
                        .await
                        .unwrap_or_else(|_| json!({ "status": status.as_u16() }));
                    if !status.is_success() {
                        return Err(format!("Server returned {}: {}", status, body));
                    }
                    Ok(body)
                }
            }
        }
        "unload_model" => {
            let model_id = args
                .get("model_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'model_id'".to_string())?
                .to_string();
            match ctx {
                McpContext::InProcess { model_manager, .. } => {
                    let mut mgr = model_manager.lock().await;
                    let resolved = mgr.resolve_id(&model_id).unwrap_or(model_id);
                    mgr.remove(&resolved).await?;
                    Ok(json!({ "status": "unloaded", "model_id": resolved }))
                }
                McpContext::Remote {
                    base_url,
                    api_key,
                    client,
                } => {
                    let url = format!("{}/v1/models/unload", base_url.trim_end_matches('/'));
                    let resp = apply_remote_auth(
                        client.post(&url).json(&json!({ "model_id": model_id })),
                        api_key,
                    )
                    .send()
                    .await
                    .map_err(|e| format!("Failed to call /v1/models/unload: {}", e))?;
                    let status = resp.status();
                    let body: Value = resp
                        .json()
                        .await
                        .unwrap_or_else(|_| json!({ "status": status.as_u16() }));
                    if !status.is_success() {
                        return Err(format!("Server returned {}: {}", status, body));
                    }
                    Ok(body)
                }
            }
        }
        "set_default_model" => {
            let model_id = args
                .get("model_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'model_id'".to_string())?
                .to_string();
            match ctx {
                McpContext::InProcess { model_manager, .. } => {
                    let mut mgr = model_manager.lock().await;
                    let resolved = mgr.resolve_id(&model_id).unwrap_or(model_id);
                    mgr.set_default(&resolved)?;
                    Ok(json!({ "status": "ok", "default_model": resolved }))
                }
                McpContext::Remote {
                    base_url,
                    api_key,
                    client,
                } => {
                    let url = format!("{}/v1/models/default", base_url.trim_end_matches('/'));
                    let resp = apply_remote_auth(
                        client.post(&url).json(&json!({ "model_id": model_id })),
                        api_key,
                    )
                    .send()
                    .await
                    .map_err(|e| format!("Failed to call /v1/models/default: {}", e))?;
                    let status = resp.status();
                    let body: Value = resp
                        .json()
                        .await
                        .unwrap_or_else(|_| json!({ "status": status.as_u16() }));
                    if !status.is_success() {
                        return Err(format!("Server returned {}: {}", status, body));
                    }
                    Ok(body)
                }
            }
        }
        "get_model_profile" => {
            let model_id = args
                .get("model_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'model_id'".to_string())?
                .to_string();
            let cfg = AppConfig::load().unwrap_or_default();
            let key = ModelProfileStore::profile_key(&model_id);
            let id_clone = model_id.clone();
            let profile = tokio::task::spawn_blocking(move || {
                ModelProfileStore::default_store().load(&id_clone)
            })
            .await
            .unwrap_or_default();
            let effective = profile.resolve(&cfg.inference);
            Ok(json!({
                "model_id": model_id,
                "profile_key": key,
                "profile": profile,
                "effective": effective,
            }))
        }
        "update_model_profile" => {
            let model_id = args
                .get("model_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'model_id'".to_string())?
                .to_string();
            let patch_val = args
                .get("patch")
                .cloned()
                .ok_or_else(|| "Missing required 'patch'".to_string())?;
            let patch: ModelProfile = serde_json::from_value(patch_val.clone())
                .map_err(|e| format!("Invalid profile patch: {}", e))?;

            let reload_required = patch.context_size.is_some()
                || patch.batch_size.is_some()
                || patch.ubatch_size.is_some()
                || patch.gpu_layers.is_some()
                || patch.flash_attention.is_some()
                || patch.kv_cache_type.is_some()
                || patch.parallel_slots.is_some()
                || patch.reasoning_budget.is_some()
                || patch.draft_model.is_some()
                || patch.draft_max_tokens.is_some()
                || patch.spec_mode.is_some()
                || patch.prompt_cache_enabled.is_some()
                || patch.load_mode.is_some()
                || patch.lazy_mode.is_some()
                || patch.moe_offload.is_some()
                || patch.moe_cpu_layers.is_some()
                || patch.moe_cache_mib.is_some()
                || patch.moe_cache_cpu_share.is_some();

            let id_for_io = model_id.clone();
            let merged = tokio::task::spawn_blocking(move || -> Result<ModelProfile, String> {
                let store = ModelProfileStore::default_store();
                let mut current = store.load(&id_for_io);
                current.merge_patch(patch);
                store
                    .save(&id_for_io, &current)
                    .map_err(|e| format!("Failed to save profile: {}", e))?;
                Ok(current)
            })
            .await
            .map_err(|e| format!("Profile save task failed: {}", e))??;

            // Hot-sync with running server if available
            match ctx {
                McpContext::InProcess { model_manager, .. } => {
                    let mut mgr = model_manager.lock().await;
                    let resolved = mgr
                        .resolve_id(&model_id)
                        .unwrap_or_else(|| model_id.clone());
                    mgr.set_profile(&resolved, merged.clone());
                }
                McpContext::Remote {
                    base_url,
                    api_key,
                    client,
                } => {
                    let url = format!(
                        "{}/v1/models/{}/profile",
                        base_url.trim_end_matches('/'),
                        ModelProfileStore::profile_key(&model_id)
                    );
                    let _ = apply_remote_auth(client.put(&url).json(&patch_val), api_key)
                        .send()
                        .await;
                }
            }

            let cfg = AppConfig::load().unwrap_or_default();
            let effective = merged.resolve(&cfg.inference);
            Ok(json!({
                "status": "updated",
                "model_id": model_id,
                "reload_required": reload_required,
                "profile": merged,
                "effective": effective,
            }))
        }
        "chat_completion" => {
            let prompt = args
                .get("prompt")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "Missing required 'prompt'".to_string())?
                .to_string();
            let system = args
                .get("system")
                .and_then(|v| v.as_str())
                .map(String::from);
            let model = args
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let temperature = args
                .get("temperature")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            let max_tokens = args
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);

            match ctx {
                McpContext::InProcess {
                    model_manager,
                    inference_defaults,
                    ..
                } => {
                    let (backend, resolved_id) = {
                        let mgr = model_manager.lock().await;
                        let b = mgr
                            .get(if model.is_empty() {
                                None
                            } else {
                                Some(model.as_str())
                            })
                            .or_else(|| mgr.get(None))
                            .ok_or_else(|| "No model currently loaded in server".to_string())?;
                        let rid = mgr
                            .resolve_id(&model)
                            .or_else(|| mgr.default_id().map(String::from))
                            .unwrap_or_else(|| model.clone());
                        (b, rid)
                    };

                    let mut messages = Vec::new();
                    if let Some(sys) = system {
                        messages.push(ChatMessage::system(sys));
                    }
                    messages.push(ChatMessage::user(prompt));

                    let profile = {
                        let mgr = model_manager.lock().await;
                        mgr.get_profile(&resolved_id)
                    };
                    let eff = profile.resolve(inference_defaults);

                    let reasoning_effort = if !eff.reasoning_enabled || eff.reasoning_budget == 0 {
                        Some("none".to_string())
                    } else {
                        Some("on".to_string())
                    };
                    let req = ChatRequest {
                        model: resolved_id,
                        messages,
                        temperature: temperature.or(Some(eff.temperature)),
                        top_p: Some(eff.top_p),
                        max_tokens: max_tokens.or(Some(eff.max_tokens)),
                        stream: false,
                        reasoning_effort,
                        min_p: eff.min_p,
                        top_k: eff.top_k,
                        repeat_penalty: eff.repeat_penalty,
                        presence_penalty: eff.presence_penalty,
                        frequency_penalty: eff.frequency_penalty,
                        ..Default::default()
                    };

                    let resp = backend
                        .chat(req)
                        .await
                        .map_err(|e| format!("Inference error: {}", e))?;
                    Ok(json!({
                        "model": resp.model,
                        "content": resp.message.content.as_text(),
                        "reasoning_content": resp.reasoning_content,
                        "usage": {
                            "prompt_tokens": resp.stats.tokens_prompt,
                            "completion_tokens": resp.stats.tokens_generated,
                            "tokens_per_second": resp.stats.tokens_per_second,
                        }
                    }))
                }
                McpContext::Remote {
                    base_url,
                    api_key,
                    client,
                } => {
                    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
                    let mut messages = Vec::new();
                    if let Some(sys) = system {
                        messages.push(json!({ "role": "system", "content": sys }));
                    }
                    messages.push(json!({ "role": "user", "content": prompt }));
                    let mut payload = json!({
                        "model": model,
                        "messages": messages,
                        "stream": false,
                    });
                    if let Some(t) = temperature {
                        payload["temperature"] = json!(t);
                    }
                    if let Some(mt) = max_tokens {
                        payload["max_tokens"] = json!(mt);
                    }
                    let resp = apply_remote_auth(client.post(&url).json(&payload), api_key)
                        .send()
                        .await
                        .map_err(|e| format!("Failed to call /v1/chat/completions: {}", e))?;
                    let status = resp.status();
                    let body: Value = resp
                        .json()
                        .await
                        .map_err(|e| format!("Invalid JSON response ({}): {}", status, e))?;
                    if !status.is_success() {
                        return Err(format!("Server returned {}: {}", status, body));
                    }
                    Ok(body)
                }
            }
        }
        other => Err(format!("Unknown tool: {}", other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    use crate::model_manager::ModelManager;

    fn test_ctx() -> McpContext {
        McpContext::InProcess {
            model_manager: Arc::new(Mutex::new(ModelManager::new())),
            inference_defaults: AppConfig::default().inference,
            auto_install_deps: false,
        }
    }

    #[tokio::test]
    async fn initialize_ping_and_notification_follow_jsonrpc_spec() {
        let ctx = test_ctx();

        let init = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: Some(json!(1)),
                method: "initialize".into(),
                params: Some(json!({})),
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(init.error.is_none());
        let res = init.result.unwrap();
        assert_eq!(res["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(res["serverInfo"]["name"], "athenas-studio");
        assert!(res["capabilities"]["tools"].is_object());
        assert!(res["capabilities"]["resources"].is_object());
        assert!(res["capabilities"]["prompts"].is_object());

        // Notifications must return None
        let notif = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: None,
                method: "notifications/initialized".into(),
                params: None,
            },
            &ctx,
        )
        .await;
        assert!(notif.is_none());

        let ping = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: Some(json!(2)),
                method: "ping".into(),
                params: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(ping.result, Some(json!({})));
    }

    #[tokio::test]
    async fn lists_all_tools_resources_and_prompts_and_handles_unknown_method() {
        let ctx = test_ctx();

        let tools_resp = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: Some(json!(10)),
                method: "tools/list".into(),
                params: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        let tools = tools_resp.result.unwrap()["tools"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(tools.len(), 10);

        let res_resp = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: Some(json!(11)),
                method: "resources/read".into(),
                params: Some(json!({ "uri": "athenas://config" })),
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(res_resp.error.is_none());
        let text = res_resp.result.unwrap()["contents"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert!(parsed["huggingface"]["token"].is_null());

        let prompt_resp = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: Some(json!(12)),
                method: "prompts/get".into(),
                params: Some(json!({
                    "name": "optimize_model_for_hardware",
                    "arguments": { "model_name": "Qwen3-30B-A3B" }
                })),
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(prompt_resp.error.is_none());

        let unknown = handle_mcp_request(
            JsonRpcRequest {
                jsonrpc: Some("2.0".into()),
                id: Some(json!(13)),
                method: "does/not/exist".into(),
                params: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert_eq!(unknown.error.unwrap().code, -32601);
    }
}
