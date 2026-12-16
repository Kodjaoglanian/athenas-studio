//! Anthropic Messages API (`/v1/messages`) request/response translation.
//!
//! Translates Anthropic Messages API payloads (used by Claude Code and the
//! official Anthropic SDKs) to and from Athenas's internal `ChatRequest` /
//! `ChatResponse` types so any local model can serve `/v1/messages` natively.

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;

use athenas_inference::{
    ChatMessage, ChatRequest, ChatResponse, ContentPart, ImageUrl, MessageContent, Role,
};

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    #[serde(default)]
    pub max_tokens: u32,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: serde_json::Value,
}

/// Build an Anthropic-formatted JSON error response.
pub fn anthropic_error(status: StatusCode, err_type: &str, message: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            }
        })),
    )
        .into_response()
}

/// Map an internal OpenAI-style `finish_reason` to an Anthropic `stop_reason`.
pub fn map_stop_reason(
    finish_reason: Option<&str>,
    has_tool_calls: bool,
    has_stop_sequence: bool,
) -> &'static str {
    if has_tool_calls {
        return "tool_use";
    }
    if has_stop_sequence {
        return "stop_sequence";
    }
    match finish_reason {
        Some("tool_calls") | Some("function_call") => "tool_use",
        Some("length") => "max_tokens",
        _ => "end_turn",
    }
}

/// Extract plain text from a `tool_result.content` field (string or array of blocks).
fn extract_tool_result_text(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Convert an `AnthropicMessagesRequest` into an internal `ChatRequest`.
pub fn anthropic_to_chat_request(req: &AnthropicMessagesRequest) -> ChatRequest {
    let mut messages = Vec::new();

    if let Some(ref sys) = req.system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s.clone(),
            AnthropicSystem::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            messages.push(ChatMessage::system(sys_text));
        }
    }

    for msg in &req.messages {
        let is_assistant = msg.role.eq_ignore_ascii_case("assistant");
        match &msg.content {
            AnthropicContent::Text(text) => {
                if is_assistant {
                    messages.push(ChatMessage::assistant(text.clone()));
                } else {
                    messages.push(ChatMessage::user(text.clone()));
                }
            }
            AnthropicContent::Blocks(blocks) => {
                let mut content_parts: Vec<ContentPart> = Vec::new();
                let mut has_images = false;
                let mut assistant_tool_calls: Vec<serde_json::Value> = Vec::new();
                let mut tool_results: Vec<(String, String)> = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                                content_parts.push(ContentPart::Text {
                                    text: t.to_string(),
                                });
                            }
                        }
                        "image" => {
                            if let Some(source) = block.get("source") {
                                let src_type =
                                    source.get("type").and_then(|v| v.as_str()).unwrap_or("");
                                if src_type == "base64" {
                                    let media = source
                                        .get("media_type")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("image/png");
                                    if let Some(data) = source.get("data").and_then(|v| v.as_str())
                                    {
                                        has_images = true;
                                        content_parts.push(ContentPart::ImageUrl {
                                            image_url: ImageUrl {
                                                url: format!("data:{};base64,{}", media, data),
                                                detail: None,
                                            },
                                        });
                                    }
                                } else if src_type == "url" {
                                    if let Some(url) = source.get("url").and_then(|v| v.as_str()) {
                                        has_images = true;
                                        content_parts.push(ContentPart::ImageUrl {
                                            image_url: ImageUrl {
                                                url: url.to_string(),
                                                detail: None,
                                            },
                                        });
                                    }
                                }
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_0")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let input = block
                                .get("input")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({}));
                            assistant_tool_calls.push(serde_json::json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input.to_string(),
                                }
                            }));
                        }
                        "tool_result" => {
                            let call_id = block
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let result_text = extract_tool_result_text(block.get("content"));
                            tool_results.push((call_id, result_text));
                        }
                        // Ignore thinking blocks in input history (not re-fed as user text)
                        _ => {}
                    }
                }

                // Emit tool_result blocks as OpenAI `role: "tool"` messages first
                for (call_id, result_text) in tool_results {
                    messages.push(ChatMessage {
                        role: Role::Tool,
                        content: MessageContent::Text(result_text),
                        name: None,
                        tool_calls: None,
                        tool_call_id: Some(call_id),
                    });
                }

                if is_assistant {
                    if !content_parts.is_empty() || !assistant_tool_calls.is_empty() {
                        let text = content_parts
                            .iter()
                            .filter_map(|p| match p {
                                ContentPart::Text { text } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("");
                        messages.push(ChatMessage {
                            role: Role::Assistant,
                            content: MessageContent::Text(text),
                            name: None,
                            tool_calls: if assistant_tool_calls.is_empty() {
                                None
                            } else {
                                Some(serde_json::Value::Array(assistant_tool_calls))
                            },
                            tool_call_id: None,
                        });
                    }
                } else if !content_parts.is_empty() {
                    if has_images {
                        messages.push(ChatMessage::user_multimodal(content_parts));
                    } else {
                        let text = content_parts
                            .into_iter()
                            .filter_map(|p| match p {
                                ContentPart::Text { text } => Some(text),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("");
                        messages.push(ChatMessage::user(text));
                    }
                }
            }
        }
    }

    let tools = req.tools.as_ref().map(|ts| {
        serde_json::Value::Array(
            ts.iter()
                .map(|t| {
                    let mut func = serde_json::json!({
                        "name": t.name,
                        "parameters": t.input_schema,
                    });
                    if let Some(ref desc) = t.description {
                        func["description"] = serde_json::json!(desc);
                    }
                    serde_json::json!({
                        "type": "function",
                        "function": func,
                    })
                })
                .collect(),
        )
    });

    let tool_choice = req.tool_choice.as_ref().and_then(|tc| {
        let tc_type = tc.get("type").and_then(|v| v.as_str())?;
        match tc_type {
            "auto" => Some(serde_json::json!("auto")),
            "any" => Some(serde_json::json!("required")),
            "none" => Some(serde_json::json!("none")),
            "tool" => tc.get("name").and_then(|v| v.as_str()).map(|name| {
                serde_json::json!({
                    "type": "function",
                    "function": { "name": name }
                })
            }),
            _ => None,
        }
    });

    ChatRequest {
        model: req.model.clone(),
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: if req.max_tokens > 0 {
            Some(req.max_tokens)
        } else {
            None
        },
        stream: req.stream.unwrap_or(false),
        stop: req.stop_sequences.clone(),
        seed: None,
        tools,
        tool_choice,
        response_format: None,
        grammar: None,
        reasoning_effort: None,
        min_p: None,
        top_k: req.top_k,
        repeat_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
    }
}

/// Convert an internal non-streaming `ChatResponse` to an Anthropic Messages
/// JSON payload.
pub fn build_anthropic_response(
    msg_id: &str,
    model: &str,
    resp: &ChatResponse,
) -> serde_json::Value {
    let mut content: Vec<serde_json::Value> = Vec::new();

    if let Some(ref reasoning) = resp.reasoning_content {
        if !reasoning.is_empty() {
            content.push(serde_json::json!({
                "type": "thinking",
                "thinking": reasoning,
            }));
        }
    }

    let resp_text = resp.message.content.as_text();
    if !resp_text.is_empty() {
        content.push(serde_json::json!({
            "type": "text",
            "text": resp_text,
        }));
    }

    let mut has_tool_calls = false;
    if let Some(ref tool_calls) = resp.tool_calls {
        for tc in tool_calls {
            has_tool_calls = true;
            let input: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                .unwrap_or_else(|_| serde_json::json!({}));
            content.push(serde_json::json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": input,
            }));
        }
    }

    // Anthropic requires at least one content block even on empty completions
    if content.is_empty() {
        content.push(serde_json::json!({
            "type": "text",
            "text": "",
        }));
    }

    let stop_reason = map_stop_reason(
        resp.finish_reason.as_deref(),
        has_tool_calls,
        resp.stop_reason.is_some(),
    );

    serde_json::json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": resp.stop_reason,
        "usage": {
            "input_tokens": resp.stats.tokens_prompt,
            "output_tokens": resp.stats.tokens_generated,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use athenas_inference::{InferenceStats, ToolCall, ToolCallFunction};

    #[test]
    fn converts_system_blocks_tools_and_tool_results() {
        let raw = serde_json::json!({
            "model": "qwen3-30b",
            "max_tokens": 1024,
            "system": [{"type": "text", "text": "Be concise."}],
            "temperature": 0.2,
            "top_k": 40,
            "stop_sequences": ["DONE"],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "Read foo.rs"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "foo.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "fn main() {}"}
                ]}
            ]
        });

        let req: AnthropicMessagesRequest = serde_json::from_value(raw).unwrap();
        let chat = anthropic_to_chat_request(&req);

        assert_eq!(chat.model, "qwen3-30b");
        assert_eq!(chat.max_tokens, Some(1024));
        assert_eq!(chat.top_k, Some(40));
        assert_eq!(chat.stop, Some(vec!["DONE".to_string()]));
        assert_eq!(chat.tool_choice, Some(serde_json::json!("required")));
        assert_eq!(chat.tools.as_ref().unwrap().as_array().unwrap().len(), 1);
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[0].role, Role::System);
        assert_eq!(chat.messages[0].content.as_text(), "Be concise.");
        assert_eq!(chat.messages[1].role, Role::User);
        assert_eq!(chat.messages[2].role, Role::Assistant);
        assert!(chat.messages[2].tool_calls.is_some());
        assert_eq!(chat.messages[3].role, Role::Tool);
        assert_eq!(chat.messages[3].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(chat.messages[3].content.as_text(), "fn main() {}");
    }

    #[test]
    fn builds_response_with_thinking_text_and_tool_use() {
        let resp = ChatResponse {
            model: "local".to_string(),
            message: ChatMessage::assistant("Let me check."),
            reasoning_content: Some("Need to read file".to_string()),
            stats: InferenceStats {
                tokens_prompt: 120,
                tokens_generated: 35,
                time_total_ms: 500,
                tokens_per_second: 70.0,
            },
            tool_calls: Some(vec![ToolCall {
                id: "call_1".to_string(),
                call_type: "function".to_string(),
                function: ToolCallFunction {
                    name: "read_file".to_string(),
                    arguments: "{\"path\":\"a.rs\"}".to_string(),
                },
            }]),
            finish_reason: Some("tool_calls".to_string()),
            stop_reason: None,
        };

        let out = build_anthropic_response("msg_123", "local", &resp);
        assert_eq!(out["id"], "msg_123");
        assert_eq!(out["type"], "message");
        assert_eq!(out["stop_reason"], "tool_use");
        assert_eq!(out["usage"]["input_tokens"], 120);
        assert_eq!(out["usage"]["output_tokens"], 35);
        let blocks = out["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0]["type"], "thinking");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[2]["type"], "tool_use");
        assert_eq!(blocks[2]["input"]["path"], "a.rs");

        // Stop sequence mapping
        let stopped = ChatResponse {
            model: "local".to_string(),
            message: ChatMessage::assistant("1 2 3 4 "),
            reasoning_content: None,
            stats: InferenceStats {
                tokens_prompt: 10,
                tokens_generated: 5,
                time_total_ms: 100,
                tokens_per_second: 50.0,
            },
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            stop_reason: Some("5".to_string()),
        };
        let stopped_out = build_anthropic_response("msg_456", "local", &stopped);
        assert_eq!(stopped_out["stop_reason"], "stop_sequence");
        assert_eq!(stopped_out["stop_sequence"], "5");
    }
}
