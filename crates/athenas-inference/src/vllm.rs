use async_trait::async_trait;
use std::process::Stdio;
use tokio::sync::mpsc;
use tracing::info;

use athenas_core::{AthenasError, HardwareInfo, Result};

use crate::backend::{Backend, ModelInfo};
use crate::types::{
    ChatMessage, ChatRequest, ChatResponse, CompletionRequest, CompletionResponse, EmbeddingData,
    EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, InferenceStats, MessageContent,
    ModelLoadConfig, StreamChunk,
};

/// vLLM backend — manages a vLLM Python subprocess for high-throughput inference
pub struct VllmBackend {
    hardware: HardwareInfo,
    loaded: bool,
    model_path: String,
    model_name: String,
    context_size: u32,
    server_handle: Option<tokio::process::Child>,
    server_port: u16,
    client: reqwest::Client,
}

impl VllmBackend {
    pub fn new(hardware: &HardwareInfo) -> Self {
        Self {
            hardware: hardware.clone(),
            loaded: false,
            model_path: String::new(),
            model_name: String::new(),
            context_size: 4096,
            server_handle: None,
            server_port: 0,
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .connect_timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }

    fn find_vllm(&self) -> Option<String> {
        for cmd in &["vllm", "python3", "python"] {
            if which::which(cmd).is_ok() {
                return Some(cmd.to_string());
            }
        }
        None
    }

    async fn start_server(&mut self, config: &ModelLoadConfig) -> Result<()> {
        let bin = self.find_vllm().ok_or_else(|| {
            AthenasError::Backend(
                "Python/vLLM not found. Install vLLM: pip install vllm".to_string(),
            )
        })?;

        self.server_port = find_free_port();

        let mut cmd = tokio::process::Command::new(&bin);
        if bin == "vllm" {
            cmd.arg("serve")
                .arg(&config.model_path)
                .arg("--port")
                .arg(self.server_port.to_string())
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--max-model-len")
                .arg(config.context_size.to_string());
        } else {
            cmd.arg("-m")
                .arg("vllm.entrypoints.openai.api_server")
                .arg("--model")
                .arg(&config.model_path)
                .arg("--port")
                .arg(self.server_port.to_string())
                .arg("--host")
                .arg("127.0.0.1")
                .arg("--max-model-len")
                .arg(config.context_size.to_string());
        }

        // GPU configuration
        if self.hardware.has_cuda {
            info!("Configuring vLLM with CUDA support");
        } else if self.hardware.has_rocm {
            info!("Configuring vLLM with ROCm support");
        }

        // Redirect stdout/stderr to a log file (or null) instead of undrained pipes
        // to avoid the 64KB pipe buffer deadlock.
        let vllm_log = dirs::home_dir().and_then(|home| {
            let dir = home.join(".athenas");
            let _ = std::fs::create_dir_all(&dir);
            let launch_id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default();
            let log_path = dir.join(format!(
                "vllm-server-{}-{}.log",
                self.server_port, launch_id
            ));
            let file = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&log_path)
                .ok()?;
            let file_clone = file.try_clone().ok()?;
            info!("vLLM server logs: {}", log_path.display());
            Some((file, file_clone))
        });

        match vllm_log {
            Some((out, err)) => {
                cmd.stdout(Stdio::from(out))
                    .stderr(Stdio::from(err))
                    .kill_on_drop(true);
            }
            None => {
                cmd.stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .kill_on_drop(true);
            }
        }

        info!(
            "Starting vLLM server on port {} with model: {}",
            self.server_port, config.model_path
        );

        let child = cmd
            .spawn()
            .map_err(|e| AthenasError::Backend(format!("Failed to start vLLM: {}", e)))?;

        self.server_handle = Some(child);

        // Wait for vLLM to be ready (can take longer than llama.cpp)
        tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
        for _attempt in 0..60 {
            let url = format!("http://127.0.0.1:{}/health", self.server_port);
            if let Ok(resp) = self
                .client
                .get(&url)
                .timeout(tokio::time::Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    info!("vLLM server is ready on port {}", self.server_port);
                    return Ok(());
                }
            }
            if let Some(ref mut child) = self.server_handle {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        self.server_handle = None;
                        return Err(AthenasError::Backend(format!(
                            "vLLM exited early with status: {}. Make sure vLLM is installed: pip install vllm",
                            status
                        )));
                    }
                    Ok(None) => {}
                    Err(_) => {}
                }
            }
            tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;
        }

        if let Some(mut child) = self.server_handle.take() {
            let _ = child.kill().await;
        }

        Err(AthenasError::Backend(
            "vLLM failed to start within 60 seconds".to_string(),
        ))
    }

    async fn stop_server(&mut self) -> Result<()> {
        if let Some(mut child) = self.server_handle.take() {
            child
                .kill()
                .await
                .map_err(|e| AthenasError::Backend(format!("Failed to kill vLLM: {}", e)))?;
            info!("vLLM server stopped");
        }
        Ok(())
    }

    fn server_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.server_port)
    }
}

#[async_trait]
impl Backend for VllmBackend {
    fn name(&self) -> &str {
        "vllm"
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    async fn load_model(&mut self, config: ModelLoadConfig) -> Result<()> {
        self.stop_server().await?;
        self.loaded = false;
        self.model_path = config.model_path.clone();
        self.model_name = std::path::Path::new(&config.model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        self.context_size = config.context_size;

        self.start_server(&config).await?;
        self.loaded = true;
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        self.stop_server().await?;
        self.loaded = false;
        self.model_path.clear();
        self.model_name.clear();
        Ok(())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let messages: Vec<serde_json::Value> = request
            .messages
            .iter()
            .map(|m| {
                let content = match &m.content {
                    MessageContent::Text(s) => serde_json::Value::String(s.clone()),
                    MessageContent::Parts(parts) => {
                        serde_json::to_value(parts).unwrap_or(serde_json::Value::Null)
                    }
                };
                serde_json::json!({
                    "role": m.role.to_string(),
                    "content": content,
                })
            })
            .collect();

        let mut body = serde_json::json!({
            "model": self.model_path,
            "messages": messages,
            "temperature": request.temperature.unwrap_or(0.7),
            "top_p": request.top_p.unwrap_or(0.9),
            "max_tokens": request.max_tokens.unwrap_or(2048),
            "stream": false,
        });

        if let Some(top_k) = request.top_k {
            body["top_k"] = serde_json::json!(top_k);
        }
        if let Some(ref stop) = request.stop {
            if !stop.is_empty() {
                body["stop"] = serde_json::json!(stop);
            }
        }
        if let Some(ref rf) = request.response_format {
            body["response_format"] = rf.clone();
        }
        if let Some(ref grammar) = request.grammar {
            body["guided_grammar"] = serde_json::Value::String(grammar.clone());
        }

        let url = format!("{}/v1/chat/completions", self.server_url());
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "vLLM returned {}: {}",
                status, text
            )));
        }

        let result: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AthenasError::Backend(format!("Invalid response: {}", e)))?;

        let content = result
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let reasoning_content = result
            .pointer("/choices/0/message/reasoning_content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from);

        let usage = result.get("usage");
        let prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let completion_tokens = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;

        let finish_reason = result
            .pointer("/choices/0/finish_reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && *s != "null")
            .map(String::from);
        let stop_reason = result
            .pointer("/choices/0/stop_reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && *s != "null")
            .map(String::from);

        Ok(ChatResponse {
            model: self.model_name.clone(),
            message: ChatMessage::assistant(content),
            stats: InferenceStats {
                tokens_generated: completion_tokens,
                tokens_prompt: prompt_tokens,
                time_total_ms: 0,
                tokens_per_second: 0.0,
            },
            reasoning_content,
            tool_calls: None,
            finish_reason,
            stop_reason,
        })
    }

    async fn chat_stream(&self, request: ChatRequest, tx: mpsc::Sender<StreamChunk>) -> Result<()> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let messages: Vec<serde_json::Value> = request
            .messages
            .iter()
            .map(|m| {
                let content = match &m.content {
                    MessageContent::Text(s) => serde_json::Value::String(s.clone()),
                    MessageContent::Parts(parts) => {
                        serde_json::to_value(parts).unwrap_or(serde_json::Value::Null)
                    }
                };
                serde_json::json!({
                    "role": m.role.to_string(),
                    "content": content,
                })
            })
            .collect();

        let mut body = serde_json::json!({
            "model": self.model_path,
            "messages": messages,
            "temperature": request.temperature.unwrap_or(0.7),
            "top_p": request.top_p.unwrap_or(0.9),
            "max_tokens": request.max_tokens.unwrap_or(2048),
            "stream": true,
            "stream_options": {"include_usage": true},
        });

        if let Some(top_k) = request.top_k {
            body["top_k"] = serde_json::json!(top_k);
        }
        if let Some(ref stop) = request.stop {
            if !stop.is_empty() {
                body["stop"] = serde_json::json!(stop);
            }
        }
        if let Some(ref rf) = request.response_format {
            body["response_format"] = rf.clone();
        }
        if let Some(ref grammar) = request.grammar {
            body["guided_grammar"] = serde_json::Value::String(grammar.clone());
        }

        let url = format!("{}/v1/chat/completions", self.server_url());
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "vLLM returned {}: {}",
                status, text
            )));
        }

        use futures::StreamExt;
        let mut stream = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut last_finish_reason: Option<String> = None;
        let mut last_stop_reason: Option<String> = None;
        let mut last_stats: Option<InferenceStats> = None;

        while let Some(chunk_result) = stream.next().await {
            let chunk =
                chunk_result.map_err(|e| AthenasError::Backend(format!("Stream error: {}", e)))?;
            buffer.extend_from_slice(&chunk);

            while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buffer.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes).trim().to_string();

                if line.is_empty() || !line.starts_with("data: ") {
                    continue;
                }

                let data = &line[6..];
                if data == "[DONE]" {
                    let _ = tx
                        .send(StreamChunk {
                            text: String::new(),
                            done: true,
                            is_reasoning: false,
                            stats: last_stats,
                            tool_calls_delta: None,
                            finish_reason: last_finish_reason,
                            stop_reason: last_stop_reason,
                            error: None,
                        })
                        .await;
                    return Ok(());
                }

                if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                    if let Some(u) = json.get("usage").filter(|u| u.is_object()) {
                        last_stats = Some(InferenceStats {
                            tokens_generated: u
                                .get("completion_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as u32,
                            tokens_prompt: u
                                .get("prompt_tokens")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as u32,
                            time_total_ms: 0,
                            tokens_per_second: 0.0,
                        });
                    }

                    let delta = json.pointer("/choices/0/delta");
                    let reasoning = delta
                        .and_then(|d| d.get("reasoning_content"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !reasoning.is_empty()
                        && tx
                            .send(StreamChunk {
                                text: reasoning.to_string(),
                                done: false,
                                is_reasoning: true,
                                stats: None,
                                ..Default::default()
                            })
                            .await
                            .is_err()
                    {
                        return Ok(());
                    }

                    let content = delta
                        .and_then(|d| d.get("content"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");

                    if !content.is_empty()
                        && tx
                            .send(StreamChunk {
                                text: content.to_string(),
                                done: false,
                                is_reasoning: false,
                                stats: None,
                                ..Default::default()
                            })
                            .await
                            .is_err()
                    {
                        return Ok(());
                    }

                    if let Some(tc) = delta
                        .and_then(|d| d.get("tool_calls"))
                        .filter(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false))
                    {
                        if tx
                            .send(StreamChunk {
                                tool_calls_delta: Some(tc.clone()),
                                ..Default::default()
                            })
                            .await
                            .is_err()
                        {
                            return Ok(());
                        }
                    }

                    if let Some(reason) = json
                        .pointer("/choices/0/finish_reason")
                        .and_then(|v| v.as_str())
                        .filter(|r| !r.is_null_value() && *r != "null")
                    {
                        last_finish_reason = Some(reason.to_string());
                    }
                    if let Some(sr) = json
                        .pointer("/choices/0/stop_reason")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty() && *s != "null")
                    {
                        last_stop_reason = Some(sr.to_string());
                    }
                }
            }
        }

        let _ = tx
            .send(StreamChunk {
                text: String::new(),
                done: true,
                is_reasoning: false,
                stats: last_stats,
                tool_calls_delta: None,
                finish_reason: last_finish_reason,
                stop_reason: last_stop_reason,
                error: None,
            })
            .await;
        Ok(())
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let mut body = serde_json::json!({
            "model": self.model_path,
            "prompt": request.prompt,
            "temperature": request.temperature.unwrap_or(0.7),
            "top_p": request.top_p.unwrap_or(0.9),
            "max_tokens": request.max_tokens.unwrap_or(2048),
            "stream": false,
        });

        if let Some(top_k) = request.top_k {
            body["top_k"] = serde_json::json!(top_k);
        }
        if let Some(ref stop) = request.stop {
            if !stop.is_empty() {
                body["stop"] = serde_json::json!(stop);
            }
        }
        if let Some(ref grammar) = request.grammar {
            body["guided_grammar"] = serde_json::Value::String(grammar.clone());
        }
        if let Some(ref rf) = request.response_format {
            body["response_format"] = rf.clone();
        }

        let url = format!("{}/v1/completions", self.server_url());
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "vLLM returned {}: {}",
                status, text
            )));
        }

        let result: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AthenasError::Backend(format!("Invalid response: {}", e)))?;

        let text = result
            .pointer("/choices/0/text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let usage = result.get("usage");
        let prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let completion_tokens = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;

        let stop_reason = result
            .pointer("/choices/0/stop_reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && *s != "null")
            .map(String::from);

        Ok(CompletionResponse {
            model: self.model_name.clone(),
            text,
            stats: InferenceStats {
                tokens_generated: completion_tokens,
                tokens_prompt: prompt_tokens,
                time_total_ms: 0,
                tokens_per_second: 0.0,
            },
            stop_reason,
        })
    }

    async fn complete_stream(
        &self,
        request: CompletionRequest,
        tx: mpsc::Sender<StreamChunk>,
    ) -> Result<()> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let body = serde_json::json!({
            "model": self.model_path,
            "prompt": request.prompt,
            "temperature": request.temperature.unwrap_or(0.7),
            "top_p": request.top_p.unwrap_or(0.9),
            "max_tokens": request.max_tokens.unwrap_or(2048),
            "stream": true,
        });

        let url = format!("{}/v1/completions", self.server_url());
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "vLLM returned {}: {}",
                status, text
            )));
        }

        use futures::StreamExt;
        let mut stream = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();

        while let Some(chunk_result) = stream.next().await {
            let chunk =
                chunk_result.map_err(|e| AthenasError::Backend(format!("Stream error: {}", e)))?;
            buffer.extend_from_slice(&chunk);

            while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buffer.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes).trim().to_string();

                if line.is_empty() || !line.starts_with("data: ") {
                    continue;
                }

                let data = &line[6..];
                if data == "[DONE]" {
                    let _ = tx
                        .send(StreamChunk {
                            text: String::new(),
                            done: true,
                            is_reasoning: false,
                            stats: None,
                            ..Default::default()
                        })
                        .await;
                    return Ok(());
                }

                if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                    let text = json
                        .pointer("/choices/0/text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");

                    if !text.is_empty()
                        && tx
                            .send(StreamChunk {
                                text: text.to_string(),
                                done: false,
                                is_reasoning: false,
                                stats: None,
                                ..Default::default()
                            })
                            .await
                            .is_err()
                    {
                        return Ok(());
                    }

                    let finish = json
                        .pointer("/choices/0/finish_reason")
                        .and_then(|v| v.as_str());
                    if let Some(reason) = finish {
                        if !reason.is_null_value() && reason != "null" {
                            let _ = tx
                                .send(StreamChunk {
                                    text: String::new(),
                                    done: true,
                                    is_reasoning: false,
                                    stats: None,
                                    ..Default::default()
                                })
                                .await;
                            return Ok(());
                        }
                    }
                }
            }
        }

        let _ = tx
            .send(StreamChunk {
                text: String::new(),
                done: true,
                is_reasoning: false,
                stats: None,
                ..Default::default()
            })
            .await;
        Ok(())
    }

    async fn embeddings(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let inputs = request.input.as_vec();
        let body = serde_json::json!({
            "model": self.model_path,
            "input": inputs,
        });

        let url = format!("http://127.0.0.1:{}/v1/embeddings", self.server_port);
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Embeddings request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "vLLM embeddings returned {}: {}",
                status, text
            )));
        }

        let result: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AthenasError::Backend(format!("Invalid embeddings response: {}", e)))?;

        let data_arr = result
            .get("data")
            .and_then(|d| d.as_array())
            .ok_or_else(|| {
                AthenasError::Backend("Missing 'data' in embeddings response".to_string())
            })?;

        let data: Vec<EmbeddingData> = data_arr
            .iter()
            .map(|d| {
                let embedding = d
                    .get("embedding")
                    .and_then(|e| e.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_f64().map(|f| f as f32))
                            .collect()
                    })
                    .unwrap_or_default();
                let index = d.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                EmbeddingData {
                    object: "embedding".to_string(),
                    embedding,
                    index,
                }
            })
            .collect();

        let usage = result.get("usage");
        let prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let total_tokens = usage
            .and_then(|u| u.get("total_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(prompt_tokens as u64) as u32;

        Ok(EmbeddingResponse {
            object: "list".to_string(),
            data,
            model: self.model_name.clone(),
            usage: EmbeddingUsage {
                prompt_tokens,
                total_tokens,
            },
        })
    }

    async fn health_check(&self) -> Result<bool> {
        if !self.loaded || self.server_port == 0 {
            return Ok(false);
        }
        let url = format!("{}/health", self.server_url());
        match self
            .client
            .get(&url)
            .timeout(tokio::time::Duration::from_secs(3))
            .send()
            .await
        {
            Ok(resp) => Ok(resp.status().is_success()),
            Err(_) => Ok(false),
        }
    }

    fn model_info(&self) -> Option<ModelInfo> {
        if self.loaded {
            Some(ModelInfo {
                name: self.model_name.clone(),
                context_size: self.context_size,
                gpu_layers: -1,
                backend_name: "vllm".to_string(),
                draft_model: None,
            })
        } else {
            None
        }
    }

    fn boxed_clone(&self) -> Box<dyn Backend> {
        Box::new(VllmBackend {
            hardware: self.hardware.clone(),
            loaded: self.loaded,
            model_path: self.model_path.clone(),
            model_name: self.model_name.clone(),
            context_size: self.context_size,
            server_handle: None,
            server_port: self.server_port,
            client: self.client.clone(),
        })
    }
}

impl Drop for VllmBackend {
    fn drop(&mut self) {
        if let Some(mut child) = self.server_handle.take() {
            let _ = child.start_kill();
        }
    }
}

fn find_free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| {
            let addr = listener.local_addr()?;
            Ok(addr.port())
        })
        .unwrap_or(9091)
}

trait IsNullValue {
    fn is_null_value(&self) -> bool;
}

impl IsNullValue for &str {
    fn is_null_value(&self) -> bool {
        self == &"null" || self.is_empty()
    }
}
