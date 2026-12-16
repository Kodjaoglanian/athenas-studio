use async_trait::async_trait;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Instant;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use athenas_core::{AthenasError, HardwareInfo, Result};

use crate::backend::{Backend, ModelInfo};
use crate::types::{
    ChatMessage, ChatRequest, ChatResponse, CompletionRequest, CompletionResponse, InferenceStats,
    MessageContent, ModelLoadConfig, StreamChunk, ToolCall,
};

/// Default base URL for the singleton Magnitude daemon (`magnitude serve`).
pub const DEFAULT_MAGNITUDE_URL: &str = "http://127.0.0.1:10100";

/// Locate the `magnitude` CLI binary in `PATH` or default install locations
/// (`~/.magnitude/bin/magnitude`, `~/.magnitude/cli/magnitude`).
pub fn find_magnitude_binary() -> Option<PathBuf> {
    if let Ok(path) = which::which("magnitude") {
        return Some(path);
    }

    let home = dirs::home_dir()?;
    let bin_name = if cfg!(windows) {
        "magnitude.exe"
    } else {
        "magnitude"
    };

    for rel in [".magnitude/bin", ".magnitude/cli"] {
        let candidate = home.join(rel).join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    None
}

/// Resolve the Magnitude daemon base URL, honoring `ATHENAS_MAGNITUDE_URL`
/// when set and falling back to [`DEFAULT_MAGNITUDE_URL`].
pub fn magnitude_base_url() -> String {
    std::env::var("ATHENAS_MAGNITUDE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_MAGNITUDE_URL.to_string())
}

/// Pluggable backend for Magnitude (`magnitudedev/magnitude`).
///
/// Magnitude runs as a singleton local daemon per user on `http://127.0.0.1:10100`
/// (shared with the Magnitude Desktop app when open). On `load_model`, this
/// backend attaches to an existing healthy daemon or spawns `magnitude serve`,
/// registers the model's folder so Magnitude can discover Athenas-managed GGUFs,
/// loads the model via `magnitude models load <id>`, and routes OpenAI-compatible
/// chat requests to `/inference/v1/chat/completions`.
pub struct MagnitudeBackend {
    hardware: HardwareInfo,
    loaded: bool,
    model_path: String,
    model_name: String,
    magnitude_model_id: String,
    context_size: u32,
    base_url: String,
    server_handle: Option<tokio::process::Child>,
    owns_server: bool,
    client: reqwest::Client,
}

impl MagnitudeBackend {
    pub fn new(hardware: &HardwareInfo) -> Self {
        Self {
            hardware: hardware.clone(),
            loaded: false,
            model_path: String::new(),
            model_name: String::new(),
            magnitude_model_id: String::new(),
            context_size: 4096,
            base_url: magnitude_base_url(),
            server_handle: None,
            owns_server: false,
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .connect_timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }

    async fn is_daemon_healthy(&self) -> bool {
        let url = format!("{}/health", self.base_url);
        match self
            .client
            .get(&url)
            .timeout(std::time::Duration::from_secs(2))
            .send()
            .await
        {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        }
    }

    async fn ensure_daemon_running(&mut self) -> Result<Option<PathBuf>> {
        let bin = find_magnitude_binary();

        if self.is_daemon_healthy().await {
            info!("Attached to existing Magnitude daemon at {}", self.base_url);
            return Ok(bin);
        }

        let bin_path = bin.clone().ok_or_else(|| {
            AthenasError::Backend(
                "Magnitude CLI not found and no daemon is listening on http://127.0.0.1:10100. \
                 Install Magnitude with: curl -fsSL https://magnitude.dev/install.sh | sh \
                 (Windows: irm https://magnitude.dev/install.ps1 | iex)"
                    .to_string(),
            )
        })?;

        let mut cmd = tokio::process::Command::new(&bin_path);
        cmd.arg("serve");

        // Redirect stdout/stderr to a log file (or null) to avoid pipe buffer deadlocks.
        let log_files = dirs::home_dir().and_then(|home| {
            let dir = home.join(".athenas");
            let _ = std::fs::create_dir_all(&dir);
            let launch_id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default();
            let log_path = dir.join(format!("magnitude-server-{}.log", launch_id));
            let file = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&log_path)
                .ok()?;
            let file_clone = file.try_clone().ok()?;
            info!("Magnitude server logs: {}", log_path.display());
            Some((file, file_clone))
        });

        match log_files {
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
            "Starting Magnitude daemon via {} serve (expected at {})",
            bin_path.display(),
            self.base_url
        );

        let child = cmd.spawn().map_err(|e| {
            AthenasError::Backend(format!("Failed to start magnitude serve: {}", e))
        })?;

        self.server_handle = Some(child);
        self.owns_server = true;

        for _ in 0..60 {
            if self.is_daemon_healthy().await {
                info!("Magnitude daemon is ready at {}", self.base_url);
                return Ok(bin);
            }
            if let Some(ref mut child) = self.server_handle {
                if let Ok(Some(status)) = child.try_wait() {
                    self.server_handle = None;
                    self.owns_server = false;
                    return Err(AthenasError::Backend(format!(
                        "magnitude serve exited early with status: {}. Check ~/.athenas/magnitude-server-*.log",
                        status
                    )));
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }

        if let Some(mut child) = self.server_handle.take() {
            let _ = child.kill().await;
        }
        self.owns_server = false;

        Err(AthenasError::Backend(
            "Magnitude daemon failed to become healthy within 30 seconds".to_string(),
        ))
    }

    async fn register_model_folder(&self, bin: &Path, model_path: &str) {
        let path = Path::new(model_path);
        let folder = if path.is_dir() {
            Some(path.to_path_buf())
        } else if path.is_file() {
            path.parent().map(|p| p.to_path_buf())
        } else {
            None
        };

        let Some(dir) = folder else {
            return;
        };

        match tokio::process::Command::new(bin)
            .args(["models", "folders", "add"])
            .arg(&dir)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .await
        {
            Ok(out) if out.status.success() => {
                debug!("Registered model folder with Magnitude: {}", dir.display());
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr);
                debug!(
                    "magnitude models folders add {} returned {}: {}",
                    dir.display(),
                    out.status,
                    stderr.trim()
                );
            }
            Err(e) => {
                debug!("Could not run magnitude models folders add: {}", e);
            }
        }
    }

    async fn list_magnitude_models(&self, bin: Option<&Path>) -> MagnitudeCatalog {
        if let Some(bin_path) = bin {
            if let Ok(output) = tokio::process::Command::new(bin_path)
                .args(["models", "list", "--json"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .output()
                .await
            {
                if output.status.success() {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    let parsed = parse_models_list_json(&stdout);
                    if !parsed.is_empty() {
                        return parsed;
                    }
                }
            }
        }

        // Fallback: query the OpenAI-compatible models endpoint directly.
        let url = format!("{}/inference/v1/models", self.base_url);
        if let Ok(resp) = self
            .client
            .get(&url)
            .timeout(std::time::Duration::from_secs(5))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(text) = resp.text().await {
                    return parse_models_list_json(&text);
                }
            }
        }

        MagnitudeCatalog::default()
    }

    async fn cli_load_model(&self, bin: &Path, model_id: &str) -> Result<()> {
        info!("Loading model '{}' via Magnitude CLI", model_id);
        let output = tokio::process::Command::new(bin)
            .args(["models", "load", model_id])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .map_err(|e| {
                AthenasError::Backend(format!("Failed to execute magnitude models load: {}", e))
            })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().to_string()
            };
            return Err(AthenasError::Backend(format!(
                "magnitude models load '{}' failed ({}): {}",
                model_id, output.status, detail
            )));
        }

        Ok(())
    }

    async fn cli_stop_model(&self, model_id: &str) {
        let Some(bin) = find_magnitude_binary() else {
            return;
        };
        match tokio::process::Command::new(&bin)
            .args(["models", "stop", model_id])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .await
        {
            Ok(out) if out.status.success() => {
                info!("Stopped Magnitude model '{}'", model_id);
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr);
                warn!(
                    "magnitude models stop '{}' exited with {}: {}",
                    model_id,
                    out.status,
                    stderr.trim()
                );
            }
            Err(e) => {
                warn!("Failed to stop Magnitude model '{}': {}", model_id, e);
            }
        }
    }

    fn chat_completions_url(&self) -> String {
        format!("{}/inference/v1/chat/completions", self.base_url)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct MagnitudeCatalog {
    supported: Vec<MagnitudeModelEntry>,
    unsupported: Vec<MagnitudeUnsupportedEntry>,
}

impl MagnitudeCatalog {
    fn is_empty(&self) -> bool {
        self.supported.is_empty() && self.unsupported.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MagnitudeModelEntry {
    id: String,
    name: Option<String>,
    path: Option<String>,
    folder: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MagnitudeUnsupportedEntry {
    id: String,
    path: Option<String>,
    folder: Option<String>,
    detail: String,
}

fn parse_models_list_json(raw: &str) -> MagnitudeCatalog {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return MagnitudeCatalog::default();
    };

    let supported = val
        .as_array()
        .or_else(|| val.get("models").and_then(|v| v.as_array()))
        .or_else(|| val.get("data").and_then(|v| v.as_array()))
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let id = item
                        .get("modelId")
                        .or_else(|| item.get("id"))
                        .or_else(|| item.get("model_id"))
                        .or_else(|| item.get("slug"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())?;
                    let name = item
                        .pointer("/presentation/displayName")
                        .or_else(|| item.get("displayName"))
                        .or_else(|| item.get("name"))
                        .or_else(|| item.get("display_name"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    let path = item
                        .get("path")
                        .or_else(|| item.get("file_path"))
                        .or_else(|| item.get("filepath"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    let folder = item
                        .pointer("/origin/source/path")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    Some(MagnitudeModelEntry {
                        id,
                        name,
                        path,
                        folder,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let unsupported = val
        .get("unsupported")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    let id = item
                        .get("modelId")
                        .or_else(|| item.get("id"))
                        .or_else(|| item.get("model_id"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let path = item
                        .get("path")
                        .or_else(|| item.get("file_path"))
                        .or_else(|| item.get("filepath"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    let folder = item
                        .pointer("/origin/source/path")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    let detail = item
                        .get("detail")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("unsupported by Magnitude")
                        .to_string();
                    MagnitudeUnsupportedEntry {
                        id,
                        path,
                        folder,
                        detail,
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    MagnitudeCatalog {
        supported,
        unsupported,
    }
}

fn local_id_slug(id: &str) -> Option<&str> {
    let rest = id.strip_prefix("local:")?;
    rest.split(':').next().filter(|s| !s.is_empty())
}

fn paths_match(candidate: &str, target_raw: &str, target_canon: Option<&PathBuf>) -> bool {
    if candidate == target_raw {
        return true;
    }
    target_canon.is_some_and(|tc| std::fs::canonicalize(candidate).ok().as_ref() == Some(tc))
}

fn find_matched_model_id(catalog: &MagnitudeCatalog, model_path: &str) -> Result<Option<String>> {
    let target_path = Path::new(model_path);
    let target_filename = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model_path);
    let target_stem = target_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(model_path);
    let target_canon = std::fs::canonicalize(target_path).ok();
    let target_parent = target_path.parent().and_then(|p| p.to_str());
    let target_parent_canon = target_path
        .parent()
        .and_then(|p| std::fs::canonicalize(p).ok());
    let stem_lower = target_stem.to_lowercase();
    let filename_lower = target_filename.to_lowercase();

    // 0. Check if Magnitude explicitly marked this model as unsupported.
    if let Some(u) = catalog.unsupported.iter().find(|u| {
        (!u.id.is_empty() && u.id == model_path)
            || u.path
                .as_deref()
                .is_some_and(|p| paths_match(p, model_path, target_canon.as_ref()))
            || local_id_slug(&u.id).is_some_and(|slug| slug.to_lowercase() == stem_lower)
            || (target_parent.is_some()
                && u.folder.as_deref().is_some_and(|f| {
                    paths_match(f, target_parent.unwrap_or(""), target_parent_canon.as_ref())
                })
                && u.path.as_deref().is_some_and(|p| {
                    Path::new(p)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.to_lowercase() == stem_lower)
                }))
    }) {
        return Err(AthenasError::Backend(format!(
            "Magnitude does not support '{}': {}",
            target_filename, u.detail
        )));
    }

    let candidates = &catalog.supported;

    // 1. Exact ID match
    if let Some(m) = candidates.iter().find(|m| m.id == model_path) {
        return Ok(Some(m.id.clone()));
    }

    // 2. Exact path match (raw or canonicalized)
    if let Some(m) = candidates.iter().find(|m| {
        m.path
            .as_deref()
            .is_some_and(|p| paths_match(p, model_path, target_canon.as_ref()))
    }) {
        return Ok(Some(m.id.clone()));
    }

    // 3. Magnitude `local:<slug>:<hash>` match against file stem (e.g. `local:lfm3-1.7b-qad-q4_0:...`)
    if let Some(m) = candidates
        .iter()
        .find(|m| local_id_slug(&m.id).is_some_and(|slug| slug.to_lowercase() == stem_lower))
    {
        return Ok(Some(m.id.clone()));
    }

    // 4. Folder match (`origin.source.path` == parent dir of the GGUF)
    if let Some(parent_str) = target_parent {
        let in_folder: Vec<&MagnitudeModelEntry> = candidates
            .iter()
            .filter(|m| {
                m.folder
                    .as_deref()
                    .is_some_and(|f| paths_match(f, parent_str, target_parent_canon.as_ref()))
            })
            .collect();
        if let Some(m) = in_folder
            .iter()
            .find(|m| m.id.to_lowercase().contains(&stem_lower))
        {
            return Ok(Some(m.id.clone()));
        }
        if in_folder.len() == 1 {
            return Ok(Some(in_folder[0].id.clone()));
        }
    }

    // 5. Case-insensitive match on filename or stem against id, name, or entry path stem
    if let Some(m) = candidates.iter().find(|m| {
        m.id.to_lowercase() == stem_lower
            || m.id.to_lowercase() == filename_lower
            || m.name
                .as_deref()
                .is_some_and(|n| n.to_lowercase() == stem_lower)
            || m.path.as_deref().is_some_and(|p| {
                Path::new(p)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|f| f.to_lowercase() == filename_lower)
                    || Path::new(p)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.to_lowercase() == stem_lower)
            })
    }) {
        return Ok(Some(m.id.clone()));
    }

    Ok(None)
}

fn resolve_magnitude_model_id(catalog: &MagnitudeCatalog, model_path: &str) -> Result<String> {
    if let Some(matched) = find_matched_model_id(catalog, model_path)? {
        return Ok(matched);
    }

    let target_stem = Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(model_path);

    // Fallback: if user passed a filesystem path use its stem, else use raw model ID
    if model_path.contains(std::path::MAIN_SEPARATOR) || model_path.ends_with(".gguf") {
        Ok(target_stem.to_string())
    } else {
        Ok(model_path.to_string())
    }
}

fn build_chat_body(model_id: &str, request: &ChatRequest, stream: bool) -> serde_json::Value {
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
            let mut msg = serde_json::json!({
                "role": m.role.to_string(),
                "content": content,
            });
            if let Some(ref name) = m.name {
                msg["name"] = serde_json::Value::String(name.clone());
            }
            if let Some(ref tool_calls) = m.tool_calls {
                msg["tool_calls"] = tool_calls.clone();
            }
            if let Some(ref tool_call_id) = m.tool_call_id {
                msg["tool_call_id"] = serde_json::Value::String(tool_call_id.clone());
            }
            msg
        })
        .collect();

    let mut body = serde_json::json!({
        "model": model_id,
        "messages": messages,
        "temperature": request.temperature.unwrap_or(0.7),
        "top_p": request.top_p.unwrap_or(0.9),
        "max_tokens": request.max_tokens.unwrap_or(2048),
        "stream": stream,
    });

    if stream {
        body["stream_options"] = serde_json::json!({"include_usage": true});
    }
    if let Some(ref stop) = request.stop {
        if !stop.is_empty() {
            body["stop"] = serde_json::json!(stop);
        }
    }
    if let Some(seed) = request.seed {
        body["seed"] = serde_json::json!(seed);
    }
    if let Some(ref tools) = request.tools {
        body["tools"] = tools.clone();
    }
    if let Some(ref tool_choice) = request.tool_choice {
        body["tool_choice"] = tool_choice.clone();
    }
    if let Some(ref rf) = request.response_format {
        body["response_format"] = rf.clone();
    }
    if let Some(ref effort) = request.reasoning_effort {
        body["reasoning_effort"] = serde_json::Value::String(effort.clone());
    }
    if let Some(top_k) = request.top_k {
        body["top_k"] = serde_json::json!(top_k);
    }
    if let Some(pp) = request.presence_penalty {
        body["presence_penalty"] = serde_json::json!(pp);
    }
    if let Some(fp) = request.frequency_penalty {
        body["frequency_penalty"] = serde_json::json!(fp);
    }

    body
}

fn parse_chat_response(
    model_name: &str,
    result: &serde_json::Value,
    elapsed_ms: u64,
) -> ChatResponse {
    let message = result.pointer("/choices/0/message");

    let content = message
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let reasoning_content = message
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);

    let tool_calls = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| serde_json::from_value::<Vec<ToolCall>>(v.clone()).ok())
        .filter(|tc| !tc.is_empty());

    let finish_reason = result
        .pointer("/choices/0/finish_reason")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && *s != "null")
        .map(String::from);

    let stop_reason = result
        .pointer("/choices/0/stop_reason")
        .or_else(|| result.pointer("/choices/0/stopping_word"))
        .or_else(|| result.get("stopping_word"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && *s != "null")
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

    let tokens_per_second = if elapsed_ms > 0 && completion_tokens > 0 {
        (completion_tokens as f64 / (elapsed_ms as f64 / 1000.0)) as f32
    } else {
        0.0
    };

    ChatResponse {
        model: model_name.to_string(),
        message: ChatMessage::assistant(content),
        stats: InferenceStats {
            tokens_generated: completion_tokens,
            tokens_prompt: prompt_tokens,
            time_total_ms: elapsed_ms,
            tokens_per_second,
        },
        reasoning_content,
        tool_calls,
        finish_reason,
        stop_reason,
    }
}

#[async_trait]
impl Backend for MagnitudeBackend {
    fn name(&self) -> &str {
        "magnitude"
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    async fn load_model(&mut self, config: ModelLoadConfig) -> Result<()> {
        if self.loaded && !self.magnitude_model_id.is_empty() {
            let prev = self.magnitude_model_id.clone();
            self.cli_stop_model(&prev).await;
            self.loaded = false;
        }

        let bin = self.ensure_daemon_running().await?;

        if let Some(ref bin_path) = bin {
            self.register_model_folder(bin_path, &config.model_path)
                .await;
        }

        // Magnitude indexes newly added folders asynchronously; retry briefly so
        // `local:<slug>:<hash>` (or an `unsupported` diagnosis) has time to appear.
        let mut resolved_id = None;
        for attempt in 0..6 {
            let catalog = self.list_magnitude_models(bin.as_deref()).await;
            if let Some(matched) = find_matched_model_id(&catalog, &config.model_path)? {
                resolved_id = Some(matched);
                break;
            }
            if attempt < 5 {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
        }
        let resolved_id = match resolved_id {
            Some(id) => id,
            None => {
                let catalog = self.list_magnitude_models(bin.as_deref()).await;
                resolve_magnitude_model_id(&catalog, &config.model_path)?
            }
        };

        if let Some(ref bin_path) = bin {
            self.cli_load_model(bin_path, &resolved_id).await?;
        }

        self.model_path = config.model_path.clone();
        self.model_name = Path::new(&config.model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&resolved_id)
            .to_string();
        self.magnitude_model_id = resolved_id;
        self.context_size = config.context_size;
        self.loaded = true;

        info!(
            "Magnitude backend ready: model='{}' (id='{}') at {}",
            self.model_name, self.magnitude_model_id, self.base_url
        );
        Ok(())
    }

    async fn unload_model(&mut self) -> Result<()> {
        if self.loaded && !self.magnitude_model_id.is_empty() {
            let id = self.magnitude_model_id.clone();
            self.cli_stop_model(&id).await;
        }
        self.loaded = false;
        self.model_path.clear();
        self.model_name.clear();
        self.magnitude_model_id.clear();
        Ok(())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let start = Instant::now();
        let body = build_chat_body(&self.magnitude_model_id, &request, false);
        let url = self.chat_completions_url();

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Magnitude request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "Magnitude returned {}: {}",
                status, text
            )));
        }

        let result: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AthenasError::Backend(format!("Invalid Magnitude response: {}", e)))?;

        let elapsed_ms = start.elapsed().as_millis() as u64;
        Ok(parse_chat_response(&self.model_name, &result, elapsed_ms))
    }

    async fn chat_stream(&self, request: ChatRequest, tx: mpsc::Sender<StreamChunk>) -> Result<()> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let start = Instant::now();
        let body = build_chat_body(&self.magnitude_model_id, &request, true);
        let url = self.chat_completions_url();

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Magnitude request failed: {}", e)))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AthenasError::Backend(format!(
                "Magnitude returned {}: {}",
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
            let chunk = chunk_result
                .map_err(|e| AthenasError::Backend(format!("Magnitude stream error: {}", e)))?;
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
                    if let Some(usage) = json.get("usage").filter(|u| u.is_object()) {
                        let elapsed_ms = start.elapsed().as_millis() as u64;
                        let completion_tokens = usage
                            .get("completion_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32;
                        let prompt_tokens = usage
                            .get("prompt_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32;
                        let tps = if elapsed_ms > 0 && completion_tokens > 0 {
                            (completion_tokens as f64 / (elapsed_ms as f64 / 1000.0)) as f32
                        } else {
                            0.0
                        };
                        last_stats = Some(InferenceStats {
                            tokens_generated: completion_tokens,
                            tokens_prompt: prompt_tokens,
                            time_total_ms: elapsed_ms,
                            tokens_per_second: tps,
                        });
                    }

                    let delta = json.pointer("/choices/0/delta");

                    let reasoning = delta
                        .and_then(|d| d.get("reasoning_content").or_else(|| d.get("reasoning")))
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
                        .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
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
                        .filter(|s| !s.is_empty() && *s != "null")
                    {
                        last_finish_reason = Some(reason.to_string());
                    }
                    if let Some(sr) = json
                        .pointer("/choices/0/stop_reason")
                        .or_else(|| json.pointer("/choices/0/stopping_word"))
                        .or_else(|| json.get("stopping_word"))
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
        // Magnitude exposes chat/responses/messages endpoints rather than legacy /v1/completions.
        // Wrap the prompt as a single user message so completion callers work transparently.
        let chat_req = ChatRequest {
            model: request.model,
            messages: vec![ChatMessage::user(request.prompt)],
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            max_tokens: request.max_tokens,
            stream: false,
            stop: request.stop,
            seed: request.seed,
            response_format: request.response_format,
            grammar: request.grammar,
            ..Default::default()
        };
        let resp = self.chat(chat_req).await?;
        Ok(CompletionResponse {
            model: resp.model,
            text: resp.message.content.as_text(),
            stats: resp.stats,
            stop_reason: resp.stop_reason,
        })
    }

    async fn complete_stream(
        &self,
        request: CompletionRequest,
        tx: mpsc::Sender<StreamChunk>,
    ) -> Result<()> {
        let chat_req = ChatRequest {
            model: request.model,
            messages: vec![ChatMessage::user(request.prompt)],
            temperature: request.temperature,
            top_p: request.top_p,
            max_tokens: request.max_tokens,
            stream: true,
            stop: request.stop,
            seed: request.seed,
            response_format: request.response_format,
            grammar: request.grammar,
            ..Default::default()
        };
        self.chat_stream(chat_req, tx).await
    }

    async fn health_check(&self) -> Result<bool> {
        if !self.loaded {
            return Ok(false);
        }
        Ok(self.is_daemon_healthy().await)
    }

    fn model_info(&self) -> Option<ModelInfo> {
        if self.loaded {
            Some(ModelInfo {
                name: self.model_name.clone(),
                context_size: self.context_size,
                gpu_layers: -1,
                backend_name: "magnitude".to_string(),
                draft_model: None,
            })
        } else {
            None
        }
    }

    fn boxed_clone(&self) -> Box<dyn Backend> {
        Box::new(MagnitudeBackend {
            hardware: self.hardware.clone(),
            loaded: self.loaded,
            model_path: self.model_path.clone(),
            model_name: self.model_name.clone(),
            magnitude_model_id: self.magnitude_model_id.clone(),
            context_size: self.context_size,
            base_url: self.base_url.clone(),
            server_handle: None,
            owns_server: false,
            client: self.client.clone(),
        })
    }
}

impl Drop for MagnitudeBackend {
    fn drop(&mut self) {
        if self.owns_server {
            if let Some(mut child) = self.server_handle.take() {
                let _ = child.start_kill();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ContentPart, ImageUrl, Role};

    #[test]
    fn parse_models_list_handles_array_models_and_openai_data() {
        let from_array = parse_models_list_json(
            r#"[{"id":"qwen3.5-9b","name":"Qwen 3.5 9B","path":"/models/qwen3.5-9b.gguf"}]"#,
        );
        assert_eq!(from_array.supported.len(), 1);
        assert_eq!(from_array.supported[0].id, "qwen3.5-9b");
        assert_eq!(
            from_array.supported[0].path.as_deref(),
            Some("/models/qwen3.5-9b.gguf")
        );

        let from_data = parse_models_list_json(r#"{"object":"list","data":[{"id":"gemma-4"}]}"#);
        assert_eq!(from_data.supported.len(), 1);
        assert_eq!(from_data.supported[0].id, "gemma-4");

        let from_models =
            parse_models_list_json(r#"{"models":[{"slug":"llama-3","display_name":"Llama 3"}]}"#);
        assert_eq!(from_models.supported.len(), 1);
        assert_eq!(from_models.supported[0].id, "llama-3");
        assert_eq!(from_models.supported[0].name.as_deref(), Some("Llama 3"));

        let from_magnitude_cli = parse_models_list_json(
            r#"{
                "models": [{
                    "modelId": "local:lfm3-1.7b-qad-q4_0:ce7805ce95d4",
                    "origin": {
                        "_tag": "Found",
                        "source": {
                            "_tag": "Folder",
                            "path": "/home/user/.athenas/models/LiquidAI__LFM3-1.7B-GGUF"
                        }
                    },
                    "presentation": {
                        "displayName": "LFM3 1.7B",
                        "variantLabel": "QAD-Q4_0"
                    }
                }],
                "unsupported": [{
                    "modelId": "local:nanbeige4.3-3b-aa-q4_k_m:52a1f0e5eee1",
                    "path": "/home/user/.athenas/models/Nanbeige__Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf",
                    "detail": "no registered model family recognizes architecture \"nanbeige\""
                }]
            }"#,
        );
        assert_eq!(from_magnitude_cli.supported.len(), 1);
        assert_eq!(
            from_magnitude_cli.supported[0].id,
            "local:lfm3-1.7b-qad-q4_0:ce7805ce95d4"
        );
        assert_eq!(
            from_magnitude_cli.supported[0].name.as_deref(),
            Some("LFM3 1.7B")
        );
        assert_eq!(
            from_magnitude_cli.supported[0].folder.as_deref(),
            Some("/home/user/.athenas/models/LiquidAI__LFM3-1.7B-GGUF")
        );
        assert_eq!(from_magnitude_cli.unsupported.len(), 1);
        assert!(from_magnitude_cli.unsupported[0]
            .detail
            .contains("nanbeige"));
    }

    #[test]
    fn resolve_model_id_matches_id_path_stem_local_slug_and_unsupported() {
        let catalog = MagnitudeCatalog {
            supported: vec![
                MagnitudeModelEntry {
                    id: "qwen3.5-35b-a3b".to_string(),
                    name: Some("Qwen3.5-35B-A3B-UD-IQ4_XS".to_string()),
                    path: Some("/root/.athenas/models/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf".to_string()),
                    folder: None,
                },
                MagnitudeModelEntry {
                    id: "local:lfm3-1.7b-qad-q4_0:ce7805ce95d4".to_string(),
                    name: Some("LFM3 1.7B".to_string()),
                    path: None,
                    folder: Some(
                        "/home/user/.athenas/models/LiquidAI__LFM3-1.7B-GGUF".to_string(),
                    ),
                },
                MagnitudeModelEntry {
                    id: "gemma-4-12b".to_string(),
                    name: None,
                    path: None,
                    folder: None,
                },
            ],
            unsupported: vec![MagnitudeUnsupportedEntry {
                id: "local:nanbeige4.3-3b-aa-q4_k_m:52a1f0e5eee1".to_string(),
                path: Some(
                    "/home/user/.athenas/models/Nanbeige__Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf"
                        .to_string(),
                ),
                folder: Some(
                    "/home/user/.athenas/models/Nanbeige__Nanbeige4.3-3B-GGUF".to_string(),
                ),
                detail: "no registered model family recognizes architecture \"nanbeige\""
                    .to_string(),
            }],
        };

        assert_eq!(
            resolve_magnitude_model_id(&catalog, "gemma-4-12b").unwrap(),
            "gemma-4-12b"
        );
        assert_eq!(
            resolve_magnitude_model_id(
                &catalog,
                "/root/.athenas/models/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf"
            )
            .unwrap(),
            "qwen3.5-35b-a3b"
        );
        assert_eq!(
            resolve_magnitude_model_id(&catalog, "/other/dir/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf")
                .unwrap(),
            "qwen3.5-35b-a3b"
        );
        assert_eq!(
            resolve_magnitude_model_id(
                &catalog,
                "/home/user/.athenas/models/LiquidAI__LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf"
            )
            .unwrap(),
            "local:lfm3-1.7b-qad-q4_0:ce7805ce95d4"
        );
        assert_eq!(
            resolve_magnitude_model_id(&catalog, "unknown-catalog-id").unwrap(),
            "unknown-catalog-id"
        );
        assert_eq!(
            resolve_magnitude_model_id(&catalog, "/models/Custom-Model-Q4.gguf").unwrap(),
            "Custom-Model-Q4"
        );

        let err = resolve_magnitude_model_id(
            &catalog,
            "/home/user/.athenas/models/Nanbeige__Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf",
        )
        .unwrap_err();
        assert!(err.to_string().contains("nanbeige"));
    }

    #[test]
    fn build_chat_body_includes_multimodal_tools_and_stream_options() {
        let req = ChatRequest {
            model: "ignored".to_string(),
            messages: vec![
                ChatMessage::system("You are helpful."),
                ChatMessage::user_multimodal(vec![
                    ContentPart::Text {
                        text: "Describe this".to_string(),
                    },
                    ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: "data:image/png;base64,AAAA".to_string(),
                            detail: Some("high".to_string()),
                        },
                    },
                ]),
                ChatMessage {
                    role: Role::Tool,
                    content: MessageContent::Text("{\"ok\":true}".to_string()),
                    name: Some("lookup".to_string()),
                    tool_calls: None,
                    tool_call_id: Some("call_1".to_string()),
                },
            ],
            temperature: Some(0.3),
            top_p: Some(0.85),
            max_tokens: Some(512),
            stream: true,
            stop: Some(vec!["STOP".to_string()]),
            seed: Some(42),
            tools: Some(serde_json::json!([{"type": "function"}])),
            tool_choice: Some(serde_json::json!("auto")),
            reasoning_effort: Some("low".to_string()),
            ..Default::default()
        };

        let body = build_chat_body("qwen3.5-9b", &req, true);
        assert_eq!(body["model"], "qwen3.5-9b");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["seed"], 42);
        assert_eq!(body["reasoning_effort"], "low");
        assert_eq!(body["messages"][2]["tool_call_id"], "call_1");
        assert_eq!(body["messages"][2]["name"], "lookup");
    }

    #[test]
    fn parse_chat_response_extracts_reasoning_tool_calls_and_tps() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Done.",
                    "reasoning_content": "Thinking step...",
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"SP\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 100
            }
        });

        let parsed = parse_chat_response("qwen3.5-9b", &raw, 2000);
        assert_eq!(parsed.model, "qwen3.5-9b");
        assert_eq!(parsed.message.content.as_text(), "Done.");
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("Thinking step...")
        );
        assert_eq!(parsed.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(parsed.stats.tokens_prompt, 50);
        assert_eq!(parsed.stats.tokens_generated, 100);
        assert_eq!(parsed.stats.time_total_ms, 2000);
        assert!((parsed.stats.tokens_per_second - 50.0).abs() < 0.01);
        let tcs = parsed.tool_calls.unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "get_weather");
    }
}
