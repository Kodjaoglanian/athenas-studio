use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Role::System => write!(f, "system"),
            Role::User => write!(f, "user"),
            Role::Assistant => write!(f, "assistant"),
            Role::Tool => write!(f, "tool"),
        }
    }
}

/// A single content part in a multimodal message (OpenAI vision format).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrl {
    /// Either a data URI (data:image/png;base64,...) or a remote URL
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Message content: either plain text or an array of content parts (multimodal).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }

    pub fn has_images(&self) -> bool {
        match self {
            MessageContent::Text(_) => false,
            MessageContent::Parts(parts) => parts
                .iter()
                .any(|p| matches!(p, ContentPart::ImageUrl { .. })),
        }
    }
}

impl Default for MessageContent {
    fn default() -> Self {
        MessageContent::Text(String::new())
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        MessageContent::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        MessageContent::Text(s.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: MessageContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: MessageContent::Text(content.into()),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
    /// Create a user message with multimodal content (text + images)
    pub fn user_multimodal(parts: Vec<ContentPart>) -> Self {
        Self {
            role: Role::User,
            content: MessageContent::Parts(parts),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub seed: Option<u64>,
    /// Optional tools/functions for function calling (OpenAI format)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    /// Tool choice: "auto", "none", "required", or specific tool
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// JSON mode / structured output: {"type": "json_object"} or {"type": "json_schema", "json_schema": {...}}
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    /// GBNF grammar string for grammar-constrained generation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
    /// Optional per-request reasoning effort ("none", "minimal", "low", "medium", "high")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub model: String,
    pub message: ChatMessage,
    pub stats: InferenceStats,
    /// Separated reasoning/thinking trace (OpenAI-compatible `reasoning_content`), if any
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls from the model (if function calling was used)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Finish reason: "stop", "tool_calls", "length", etc.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Exact stop sequence that halted generation, if stopped by a `stop` string (vLLM-compatible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    pub max_tokens: Option<u32>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub seed: Option<u64>,
    /// GBNF grammar string for grammar-constrained generation
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
    /// JSON mode / structured output: {"type": "json_object"} or {"type": "json_schema", ...}
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub model: String,
    pub text: String,
    pub stats: InferenceStats,
    /// Exact stop sequence that halted generation, if stopped by a `stop` string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct InferenceStats {
    pub tokens_generated: u32,
    pub tokens_prompt: u32,
    pub time_total_ms: u64,
    pub tokens_per_second: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamChunk {
    pub text: String,
    pub done: bool,
    pub stats: Option<InferenceStats>,
    /// True if this chunk is reasoning/thinking content (not regular response)
    #[serde(default)]
    pub is_reasoning: bool,
    /// Incremental OpenAI `delta.tool_calls` payload (when streaming tool calls)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls_delta: Option<serde_json::Value>,
    /// Final finish reason on the terminating chunk ("stop", "tool_calls", "length", etc.)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Exact stop sequence that halted generation, if stopped by a `stop` string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    /// Optional error message propagated to streaming clients when backend fails mid-stream
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLoadConfig {
    pub model_path: String,
    pub gpu_layers: i32,
    /// GPU runtime to use: auto, cuda, rocm, vulkan, metal, cpu
    #[serde(default)]
    pub gpu_runtime: athenas_core::GpuRuntime,
    /// Which GPU device to use (0, 1, 2, ...). None = use default.
    #[serde(default)]
    pub gpu_device: Option<u32>,
    pub context_size: u32,
    pub batch_size: u32,
    /// Physical microbatch size (`--ubatch-size`), decoupled from `batch_size`.
    #[serde(default = "default_ubatch_size")]
    pub ubatch_size: u32,
    pub threads: u32,
    pub flash_attention: bool,
    /// KV cache quantization (`f16`, `q8_0`, `q4_0`).
    #[serde(default)]
    pub kv_cache_type: athenas_core::KvCacheType,
    pub use_mmap: bool,
    pub use_mlock: bool,
    pub reasoning_enabled: bool,
    pub reasoning_budget: i32,
    /// Path to multimodal projector file (mmproj) for vision models.
    /// If None, auto-detection will be attempted in the model's directory.
    pub mmproj_path: Option<String>,
    /// LoRA adapter paths to load (one or more .gguf LoRA files)
    #[serde(default)]
    pub lora_paths: Vec<String>,
    /// Number of parallel slots for batched inference (decoding multiple sequences simultaneously)
    #[serde(default = "default_parallel_slots")]
    pub parallel_slots: u32,
    /// Path to a draft model for speculative decoding (smaller model that
    /// proposes tokens for the main model to verify). None = disabled.
    #[serde(default)]
    pub draft_model_path: Option<String>,
    /// Maximum number of tokens the draft model can propose per step.
    /// Higher = more speculative tokens but more compute if rejected.
    #[serde(default = "default_draft_max_tokens")]
    pub draft_max_tokens: u32,
    /// Minimum context size for the draft model.
    #[serde(default = "default_draft_min_ctx")]
    pub draft_min_ctx: u32,
    /// Model-free speculative decoding mode (`none`, `ngram-cache`, `ngram-simple`, `ngram-mod`).
    #[serde(default)]
    pub spec_mode: athenas_core::SpeculativeMode,
    /// Persist and reuse prompt KV prefixes on disk (`--slot-save-path` + `--cache-reuse`).
    #[serde(default = "default_true_bool")]
    pub prompt_cache_enabled: bool,
    /// Directory for persisted llama-server KV slots (auto-resolved if None).
    #[serde(default)]
    pub slot_save_path: Option<String>,
    /// Model loading / SSD-NVMe I/O strategy (`auto`, `mmap`, `mlock`, `mmap+mlock`, `dio`, `none`).
    #[serde(default)]
    pub load_mode: athenas_core::LoadMode,
    /// On-demand reading of large tensors from SSD/NVMe (`auto`, `on`, `off`; requires `mmap`).
    #[serde(default)]
    pub lazy_mode: athenas_core::LazyMode,
    /// Manual MoE expert offload mode (`off`, `all-cpu`, `first-n-layers`).
    #[serde(default)]
    pub moe_offload: athenas_core::MoeOffloadMode,
    /// Number of initial MoE layers kept on CPU when `moe_offload = first-n-layers`.
    #[serde(default)]
    pub moe_cpu_layers: u32,
    /// GPU cache size (MiB) for hot MoE experts kept in CPU RAM (`--moe-cache-mib`, 0 = disabled).
    #[serde(default)]
    pub moe_cache_mib: u32,
    /// Fraction (0.0–1.0) of MoE cache misses computed on CPU instead of GPU upload (`--moe-cache-cpu-share`).
    #[serde(default)]
    pub moe_cache_cpu_share: f32,
    /// Model-level generation defaults (used when a request omits them).
    #[serde(default = "default_temperature")]
    pub default_temperature: f32,
    #[serde(default = "default_top_p")]
    pub default_top_p: f32,
    #[serde(default)]
    pub default_min_p: Option<f32>,
    #[serde(default)]
    pub default_top_k: Option<u32>,
    #[serde(default)]
    pub default_repeat_penalty: Option<f32>,
    #[serde(default = "default_max_tokens")]
    pub default_max_tokens: u32,
    /// Allow installing missing system libraries (libgomp, Vulkan loader)
    /// via the OS package manager. Default false.
    #[serde(default)]
    pub auto_install_deps: bool,
}

fn default_ubatch_size() -> u32 {
    512
}

fn default_true_bool() -> bool {
    true
}

fn default_temperature() -> f32 {
    0.7
}

fn default_top_p() -> f32 {
    0.9
}

fn default_max_tokens() -> u32 {
    2048
}

fn default_draft_max_tokens() -> u32 {
    4
}

fn default_draft_min_ctx() -> u32 {
    512
}

fn default_parallel_slots() -> u32 {
    4
}

impl ModelLoadConfig {
    /// Single-source-of-truth builder combining global `AppConfig` with a
    /// per-model `ModelProfile`.
    pub fn from_profile(
        model_path: String,
        config: &athenas_core::AppConfig,
        profile: &athenas_core::ModelProfile,
    ) -> Self {
        let eff = profile.resolve(&config.inference);
        let draft_model_path = eff
            .draft_model
            .as_deref()
            .and_then(|p| athenas_core::resolve_draft_model_path(p, &config.paths.models_dir));
        let slot_save_path = if eff.prompt_cache_enabled {
            let key = athenas_core::ModelProfileStore::profile_key(&model_path);
            Some(
                config
                    .paths
                    .cache_dir
                    .join("slots")
                    .join(key)
                    .to_string_lossy()
                    .to_string(),
            )
        } else {
            None
        };
        Self {
            model_path,
            gpu_layers: eff.gpu_layers,
            gpu_runtime: config.inference.gpu_runtime,
            gpu_device: config.inference.gpu_device,
            context_size: eff.context_size,
            batch_size: eff.batch_size,
            ubatch_size: eff.ubatch_size,
            threads: config.inference.default_threads,
            flash_attention: eff.flash_attention,
            kv_cache_type: eff.kv_cache_type,
            use_mmap: true,
            use_mlock: false,
            reasoning_enabled: eff.reasoning_enabled,
            reasoning_budget: eff.reasoning_budget,
            mmproj_path: None,
            lora_paths: config.inference.lora_paths.clone(),
            parallel_slots: eff.parallel_slots,
            draft_model_path,
            draft_max_tokens: eff.draft_max_tokens,
            draft_min_ctx: config.inference.draft_min_ctx,
            spec_mode: eff.spec_mode,
            prompt_cache_enabled: eff.prompt_cache_enabled,
            slot_save_path,
            load_mode: eff.load_mode,
            lazy_mode: eff.lazy_mode,
            moe_offload: eff.moe_offload,
            moe_cpu_layers: eff.moe_cpu_layers,
            moe_cache_mib: eff.moe_cache_mib,
            moe_cache_cpu_share: eff.moe_cache_cpu_share,
            default_temperature: eff.temperature,
            default_top_p: eff.top_p,
            default_min_p: eff.min_p,
            default_top_k: eff.top_k,
            default_repeat_penalty: eff.repeat_penalty,
            default_max_tokens: eff.max_tokens,
            auto_install_deps: config.inference.auto_install_deps,
        }
    }
}

impl Default for ModelLoadConfig {
    fn default() -> Self {
        let total_threads = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);
        Self {
            model_path: String::new(),
            gpu_layers: -1,
            gpu_runtime: athenas_core::GpuRuntime::Auto,
            gpu_device: None,
            context_size: 2048,
            batch_size: 512,
            ubatch_size: 512,
            // Leave at least 1 core free for the system
            threads: total_threads.saturating_sub(1).max(1),
            flash_attention: true,
            kv_cache_type: athenas_core::KvCacheType::Q8_0,
            use_mmap: true,
            use_mlock: false,
            reasoning_enabled: true,
            reasoning_budget: -1,
            mmproj_path: None,
            lora_paths: Vec::new(),
            parallel_slots: 4,
            draft_model_path: None,
            draft_max_tokens: 4,
            draft_min_ctx: 512,
            spec_mode: athenas_core::SpeculativeMode::None,
            prompt_cache_enabled: true,
            slot_save_path: None,
            load_mode: athenas_core::LoadMode::Auto,
            lazy_mode: athenas_core::LazyMode::Auto,
            moe_offload: athenas_core::MoeOffloadMode::Off,
            moe_cpu_layers: 0,
            moe_cache_mib: 0,
            moe_cache_cpu_share: 0.0,
            default_temperature: 0.7,
            default_top_p: 0.9,
            default_min_p: None,
            default_top_k: None,
            default_repeat_penalty: None,
            default_max_tokens: 2048,
            auto_install_deps: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct InferenceConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: u32,
    pub repeat_penalty: f32,
    pub seed: Option<u64>,
}

// ─── Embeddings ───

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    /// Single string or array of strings
    pub input: EmbeddingInput,
    #[serde(default = "default_encoding_format")]
    pub encoding_format: String,
}

fn default_encoding_format() -> String {
    "float".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Batch(Vec<String>),
}

impl EmbeddingInput {
    pub fn as_vec(&self) -> Vec<&str> {
        match self {
            EmbeddingInput::Single(s) => vec![s.as_str()],
            EmbeddingInput::Batch(v) => v.iter().map(|s| s.as_str()).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub embedding: Vec<f32>,
    pub index: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

// ─── Function Calling / Tool Use ───

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    pub description: Option<String>,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Specific(ToolChoiceSpecific),
}

impl Serialize for ToolChoice {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ToolChoice::Auto => serializer.serialize_str("auto"),
            ToolChoice::None => serializer.serialize_str("none"),
            ToolChoice::Required => serializer.serialize_str("required"),
            ToolChoice::Specific(spec) => spec.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "lowercase")]
        enum ToolChoiceMode {
            Auto,
            None,
            Required,
        }

        #[derive(Deserialize)]
        #[serde(untagged)]
        enum ToolChoiceHelper {
            Mode(ToolChoiceMode),
            Specific(ToolChoiceSpecific),
        }

        match ToolChoiceHelper::deserialize(deserializer)? {
            ToolChoiceHelper::Mode(ToolChoiceMode::Auto) => Ok(ToolChoice::Auto),
            ToolChoiceHelper::Mode(ToolChoiceMode::None) => Ok(ToolChoice::None),
            ToolChoiceHelper::Mode(ToolChoiceMode::Required) => Ok(ToolChoice::Required),
            ToolChoiceHelper::Specific(spec) => Ok(ToolChoice::Specific(spec)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolChoiceSpecific {
    #[serde(rename = "type")]
    pub choice_type: String,
    pub function: ToolChoiceFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolChoiceFunction {
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

// ─── Tokenization ───

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeRequest {
    /// Text to tokenize (or detokenize if `detokenize` is true)
    pub text: String,
    /// If true, treat `text` as a comma-separated list of token IDs to detokenize
    #[serde(default)]
    pub detokenize: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeResponse {
    /// Token IDs (for tokenize)
    pub tokens: Vec<u32>,
    /// Number of tokens
    pub count: usize,
    /// Decoded text (only present for detokenize)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

// ---------------------------------------------------------------------------
// Whisper / Audio transcription types
// ---------------------------------------------------------------------------

/// Request for audio transcription (OpenAI-compatible).
#[derive(Debug, Clone, Deserialize)]
pub struct TranscriptionRequest {
    /// Audio file bytes (multipart upload)
    pub audio_data: Vec<u8>,
    /// Original filename (used to detect format: .wav, .mp3, .flac, etc.)
    pub filename: String,
    /// Whisper model path (GGUF)
    pub model: String,
    /// Language hint (e.g. "en", "pt", "auto")
    #[serde(default)]
    pub language: Option<String>,
    /// Output format: "text", "json", "srt", "vtt"
    #[serde(default)]
    pub response_format: Option<String>,
    /// Translate to English
    #[serde(default)]
    pub translate: Option<bool>,
    /// Max segment length in characters
    #[serde(default)]
    pub max_len: Option<u32>,
}

/// Response from audio transcription.
#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionResponse {
    /// Transcribed text
    pub text: String,
    /// Language detected (if auto-detected)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Duration in seconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// Segments with timestamps (for SRT/VTT)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<TranscriptionSegment>,
}

/// A single transcription segment with timing.
#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionSegment {
    pub id: u32,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_choice_serde_roundtrip() {
        assert_eq!(
            serde_json::to_string(&ToolChoice::Auto).unwrap(),
            "\"auto\""
        );
        assert_eq!(
            serde_json::to_string(&ToolChoice::None).unwrap(),
            "\"none\""
        );
        assert_eq!(
            serde_json::to_string(&ToolChoice::Required).unwrap(),
            "\"required\""
        );

        assert_eq!(
            serde_json::from_str::<ToolChoice>("\"auto\"").unwrap(),
            ToolChoice::Auto
        );
        assert_eq!(
            serde_json::from_str::<ToolChoice>("\"none\"").unwrap(),
            ToolChoice::None
        );
        assert_eq!(
            serde_json::from_str::<ToolChoice>("\"required\"").unwrap(),
            ToolChoice::Required
        );

        let specific = ToolChoice::Specific(ToolChoiceSpecific {
            choice_type: "function".to_string(),
            function: ToolChoiceFunction {
                name: "get_weather".to_string(),
            },
        });
        let json = serde_json::to_string(&specific).unwrap();
        assert_eq!(serde_json::from_str::<ToolChoice>(&json).unwrap(), specific);

        assert!(serde_json::from_str::<ToolChoice>("null").is_err());
        assert!(serde_json::from_str::<ToolChoice>("\"invalid\"").is_err());
    }
}
