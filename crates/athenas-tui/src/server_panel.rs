use athenas_core::{
    AppConfig, BackendType, HardwareInfo, ModelInfo as RegistryModelInfo, ModelRegistry,
};
use athenas_inference::{Backend, BackendFactory, ModelLoadConfig};

/// Persisted TUI API key — created via POST /v1/keys on first connect
/// and stored in ~/.athenas/tui_key.json with mode 0600.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct TuiKeyFile {
    key_id: String,
    api_key: String,
}

fn tui_key_path() -> std::path::PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".athenas")
        .join("tui_key.json")
}

/// Load the persisted TUI API key. Returns (key_id, api_key).
pub fn load_tui_key() -> Option<(String, String)> {
    let content = std::fs::read_to_string(tui_key_path()).ok()?;
    let parsed: TuiKeyFile = serde_json::from_str(&content).ok()?;
    Some((parsed.key_id, parsed.api_key))
}

/// Save the TUI API key with owner-only permissions (0600 on Unix).
pub fn save_tui_key(key_id: &str, api_key: &str) {
    let path = tui_key_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let json = serde_json::json!({"key_id": key_id, "api_key": api_key});
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    if let Ok(mut f) = opts.open(&path) {
        use std::io::Write;
        let _ = f.write_all(json.to_string().as_bytes());
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ServerPhase {
    Configuring,
    LoadingModel,
    Running,
    Error,
}

#[derive(Debug, Clone)]
pub struct LoadedModelInfo {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub is_default: bool,
}

/// Info about a managed API key, fetched from the running server.
#[derive(Debug, Clone)]
pub struct ApiKeyInfo {
    pub key_id: String,
    pub api_key: String,
    pub name: String,
    pub active: bool,
    pub rate_limit_per_minute: u32,
    pub daily_token_limit: u64,
    pub allowed_models: Vec<String>,
    pub created_at: String,
    // Usage metrics (today's stats)
    pub usage_requests: u64,
    pub usage_tokens_prompt: u64,
    pub usage_tokens_generated: u64,
    pub usage_tokens_total: u64,
    pub usage_date: String,
    pub rate_limit_remaining: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerSubTab {
    General,
    Inference,
    Advanced,
    RagCache,
    OtelSecurity,
}

impl ServerSubTab {
    pub const ALL: [ServerSubTab; 5] = [
        ServerSubTab::General,
        ServerSubTab::Inference,
        ServerSubTab::Advanced,
        ServerSubTab::RagCache,
        ServerSubTab::OtelSecurity,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            ServerSubTab::General => "General",
            ServerSubTab::Inference => "Inference",
            ServerSubTab::Advanced => "Advanced",
            ServerSubTab::RagCache => "RAG & Cache",
            ServerSubTab::OtelSecurity => "OTEL & Security",
        }
    }

    pub fn index(&self) -> usize {
        match self {
            ServerSubTab::General => 0,
            ServerSubTab::Inference => 1,
            ServerSubTab::Advanced => 2,
            ServerSubTab::RagCache => 3,
            ServerSubTab::OtelSecurity => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConfigField {
    // Model selection
    ModelSelection,
    // Server config
    Host,
    Port,
    MaxConcurrent,
    RateLimit,
    TimeoutSecs,
    MaxBodySize,
    CorsEnabled,
    MetricsEnabled,
    CompressionEnabled,
    QueueVisibility,
    // Inference / optimization
    Backend,
    GpuRuntime,
    GpuDevice,
    GpuLayers,
    ContextSize,
    BatchSize,
    UBatchSize,
    Threads,
    FlashAttention,
    KvCacheType,
    // Generation params
    MaxTokens,
    Temperature,
    TopP,
    MinP,
    RepeatPenalty,
    Reasoning,
    ReasoningBudget,
    // Hardware protection
    RamReserve,
    CpuReserve,
    AutoResourceLimits,
    // Advanced inference
    ParallelSlots,
    LoraPaths,
    DraftModel,
    DraftMaxTokens,
    DraftMinCtx,
    SpecMode,
    PromptCacheEnabled,
    LoadMode,
    LazyMode,
    MoeOffload,
    MoeCpuLayers,
    MoeCacheMib,
    MoeCacheCpuShare,
    // Vector store
    VectorStoreEnabled,
    VectorStoreMaxDocs,
    VectorStoreTopK,
    // OpenTelemetry
    OtelEnabled,
    OtelEndpoint,
    OtelServiceName,
    OtelSampleRatio,
    OtelExportLogs,
    OtelExportMetrics,
    OtelEnvironment,
    // IP filter
    IpAllowlist,
    IpDenylist,
    // Actions
    StartServer,
    StopServer,
    LoadAdditionalModel,
    UnloadModel,
    SetDefaultModel,
    // API Key Management (multi-tenant) — opens a modal
    ManageApiKeys,
}

impl ConfigField {
    pub fn all() -> Vec<ConfigField> {
        vec![
            ConfigField::ModelSelection,
            ConfigField::Host,
            ConfigField::Port,
            ConfigField::MaxConcurrent,
            ConfigField::RateLimit,
            ConfigField::TimeoutSecs,
            ConfigField::MaxBodySize,
            ConfigField::CorsEnabled,
            ConfigField::MetricsEnabled,
            ConfigField::CompressionEnabled,
            ConfigField::QueueVisibility,
            ConfigField::Backend,
            ConfigField::GpuRuntime,
            ConfigField::GpuDevice,
            ConfigField::GpuLayers,
            ConfigField::ContextSize,
            ConfigField::BatchSize,
            ConfigField::UBatchSize,
            ConfigField::Threads,
            ConfigField::FlashAttention,
            ConfigField::KvCacheType,
            ConfigField::MaxTokens,
            ConfigField::Temperature,
            ConfigField::TopP,
            ConfigField::MinP,
            ConfigField::RepeatPenalty,
            ConfigField::Reasoning,
            ConfigField::ReasoningBudget,
            ConfigField::RamReserve,
            ConfigField::CpuReserve,
            ConfigField::AutoResourceLimits,
            ConfigField::ParallelSlots,
            ConfigField::LoraPaths,
            ConfigField::DraftModel,
            ConfigField::DraftMaxTokens,
            ConfigField::DraftMinCtx,
            ConfigField::SpecMode,
            ConfigField::PromptCacheEnabled,
            ConfigField::LoadMode,
            ConfigField::LazyMode,
            ConfigField::MoeOffload,
            ConfigField::MoeCpuLayers,
            ConfigField::MoeCacheMib,
            ConfigField::MoeCacheCpuShare,
            ConfigField::VectorStoreEnabled,
            ConfigField::VectorStoreMaxDocs,
            ConfigField::VectorStoreTopK,
            ConfigField::OtelEnabled,
            ConfigField::OtelEndpoint,
            ConfigField::OtelServiceName,
            ConfigField::OtelSampleRatio,
            ConfigField::OtelExportLogs,
            ConfigField::OtelExportMetrics,
            ConfigField::OtelEnvironment,
            ConfigField::IpAllowlist,
            ConfigField::IpDenylist,
            ConfigField::StartServer,
            ConfigField::StopServer,
            ConfigField::LoadAdditionalModel,
            ConfigField::UnloadModel,
            ConfigField::SetDefaultModel,
            ConfigField::ManageApiKeys,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            ConfigField::ModelSelection => "Model",
            ConfigField::Host => "Host",
            ConfigField::Port => "Port",
            ConfigField::MaxConcurrent => "Max Concurrent",
            ConfigField::RateLimit => "Rate Limit (req/s)",
            ConfigField::TimeoutSecs => "Timeout (secs)",
            ConfigField::MaxBodySize => "Max Body Size (MB)",
            ConfigField::CorsEnabled => "CORS",
            ConfigField::MetricsEnabled => "Metrics",
            ConfigField::CompressionEnabled => "Compression",
            ConfigField::QueueVisibility => "Queue Info",
            ConfigField::Backend => "Backend",
            ConfigField::GpuRuntime => "GPU Runtime",
            ConfigField::GpuDevice => "GPU Device",
            ConfigField::GpuLayers => "GPU Layers",
            ConfigField::ContextSize => "Context Size",
            ConfigField::BatchSize => "Batch Size",
            ConfigField::UBatchSize => "UBatch Size",
            ConfigField::Threads => "Threads",
            ConfigField::FlashAttention => "Flash Attention",
            ConfigField::KvCacheType => "KV Cache Type",
            ConfigField::MaxTokens => "Max Tokens",
            ConfigField::Temperature => "Temperature",
            ConfigField::TopP => "Top P",
            ConfigField::MinP => "Min P",
            ConfigField::RepeatPenalty => "Repeat Penalty",
            ConfigField::Reasoning => "Reasoning/Thinking",
            ConfigField::ReasoningBudget => "Reasoning Budget",
            ConfigField::RamReserve => "RAM Reserve (MB)",
            ConfigField::CpuReserve => "CPU Reserve (cores)",
            ConfigField::AutoResourceLimits => "Auto Resource Limits",
            ConfigField::ParallelSlots => "Parallel Slots",
            ConfigField::LoraPaths => "LoRA Adapters",
            ConfigField::DraftModel => "Draft Model",
            ConfigField::DraftMaxTokens => "Draft Max Tokens",
            ConfigField::DraftMinCtx => "Draft Min Ctx",
            ConfigField::SpecMode => "Speculative Mode",
            ConfigField::PromptCacheEnabled => "Prompt Disk Cache",
            ConfigField::LoadMode => "Model Load Mode",
            ConfigField::LazyMode => "NVMe Lazy Loading",
            ConfigField::MoeOffload => "MoE Offload",
            ConfigField::MoeCpuLayers => "MoE CPU Layers",
            ConfigField::MoeCacheMib => "MoE GPU Cache (MiB)",
            ConfigField::MoeCacheCpuShare => "MoE Cache CPU Share",
            ConfigField::VectorStoreEnabled => "Vector Store",
            ConfigField::VectorStoreMaxDocs => "VS Max Documents",
            ConfigField::VectorStoreTopK => "VS Default Top-K",
            ConfigField::OtelEnabled => "OpenTelemetry",
            ConfigField::OtelEndpoint => "OTLP Endpoint",
            ConfigField::OtelServiceName => "OTel Service Name",
            ConfigField::OtelSampleRatio => "OTel Sample Ratio",
            ConfigField::OtelExportLogs => "OTel Export Logs",
            ConfigField::OtelExportMetrics => "OTel Export Metrics",
            ConfigField::OtelEnvironment => "OTel Environment",
            ConfigField::IpAllowlist => "IP Allowlist",
            ConfigField::IpDenylist => "IP Denylist",
            ConfigField::StartServer => "Start Server",
            ConfigField::StopServer => "Stop Server",
            ConfigField::LoadAdditionalModel => "Load Additional Model",
            ConfigField::UnloadModel => "Unload Model",
            ConfigField::SetDefaultModel => "Set Default Model",
            ConfigField::ManageApiKeys => "Manage API Keys",
        }
    }

    pub fn section(&self) -> &'static str {
        match self {
            ConfigField::ModelSelection => "MODEL",
            ConfigField::Host
            | ConfigField::Port
            | ConfigField::MaxConcurrent
            | ConfigField::RateLimit
            | ConfigField::TimeoutSecs
            | ConfigField::MaxBodySize
            | ConfigField::CorsEnabled
            | ConfigField::MetricsEnabled
            | ConfigField::CompressionEnabled
            | ConfigField::QueueVisibility => "SERVER",
            ConfigField::Backend
            | ConfigField::GpuRuntime
            | ConfigField::GpuDevice
            | ConfigField::GpuLayers
            | ConfigField::ContextSize
            | ConfigField::BatchSize
            | ConfigField::UBatchSize
            | ConfigField::Threads
            | ConfigField::FlashAttention
            | ConfigField::KvCacheType
            | ConfigField::MaxTokens
            | ConfigField::Temperature
            | ConfigField::TopP
            | ConfigField::MinP
            | ConfigField::RepeatPenalty
            | ConfigField::Reasoning
            | ConfigField::ReasoningBudget
            | ConfigField::RamReserve
            | ConfigField::CpuReserve
            | ConfigField::AutoResourceLimits
            | ConfigField::ParallelSlots
            | ConfigField::LoraPaths
            | ConfigField::DraftModel
            | ConfigField::DraftMaxTokens
            | ConfigField::DraftMinCtx
            | ConfigField::SpecMode
            | ConfigField::PromptCacheEnabled
            | ConfigField::LoadMode
            | ConfigField::LazyMode
            | ConfigField::MoeOffload
            | ConfigField::MoeCpuLayers
            | ConfigField::MoeCacheMib
            | ConfigField::MoeCacheCpuShare => "ADVANCED",
            ConfigField::VectorStoreEnabled
            | ConfigField::VectorStoreMaxDocs
            | ConfigField::VectorStoreTopK => "VECTOR STORE",
            ConfigField::OtelEnabled
            | ConfigField::OtelEndpoint
            | ConfigField::OtelServiceName
            | ConfigField::OtelSampleRatio
            | ConfigField::OtelExportLogs
            | ConfigField::OtelExportMetrics
            | ConfigField::OtelEnvironment => "TRACING",
            ConfigField::IpAllowlist | ConfigField::IpDenylist => "SECURITY",
            ConfigField::StartServer
            | ConfigField::StopServer
            | ConfigField::LoadAdditionalModel
            | ConfigField::UnloadModel
            | ConfigField::SetDefaultModel => "ACTION",
            ConfigField::ManageApiKeys => "API KEYS",
        }
    }

    pub fn is_editable(&self) -> bool {
        !matches!(
            self,
            ConfigField::ModelSelection
                | ConfigField::StartServer
                | ConfigField::StopServer
                | ConfigField::LoadAdditionalModel
                | ConfigField::UnloadModel
                | ConfigField::SetDefaultModel
                | ConfigField::ManageApiKeys
        )
    }

    pub fn is_toggle(&self) -> bool {
        matches!(
            self,
            ConfigField::CorsEnabled
                | ConfigField::MetricsEnabled
                | ConfigField::CompressionEnabled
                | ConfigField::QueueVisibility
                | ConfigField::FlashAttention
                | ConfigField::Reasoning
                | ConfigField::AutoResourceLimits
                | ConfigField::PromptCacheEnabled
                | ConfigField::VectorStoreEnabled
                | ConfigField::OtelEnabled
                | ConfigField::OtelExportLogs
                | ConfigField::OtelExportMetrics
        )
    }

    pub fn is_action(&self) -> bool {
        matches!(
            self,
            ConfigField::StartServer
                | ConfigField::StopServer
                | ConfigField::LoadAdditionalModel
                | ConfigField::UnloadModel
                | ConfigField::SetDefaultModel
                | ConfigField::ManageApiKeys
        )
    }

    pub fn subtab(&self) -> ServerSubTab {
        match self {
            ConfigField::ModelSelection
            | ConfigField::Host
            | ConfigField::Port
            | ConfigField::MaxConcurrent
            | ConfigField::RateLimit
            | ConfigField::TimeoutSecs
            | ConfigField::MaxBodySize
            | ConfigField::CorsEnabled
            | ConfigField::MetricsEnabled
            | ConfigField::CompressionEnabled
            | ConfigField::QueueVisibility
            | ConfigField::StartServer
            | ConfigField::StopServer
            | ConfigField::LoadAdditionalModel
            | ConfigField::UnloadModel
            | ConfigField::SetDefaultModel
            | ConfigField::ManageApiKeys => ServerSubTab::General,
            ConfigField::Backend
            | ConfigField::GpuRuntime
            | ConfigField::GpuDevice
            | ConfigField::GpuLayers
            | ConfigField::ContextSize
            | ConfigField::BatchSize
            | ConfigField::UBatchSize
            | ConfigField::Threads
            | ConfigField::FlashAttention
            | ConfigField::KvCacheType
            | ConfigField::MaxTokens
            | ConfigField::Temperature
            | ConfigField::TopP
            | ConfigField::MinP
            | ConfigField::RepeatPenalty
            | ConfigField::Reasoning
            | ConfigField::ReasoningBudget => ServerSubTab::Inference,
            ConfigField::RamReserve
            | ConfigField::CpuReserve
            | ConfigField::AutoResourceLimits
            | ConfigField::ParallelSlots
            | ConfigField::LoraPaths
            | ConfigField::DraftModel
            | ConfigField::DraftMaxTokens
            | ConfigField::DraftMinCtx
            | ConfigField::SpecMode
            | ConfigField::PromptCacheEnabled
            | ConfigField::LoadMode
            | ConfigField::LazyMode
            | ConfigField::MoeOffload
            | ConfigField::MoeCpuLayers
            | ConfigField::MoeCacheMib
            | ConfigField::MoeCacheCpuShare => ServerSubTab::Advanced,
            ConfigField::VectorStoreEnabled
            | ConfigField::VectorStoreMaxDocs
            | ConfigField::VectorStoreTopK => ServerSubTab::RagCache,
            ConfigField::OtelEnabled
            | ConfigField::OtelEndpoint
            | ConfigField::OtelServiceName
            | ConfigField::OtelSampleRatio
            | ConfigField::OtelExportLogs
            | ConfigField::OtelExportMetrics
            | ConfigField::OtelEnvironment
            | ConfigField::IpAllowlist
            | ConfigField::IpDenylist => ServerSubTab::OtelSecurity,
        }
    }
}

/// Which field of the "Create API Key" form is being edited.
#[derive(Debug, Clone, PartialEq)]
pub enum KeyEditField {
    Name,
    RateLimit,
    TokenLimit,
    AllowedModels,
}

/// Estimated memory footprint for loading the currently selected model
/// with the panel's current GPU/context settings. Shown in the hardware
/// banner so the user knows the cost *before* starting the server.
#[derive(Debug, Clone)]
pub struct LoadEstimate {
    /// Model file size in MB
    pub model_size_mb: u64,
    /// Estimated host RAM needed in MB
    pub ram_mb: u64,
    /// Estimated VRAM needed in MB (None = CPU-only load)
    pub vram_mb: Option<u64>,
    /// Available system RAM in MB (0 = detection failed)
    pub ram_available_mb: u64,
    /// Free VRAM in MB on the target GPU (when offloading)
    pub vram_free_mb: Option<u64>,
    /// True when the model is fully offloaded to the GPU (gpu_layers = -1)
    pub full_gpu_offload: bool,
    /// True when some layers are offloaded (0 < gpu_layers)
    pub partial_gpu_offload: bool,
    /// GPU layers setting the estimate is based on
    pub gpu_layers: i32,
    /// Whether the target GPU is an APU (unified memory)
    pub is_apu: bool,
    /// Whether the estimate fits in the available memory
    pub fits: bool,
    /// Whether it fits but with little headroom (>= 90% of available RAM)
    pub tight: bool,
}

impl LoadEstimate {
    /// Identify the specific resource causing an OOM verdict:
    /// `(resource_label, needed_mb, available_mb)`. Returns `None` if it fits.
    pub fn shortfall(&self) -> Option<(&'static str, u64, u64)> {
        if self.fits {
            return None;
        }
        if let Some(vram_need) = self.vram_mb {
            if self.is_apu {
                if self.ram_available_mb > 0 && vram_need > self.ram_available_mb {
                    return Some(("unified memory", vram_need, self.ram_available_mb));
                }
            } else if let Some(vram_free) = self.vram_free_mb {
                if vram_free > 0 && vram_need > vram_free {
                    return Some(("VRAM", vram_need, vram_free));
                }
            }
        }
        if self.ram_available_mb > 0 && self.ram_mb > self.ram_available_mb {
            return Some(("RAM", self.ram_mb, self.ram_available_mb));
        }
        None
    }
}

pub struct ServerPanelState {
    pub fields: Vec<ConfigField>,
    pub active_subtab: ServerSubTab,
    pub selected: usize,
    pub editing: bool,
    pub edit_buffer: String,

    // Model selection
    pub models: Vec<RegistryModelInfo>,
    pub model_selected: usize,
    pub draft_candidates: Vec<RegistryModelInfo>,

    // Config values (edited copies)
    pub host: String,
    pub port: u16,
    pub max_concurrent: u32,
    pub rate_limit: u32,
    pub timeout_secs: u64,
    pub max_body_size: u32,
    pub cors_enabled: bool,
    pub metrics_enabled: bool,
    pub compression_enabled: bool,
    pub queue_visibility: bool,

    // Optimization
    pub backend: BackendType,
    pub gpu_layers: i32,
    pub gpu_runtime: athenas_core::GpuRuntime,
    pub gpu_device: Option<u32>,
    pub context_size: u32,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub threads: u32,
    pub flash_attention: bool,
    pub kv_cache_type: athenas_core::KvCacheType,

    // Generation params
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub reasoning_enabled: bool,
    pub reasoning_budget: i32,

    // Hardware protection
    pub ram_reserve_mb: u64,
    pub cpu_reserve_cores: u32,
    pub auto_resource_limits: bool,

    // Advanced inference
    pub parallel_slots: u32,
    pub lora_paths: String,
    pub draft_model: String,
    pub draft_max_tokens: u32,
    pub draft_min_ctx: u32,
    pub spec_mode: athenas_core::SpeculativeMode,
    pub prompt_cache_enabled: bool,
    pub load_mode: athenas_core::LoadMode,
    pub lazy_mode: athenas_core::LazyMode,
    pub moe_offload: athenas_core::MoeOffloadMode,
    pub moe_cpu_layers: u32,
    pub moe_cache_mib: u32,
    pub moe_cache_cpu_share: f32,
    /// Pass-through from config — allows auto-installing system deps
    /// (libgomp, Vulkan loader) via the OS package manager.
    pub auto_install_deps: bool,

    // Vector store
    pub vs_enabled: bool,
    pub vs_max_documents: usize,
    pub vs_top_k: usize,

    // OpenTelemetry
    pub otel_enabled: bool,
    pub otel_endpoint: String,
    pub otel_service_name: String,
    pub otel_sample_ratio: f64,
    pub otel_export_logs: bool,
    pub otel_export_metrics: bool,
    pub otel_environment: String,

    // IP filter
    pub ip_allowlist: String,
    pub ip_denylist: String,

    // Runtime state
    pub phase: ServerPhase,
    pub status_message: Option<String>,
    /// Whether the status message is an error (red) or info (cyan/green)
    pub status_is_error: bool,
    pub server_url: Option<String>,
    pub loaded_model_name: Option<String>,
    pub loaded_backend_name: Option<String>,
    pub loaded_models: Vec<LoadedModelInfo>,
    pub unload_model_selected: usize,
    pub default_model_selected: usize,

    // Hardware info for display
    pub hardware: HardwareInfo,

    // Multi-tenant API key management
    pub api_keys: Vec<ApiKeyInfo>,
    /// The TUI's own API key (created via POST /v1/keys on first connect
    /// and persisted in ~/.athenas/tui_key.json). Listing endpoints only
    /// return masked keys, so this is the only usable secret the TUI has.
    pub tui_api_key: Option<String>,
    pub tui_key_id: Option<String>,
    pub api_key_selected: usize,
    pub new_key_name: String,
    pub new_key_rate_limit: String,
    pub new_key_token_limit: String,
    pub new_key_allowed_models: String,
    pub editing_key_field: Option<KeyEditField>,
}

impl ServerPanelState {
    pub fn new(config: &AppConfig, hardware: HardwareInfo) -> Self {
        let registry = ModelRegistry::new(config.paths.models_dir.clone());
        let models = registry.list_local_models().unwrap_or_default();
        let draft_candidates = registry.list_draft_models().unwrap_or_default();

        Self {
            fields: ConfigField::all(),
            active_subtab: ServerSubTab::General,
            selected: 0,
            editing: false,
            edit_buffer: String::new(),
            models,
            model_selected: 0,
            draft_candidates,
            host: config.server.default_host.clone(),
            port: config.server.default_port,
            max_concurrent: config.server.max_concurrent_requests,
            rate_limit: config.server.rate_limit_per_second,
            timeout_secs: config.server.request_timeout_secs,
            max_body_size: config.server.max_body_size_mb,
            cors_enabled: config.server.cors_enabled,
            metrics_enabled: config.server.enable_metrics,
            compression_enabled: config.server.enable_compression,
            queue_visibility: config.server.queue_visibility,
            backend: config.inference.default_backend,
            gpu_layers: config.inference.default_gpu_layers,
            gpu_runtime: config.inference.gpu_runtime,
            gpu_device: config.inference.gpu_device,
            context_size: config.inference.default_context_size,
            batch_size: config.inference.default_batch_size,
            ubatch_size: config.inference.default_ubatch_size,
            threads: config.inference.default_threads,
            flash_attention: config.inference.flash_attention,
            kv_cache_type: config.inference.kv_cache_type,
            max_tokens: config.inference.default_max_tokens,
            temperature: config.inference.default_temperature,
            top_p: config.inference.default_top_p,
            min_p: config.inference.default_min_p,
            repeat_penalty: config.inference.default_repeat_penalty,
            reasoning_enabled: config.inference.reasoning_enabled,
            reasoning_budget: config.inference.reasoning_budget,
            ram_reserve_mb: config.inference.ram_reserve_mb,
            cpu_reserve_cores: config.inference.cpu_reserve_cores,
            auto_resource_limits: config.inference.auto_resource_limits,
            parallel_slots: config.inference.parallel_slots,
            lora_paths: config.inference.lora_paths.join(", "),
            draft_model: config
                .inference
                .draft_model
                .as_deref()
                .map(|s| s.replace(['\r', '\n'], "").trim().to_string())
                .unwrap_or_default(),
            draft_max_tokens: config.inference.draft_max_tokens,
            draft_min_ctx: config.inference.draft_min_ctx,
            spec_mode: config.inference.spec_mode,
            prompt_cache_enabled: config.inference.prompt_cache_enabled,
            load_mode: config.inference.load_mode,
            lazy_mode: config.inference.lazy_mode,
            moe_offload: config.inference.moe_offload,
            moe_cpu_layers: config.inference.moe_cpu_layers,
            moe_cache_mib: config.inference.moe_cache_mib,
            moe_cache_cpu_share: config.inference.moe_cache_cpu_share,
            auto_install_deps: config.inference.auto_install_deps,
            vs_enabled: config.server.vector_store.enabled,
            vs_max_documents: config.server.vector_store.max_documents,
            vs_top_k: config.server.vector_store.default_top_k,
            otel_enabled: config.server.otel.enabled,
            otel_endpoint: config.server.otel.endpoint.clone().unwrap_or_default(),
            otel_service_name: config.server.otel.service_name.clone(),
            otel_sample_ratio: config.server.otel.sample_ratio,
            otel_export_logs: config.server.otel.export_logs,
            otel_export_metrics: config.server.otel.export_metrics,
            otel_environment: config.server.otel.environment.clone().unwrap_or_default(),
            ip_allowlist: config.server.ip_allowlist.join(", "),
            ip_denylist: config.server.ip_denylist.join(", "),
            phase: ServerPhase::Configuring,
            status_message: None,
            status_is_error: false,
            server_url: None,
            loaded_model_name: None,
            loaded_backend_name: None,
            loaded_models: Vec::new(),
            unload_model_selected: 0,
            default_model_selected: 0,
            hardware,
            api_keys: Vec::new(),
            tui_api_key: None,
            tui_key_id: None,
            api_key_selected: 0,
            new_key_name: String::new(),
            new_key_rate_limit: "60".to_string(),
            new_key_token_limit: "0".to_string(),
            new_key_allowed_models: String::new(),
            editing_key_field: None,
        }
    }

    pub fn refresh_models(&mut self, config: &AppConfig) {
        let registry = ModelRegistry::new(config.paths.models_dir.clone());
        self.models = registry.list_local_models().unwrap_or_default();
        self.draft_candidates = registry.list_draft_models().unwrap_or_default();
        // Keep the selection in bounds — models may have been deleted
        // or added since the last scan.
        if self.models.is_empty() {
            self.model_selected = 0;
        } else if self.model_selected >= self.models.len() {
            self.model_selected = self.models.len() - 1;
        }
        self.load_profile_for_selected_model(config);
    }

    /// Set an informational status message (cyan/green in the status bar).
    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status_message = Some(msg.into());
        self.status_is_error = false;
    }

    /// Set an error status message (red in the status bar).
    pub fn set_error(&mut self, msg: impl Into<String>) {
        self.status_message = Some(msg.into());
        self.status_is_error = true;
    }

    /// Clear the status message.
    pub fn clear_status(&mut self) {
        self.status_message = None;
        self.status_is_error = false;
    }

    pub fn set_models(&mut self, models: Vec<RegistryModelInfo>) {
        let prev_path = self.selected_model_path();
        self.models = models;
        if let Some(ref prev) = prev_path {
            if let Some(idx) = self
                .models
                .iter()
                .position(|m| m.file_path.to_string_lossy() == *prev)
            {
                self.model_selected = idx;
                return;
            }
        }
        if self.models.is_empty() {
            self.model_selected = 0;
        } else if self.model_selected >= self.models.len() {
            self.model_selected = self.models.len() - 1;
        }
    }

    /// Sync shared config fields from `AppConfig` (e.g. after edits in Settings tab).
    pub fn sync_from_config(&mut self, config: &AppConfig) {
        self.host = config.server.default_host.clone();
        self.port = config.server.default_port;
        self.max_concurrent = config.server.max_concurrent_requests;
        self.rate_limit = config.server.rate_limit_per_second;
        self.timeout_secs = config.server.request_timeout_secs;
        self.max_body_size = config.server.max_body_size_mb;
        self.cors_enabled = config.server.cors_enabled;
        self.metrics_enabled = config.server.enable_metrics;
        self.compression_enabled = config.server.enable_compression;
        self.queue_visibility = config.server.queue_visibility;
        self.backend = config.inference.default_backend;
        self.gpu_layers = config.inference.default_gpu_layers;
        self.gpu_runtime = config.inference.gpu_runtime;
        self.gpu_device = config.inference.gpu_device;
        self.context_size = config.inference.default_context_size;
        self.batch_size = config.inference.default_batch_size;
        self.ubatch_size = config.inference.default_ubatch_size;
        self.threads = config.inference.default_threads;
        self.flash_attention = config.inference.flash_attention;
        self.kv_cache_type = config.inference.kv_cache_type;
        self.max_tokens = config.inference.default_max_tokens;
        self.temperature = config.inference.default_temperature;
        self.top_p = config.inference.default_top_p;
        self.min_p = config.inference.default_min_p;
        self.repeat_penalty = config.inference.default_repeat_penalty;
        self.reasoning_enabled = config.inference.reasoning_enabled;
        self.reasoning_budget = config.inference.reasoning_budget;
        self.ram_reserve_mb = config.inference.ram_reserve_mb;
        self.cpu_reserve_cores = config.inference.cpu_reserve_cores;
        self.auto_resource_limits = config.inference.auto_resource_limits;
        self.auto_install_deps = config.inference.auto_install_deps;
        self.parallel_slots = config.inference.parallel_slots;
        self.lora_paths = config.inference.lora_paths.join(", ");
        self.draft_model = config
            .inference
            .draft_model
            .as_deref()
            .map(|s| s.replace(['\r', '\n'], "").trim().to_string())
            .unwrap_or_default();
        self.draft_max_tokens = config.inference.draft_max_tokens;
        self.draft_min_ctx = config.inference.draft_min_ctx;
        self.spec_mode = config.inference.spec_mode;
        self.prompt_cache_enabled = config.inference.prompt_cache_enabled;
        self.load_mode = config.inference.load_mode;
        self.lazy_mode = config.inference.lazy_mode;
        self.moe_offload = config.inference.moe_offload;
        self.moe_cpu_layers = config.inference.moe_cpu_layers;
        self.moe_cache_mib = config.inference.moe_cache_mib;
        self.moe_cache_cpu_share = config.inference.moe_cache_cpu_share;
        self.vs_enabled = config.server.vector_store.enabled;
        self.vs_max_documents = config.server.vector_store.max_documents;
        self.vs_top_k = config.server.vector_store.default_top_k;
        self.otel_enabled = config.server.otel.enabled;
        self.otel_endpoint = config.server.otel.endpoint.clone().unwrap_or_default();
        self.otel_service_name = config.server.otel.service_name.clone();
        self.otel_sample_ratio = config.server.otel.sample_ratio;
        self.otel_export_logs = config.server.otel.export_logs;
        self.otel_export_metrics = config.server.otel.export_metrics;
        self.otel_environment = config.server.otel.environment.clone().unwrap_or_default();
        self.ip_allowlist = config.server.ip_allowlist.join(", ");
        self.ip_denylist = config.server.ip_denylist.join(", ");
        self.load_profile_for_selected_model(config);
    }

    pub fn visible_field_indices(&self) -> Vec<usize> {
        self.fields
            .iter()
            .enumerate()
            .filter(|(_, f)| f.subtab() == self.active_subtab)
            .map(|(i, _)| i)
            .collect()
    }

    pub fn set_subtab(&mut self, tab: ServerSubTab) {
        if self.editing {
            return;
        }
        self.active_subtab = tab;
        if let Some(&first) = self.visible_field_indices().first() {
            self.selected = first;
        }
    }

    pub fn next_subtab(&mut self) {
        let idx = (self.active_subtab.index() + 1) % ServerSubTab::ALL.len();
        self.set_subtab(ServerSubTab::ALL[idx]);
    }

    pub fn prev_subtab(&mut self) {
        let len = ServerSubTab::ALL.len();
        let idx = (self.active_subtab.index() + len - 1) % len;
        self.set_subtab(ServerSubTab::ALL[idx]);
    }

    pub fn next(&mut self) {
        if self.editing {
            return;
        }
        let indices = self.visible_field_indices();
        if indices.is_empty() {
            return;
        }
        let pos = indices
            .iter()
            .position(|&i| i == self.selected)
            .unwrap_or(0);
        self.selected = indices[(pos + 1) % indices.len()];
    }

    pub fn previous(&mut self) {
        if self.editing {
            return;
        }
        let indices = self.visible_field_indices();
        if indices.is_empty() {
            return;
        }
        let pos = indices
            .iter()
            .position(|&i| i == self.selected)
            .unwrap_or(0);
        self.selected = indices[(pos + indices.len() - 1) % indices.len()];
    }

    /// Jump forward `n` fields (PageDown) within the active subtab.
    pub fn jump_forward(&mut self, n: usize) {
        if self.editing {
            return;
        }
        let indices = self.visible_field_indices();
        if indices.is_empty() {
            return;
        }
        let pos = indices
            .iter()
            .position(|&i| i == self.selected)
            .unwrap_or(0);
        self.selected = indices[(pos + n).min(indices.len() - 1)];
    }

    /// Jump backward `n` fields (PageUp) within the active subtab.
    pub fn jump_back(&mut self, n: usize) {
        if self.editing {
            return;
        }
        let indices = self.visible_field_indices();
        if indices.is_empty() {
            return;
        }
        let pos = indices
            .iter()
            .position(|&i| i == self.selected)
            .unwrap_or(0);
        self.selected = indices[pos.saturating_sub(n)];
    }

    pub fn current_field(&self) -> &ConfigField {
        &self.fields[self.selected]
    }

    pub fn field_value(&self, field: &ConfigField) -> String {
        match field {
            ConfigField::ModelSelection => {
                if self.models.is_empty() {
                    "No models found".to_string()
                } else {
                    self.models
                        .get(self.model_selected)
                        .map(|m| {
                            let q = m
                                .quantization
                                .as_ref()
                                .map(|q| format!(" [{}]", q))
                                .unwrap_or_default();
                            format!("{}{} ({})", m.name, q, m.format_size())
                        })
                        .unwrap_or_default()
                }
            }
            ConfigField::Host => self.host.clone(),
            ConfigField::Port => self.port.to_string(),
            ConfigField::MaxConcurrent => self.max_concurrent.to_string(),
            ConfigField::RateLimit => self.rate_limit.to_string(),
            ConfigField::TimeoutSecs => self.timeout_secs.to_string(),
            ConfigField::MaxBodySize => self.max_body_size.to_string(),
            ConfigField::CorsEnabled => on_off(self.cors_enabled),
            ConfigField::MetricsEnabled => on_off(self.metrics_enabled),
            ConfigField::CompressionEnabled => on_off(self.compression_enabled),
            ConfigField::QueueVisibility => on_off(self.queue_visibility),
            ConfigField::Backend => self.backend.to_string(),
            ConfigField::GpuRuntime => self.gpu_runtime.to_string(),
            ConfigField::GpuDevice => match self.gpu_device {
                Some(d) => d.to_string(),
                None => "auto".to_string(),
            },
            ConfigField::GpuLayers => {
                if self.gpu_layers < 0 {
                    "all".to_string()
                } else {
                    self.gpu_layers.to_string()
                }
            }
            ConfigField::ContextSize => self.context_size.to_string(),
            ConfigField::BatchSize => self.batch_size.to_string(),
            ConfigField::UBatchSize => self.ubatch_size.to_string(),
            ConfigField::Threads => self.threads.to_string(),
            ConfigField::FlashAttention => on_off(self.flash_attention),
            ConfigField::KvCacheType => format!("◀ {} ▶", self.kv_cache_type),
            ConfigField::MaxTokens => self.max_tokens.to_string(),
            ConfigField::Temperature => self.temperature.to_string(),
            ConfigField::TopP => self.top_p.to_string(),
            ConfigField::MinP => self
                .min_p
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "(off)".to_string()),
            ConfigField::RepeatPenalty => self
                .repeat_penalty
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "(off)".to_string()),
            ConfigField::Reasoning => on_off(self.reasoning_enabled),
            ConfigField::ReasoningBudget => self.reasoning_budget.to_string(),
            ConfigField::RamReserve => self.ram_reserve_mb.to_string(),
            ConfigField::CpuReserve => self.cpu_reserve_cores.to_string(),
            ConfigField::AutoResourceLimits => on_off(self.auto_resource_limits),
            ConfigField::ParallelSlots => self.parallel_slots.to_string(),
            ConfigField::LoraPaths => {
                if self.lora_paths.is_empty() {
                    "(none)".to_string()
                } else {
                    self.lora_paths.clone()
                }
            }
            ConfigField::DraftModel => {
                let display = if self.draft_model.is_empty() {
                    "(none)".to_string()
                } else if self.draft_model.eq_ignore_ascii_case("auto") {
                    "auto (sibling dspark/dflash)".to_string()
                } else {
                    std::path::Path::new(&self.draft_model)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&self.draft_model)
                        .to_string()
                };
                format!("◀ {} ▶", display)
            }
            ConfigField::DraftMaxTokens => self.draft_max_tokens.to_string(),
            ConfigField::DraftMinCtx => self.draft_min_ctx.to_string(),
            ConfigField::SpecMode => format!("◀ {} ▶", self.spec_mode),
            ConfigField::PromptCacheEnabled => on_off(self.prompt_cache_enabled),
            ConfigField::LoadMode => format!("◀ {} ▶", self.load_mode),
            ConfigField::LazyMode => format!("◀ {} ▶", self.lazy_mode),
            ConfigField::MoeOffload => format!("◀ {} ▶", self.moe_offload),
            ConfigField::MoeCpuLayers => self.moe_cpu_layers.to_string(),
            ConfigField::MoeCacheMib => {
                if self.moe_cache_mib == 0 {
                    "0 (off)".to_string()
                } else {
                    format!("{} MiB", self.moe_cache_mib)
                }
            }
            ConfigField::MoeCacheCpuShare => {
                if self.moe_cache_cpu_share <= 0.0 {
                    "0.00 (GPU upload)".to_string()
                } else {
                    format!("{:.2}", self.moe_cache_cpu_share)
                }
            }
            ConfigField::VectorStoreEnabled => on_off(self.vs_enabled),
            ConfigField::VectorStoreMaxDocs => {
                if self.vs_max_documents == 0 {
                    "unlimited".to_string()
                } else {
                    self.vs_max_documents.to_string()
                }
            }
            ConfigField::VectorStoreTopK => self.vs_top_k.to_string(),
            ConfigField::OtelEnabled => on_off(self.otel_enabled),
            ConfigField::OtelEndpoint => {
                if self.otel_endpoint.is_empty() {
                    "(none)".to_string()
                } else {
                    self.otel_endpoint.clone()
                }
            }
            ConfigField::OtelServiceName => self.otel_service_name.clone(),
            ConfigField::OtelSampleRatio => self.otel_sample_ratio.to_string(),
            ConfigField::OtelExportLogs => on_off(self.otel_export_logs),
            ConfigField::OtelExportMetrics => on_off(self.otel_export_metrics),
            ConfigField::OtelEnvironment => {
                if self.otel_environment.is_empty() {
                    "(none)".to_string()
                } else {
                    self.otel_environment.clone()
                }
            }
            ConfigField::IpAllowlist => {
                if self.ip_allowlist.is_empty() {
                    "(allow all)".to_string()
                } else {
                    self.ip_allowlist.clone()
                }
            }
            ConfigField::IpDenylist => {
                if self.ip_denylist.is_empty() {
                    "(none)".to_string()
                } else {
                    self.ip_denylist.clone()
                }
            }
            ConfigField::StartServer => {
                if self.phase == ServerPhase::Running {
                    "Server is running".to_string()
                } else {
                    "Press Enter to start".to_string()
                }
            }
            ConfigField::StopServer => "Press Enter to stop".to_string(),
            ConfigField::LoadAdditionalModel => {
                if self.phase == ServerPhase::Running {
                    "Press Enter to load another model".to_string()
                } else {
                    "Start server first".to_string()
                }
            }
            ConfigField::UnloadModel => {
                if self.loaded_models.is_empty() {
                    "No models loaded".to_string()
                } else {
                    let m = &self.loaded_models
                        [self.unload_model_selected.min(self.loaded_models.len() - 1)];
                    format!(
                        "{}{} (Left/Right to select)",
                        m.name,
                        if m.is_default { " [default]" } else { "" }
                    )
                }
            }
            ConfigField::SetDefaultModel => {
                if self.loaded_models.is_empty() {
                    "No models loaded".to_string()
                } else {
                    let m = &self.loaded_models[self
                        .default_model_selected
                        .min(self.loaded_models.len() - 1)];
                    format!("{} (Left/Right to select)", m.name)
                }
            }
            ConfigField::ManageApiKeys => {
                if self.api_keys.is_empty() {
                    "Press Enter to open manager".to_string()
                } else {
                    format!("{} key(s) — Enter to manage", self.api_keys.len())
                }
            }
        }
    }

    pub fn field_hint(&self, field: &ConfigField) -> &'static str {
        match field {
            ConfigField::ModelSelection => "Left/Right to select from local models",
            ConfigField::Host => "0.0.0.0 for all interfaces, 127.0.0.1 for local",
            ConfigField::Port => "Port number (e.g. 8080)",
            ConfigField::MaxConcurrent => "Max simultaneous inference requests",
            ConfigField::RateLimit => "Token bucket: requests per second per IP",
            ConfigField::TimeoutSecs => "Kill stuck requests after N seconds",
            ConfigField::MaxBodySize => "Reject request bodies larger than N MB",
            ConfigField::CorsEnabled => "Allow cross-origin requests",
            ConfigField::MetricsEnabled => "Expose /metrics endpoint (Prometheus)",
            ConfigField::CompressionEnabled => "gzip response compression",
            ConfigField::QueueVisibility => "X-Queue-Position headers in responses",
            ConfigField::Backend => "auto, llama.cpp, vllm, onnx, or magnitude",
            ConfigField::GpuRuntime => "auto, cuda, rocm, vulkan, metal, or cpu",
            ConfigField::GpuDevice => "GPU index (0, 1, 2, ...) or 'auto' for default",
            ConfigField::GpuLayers => {
                "-1 = all layers on GPU (CUDA/ROCm/Vulkan/Metal), 0 = CPU only"
            }
            ConfigField::ContextSize => "Context window size in tokens",
            ConfigField::BatchSize => "Logical prompt batch size (e.g. 512-2048)",
            ConfigField::UBatchSize => {
                "Physical GPU microbatch (256-512 prevents Vulkan ErrorDeviceLost)"
            }
            ConfigField::Threads => "CPU threads (0 = auto)",
            ConfigField::FlashAttention => "Enable flash attention if supported",
            ConfigField::KvCacheType => {
                "Left/Right: f16 | q8_0 (~50% less KV RAM & faster long ctx) | q4_0"
            }
            ConfigField::MaxTokens => "Max tokens to generate (e.g. 4096)",
            ConfigField::Temperature => "0.0 - 2.0 (saved per model profile; hot-applied)",
            ConfigField::TopP => "0.0 - 1.0 (nucleus sampling; saved per model profile)",
            ConfigField::MinP => "0.0 - 1.0 (empty = off; recommended 0.05 for coding)",
            ConfigField::RepeatPenalty => "0.5 - 2.0 (empty = off; e.g. 1.05-1.15)",
            ConfigField::Reasoning => "Enable thinking mode (Qwen3.5, DeepSeek R1)",
            ConfigField::ReasoningBudget => "-1 = unlimited, 0 = off, N = token limit",
            ConfigField::RamReserve => "MB reserved for OS (e.g. 2048)",
            ConfigField::CpuReserve => "Cores to leave free (e.g. 1)",
            ConfigField::AutoResourceLimits => "Auto-cap threads/ctx/batch based on hardware",
            ConfigField::ParallelSlots => "Parallel decoding slots (1=safe, 4=fast but more RAM)",
            ConfigField::LoraPaths => "Comma-separated paths to .gguf LoRA adapter files",
            ConfigField::DraftModel => {
                "Left/Right: (none)=off, auto=sibling dspark/dflash, or pick draft GGUF (Enter: custom path)"
            }
            ConfigField::DraftMaxTokens => {
                "Max tokens draft model proposes per step (default 4; 3-7 for dspark)"
            }
            ConfigField::DraftMinCtx => "Minimum context size for draft model",
            ConfigField::SpecMode => {
                "Left/Right: draft-mtp (built-in MTP) or ngram-* (model-free speculative decoding)"
            }
            ConfigField::PromptCacheEnabled => {
                "Persist KV prefix cache to disk (--slot-save-path + --cache-reuse)"
            }
            ConfigField::LoadMode => {
                "Left/Right: auto, mmap, mlock, mmap+mlock, dio (DirectIO NVMe), none"
            }
            ConfigField::LazyMode => {
                "Left/Right: stream large tensors on demand from SSD/NVMe (requires mmap)"
            }
            ConfigField::MoeOffload => {
                "Left/Right: off, all-cpu (--cpu-moe), first-n-layers (--n-cpu-moe)"
            }
            ConfigField::MoeCpuLayers => {
                "First N MoE layers kept in CPU RAM when MoE Offload = first-n-layers"
            }
            ConfigField::MoeCacheMib => {
                "GPU cache (MiB) for hot MoE experts kept on CPU (0 = off, --moe-cache-mib)"
            }
            ConfigField::MoeCacheCpuShare => {
                "Fraction 0.0-1.0 of MoE cache misses run on CPU (--moe-cache-cpu-share)"
            }
            ConfigField::VectorStoreEnabled => "Enable integrated vector store for RAG",
            ConfigField::VectorStoreMaxDocs => "Max documents (0 = unlimited)",
            ConfigField::VectorStoreTopK => "Default search results count",
            ConfigField::OtelEnabled => "Enable OpenTelemetry distributed tracing",
            ConfigField::OtelEndpoint => "OTLP endpoint (e.g. http://localhost:4317)",
            ConfigField::OtelServiceName => "Service name for traces",
            ConfigField::OtelSampleRatio => "Sampling ratio 0.0-1.0",
            ConfigField::OtelExportLogs => "Export logs via OTLP (tracing events → OTEL logs)",
            ConfigField::OtelExportMetrics => "Export metrics via OTLP (request counters, etc.)",
            ConfigField::OtelEnvironment => "Deployment environment (e.g. production, staging)",
            ConfigField::IpAllowlist => "Comma-separated IPs/CIDRs (empty = allow all)",
            ConfigField::IpDenylist => "Comma-separated IPs/CIDRs to block",
            ConfigField::StartServer => "Loads model and starts the API server",
            ConfigField::StopServer => "Stops the running server",
            ConfigField::LoadAdditionalModel => "Load another model while server is running",
            ConfigField::UnloadModel => "Unload a model from memory (Left/Right to pick)",
            ConfigField::SetDefaultModel => "Set which model handles requests without model field",
            ConfigField::ManageApiKeys => "Open the API key management modal",
        }
    }

    /// Raw value used to pre-fill the edit buffer. Unlike `field_value`,
    /// this never returns display placeholders ("(none)", "unlimited",
    /// masked secrets, ...) — those would otherwise be saved literally
    /// into the config when the user presses Enter.
    pub fn edit_value(&self, field: &ConfigField) -> String {
        match field {
            ConfigField::GpuDevice => match self.gpu_device {
                Some(d) => d.to_string(),
                None => String::new(),
            },
            ConfigField::GpuLayers => self.gpu_layers.to_string(),
            ConfigField::VectorStoreMaxDocs => self.vs_max_documents.to_string(),
            ConfigField::LoraPaths => self.lora_paths.clone(),
            ConfigField::DraftModel => self.draft_model.clone(),
            ConfigField::DraftMaxTokens => self.draft_max_tokens.to_string(),
            ConfigField::DraftMinCtx => self.draft_min_ctx.to_string(),
            ConfigField::KvCacheType => self.kv_cache_type.to_string(),
            ConfigField::SpecMode => self.spec_mode.to_string(),
            ConfigField::LoadMode => self.load_mode.to_string(),
            ConfigField::LazyMode => self.lazy_mode.to_string(),
            ConfigField::MoeOffload => self.moe_offload.to_string(),
            ConfigField::MoeCpuLayers => self.moe_cpu_layers.to_string(),
            ConfigField::MoeCacheMib => self.moe_cache_mib.to_string(),
            ConfigField::MoeCacheCpuShare => format!("{:.2}", self.moe_cache_cpu_share),
            ConfigField::MinP => self.min_p.map(|v| v.to_string()).unwrap_or_default(),
            ConfigField::RepeatPenalty => self
                .repeat_penalty
                .map(|v| v.to_string())
                .unwrap_or_default(),
            ConfigField::OtelEndpoint => self.otel_endpoint.clone(),
            ConfigField::OtelEnvironment => self.otel_environment.clone(),
            ConfigField::IpAllowlist => self.ip_allowlist.clone(),
            ConfigField::IpDenylist => self.ip_denylist.clone(),
            // Booleans are toggled, not edited — but keep a sane default.
            _ => self.field_value(field),
        }
    }

    pub fn start_edit(&mut self) {
        let field = self.current_field().clone();
        if !field.is_editable() {
            return;
        }
        self.edit_buffer = self.edit_value(&field);
        self.editing = true;
    }

    pub fn cancel_edit(&mut self) {
        self.editing = false;
        self.edit_buffer.clear();
    }

    pub fn save_edit(&mut self) -> Result<(), String> {
        let field = self.current_field().clone();
        // Strip CR/LF so wrapped terminal pastes never corrupt single-line values/paths.
        let value = self
            .edit_buffer
            .replace(['\r', '\n'], "")
            .trim()
            .to_string();

        match field {
            ConfigField::Host => {
                if value.is_empty() {
                    return Err("Host cannot be empty".to_string());
                }
                self.host = value;
            }
            ConfigField::Port => {
                let port = value
                    .parse::<u16>()
                    .map_err(|_| "Must be a valid port (1-65535)")?;
                if port == 0 {
                    return Err("Must be a valid port (1-65535)".to_string());
                }
                self.port = port;
            }
            ConfigField::MaxConcurrent => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n == 0 {
                    return Err("Must be at least 1 (0 would block all requests)".to_string());
                }
                self.max_concurrent = n;
            }
            ConfigField::RateLimit => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n == 0 {
                    return Err("Must be at least 1 (0 would block all requests)".to_string());
                }
                self.rate_limit = n;
            }
            ConfigField::TimeoutSecs => {
                self.timeout_secs = value
                    .parse::<u64>()
                    .map_err(|_| "Must be a positive number")?;
            }
            ConfigField::MaxBodySize => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n == 0 {
                    return Err("Must be at least 1 MB".to_string());
                }
                self.max_body_size = n;
            }
            ConfigField::Backend => {
                self.backend = match value.to_lowercase().as_str() {
                    "auto" => BackendType::Auto,
                    "llama.cpp" | "llamacpp" | "llama" => BackendType::LlamaCpp,
                    "vllm" => BackendType::Vllm,
                    "onnx" => BackendType::Onnx,
                    "magnitude" => BackendType::Magnitude,
                    _ => {
                        return Err("Must be: auto, llama.cpp, vllm, onnx, or magnitude".to_string())
                    }
                };
            }
            ConfigField::GpuRuntime => {
                self.gpu_runtime = match value.to_lowercase().as_str() {
                    "auto" => athenas_core::GpuRuntime::Auto,
                    "cuda" => athenas_core::GpuRuntime::Cuda,
                    "rocm" => athenas_core::GpuRuntime::Rocm,
                    "vulkan" => athenas_core::GpuRuntime::Vulkan,
                    "metal" => athenas_core::GpuRuntime::Metal,
                    "cpu" => athenas_core::GpuRuntime::Cpu,
                    _ => return Err("Must be: auto, cuda, rocm, vulkan, metal, or cpu".to_string()),
                };
            }
            ConfigField::GpuDevice => {
                self.gpu_device =
                    if value.is_empty() || value.to_lowercase() == "auto" {
                        None
                    } else {
                        Some(value.parse::<u32>().map_err(|_| {
                            "Must be a GPU index (0, 1, 2, ...) or 'auto'".to_string()
                        })?)
                    };
            }
            ConfigField::GpuLayers => {
                self.gpu_layers = if value == "all" || value == "-1" {
                    -1
                } else {
                    value
                        .parse::<i32>()
                        .map_err(|_| "Must be a number or 'all'")?
                };
            }
            ConfigField::ContextSize => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n < 256 {
                    return Err("Must be at least 256 tokens".to_string());
                }
                self.context_size = n;
            }
            ConfigField::BatchSize => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n == 0 {
                    return Err("Must be at least 1".to_string());
                }
                self.batch_size = n;
            }
            ConfigField::UBatchSize => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n == 0 {
                    return Err("Must be at least 1".to_string());
                }
                self.ubatch_size = n;
            }
            ConfigField::KvCacheType => {
                self.kv_cache_type = athenas_core::KvCacheType::from_str_loose(&value)
                    .ok_or_else(|| "Must be: f16, q8_0, or q4_0".to_string())?;
            }
            ConfigField::Threads => {
                self.threads = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a number (0 = auto)")?;
            }
            ConfigField::MaxTokens => {
                let n = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a positive number")?;
                if n == 0 {
                    return Err("Must be at least 1".to_string());
                }
                self.max_tokens = n;
            }
            ConfigField::Temperature => {
                let v = value
                    .parse::<f32>()
                    .map_err(|_| "Must be a float (0.0-2.0)")?;
                if !(0.0..=2.0).contains(&v) {
                    return Err("Must be between 0.0 and 2.0".to_string());
                }
                self.temperature = v;
            }
            ConfigField::TopP => {
                let v = value
                    .parse::<f32>()
                    .map_err(|_| "Must be a float (0.0-1.0)")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("Must be between 0.0 and 1.0".to_string());
                }
                self.top_p = v;
            }
            ConfigField::MinP => {
                if value.is_empty() || value.eq_ignore_ascii_case("off") {
                    self.min_p = None;
                } else {
                    let v = value
                        .parse::<f32>()
                        .map_err(|_| "Must be a float (0.0-1.0) or empty")?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err("Must be between 0.0 and 1.0".to_string());
                    }
                    self.min_p = Some(v);
                }
            }
            ConfigField::RepeatPenalty => {
                if value.is_empty() || value.eq_ignore_ascii_case("off") {
                    self.repeat_penalty = None;
                } else {
                    let v = value
                        .parse::<f32>()
                        .map_err(|_| "Must be a float (0.5-2.0) or empty")?;
                    if !(0.5..=2.0).contains(&v) {
                        return Err("Must be between 0.5 and 2.0".to_string());
                    }
                    self.repeat_penalty = Some(v);
                }
            }
            ConfigField::ReasoningBudget => {
                self.reasoning_budget = value
                    .parse::<i32>()
                    .map_err(|_| "-1 = unlimited, 0 = off, N = token limit")?;
            }
            ConfigField::RamReserve => {
                self.ram_reserve_mb = value.parse::<u64>().map_err(|_| "Must be a number (MB)")?;
            }
            ConfigField::CpuReserve => {
                self.cpu_reserve_cores = value
                    .parse::<u32>()
                    .map_err(|_| "Must be a number (cores)")?;
            }
            ConfigField::ParallelSlots => {
                let n = value.parse::<u32>().map_err(|_| "Must be 1-16")?;
                if !(1..=16).contains(&n) {
                    return Err("Must be 1-16".to_string());
                }
                self.parallel_slots = n;
            }
            ConfigField::LoraPaths => {
                self.lora_paths = value.to_string();
            }
            ConfigField::DraftModel => {
                if value.is_empty()
                    || value.eq_ignore_ascii_case("none")
                    || value.eq_ignore_ascii_case("off")
                {
                    self.draft_model.clear();
                } else if value.eq_ignore_ascii_case("auto") {
                    self.draft_model = "auto".to_string();
                } else {
                    self.draft_model = value.to_string();
                }
            }
            ConfigField::DraftMaxTokens => {
                let n = value.parse::<u32>().map_err(|_| "Must be 1-256")?;
                if !(1..=256).contains(&n) {
                    return Err("Must be 1-256".to_string());
                }
                self.draft_max_tokens = n;
            }
            ConfigField::DraftMinCtx => {
                let n = value.parse::<u32>().map_err(|_| "Must be 64-65536")?;
                if !(64..=65536).contains(&n) {
                    return Err("Must be 64-65536".to_string());
                }
                self.draft_min_ctx = n;
            }
            ConfigField::SpecMode => {
                self.spec_mode =
                    athenas_core::SpeculativeMode::from_str_loose(&value).ok_or_else(|| {
                        "Must be: none, draft-mtp, ngram-cache, ngram-simple, or ngram-mod"
                            .to_string()
                    })?;
            }
            ConfigField::LoadMode => {
                self.load_mode =
                    athenas_core::LoadMode::from_str_loose(&value).ok_or_else(|| {
                        "Must be: auto, mmap, mlock, mmap+mlock, dio, or none".to_string()
                    })?;
            }
            ConfigField::LazyMode => {
                self.lazy_mode = athenas_core::LazyMode::from_str_loose(&value)
                    .ok_or_else(|| "Must be: auto, on, or off".to_string())?;
            }
            ConfigField::MoeOffload => {
                self.moe_offload = athenas_core::MoeOffloadMode::from_str_loose(&value)
                    .ok_or_else(|| "Must be: off, all-cpu, or first-n-layers".to_string())?;
            }
            ConfigField::MoeCpuLayers => {
                let n = value.parse::<u32>().map_err(|_| "Must be 0-512")?;
                if n > 512 {
                    return Err("Must be 0-512".to_string());
                }
                self.moe_cpu_layers = n;
            }
            ConfigField::MoeCacheMib => {
                let n = value.parse::<u32>().map_err(|_| "Must be 0-131072 MiB")?;
                if n > 131_072 {
                    return Err("Must be 0-131072 MiB".to_string());
                }
                self.moe_cache_mib = n;
            }
            ConfigField::MoeCacheCpuShare => {
                let v = value.parse::<f32>().map_err(|_| "Must be 0.0-1.0")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("Must be between 0.0 and 1.0".to_string());
                }
                self.moe_cache_cpu_share = v;
            }
            ConfigField::VectorStoreMaxDocs => {
                self.vs_max_documents = value
                    .parse::<usize>()
                    .map_err(|_| "0 = unlimited, N = limit")?;
            }
            ConfigField::VectorStoreTopK => {
                self.vs_top_k = value
                    .parse::<usize>()
                    .map_err(|_| "Must be a positive number")?;
            }
            ConfigField::OtelEndpoint => {
                self.otel_endpoint = value.to_string();
            }
            ConfigField::OtelServiceName => {
                self.otel_service_name = value.to_string();
            }
            ConfigField::OtelSampleRatio => {
                let v = value.parse::<f64>().map_err(|_| "0.0-1.0")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("Must be between 0.0 and 1.0".to_string());
                }
                self.otel_sample_ratio = v;
            }
            ConfigField::OtelEnvironment => {
                self.otel_environment = value.to_string();
            }
            ConfigField::IpAllowlist => {
                self.ip_allowlist = value.to_string();
            }
            ConfigField::IpDenylist => {
                self.ip_denylist = value.to_string();
            }
            _ => {}
        }

        self.editing = false;
        self.edit_buffer.clear();
        Ok(())
    }

    pub fn toggle(&mut self) {
        let field = self.current_field().clone();
        match field {
            ConfigField::CorsEnabled => self.cors_enabled = !self.cors_enabled,
            ConfigField::MetricsEnabled => self.metrics_enabled = !self.metrics_enabled,
            ConfigField::CompressionEnabled => {
                self.compression_enabled = !self.compression_enabled;
            }
            ConfigField::QueueVisibility => {
                self.queue_visibility = !self.queue_visibility;
            }
            ConfigField::FlashAttention => self.flash_attention = !self.flash_attention,
            ConfigField::Reasoning => self.reasoning_enabled = !self.reasoning_enabled,
            ConfigField::AutoResourceLimits => {
                self.auto_resource_limits = !self.auto_resource_limits;
            }
            ConfigField::PromptCacheEnabled => {
                self.prompt_cache_enabled = !self.prompt_cache_enabled;
            }
            ConfigField::VectorStoreEnabled => self.vs_enabled = !self.vs_enabled,
            ConfigField::OtelEnabled => self.otel_enabled = !self.otel_enabled,
            ConfigField::OtelExportLogs => self.otel_export_logs = !self.otel_export_logs,
            ConfigField::OtelExportMetrics => {
                self.otel_export_metrics = !self.otel_export_metrics;
            }
            _ => {}
        }
    }

    pub fn cycle_gpu_runtime(&mut self, forward: bool) -> athenas_core::GpuRuntime {
        use athenas_core::GpuRuntime;
        let next = if forward {
            match self.gpu_runtime {
                GpuRuntime::Auto => GpuRuntime::Cuda,
                GpuRuntime::Cuda => GpuRuntime::Rocm,
                GpuRuntime::Rocm => GpuRuntime::Vulkan,
                GpuRuntime::Vulkan => GpuRuntime::Metal,
                GpuRuntime::Metal => GpuRuntime::Cpu,
                GpuRuntime::Cpu => GpuRuntime::Auto,
            }
        } else {
            match self.gpu_runtime {
                GpuRuntime::Auto => GpuRuntime::Cpu,
                GpuRuntime::Cpu => GpuRuntime::Metal,
                GpuRuntime::Metal => GpuRuntime::Vulkan,
                GpuRuntime::Vulkan => GpuRuntime::Rocm,
                GpuRuntime::Rocm => GpuRuntime::Cuda,
                GpuRuntime::Cuda => GpuRuntime::Auto,
            }
        };
        self.gpu_runtime = next;
        next
    }

    pub fn cycle_kv_cache_type(&mut self, forward: bool) -> athenas_core::KvCacheType {
        self.kv_cache_type = self.kv_cache_type.cycle(forward);
        self.kv_cache_type
    }

    pub fn cycle_spec_mode(&mut self, forward: bool) -> athenas_core::SpeculativeMode {
        self.spec_mode = self.spec_mode.cycle(forward);
        self.spec_mode
    }

    pub fn cycle_load_mode(&mut self, forward: bool) -> athenas_core::LoadMode {
        self.load_mode = self.load_mode.cycle(forward);
        self.load_mode
    }

    pub fn cycle_lazy_mode(&mut self, forward: bool) -> athenas_core::LazyMode {
        self.lazy_mode = self.lazy_mode.cycle(forward);
        self.lazy_mode
    }

    pub fn cycle_moe_offload(&mut self, forward: bool) -> athenas_core::MoeOffloadMode {
        self.moe_offload = self.moe_offload.cycle(forward);
        self.moe_offload
    }

    /// Build a `ModelProfile` snapshot from the panel's current per-model settings.
    pub fn build_selected_model_profile(&self) -> athenas_core::ModelProfile {
        athenas_core::ModelProfile {
            context_size: Some(self.context_size),
            batch_size: Some(self.batch_size),
            ubatch_size: Some(self.ubatch_size),
            gpu_layers: Some(self.gpu_layers),
            flash_attention: Some(self.flash_attention),
            kv_cache_type: Some(self.kv_cache_type),
            parallel_slots: Some(self.parallel_slots),
            reasoning_enabled: Some(self.reasoning_enabled),
            reasoning_budget: Some(self.reasoning_budget),
            draft_model: Some(if self.draft_model.is_empty() {
                "none".to_string()
            } else {
                self.draft_model.clone()
            }),
            draft_max_tokens: Some(self.draft_max_tokens),
            spec_mode: Some(self.spec_mode),
            prompt_cache_enabled: Some(self.prompt_cache_enabled),
            load_mode: Some(self.load_mode),
            lazy_mode: Some(self.lazy_mode),
            moe_offload: Some(self.moe_offload),
            moe_cpu_layers: Some(self.moe_cpu_layers),
            moe_cache_mib: Some(self.moe_cache_mib),
            moe_cache_cpu_share: Some(self.moe_cache_cpu_share),
            temperature: Some(self.temperature),
            top_p: Some(self.top_p),
            min_p: self.min_p,
            top_k: None,
            repeat_penalty: self.repeat_penalty,
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: Some(self.max_tokens),
            system_prompt: None,
        }
    }

    /// Load the saved per-model profile (overlaid on global defaults) for the
    /// currently selected model.
    pub fn load_profile_for_selected_model(&mut self, config: &AppConfig) {
        let Some(path) = self.selected_model_path() else {
            return;
        };
        let profile = athenas_core::ModelProfileStore::default_store().load(&path);
        let eff = profile.resolve(&config.inference);
        self.context_size = eff.context_size;
        self.batch_size = eff.batch_size;
        self.ubatch_size = eff.ubatch_size;
        self.gpu_layers = eff.gpu_layers;
        self.flash_attention = eff.flash_attention;
        self.kv_cache_type = eff.kv_cache_type;
        self.parallel_slots = eff.parallel_slots;
        self.reasoning_enabled = eff.reasoning_enabled;
        self.reasoning_budget = eff.reasoning_budget;
        self.draft_model = match eff.draft_model.as_deref() {
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("off") => {
                String::new()
            }
            Some(s) => s.replace(['\r', '\n'], "").trim().to_string(),
            None => String::new(),
        };
        self.draft_max_tokens = eff.draft_max_tokens;
        self.spec_mode = eff.spec_mode;
        self.prompt_cache_enabled = eff.prompt_cache_enabled;
        self.load_mode = eff.load_mode;
        self.lazy_mode = eff.lazy_mode;
        self.moe_offload = eff.moe_offload;
        self.moe_cpu_layers = eff.moe_cpu_layers;
        self.moe_cache_mib = eff.moe_cache_mib;
        self.moe_cache_cpu_share = eff.moe_cache_cpu_share;
        self.temperature = eff.temperature;
        self.top_p = eff.top_p;
        self.min_p = eff.min_p;
        self.repeat_penalty = eff.repeat_penalty;
        self.max_tokens = eff.max_tokens;
    }

    /// Persist the current inference settings as the selected model's profile.
    pub fn save_selected_model_profile(&self) -> Option<String> {
        let path = self.selected_model_path()?;
        let profile = self.build_selected_model_profile();
        let _ = athenas_core::ModelProfileStore::default_store().save(&path, &profile);
        Some(athenas_core::ModelProfileStore::profile_key(&path))
    }

    /// Delete the selected model's saved profile and reload global defaults into the panel.
    pub fn reset_selected_model_profile(&mut self, config: &AppConfig) -> Option<String> {
        let path = self.selected_model_path()?;
        let key = athenas_core::ModelProfileStore::profile_key(&path);
        let _ = athenas_core::ModelProfileStore::default_store().delete(&path);
        self.load_profile_for_selected_model(config);
        Some(key)
    }

    /// Select a model by its filesystem path and load its saved per-model profile.
    pub fn select_model_by_path(&mut self, path: &str, config: &AppConfig) -> bool {
        if let Some(idx) = self
            .models
            .iter()
            .position(|m| m.file_path.to_string_lossy() == path)
        {
            self.model_selected = idx;
            self.load_profile_for_selected_model(config);
            true
        } else {
            false
        }
    }

    /// Human-readable name (profile key) of the currently selected model.
    pub fn selected_model_display_name(&self) -> Option<String> {
        self.selected_model_path()
            .map(|p| athenas_core::ModelProfileStore::profile_key(&p))
    }

    /// Cycle `draft_model` through `(none)` (off), `auto` (sibling dspark/dflash),
    /// and all local `.gguf` draft candidates (dedicated `dspark`/`dflash` files
    /// first). Returns a concise display name for the status bar.
    pub fn cycle_draft_model(&mut self, forward: bool) -> String {
        // Index 0 = "" (disabled), index 1 = "auto", indices 2.. = draft_candidates[idx - 2].
        let total = self.draft_candidates.len() + 2;
        let current_idx = if self.draft_model.is_empty() {
            0
        } else if self.draft_model.eq_ignore_ascii_case("auto") {
            1
        } else {
            self.draft_candidates
                .iter()
                .position(|m| {
                    let p = m.file_path.to_string_lossy();
                    p == self.draft_model || m.name == self.draft_model || m.id == self.draft_model
                })
                .map(|i| i + 2)
                .unwrap_or(0)
        };

        let next_idx = if forward {
            (current_idx + 1) % total
        } else if current_idx == 0 {
            total - 1
        } else {
            current_idx - 1
        };

        match next_idx {
            0 => {
                self.draft_model.clear();
                "(none)".to_string()
            }
            1 => {
                self.draft_model = "auto".to_string();
                "auto (sibling dspark/dflash)".to_string()
            }
            idx => {
                let chosen = &self.draft_candidates[idx - 2];
                self.draft_model = chosen.file_path.to_string_lossy().to_string();
                chosen.name.clone()
            }
        }
    }

    pub fn select_model_next(&mut self) {
        if !self.models.is_empty() {
            self.model_selected = (self.model_selected + 1) % self.models.len();
        }
    }

    pub fn select_model_prev(&mut self) {
        if !self.models.is_empty() {
            if self.model_selected == 0 {
                self.model_selected = self.models.len() - 1;
            } else {
                self.model_selected -= 1;
            }
        }
    }

    pub fn selected_model_path(&self) -> Option<String> {
        self.models
            .get(self.model_selected)
            .map(|m| m.file_path.to_string_lossy().to_string())
    }

    /// Estimate the RAM/VRAM footprint of loading the currently selected
    /// model with the current panel settings. Returns None when no model
    /// is selected. This is a heuristic — the same one used by the chat
    /// loader: file size + context/KV-cache overhead.
    pub fn estimate_selected_model_load(&self) -> Option<LoadEstimate> {
        let model = self.models.get(self.model_selected)?;
        let model_size_mb = model.file_size_bytes / (1024 * 1024);

        // ONNX ignores gpu_layers unless this build has a GPU execution
        // provider — without one the model lands fully in host RAM.
        let gpu_layers = if model.format == athenas_core::ModelFormat::Onnx
            && !athenas_inference::GPU_OFFLOAD_CAPABLE
        {
            0
        } else {
            self.gpu_layers
        };

        // Shared heuristic — same RAM/VRAM split the server pre-flight uses.
        let mem = athenas_core::estimate_model_memory(
            model_size_mb,
            self.context_size,
            gpu_layers,
            &self.hardware,
        );
        let ram_mb = mem.ram_mb;
        let vram_mb = mem.vram_mb;
        let full_gpu_offload = mem.full_gpu_offload;
        let partial_gpu_offload = mem.partial_gpu_offload;

        let ram_available_mb = self.hardware.memory_available_mb;
        let gpu_offload = full_gpu_offload || partial_gpu_offload;

        let target_gpu = if gpu_offload {
            self.hardware
                .gpus
                .iter()
                .find(|g| Some(g.index) == self.gpu_device)
                .or_else(|| self.hardware.gpus.first())
        } else {
            None
        };

        // For APUs (integrated GPUs with unified memory), the "VRAM" reported
        // by the driver is just a small dedicated portion (e.g. 512 MB).
        // The GPU actually uses system RAM, so we should check against
        // system RAM available, not the tiny dedicated VRAM.
        let is_apu = target_gpu.map(|g| g.is_apu).unwrap_or(false);
        let vram_free_mb = target_gpu.map(|g| g.vram_total_mb.saturating_sub(g.vram_used_mb));

        // Unknown available memory (detection failed) → don't claim it won't fit
        let fits_ram = ram_available_mb == 0 || ram_mb <= ram_available_mb;
        // For APUs, check against system RAM instead of dedicated VRAM,
        // since the GPU uses unified memory (shared system RAM).
        let fits_vram = if is_apu {
            // APU uses system RAM — check if the total (RAM + VRAM portion)
            // fits in available system memory
            ram_available_mb == 0 || vram_mb.unwrap_or(0) <= ram_available_mb
        } else {
            match (vram_mb, vram_free_mb) {
                (Some(need), Some(free)) if free > 0 => need <= free,
                _ => true,
            }
        };
        let fits = fits_ram && fits_vram;
        let tight = fits && ram_available_mb > 0 && ram_mb * 10 >= ram_available_mb * 9;

        Some(LoadEstimate {
            model_size_mb,
            ram_mb,
            vram_mb,
            ram_available_mb,
            vram_free_mb,
            full_gpu_offload,
            partial_gpu_offload,
            gpu_layers,
            is_apu,
            fits,
            tight,
        })
    }

    /// Returns the TUI's own API key for TUI→server auth.
    /// Returns None when no key was provisioned (bootstrap mode —
    /// server allows no-auth, and admin routes accept loopback).
    pub fn auth_bearer(&self) -> Option<&str> {
        self.tui_api_key.as_deref()
    }

    pub fn api_key_select_next(&mut self) {
        if !self.api_keys.is_empty() {
            self.api_key_selected = (self.api_key_selected + 1) % self.api_keys.len();
        }
    }

    pub fn api_key_select_prev(&mut self) {
        if !self.api_keys.is_empty() {
            if self.api_key_selected == 0 {
                self.api_key_selected = self.api_keys.len() - 1;
            } else {
                self.api_key_selected -= 1;
            }
        }
    }

    pub fn selected_api_key(&self) -> Option<&ApiKeyInfo> {
        self.api_keys.get(
            self.api_key_selected
                .min(self.api_keys.len().saturating_sub(1)),
        )
    }

    pub fn build_load_config(&self, model_path: &str) -> ModelLoadConfig {
        let slot_save_path = if self.prompt_cache_enabled {
            let key = athenas_core::ModelProfileStore::profile_key(model_path);
            let cache_dir = dirs::home_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join(".athenas")
                .join("cache")
                .join("slots")
                .join(key);
            Some(cache_dir.to_string_lossy().to_string())
        } else {
            None
        };
        ModelLoadConfig {
            model_path: model_path.to_string(),
            gpu_layers: self.gpu_layers,
            gpu_runtime: self.gpu_runtime,
            gpu_device: self.gpu_device,
            context_size: self.context_size,
            batch_size: self.batch_size,
            ubatch_size: self.ubatch_size.min(self.batch_size).max(1),
            threads: self.threads,
            flash_attention: self.flash_attention,
            kv_cache_type: self.kv_cache_type,
            use_mmap: true,
            use_mlock: false,
            reasoning_enabled: self.reasoning_enabled,
            reasoning_budget: self.reasoning_budget,
            mmproj_path: None,
            lora_paths: if self.lora_paths.is_empty() {
                Vec::new()
            } else {
                self.lora_paths
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            },
            parallel_slots: self.parallel_slots,
            draft_model_path: if self.draft_model.is_empty() {
                None
            } else {
                Some(self.draft_model.clone())
            },
            draft_max_tokens: self.draft_max_tokens,
            draft_min_ctx: self.draft_min_ctx,
            spec_mode: self.spec_mode,
            prompt_cache_enabled: self.prompt_cache_enabled,
            slot_save_path,
            load_mode: self.load_mode,
            lazy_mode: self.lazy_mode,
            moe_offload: self.moe_offload,
            moe_cpu_layers: self.moe_cpu_layers,
            moe_cache_mib: self.moe_cache_mib,
            moe_cache_cpu_share: self.moe_cache_cpu_share,
            default_temperature: self.temperature,
            default_top_p: self.top_p,
            default_min_p: self.min_p,
            default_top_k: None,
            default_repeat_penalty: self.repeat_penalty,
            default_max_tokens: self.max_tokens,
            auto_install_deps: self.auto_install_deps,
        }
    }

    pub fn build_app_config(&self, base: &AppConfig) -> AppConfig {
        let mut config = base.clone();
        config.server.default_host = self.host.clone();
        config.server.default_port = self.port;
        config.server.max_concurrent_requests = self.max_concurrent;
        config.server.rate_limit_per_second = self.rate_limit;
        config.server.request_timeout_secs = self.timeout_secs;
        config.server.max_body_size_mb = self.max_body_size;
        config.server.cors_enabled = self.cors_enabled;
        config.server.enable_metrics = self.metrics_enabled;
        config.server.enable_compression = self.compression_enabled;
        config.server.queue_visibility = self.queue_visibility;
        config.inference.default_backend = self.backend;
        config.inference.gpu_runtime = self.gpu_runtime;
        config.inference.gpu_device = self.gpu_device;
        config.inference.default_threads = self.threads;
        config.inference.ram_reserve_mb = self.ram_reserve_mb;
        config.inference.cpu_reserve_cores = self.cpu_reserve_cores;
        config.inference.auto_resource_limits = self.auto_resource_limits;
        config.inference.lora_paths = if self.lora_paths.is_empty() {
            Vec::new()
        } else {
            self.lora_paths
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        config.inference.draft_min_ctx = self.draft_min_ctx;
        // Keep per-model profile fields scoped to the selected model's profile
        // (~/.athenas/profiles/<model>.toml) when a model is selected, so editing
        // one model's context_size, parallel_slots, reasoning, etc. in a multi-model
        // setup never overwrites the global defaults in config.toml for other models.
        if self.selected_model_path().is_none() {
            config.inference.default_gpu_layers = self.gpu_layers;
            config.inference.default_context_size = self.context_size;
            config.inference.default_batch_size = self.batch_size;
            config.inference.default_ubatch_size = self.ubatch_size;
            config.inference.flash_attention = self.flash_attention;
            config.inference.kv_cache_type = self.kv_cache_type;
            config.inference.default_max_tokens = self.max_tokens;
            config.inference.default_temperature = self.temperature;
            config.inference.default_top_p = self.top_p;
            config.inference.default_min_p = self.min_p;
            config.inference.default_repeat_penalty = self.repeat_penalty;
            config.inference.reasoning_enabled = self.reasoning_enabled;
            config.inference.reasoning_budget = self.reasoning_budget;
            config.inference.parallel_slots = self.parallel_slots;
            config.inference.draft_model = if self.draft_model.is_empty() {
                None
            } else {
                Some(self.draft_model.clone())
            };
            config.inference.draft_max_tokens = self.draft_max_tokens;
            config.inference.spec_mode = self.spec_mode;
            config.inference.prompt_cache_enabled = self.prompt_cache_enabled;
            config.inference.load_mode = self.load_mode;
            config.inference.lazy_mode = self.lazy_mode;
            config.inference.moe_offload = self.moe_offload;
            config.inference.moe_cpu_layers = self.moe_cpu_layers;
            config.inference.moe_cache_mib = self.moe_cache_mib;
            config.inference.moe_cache_cpu_share = self.moe_cache_cpu_share;
        }
        config.server.vector_store.enabled = self.vs_enabled;
        config.server.vector_store.max_documents = self.vs_max_documents;
        config.server.vector_store.default_top_k = self.vs_top_k;
        config.server.otel.enabled = self.otel_enabled;
        config.server.otel.endpoint = if self.otel_endpoint.is_empty() {
            None
        } else {
            Some(self.otel_endpoint.clone())
        };
        config.server.otel.service_name = self.otel_service_name.clone();
        config.server.otel.sample_ratio = self.otel_sample_ratio;
        config.server.otel.export_logs = self.otel_export_logs;
        config.server.otel.export_metrics = self.otel_export_metrics;
        config.server.otel.environment = if self.otel_environment.is_empty() {
            None
        } else {
            Some(self.otel_environment.clone())
        };
        config.server.ip_allowlist = if self.ip_allowlist.is_empty() {
            Vec::new()
        } else {
            self.ip_allowlist
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        config.server.ip_denylist = if self.ip_denylist.is_empty() {
            Vec::new()
        } else {
            self.ip_denylist
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        };
        config
    }

    pub fn create_backend(&self) -> Result<Box<dyn Backend>, String> {
        BackendFactory::create(self.backend, &self.hardware)
            .map_err(|e| format!("Failed to create backend: {}", e))
    }

    pub fn unload_select_next(&mut self) {
        if !self.loaded_models.is_empty() {
            self.unload_model_selected =
                (self.unload_model_selected + 1) % self.loaded_models.len();
        }
    }

    pub fn unload_select_prev(&mut self) {
        if !self.loaded_models.is_empty() {
            if self.unload_model_selected == 0 {
                self.unload_model_selected = self.loaded_models.len() - 1;
            } else {
                self.unload_model_selected -= 1;
            }
        }
    }

    pub fn default_select_next(&mut self) {
        if !self.loaded_models.is_empty() {
            self.default_model_selected =
                (self.default_model_selected + 1) % self.loaded_models.len();
        }
    }

    pub fn default_select_prev(&mut self) {
        if !self.loaded_models.is_empty() {
            if self.default_model_selected == 0 {
                self.default_model_selected = self.loaded_models.len() - 1;
            } else {
                self.default_model_selected -= 1;
            }
        }
    }

    pub fn selected_unload_model_id(&self) -> Option<String> {
        self.loaded_models
            .get(
                self.unload_model_selected
                    .min(self.loaded_models.len().saturating_sub(1)),
            )
            .map(|m| m.id.clone())
    }

    pub fn selected_default_model_id(&self) -> Option<String> {
        self.loaded_models
            .get(
                self.default_model_selected
                    .min(self.loaded_models.len().saturating_sub(1)),
            )
            .map(|m| m.id.clone())
    }
}

fn on_off(b: bool) -> String {
    if b {
        "ON".to_string()
    } else {
        "OFF".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use athenas_core::{ModelFormat, ModelInfo};

    fn test_hardware() -> HardwareInfo {
        HardwareInfo {
            cpus: 8,
            memory_total_mb: 16 * 1024,
            memory_available_mb: 10 * 1024,
            gpus: Vec::new(),
            has_cuda: false,
            has_rocm: false,
            has_vulkan: false,
            has_metal: false,
        }
    }

    fn test_model(size_mb: u64) -> ModelInfo {
        ModelInfo {
            id: "test/model.gguf".to_string(),
            repo_id: "test".to_string(),
            name: "model.gguf".to_string(),
            format: ModelFormat::Gguf,
            file_path: std::path::PathBuf::from("/tmp/model.gguf"),
            file_size_bytes: size_mb * 1024 * 1024,
            quantization: Some("Q4_K_M".to_string()),
            context_length: None,
            architecture: None,
            huggingface_url: None,
            license: None,
            tags: Vec::new(),
            downloaded_at: chrono::Utc::now(),
            last_used_at: None,
            category: None,
        }
    }

    fn test_state() -> ServerPanelState {
        let mut config = AppConfig::default();
        // Point at a nonexistent dir so no real models are scanned
        config.paths.models_dir = std::path::PathBuf::from("/nonexistent");
        ServerPanelState::new(&config, test_hardware())
    }

    #[test]
    fn edit_value_never_returns_placeholders() {
        let state = test_state();
        assert_eq!(state.edit_value(&ConfigField::IpAllowlist), "");
        assert_eq!(state.edit_value(&ConfigField::IpDenylist), "");
        assert_eq!(state.edit_value(&ConfigField::LoraPaths), "");
        assert_eq!(state.edit_value(&ConfigField::OtelEndpoint), "");
        assert_eq!(state.edit_value(&ConfigField::OtelEnvironment), "");
        assert_eq!(state.edit_value(&ConfigField::GpuDevice), "");
        // "unlimited" display value must become the raw number
        assert_ne!(
            state.edit_value(&ConfigField::VectorStoreMaxDocs),
            "unlimited"
        );
    }

    #[test]
    fn save_edit_validates_ranges() {
        let mut state = test_state();

        // Port 0 is invalid
        state.selected = state
            .fields
            .iter()
            .position(|f| *f == ConfigField::Port)
            .unwrap();
        state.edit_buffer = "0".to_string();
        assert!(state.save_edit().is_err());
        state.edit_buffer = "8080".to_string();
        assert!(state.save_edit().is_ok());
        assert_eq!(state.port, 8080);

        // Temperature out of range
        state.selected = state
            .fields
            .iter()
            .position(|f| *f == ConfigField::Temperature)
            .unwrap();
        state.edit_buffer = "3.5".to_string();
        assert!(state.save_edit().is_err());
        state.edit_buffer = "0.7".to_string();
        assert!(state.save_edit().is_ok());

        // Parallel slots out of range
        state.selected = state
            .fields
            .iter()
            .position(|f| *f == ConfigField::ParallelSlots)
            .unwrap();
        state.edit_buffer = "99".to_string();
        assert!(state.save_edit().is_err());

        // Zero rate limit / max concurrent would block all requests
        state.selected = state
            .fields
            .iter()
            .position(|f| *f == ConfigField::RateLimit)
            .unwrap();
        state.edit_buffer = "0".to_string();
        assert!(state.save_edit().is_err());
    }

    #[test]
    fn estimate_cpu_only_matches_shared_heuristic() {
        let mut state = test_state();
        state.models = vec![test_model(4096)];
        state.model_selected = 0;
        state.gpu_layers = 0;
        state.context_size = 4096;

        let est = state.estimate_selected_model_load().unwrap();
        assert_eq!(est.model_size_mb, 4096);
        // 4096 ctx → (4096/1024)*64 = 256 MB overhead
        assert_eq!(est.ram_mb, 4096 + 256);
        assert_eq!(est.vram_mb, None);
        assert!(est.fits);
        assert!(!est.tight);
    }

    #[test]
    fn estimate_detects_when_model_does_not_fit() {
        let mut state = test_state();
        state.models = vec![test_model(12 * 1024)]; // 12 GB model, 10 GB free
        state.model_selected = 0;
        state.gpu_layers = 0;
        state.context_size = 4096;

        let est = state.estimate_selected_model_load().unwrap();
        assert!(!est.fits);
    }

    #[test]
    fn estimate_full_gpu_offload_moves_weight_to_vram() {
        let mut state = test_state();
        state.hardware.gpus.push(athenas_core::GpuInfo {
            index: 0,
            name: "Test GPU".to_string(),
            vendor: athenas_core::hardware::GpuVendor::Nvidia,
            vram_total_mb: 12 * 1024,
            vram_used_mb: 0,
            driver_version: "test".to_string(),
            compute_capability: None,
            is_apu: false,
            gtt_total_mb: 0,
            gtt_used_mb: 0,
        });
        state.models = vec![test_model(4096)];
        state.model_selected = 0;
        state.gpu_layers = -1;
        state.context_size = 4096;

        let est = state.estimate_selected_model_load().unwrap();
        assert!(est.full_gpu_offload);
        assert_eq!(est.vram_mb, Some(4096 + 256));
        assert!(est.ram_mb < est.model_size_mb); // host keeps only overhead
        assert!(est.fits);
        assert_eq!(est.shortfall(), None);
    }

    #[test]
    fn estimate_shortfall_reports_vram_for_discrete_gpu_and_fits_on_apu() {
        // Discrete 3 GiB GPU with 20 GiB system RAM cannot fit a 7.5 GiB model
        let mut discrete = test_state();
        discrete.hardware.memory_total_mb = 28 * 1024;
        discrete.hardware.memory_available_mb = 20 * 1024;
        discrete.hardware.gpus.push(athenas_core::GpuInfo {
            index: 0,
            name: "Discrete GPU".to_string(),
            vendor: athenas_core::hardware::GpuVendor::Amd,
            vram_total_mb: 3072,
            vram_used_mb: 900,
            driver_version: "ROCm".to_string(),
            compute_capability: None,
            is_apu: false,
            gtt_total_mb: 0,
            gtt_used_mb: 0,
        });
        discrete.models = vec![test_model(7650)];
        discrete.model_selected = 0;
        discrete.gpu_layers = -1;
        discrete.context_size = 62000;

        let est = discrete.estimate_selected_model_load().unwrap();
        assert!(!est.fits);
        let (resource, need, avail) = est.shortfall().unwrap();
        assert_eq!(resource, "VRAM");
        assert!(need > avail);
        assert_eq!(avail, 3072 - 900);

        // Same 3 GiB VRAM carveout on an APU with 20 GiB unified RAM fits cleanly
        let mut apu = test_state();
        apu.hardware.memory_total_mb = 28 * 1024;
        apu.hardware.memory_available_mb = 20 * 1024;
        apu.hardware.gpus.push(athenas_core::GpuInfo {
            index: 0,
            name: "AMD Barcelo".to_string(),
            vendor: athenas_core::hardware::GpuVendor::Amd,
            vram_total_mb: 3072,
            vram_used_mb: 900,
            driver_version: "ROCm".to_string(),
            compute_capability: None,
            is_apu: true,
            gtt_total_mb: 20758,
            gtt_used_mb: 150,
        });
        apu.models = vec![test_model(7650)];
        apu.model_selected = 0;
        apu.gpu_layers = -1;
        apu.context_size = 62000;

        let apu_est = apu.estimate_selected_model_load().unwrap();
        assert!(apu_est.fits);
        assert_eq!(apu_est.shortfall(), None);
    }

    #[test]
    fn refresh_models_clamps_selection() {
        let mut state = test_state();
        state.models = vec![test_model(10)];
        state.model_selected = 5; // out of bounds
        let config = AppConfig::default();
        state.refresh_models(&config); // real dir scan → 0 or N models, index must be valid
        assert!(state.model_selected < state.models.len().max(1));
    }

    #[test]
    fn cycle_gpu_runtime_forward_and_backward() {
        use athenas_core::GpuRuntime;
        let mut state = test_state();
        state.gpu_runtime = GpuRuntime::Auto;
        assert_eq!(state.cycle_gpu_runtime(true), GpuRuntime::Cuda);
        assert_eq!(state.cycle_gpu_runtime(true), GpuRuntime::Rocm);
        assert_eq!(state.cycle_gpu_runtime(false), GpuRuntime::Cuda);
        assert_eq!(state.cycle_gpu_runtime(false), GpuRuntime::Auto);
        assert_eq!(state.cycle_gpu_runtime(false), GpuRuntime::Cpu);
    }

    #[test]
    fn cycle_draft_model_and_strip_pasted_newlines() {
        let mut state = test_state();
        let mut draft = test_model(385);
        draft.name = "dspark-Inkling-2-Mini-Q8_0.gguf".to_string();
        draft.file_path = std::path::PathBuf::from("/models/dspark-Inkling-2-Mini-Q8_0.gguf");
        state.draft_candidates = vec![draft];

        assert_eq!(
            state.cycle_draft_model(true),
            "auto (sibling dspark/dflash)"
        );
        assert_eq!(state.draft_model, "auto");
        assert_eq!(
            state.cycle_draft_model(true),
            "dspark-Inkling-2-Mini-Q8_0.gguf"
        );
        assert_eq!(state.draft_model, "/models/dspark-Inkling-2-Mini-Q8_0.gguf");
        assert_eq!(state.cycle_draft_model(true), "(none)");
        assert!(state.draft_model.is_empty());
        assert_eq!(
            state.cycle_draft_model(false),
            "dspark-Inkling-2-Mini-Q8_0.gguf"
        );
        assert_eq!(
            state.cycle_draft_model(false),
            "auto (sibling dspark/dflash)"
        );

        // Pasted wrapped paths with embedded newlines must be sanitized on save.
        state.selected = state
            .fields
            .iter()
            .position(|f| *f == ConfigField::DraftModel)
            .unwrap();
        state.edit_buffer = "/models/dspark-Inkling-2-Mini-Q8_\n0.gguf\r\n".to_string();
        assert!(state.save_edit().is_ok());
        assert_eq!(state.draft_model, "/models/dspark-Inkling-2-Mini-Q8_0.gguf");

        state.edit_buffer = "none".to_string();
        assert!(state.save_edit().is_ok());
        assert!(state.draft_model.is_empty());

        state.edit_buffer = "AUTO".to_string();
        assert!(state.save_edit().is_ok());
        assert_eq!(state.draft_model, "auto");
    }

    #[test]
    fn build_app_config_preserves_global_defaults_when_model_selected() {
        let mut base = AppConfig::default();
        base.inference.default_context_size = 128000;
        base.inference.parallel_slots = 2;

        let mut state = test_state();
        state.models = vec![test_model(1024)];
        state.model_selected = 0;
        state.context_size = 262144;
        state.parallel_slots = 1;

        let cfg = state.build_app_config(&base);
        // Editing a selected model must NOT overwrite global config.toml defaults
        assert_eq!(cfg.inference.default_context_size, 128000);
        assert_eq!(cfg.inference.parallel_slots, 2);

        // And the per-model profile captures the model-specific overrides
        let prof = state.build_selected_model_profile();
        assert_eq!(prof.context_size, Some(262144));
        assert_eq!(prof.parallel_slots, Some(1));
    }

    #[test]
    fn select_model_by_path_and_set_models_preserve_selection() {
        let cfg = AppConfig::default();
        let mut m1 = test_model(1024);
        m1.name = "gemma.gguf".to_string();
        m1.file_path = std::path::PathBuf::from("/models/gemma.gguf");
        let mut m2 = test_model(512);
        m2.name = "d1-2b.gguf".to_string();
        m2.file_path = std::path::PathBuf::from("/models/d1-2b.gguf");

        let mut state = test_state();
        state.set_models(vec![m1.clone(), m2.clone()]);
        assert!(state.select_model_by_path("/models/d1-2b.gguf", &cfg));
        assert_eq!(state.model_selected, 1);
        assert_eq!(
            state.selected_model_display_name().as_deref(),
            Some("d1-2b")
        );

        // Reordered refresh keeps d1-2b selected by path
        state.set_models(vec![m2, m1]);
        assert_eq!(state.model_selected, 0);
        assert_eq!(
            state.selected_model_display_name().as_deref(),
            Some("d1-2b")
        );
    }
}
