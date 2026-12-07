pub mod config;
pub mod errors;
pub mod hardware;
pub mod model_profile;
pub mod model_registry;
pub mod update_check;

pub use config::{
    AppConfig, BackendType, GpuRuntime, InferenceConfig, OtelConfig, SemanticCacheConfig,
    ServerConfig, VectorStoreServerConfig,
};
pub use errors::{AthenasError, Result};
pub use hardware::{
    detect_memory_mb, estimate_model_memory, estimate_model_ram_mb, is_apu_name, GpuInfo,
    GpuMemorySample, HardwareDetector, HardwareInfo, ModelMemoryEstimate,
};
pub use model_profile::{
    EffectiveModelProfile, KvCacheType, LazyMode, LoadMode, ModelProfile, ModelProfileStore,
    MoeOffloadMode, SpeculativeMode,
};
pub use model_registry::{
    dir_size, fix_gguf_phantom_mtp, is_decision_architecture, is_draft_only_architecture,
    is_draft_only_filename, is_embedding_architecture, is_onnx_model_path, read_gguf_metadata,
    resolve_draft_model_path, validate_gguf, GgufMetadata, ModelFormat, ModelInfo, ModelRegistry,
};
pub use update_check::{is_newer_version, UpdateInfo, GITHUB_REPO, UPDATE_CACHE_TTL_SECS};
