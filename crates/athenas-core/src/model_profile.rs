use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::config::InferenceConfig;
use crate::errors::{AthenasError, Result};

/// KV cache data type for llama.cpp (`--cache-type-k` / `--cache-type-v`).
/// Quantized KV (`q8_0`, `q4_0`) requires Flash Attention and cuts KV memory
/// and memory-bandwidth pressure in half (or 4x) on long contexts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    /// Full 16-bit floating point (highest precision, highest memory usage).
    F16,
    /// 8-bit quantized KV cache (~50% less memory/bandwidth, negligible PPL loss).
    #[default]
    #[serde(rename = "q8_0")]
    Q8_0,
    /// 4-bit quantized KV cache (~75% less memory/bandwidth, best for extreme contexts).
    #[serde(rename = "q4_0")]
    Q4_0,
}

impl KvCacheType {
    pub fn as_llama_arg(self) -> &'static str {
        match self {
            KvCacheType::F16 => "f16",
            KvCacheType::Q8_0 => "q8_0",
            KvCacheType::Q4_0 => "q4_0",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(Self::F16),
            "q8_0" | "q8" => Some(Self::Q8_0),
            "q4_0" | "q4" => Some(Self::Q4_0),
            _ => None,
        }
    }

    pub fn cycle(self, forward: bool) -> Self {
        const ALL: [KvCacheType; 3] = [KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0];
        let idx = ALL.iter().position(|&t| t == self).unwrap_or(0);
        let next = if forward {
            (idx + 1) % ALL.len()
        } else if idx == 0 {
            ALL.len() - 1
        } else {
            idx - 1
        };
        ALL[next]
    }
}

impl std::fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_llama_arg())
    }
}

/// Speculative decoding mode (`--spec-type`), including built-in MTP
/// (`draft-mtp`, for GGUFs with Multi-Token Prediction weights) and
/// model-free n-gram modes (`ngram-*`, zero extra VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculativeMode {
    #[default]
    None,
    DraftMtp,
    NgramCache,
    NgramSimple,
    NgramMod,
}

impl SpeculativeMode {
    pub fn as_llama_arg(self) -> Option<&'static str> {
        match self {
            SpeculativeMode::None => None,
            SpeculativeMode::DraftMtp => Some("draft-mtp"),
            SpeculativeMode::NgramCache => Some("ngram-cache"),
            SpeculativeMode::NgramSimple => Some("ngram-simple"),
            SpeculativeMode::NgramMod => Some("ngram-mod"),
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "off" => Some(Self::None),
            "draft-mtp" | "draft_mtp" | "mtp" => Some(Self::DraftMtp),
            "ngram-cache" | "ngram_cache" => Some(Self::NgramCache),
            "ngram-simple" | "ngram_simple" => Some(Self::NgramSimple),
            "ngram-mod" | "ngram_mod" => Some(Self::NgramMod),
            _ => None,
        }
    }

    pub fn cycle(self, forward: bool) -> Self {
        const ALL: [SpeculativeMode; 5] = [
            SpeculativeMode::None,
            SpeculativeMode::DraftMtp,
            SpeculativeMode::NgramCache,
            SpeculativeMode::NgramSimple,
            SpeculativeMode::NgramMod,
        ];
        let idx = ALL.iter().position(|&m| m == self).unwrap_or(0);
        let next = if forward {
            (idx + 1) % ALL.len()
        } else if idx == 0 {
            ALL.len() - 1
        } else {
            idx - 1
        };
        ALL[next]
    }
}

impl std::fmt::Display for SpeculativeMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.as_llama_arg() {
            Some(arg) => f.write_str(arg),
            None => f.write_str("none"),
        }
    }
}

/// Model loading / SSD-NVMe I/O strategy (`--load-mode`).
///
/// - `Auto`: llama.cpp default (`mmap` when supported)
/// - `Mmap`: memory-map weights directly from SSD/NVMe (cold pages stay on disk)
/// - `Mlock`: pin weights in RAM without swap
/// - `MmapMlock`: `mmap` + pin in RAM
/// - `DirectIo`: DirectIO (`dio`) from NVMe bypassing OS page cache
/// - `None`: plain buffered read into RAM
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoadMode {
    #[default]
    Auto,
    Mmap,
    Mlock,
    #[serde(rename = "mmap+mlock")]
    MmapMlock,
    #[serde(rename = "dio")]
    DirectIo,
    None,
}

impl LoadMode {
    pub fn as_llama_arg(self) -> Option<&'static str> {
        match self {
            LoadMode::Auto => None,
            LoadMode::Mmap => Some("mmap"),
            LoadMode::Mlock => Some("mlock"),
            LoadMode::MmapMlock => Some("mmap+mlock"),
            LoadMode::DirectIo => Some("dio"),
            LoadMode::None => Some("none"),
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "mmap" => Some(Self::Mmap),
            "mlock" => Some(Self::Mlock),
            "mmap+mlock" | "mmap_mlock" => Some(Self::MmapMlock),
            "dio" | "direct-io" | "direct_io" | "directio" => Some(Self::DirectIo),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    pub fn cycle(self, forward: bool) -> Self {
        const ALL: [LoadMode; 6] = [
            LoadMode::Auto,
            LoadMode::Mmap,
            LoadMode::Mlock,
            LoadMode::MmapMlock,
            LoadMode::DirectIo,
            LoadMode::None,
        ];
        let idx = ALL.iter().position(|&m| m == self).unwrap_or(0);
        let next = if forward {
            (idx + 1) % ALL.len()
        } else if idx == 0 {
            ALL.len() - 1
        } else {
            idx - 1
        };
        ALL[next]
    }
}

impl std::fmt::Display for LoadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.as_llama_arg() {
            Some(arg) => f.write_str(arg),
            None => f.write_str("auto"),
        }
    }
}

/// On-demand tensor reading from SSD/NVMe (`--lazy-mode`, requires `mmap`).
/// Allows running models larger than RAM by streaming large cold tensors
/// (such as per-layer embeddings) directly from disk on demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LazyMode {
    #[default]
    Auto,
    On,
    Off,
}

impl LazyMode {
    pub fn as_llama_arg(self) -> Option<&'static str> {
        match self {
            LazyMode::Auto => None,
            LazyMode::On => Some("on"),
            LazyMode::Off => Some("off"),
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Some(Self::Auto),
            "on" | "true" | "1" => Some(Self::On),
            "off" | "false" | "0" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn cycle(self, forward: bool) -> Self {
        const ALL: [LazyMode; 3] = [LazyMode::Auto, LazyMode::On, LazyMode::Off];
        let idx = ALL.iter().position(|&m| m == self).unwrap_or(0);
        let next = if forward {
            (idx + 1) % ALL.len()
        } else if idx == 0 {
            ALL.len() - 1
        } else {
            idx - 1
        };
        ALL[next]
    }
}

impl std::fmt::Display for LazyMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.as_llama_arg() {
            Some(arg) => f.write_str(arg),
            None => f.write_str("auto"),
        }
    }
}

/// Manual Mixture-of-Experts (MoE) offload mode (`--cpu-moe` / `--n-cpu-moe`).
/// Keeps attention + KV cache + shared experts on GPU while placing routed
/// MoE expert weights in CPU RAM (optionally backed by a GPU hot-expert cache
/// via `moe_cache_mib`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MoeOffloadMode {
    /// Disabled — let llama.cpp place MoE layers normally via `gpu_layers`.
    #[default]
    Off,
    /// Keep all routed MoE expert weights in CPU RAM (`--cpu-moe`).
    AllCpu,
    /// Keep routed MoE expert weights of the first `moe_cpu_layers` layers in CPU RAM (`--n-cpu-moe N`).
    FirstNLayers,
}

impl MoeOffloadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            MoeOffloadMode::Off => "off",
            MoeOffloadMode::AllCpu => "all-cpu",
            MoeOffloadMode::FirstNLayers => "first-n-layers",
        }
    }

    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "off" | "none" => Some(Self::Off),
            "all-cpu" | "all_cpu" | "cpu" | "cpu-moe" => Some(Self::AllCpu),
            "first-n-layers" | "first_n_layers" | "partial" | "n-cpu-moe" => {
                Some(Self::FirstNLayers)
            }
            _ => None,
        }
    }

    pub fn cycle(self, forward: bool) -> Self {
        const ALL: [MoeOffloadMode; 3] = [
            MoeOffloadMode::Off,
            MoeOffloadMode::AllCpu,
            MoeOffloadMode::FirstNLayers,
        ];
        let idx = ALL.iter().position(|&m| m == self).unwrap_or(0);
        let next = if forward {
            (idx + 1) % ALL.len()
        } else if idx == 0 {
            ALL.len() - 1
        } else {
            idx - 1
        };
        ALL[next]
    }
}

impl std::fmt::Display for MoeOffloadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Per-model configuration overrides stored in `~/.athenas/profiles/<id>.toml`.
/// Any `None` field inherits from the global `[inference]` section in `config.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ModelProfile {
    // ── Runtime / allocation settings (take effect on model load/reload) ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash_attention: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_type: Option<KvCacheType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_slots: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_mode: Option<SpeculativeMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<LoadMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lazy_mode: Option<LazyMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_offload: Option<MoeOffloadMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cpu_layers: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_mib: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_cpu_share: Option<f32>,

    // ── Generation / sampler defaults (hot-updatable without reloading) ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
}

/// Fully resolved settings for a specific model (global `InferenceConfig`
/// overlaid with the model's `ModelProfile`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectiveModelProfile {
    pub context_size: u32,
    pub batch_size: u32,
    pub ubatch_size: u32,
    pub gpu_layers: i32,
    pub flash_attention: bool,
    pub kv_cache_type: KvCacheType,
    pub parallel_slots: u32,
    pub reasoning_enabled: bool,
    pub reasoning_budget: i32,
    pub draft_model: Option<String>,
    pub draft_max_tokens: u32,
    pub spec_mode: SpeculativeMode,
    pub prompt_cache_enabled: bool,
    pub load_mode: LoadMode,
    pub lazy_mode: LazyMode,
    pub moe_offload: MoeOffloadMode,
    pub moe_cpu_layers: u32,
    pub moe_cache_mib: u32,
    pub moe_cache_cpu_share: f32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub max_tokens: u32,
    pub system_prompt: Option<String>,
}

impl ModelProfile {
    /// Overlay this profile on top of global `InferenceConfig` defaults.
    pub fn resolve(&self, global: &InferenceConfig) -> EffectiveModelProfile {
        let batch_size = self.batch_size.unwrap_or(global.default_batch_size).max(1);
        let raw_ubatch = self
            .ubatch_size
            .unwrap_or(global.default_ubatch_size)
            .max(1);
        EffectiveModelProfile {
            context_size: self.context_size.unwrap_or(global.default_context_size),
            batch_size,
            ubatch_size: raw_ubatch.min(batch_size),
            gpu_layers: self.gpu_layers.unwrap_or(global.default_gpu_layers),
            flash_attention: self.flash_attention.unwrap_or(global.flash_attention),
            kv_cache_type: self.kv_cache_type.unwrap_or(global.kv_cache_type),
            parallel_slots: self.parallel_slots.unwrap_or(global.parallel_slots),
            reasoning_enabled: self.reasoning_enabled.unwrap_or(global.reasoning_enabled),
            reasoning_budget: self.reasoning_budget.unwrap_or(global.reasoning_budget),
            draft_model: self
                .draft_model
                .clone()
                .or_else(|| global.draft_model.clone()),
            draft_max_tokens: self.draft_max_tokens.unwrap_or(global.draft_max_tokens),
            spec_mode: self.spec_mode.unwrap_or(global.spec_mode),
            prompt_cache_enabled: self
                .prompt_cache_enabled
                .unwrap_or(global.prompt_cache_enabled),
            load_mode: self.load_mode.unwrap_or(global.load_mode),
            lazy_mode: self.lazy_mode.unwrap_or(global.lazy_mode),
            moe_offload: self.moe_offload.unwrap_or(global.moe_offload),
            moe_cpu_layers: self.moe_cpu_layers.unwrap_or(global.moe_cpu_layers),
            moe_cache_mib: self.moe_cache_mib.unwrap_or(global.moe_cache_mib),
            moe_cache_cpu_share: self
                .moe_cache_cpu_share
                .unwrap_or(global.moe_cache_cpu_share)
                .clamp(0.0, 1.0),
            temperature: self.temperature.unwrap_or(global.default_temperature),
            top_p: self.top_p.unwrap_or(global.default_top_p),
            min_p: self.min_p.or(global.default_min_p),
            top_k: self.top_k.or(global.default_top_k),
            repeat_penalty: self.repeat_penalty.or(global.default_repeat_penalty),
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            max_tokens: self.max_tokens.unwrap_or(global.default_max_tokens),
            system_prompt: self.system_prompt.clone(),
        }
    }

    /// Merge non-`None` fields from `patch` into `self`.
    pub fn merge_patch(&mut self, patch: ModelProfile) {
        if patch.context_size.is_some() {
            self.context_size = patch.context_size;
        }
        if patch.batch_size.is_some() {
            self.batch_size = patch.batch_size;
        }
        if patch.ubatch_size.is_some() {
            self.ubatch_size = patch.ubatch_size;
        }
        if patch.gpu_layers.is_some() {
            self.gpu_layers = patch.gpu_layers;
        }
        if patch.flash_attention.is_some() {
            self.flash_attention = patch.flash_attention;
        }
        if patch.kv_cache_type.is_some() {
            self.kv_cache_type = patch.kv_cache_type;
        }
        if patch.parallel_slots.is_some() {
            self.parallel_slots = patch.parallel_slots;
        }
        if patch.reasoning_enabled.is_some() {
            self.reasoning_enabled = patch.reasoning_enabled;
        }
        if patch.reasoning_budget.is_some() {
            self.reasoning_budget = patch.reasoning_budget;
        }
        if patch.draft_model.is_some() {
            self.draft_model = patch.draft_model;
        }
        if patch.draft_max_tokens.is_some() {
            self.draft_max_tokens = patch.draft_max_tokens;
        }
        if patch.spec_mode.is_some() {
            self.spec_mode = patch.spec_mode;
        }
        if patch.prompt_cache_enabled.is_some() {
            self.prompt_cache_enabled = patch.prompt_cache_enabled;
        }
        if patch.load_mode.is_some() {
            self.load_mode = patch.load_mode;
        }
        if patch.lazy_mode.is_some() {
            self.lazy_mode = patch.lazy_mode;
        }
        if patch.moe_offload.is_some() {
            self.moe_offload = patch.moe_offload;
        }
        if patch.moe_cpu_layers.is_some() {
            self.moe_cpu_layers = patch.moe_cpu_layers;
        }
        if patch.moe_cache_mib.is_some() {
            self.moe_cache_mib = patch.moe_cache_mib;
        }
        if patch.moe_cache_cpu_share.is_some() {
            self.moe_cache_cpu_share = patch.moe_cache_cpu_share;
        }
        if patch.temperature.is_some() {
            self.temperature = patch.temperature;
        }
        if patch.top_p.is_some() {
            self.top_p = patch.top_p;
        }
        if patch.min_p.is_some() {
            self.min_p = patch.min_p;
        }
        if patch.top_k.is_some() {
            self.top_k = patch.top_k;
        }
        if patch.repeat_penalty.is_some() {
            self.repeat_penalty = patch.repeat_penalty;
        }
        if patch.presence_penalty.is_some() {
            self.presence_penalty = patch.presence_penalty;
        }
        if patch.frequency_penalty.is_some() {
            self.frequency_penalty = patch.frequency_penalty;
        }
        if patch.max_tokens.is_some() {
            self.max_tokens = patch.max_tokens;
        }
        if patch.system_prompt.is_some() {
            self.system_prompt = patch.system_prompt;
        }
    }

    /// True if all fields are `None` (no overrides).
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Persistent store for per-model TOML profiles under `~/.athenas/profiles/`.
#[derive(Debug, Clone)]
pub struct ModelProfileStore {
    profiles_dir: PathBuf,
}

impl ModelProfileStore {
    pub fn new(profiles_dir: PathBuf) -> Self {
        Self { profiles_dir }
    }

    /// Default store directory: `~/.athenas/profiles`.
    pub fn default_dir() -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".athenas")
            .join("profiles")
    }

    pub fn default_store() -> Self {
        Self::new(Self::default_dir())
    }

    /// Derive a stable, filesystem-safe profile key from a model ID or file path.
    /// Only strips known model file extensions (`.gguf`, `.onnx`, `.bin`,
    /// `.safetensors`, `.toml`) so version dots like `Ornith-1.5` or `A2.5B`
    /// remain intact.
    pub fn profile_key(model_id_or_path: &str) -> String {
        let trimmed = model_id_or_path.trim();
        let file_name = Path::new(trimmed)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(trimmed);
        let lower = file_name.to_ascii_lowercase();
        let stem = [".gguf", ".onnx", ".safetensors", ".bin", ".toml"]
            .iter()
            .find_map(|ext| {
                lower
                    .ends_with(ext)
                    .then(|| &file_name[..file_name.len() - ext.len()])
            })
            .unwrap_or(file_name);
        let sanitized: String = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
            "default".to_string()
        } else {
            sanitized
        }
    }

    fn path_for(&self, model_id_or_path: &str) -> PathBuf {
        let key = Self::profile_key(model_id_or_path);
        self.profiles_dir.join(format!("{key}.toml"))
    }

    /// Load a model's profile, returning `ModelProfile::default()` if none exists.
    pub fn load(&self, model_id_or_path: &str) -> ModelProfile {
        let path = self.path_for(model_id_or_path);
        match std::fs::read_to_string(&path) {
            Ok(content) => toml::from_str(&content).unwrap_or_default(),
            Err(_) => ModelProfile::default(),
        }
    }

    /// Save a model's profile to disk.
    pub fn save(&self, model_id_or_path: &str, profile: &ModelProfile) -> Result<()> {
        std::fs::create_dir_all(&self.profiles_dir)?;
        let path = self.path_for(model_id_or_path);
        let content = toml::to_string_pretty(profile)
            .map_err(|e| AthenasError::Config(format!("Failed to serialize model profile: {e}")))?;
        std::fs::write(&path, content)?;
        Ok(())
    }

    /// Delete a saved profile (reverting the model to global defaults).
    pub fn delete(&self, model_id_or_path: &str) -> Result<bool> {
        let path = self.path_for(model_id_or_path);
        if path.exists() {
            std::fs::remove_file(&path)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// List all saved profile keys.
    pub fn list_keys(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(&self.profiles_dir) else {
            return Vec::new();
        };
        let mut keys: Vec<String> = entries
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("toml") {
                    p.file_stem().and_then(|s| s.to_str()).map(String::from)
                } else {
                    None
                }
            })
            .collect();
        keys.sort();
        keys
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppConfig;

    #[test]
    fn profile_inherits_global_and_clamps_ubatch() {
        let global = AppConfig::default().inference;
        let profile = ModelProfile {
            temperature: Some(0.25),
            batch_size: Some(256),
            ubatch_size: Some(1024), // larger than batch_size -> must clamp to 256
            kv_cache_type: Some(KvCacheType::Q4_0),
            spec_mode: Some(SpeculativeMode::NgramCache),
            ..Default::default()
        };
        let eff = profile.resolve(&global);
        assert!((eff.temperature - 0.25).abs() < 1e-6);
        assert_eq!(eff.batch_size, 256);
        assert_eq!(eff.ubatch_size, 256);
        assert_eq!(eff.kv_cache_type, KvCacheType::Q4_0);
        assert_eq!(eff.spec_mode, SpeculativeMode::NgramCache);
        assert_eq!(eff.context_size, global.default_context_size);
    }

    #[test]
    fn profile_store_roundtrip_and_sanitization() {
        let dir = std::env::temp_dir().join(format!("athenas-prof-{}", uuid::Uuid::new_v4()));
        let store = ModelProfileStore::new(dir.clone());

        assert_eq!(
            ModelProfileStore::profile_key("/models/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"),
            "MiniCPM5-15B-A2.5B-Q4_K_M"
        );

        let mut p = ModelProfile {
            temperature: Some(0.3),
            min_p: Some(0.05),
            context_size: Some(65536),
            kv_cache_type: Some(KvCacheType::Q8_0),
            ..Default::default()
        };
        store.save("MiniCPM5-15B-A2.5B-Q4_K_M", &p).unwrap();

        let loaded = store.load("/some/path/MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
        assert_eq!(loaded, p);
        assert_eq!(store.list_keys(), vec!["MiniCPM5-15B-A2.5B-Q4_K_M"]);

        p.merge_patch(ModelProfile {
            temperature: Some(0.15),
            repeat_penalty: Some(1.1),
            ..Default::default()
        });
        assert_eq!(p.temperature, Some(0.15));
        assert_eq!(p.min_p, Some(0.05));
        assert_eq!(p.repeat_penalty, Some(1.1));

        assert!(store.delete("MiniCPM5-15B-A2.5B-Q4_K_M").unwrap());
        assert!(store.load("MiniCPM5-15B-A2.5B-Q4_K_M").is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn storage_mtp_and_moe_enums_parse_cycle_and_resolve() {
        assert_eq!(
            SpeculativeMode::from_str_loose("mtp"),
            Some(SpeculativeMode::DraftMtp)
        );
        assert_eq!(SpeculativeMode::DraftMtp.as_llama_arg(), Some("draft-mtp"));
        assert_eq!(SpeculativeMode::None.cycle(true), SpeculativeMode::DraftMtp);

        assert_eq!(LoadMode::from_str_loose("dio"), Some(LoadMode::DirectIo));
        assert_eq!(LoadMode::DirectIo.as_llama_arg(), Some("dio"));
        assert_eq!(LoadMode::Auto.as_llama_arg(), None);

        assert_eq!(LazyMode::from_str_loose("on"), Some(LazyMode::On));
        assert_eq!(LazyMode::On.as_llama_arg(), Some("on"));

        assert_eq!(
            MoeOffloadMode::from_str_loose("all-cpu"),
            Some(MoeOffloadMode::AllCpu)
        );
        assert_eq!(
            MoeOffloadMode::from_str_loose("first-n-layers"),
            Some(MoeOffloadMode::FirstNLayers)
        );

        let global = crate::AppConfig::default().inference;
        let mut p = ModelProfile {
            load_mode: Some(LoadMode::DirectIo),
            lazy_mode: Some(LazyMode::On),
            moe_offload: Some(MoeOffloadMode::FirstNLayers),
            moe_cpu_layers: Some(16),
            moe_cache_mib: Some(4096),
            moe_cache_cpu_share: Some(0.5),
            spec_mode: Some(SpeculativeMode::DraftMtp),
            ..Default::default()
        };
        let eff = p.resolve(&global);
        assert_eq!(eff.load_mode, LoadMode::DirectIo);
        assert_eq!(eff.lazy_mode, LazyMode::On);
        assert_eq!(eff.moe_offload, MoeOffloadMode::FirstNLayers);
        assert_eq!(eff.moe_cpu_layers, 16);
        assert_eq!(eff.moe_cache_mib, 4096);
        assert!((eff.moe_cache_cpu_share - 0.5).abs() < 1e-6);
        assert_eq!(eff.spec_mode, SpeculativeMode::DraftMtp);

        p.merge_patch(ModelProfile {
            moe_offload: Some(MoeOffloadMode::AllCpu),
            moe_cache_mib: Some(2048),
            ..Default::default()
        });
        assert_eq!(p.moe_offload, Some(MoeOffloadMode::AllCpu));
        assert_eq!(p.moe_cache_mib, Some(2048));
        assert_eq!(p.moe_cpu_layers, Some(16));
    }
}
