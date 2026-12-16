use async_trait::async_trait;
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing::{error, info, warn};

use athenas_core::{AthenasError, HardwareInfo, Result};

use crate::backend::{Backend, ModelInfo};
use crate::types::{
    ChatMessage, ChatRequest, ChatResponse, CompletionRequest, CompletionResponse, EmbeddingData,
    EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, InferenceStats, MessageContent,
    ModelLoadConfig, Role, StreamChunk, TokenizeRequest, TokenizeResponse,
};

fn configure_embedding_model(
    metadata: &athenas_core::GgufMetadata,
    config: &mut ModelLoadConfig,
) -> bool {
    let is_embedding = metadata
        .architecture
        .as_deref()
        .is_some_and(athenas_core::is_embedding_architecture);
    if !is_embedding {
        return false;
    }

    if let Some(model_context) = metadata.context_length.filter(|ctx| *ctx > 0) {
        if config.context_size == 0 || config.context_size > model_context {
            info!(
                "Embedding model context capped from {} to {} tokens",
                config.context_size, model_context
            );
            config.context_size = model_context;
        }
        config.batch_size = config.batch_size.min(config.context_size);
    }

    true
}

fn unknown_architecture_from_log(log: &str) -> Option<String> {
    log.lines()
        .rev()
        .find(|line| line.contains("unknown model architecture"))
        .and_then(|line| line.split('\'').nth(1))
        .map(str::to_string)
}

fn is_known_non_text_architecture(architecture: &str) -> bool {
    matches!(
        architecture.to_ascii_lowercase().as_str(),
        "whisper" | "speech-t5" | "tts" | "vits" | "bark" | "clvp" | "diffusion"
    )
}

/// Architectures that are never standalone text models. A newer llama-server
/// will not make them loadable (mmproj/CLIP projectors, audio, TTS).
fn is_never_text_architecture(architecture: &str) -> bool {
    let arch = architecture.to_ascii_lowercase();
    is_known_non_text_architecture(&arch) || arch == "clip"
}

fn is_managed_server_bin(server_bin: &str) -> bool {
    dirs::home_dir()
        .map(|home| std::path::Path::new(server_bin).starts_with(home.join(".athenas").join("bin")))
        .unwrap_or(false)
}

fn should_refresh_unknown_architecture(
    architecture: &str,
    server_bin: &str,
    already_refreshed: bool,
) -> bool {
    // One shot for any architecture a newer llama.cpp might have added
    // (embeddings, clef, …). Skip known non-text models and external binaries.
    !already_refreshed
        && is_managed_server_bin(server_bin)
        && !is_never_text_architecture(architecture)
}

fn reject_generative_request(decision_mode: bool) -> Result<()> {
    if decision_mode {
        Err(AthenasError::InvalidInput(
            "This model is a Clef decision model. It does not compute next-token logits, so chat and completion requests cannot run it. POST /v1/systemone with a state and questions (choice, score, or noul).".into(),
        ))
    } else {
        Ok(())
    }
}

/// Clef builds often keep a base architecture (`qwen2`, …) in
/// `general.architecture` while llama.cpp still treats them as decision
/// models. The file or GGUF name is then the only signal we have before
/// launch — without it `--ubatch-size` is omitted and llama.cpp stays at 512.
fn is_decision_model(path: &str, architecture: Option<&str>, name: Option<&str>) -> bool {
    if architecture.is_some_and(athenas_core::is_decision_architecture) {
        return true;
    }
    fn mentions_clef(value: &str) -> bool {
        value
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|part| part.eq_ignore_ascii_case("clef"))
    }
    name.is_some_and(mentions_clef)
        || std::path::Path::new(path)
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(mentions_clef)
}

fn add_batch_args(
    cmd: &mut tokio::process::Command,
    batch_size: u32,
    ubatch_size: u32,
    force_full_ubatch: bool,
) {
    // Clef and embeddings reject any prompt that does not fit in the physical
    // microbatch, so they require --ubatch-size == --batch-size. For normal
    // generative models, keep --ubatch-size decoupled (and <= batch_size) to
    // prevent long Vulkan/iGPU command buffers from triggering ErrorDeviceLost.
    let batch = batch_size.max(1);
    let ubatch = if force_full_ubatch {
        batch
    } else {
        ubatch_size.max(1).min(batch)
    };
    cmd.arg("--batch-size").arg(batch.to_string());
    cmd.arg("--ubatch-size").arg(ubatch.to_string());
}

#[derive(Debug, Clone, Copy, Default)]
struct LlamaServerCaps {
    supports_load_mode: bool,
    supports_dio: bool,
    supports_lazy_mode: bool,
    supports_cpu_moe: bool,
    supports_n_cpu_moe: bool,
    supports_moe_cache_mib: bool,
    supports_moe_cache_cpu_share: bool,
    supports_spec_draft: bool,
    supports_spec_type: bool,
    supports_no_mtp: bool,
    supports_kv_cache_type: bool,
    supports_slot_save_path: bool,
    supports_cache_reuse: bool,
}

impl LlamaServerCaps {
    fn from_help_text(help_text: &str) -> Self {
        Self {
            supports_load_mode: help_text.contains("--load-mode"),
            supports_dio: help_text.contains("- dio:"),
            supports_lazy_mode: help_text.contains("--lazy-mode"),
            supports_cpu_moe: help_text.contains("--cpu-moe"),
            supports_n_cpu_moe: help_text.contains("--n-cpu-moe"),
            supports_moe_cache_mib: help_text.contains("--moe-cache-mib"),
            supports_moe_cache_cpu_share: help_text.contains("--moe-cache-cpu-share"),
            supports_spec_draft: help_text.contains("--spec-draft-n-max"),
            supports_spec_type: help_text.contains("--spec-type"),
            supports_no_mtp: help_text.contains("--no-mtp"),
            supports_kv_cache_type: help_text.contains("--cache-type-k")
                && help_text.contains("--cache-type-v"),
            supports_slot_save_path: help_text.contains("--slot-save-path"),
            supports_cache_reuse: help_text.contains("--cache-reuse"),
        }
    }
}

/// Append SSD/NVMe loading (`--load-mode`, `--lazy-mode`) and manual MoE
/// offload (`--cpu-moe`, `--n-cpu-moe`, `--moe-cache-mib`) flags to `cmd`,
/// guarding every flag behind `LlamaServerCaps` so older binaries never fail.
fn add_storage_and_moe_args(
    cmd: &mut tokio::process::Command,
    config: &ModelLoadConfig,
    caps: LlamaServerCaps,
) {
    use athenas_core::{LazyMode, LoadMode, MoeOffloadMode};

    // Resolve effective load mode: explicit `config.load_mode` takes priority
    // over the legacy `use_mmap` / `use_mlock` booleans.
    let effective_load_mode = match config.load_mode {
        LoadMode::Auto => match (config.use_mmap, config.use_mlock) {
            (true, false) => LoadMode::Auto,
            (true, true) => LoadMode::MmapMlock,
            (false, true) => LoadMode::Mlock,
            (false, false) => LoadMode::None,
        },
        explicit => explicit,
    };

    let mmap_active = matches!(
        effective_load_mode,
        LoadMode::Auto | LoadMode::Mmap | LoadMode::MmapMlock
    );

    if let Some(mut mode_arg) = effective_load_mode.as_llama_arg() {
        if effective_load_mode == LoadMode::DirectIo && !caps.supports_dio {
            warn!("DirectIO (--load-mode dio) not supported by this llama-server; falling back to mmap");
            mode_arg = "mmap";
        }
        if caps.supports_load_mode {
            info!("Model load mode: {}", mode_arg);
            cmd.arg("--load-mode").arg(mode_arg);
        } else {
            match effective_load_mode {
                LoadMode::None | LoadMode::Mlock => {
                    cmd.arg("--no-mmap");
                }
                _ => {}
            }
            if matches!(effective_load_mode, LoadMode::Mlock | LoadMode::MmapMlock) {
                cmd.arg("--mlock");
            }
        }
    }

    // On-demand SSD/NVMe tensor reading (--lazy-mode) requires mmap.
    if let Some(lazy_arg) = config.lazy_mode.as_llama_arg() {
        if caps.supports_lazy_mode {
            if config.lazy_mode == LazyMode::On && !mmap_active {
                warn!(
                    "Ignoring --lazy-mode on because load_mode={} does not use mmap",
                    effective_load_mode
                );
            } else {
                info!("Lazy NVMe tensor loading: {}", lazy_arg);
                cmd.arg("--lazy-mode").arg(lazy_arg);
            }
        }
    }

    // Manual MoE expert offload (keeps attention/KV/shared experts on GPU
    // while placing routed MoE experts in CPU RAM, with optional GPU cache).
    match config.moe_offload {
        MoeOffloadMode::Off => {}
        MoeOffloadMode::AllCpu => {
            if caps.supports_cpu_moe {
                info!("MoE offload enabled: all routed experts in CPU RAM (--cpu-moe)");
                cmd.arg("--cpu-moe");
            } else {
                warn!("--cpu-moe not supported by this llama-server binary");
            }
        }
        MoeOffloadMode::FirstNLayers => {
            if config.moe_cpu_layers > 0 {
                if caps.supports_n_cpu_moe {
                    info!(
                        "MoE offload enabled: first {} layers' routed experts in CPU RAM (--n-cpu-moe)",
                        config.moe_cpu_layers
                    );
                    cmd.arg("--n-cpu-moe")
                        .arg(config.moe_cpu_layers.to_string());
                } else {
                    warn!("--n-cpu-moe not supported by this llama-server binary");
                }
            }
        }
    }

    if config.moe_offload != MoeOffloadMode::Off && config.moe_cache_mib > 0 {
        if caps.supports_moe_cache_mib {
            info!(
                "MoE hot-expert GPU cache enabled: {} MiB (--moe-cache-mib)",
                config.moe_cache_mib
            );
            cmd.arg("--moe-cache-mib")
                .arg(config.moe_cache_mib.to_string());
        } else {
            warn!("--moe-cache-mib not supported by this llama-server binary");
        }

        let share = config.moe_cache_cpu_share.clamp(0.0, 1.0);
        if share > 0.0 {
            if caps.supports_moe_cache_cpu_share {
                info!(
                    "MoE cache CPU miss share enabled: {:.2} (--moe-cache-cpu-share)",
                    share
                );
                cmd.arg("--moe-cache-cpu-share")
                    .arg(format!("{:.2}", share));
            } else {
                warn!("--moe-cache-cpu-share not supported by this llama-server binary");
            }
        }
    }
}

async fn probe_llama_server_caps(server_bin: &str) -> LlamaServerCaps {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CAPS_CACHE: OnceLock<Mutex<HashMap<String, LlamaServerCaps>>> = OnceLock::new();
    let cache = CAPS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&caps) = guard.get(server_bin) {
            return caps;
        }
    }

    let mut help_cmd = tokio::process::Command::new(server_bin);
    help_cmd.arg("--help");
    crate::backend_setup::apply_library_path_env(&mut help_cmd, std::path::Path::new(server_bin));
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        help_cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let help_text = help_cmd
        .output()
        .await
        .map(|o| {
            format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            )
        })
        .unwrap_or_default();
    let caps = LlamaServerCaps::from_help_text(&help_text);
    if !help_text.is_empty() {
        if let Ok(mut guard) = cache.lock() {
            guard.insert(server_bin.to_string(), caps);
        }
    }
    caps
}

/// Detect fatal GPU context resets (e.g. AMD RADV/Vulkan `ErrorDeviceLost`)
/// where llama-server stays alive on `/health` but fails every subsequent decode.
fn is_gpu_device_lost_error(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("errordevicelost")
        || lower.contains("device lost")
        || lower.contains("vk::queue::submit")
        || lower.contains("cuda_error_launch_failed")
        || lower.contains("hiperrorillegaladdress")
}

#[derive(Debug, Clone)]
struct SamplerDefaults {
    temperature: f32,
    top_p: f32,
    min_p: Option<f32>,
    top_k: Option<u32>,
    repeat_penalty: Option<f32>,
    max_tokens: u32,
}

impl Default for SamplerDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            min_p: None,
            top_k: None,
            repeat_penalty: None,
            max_tokens: 2048,
        }
    }
}

fn apply_sampler_params(
    body: &mut serde_json::Value,
    request: &ChatRequest,
    defaults: &SamplerDefaults,
) {
    body["temperature"] = serde_json::json!(request.temperature.unwrap_or(defaults.temperature));
    body["top_p"] = serde_json::json!(request.top_p.unwrap_or(defaults.top_p));
    body["max_tokens"] = serde_json::json!(request.max_tokens.unwrap_or(defaults.max_tokens));
    if let Some(min_p) = request.min_p.or(defaults.min_p) {
        body["min_p"] = serde_json::json!(min_p);
    }
    if let Some(top_k) = request.top_k.or(defaults.top_k) {
        body["top_k"] = serde_json::json!(top_k);
    }
    if let Some(rp) = request.repeat_penalty.or(defaults.repeat_penalty) {
        body["repeat_penalty"] = serde_json::json!(rp);
    }
    if let Some(pp) = request.presence_penalty {
        body["presence_penalty"] = serde_json::json!(pp);
    }
    if let Some(fp) = request.frequency_penalty {
        body["frequency_penalty"] = serde_json::json!(fp);
    }
}

/// llama.cpp backend — uses llama.cpp server subprocess for inference
pub struct LlamaCppBackend {
    hardware: HardwareInfo,
    loaded: bool,
    model_path: String,
    model_name: String,
    context_size: u32,
    gpu_layers: i32,
    embedding_mode: bool,
    /// Clef and the same family. llama-server runs them without a logits
    /// buffer, so chat/completions returns "does not support logits".
    decision_mode: bool,
    server_handle: Option<tokio::process::Child>,
    server_port: u16,
    client: reqwest::Client,
    /// Set to true if --reasoning flag caused server to fail, so we skip it on retry
    skip_reasoning_flag: bool,
    /// Set after one llama-server re-download attempt during this load —
    /// prevents retry loops when a stale binary rejects a valid model.
    refreshed_server_bin: bool,
    /// Guards to prevent unbounded recursion when auto-installing missing libs
    tried_install_libgomp: bool,
    tried_install_vulkan: bool,
    /// Whether reasoning/thinking mode is enabled (from config)
    reasoning_enabled: bool,
    /// Per-model generation sampler defaults (used when request omits them)
    sampler_defaults: SamplerDefaults,
    /// Active speculative-decoding draft model filename, if loaded
    active_draft_model: Option<String>,
    /// True on the primary instance that owns the watchdog; false on boxed_clone()
    owns_watchdog: bool,
    /// Watchdog task that periodically checks if llama-server is alive
    watchdog_handle: Option<tokio::task::JoinHandle<()>>,
    /// Shared flag to signal the watchdog to stop
    watchdog_stop: Arc<std::sync::atomic::AtomicBool>,
    /// Set by the watchdog after 3 consecutive health failures, cleared
    /// on recovery. health_check() fails fast while this is set.
    unresponsive: Arc<std::sync::atomic::AtomicBool>,
}

impl LlamaCppBackend {
    pub fn new(hardware: &HardwareInfo) -> Self {
        Self {
            hardware: hardware.clone(),
            loaded: false,
            model_path: String::new(),
            model_name: String::new(),
            context_size: 4096,
            gpu_layers: -1,
            embedding_mode: false,
            decision_mode: false,
            server_handle: None,
            server_port: 0,
            // Read timeout for requests to llama-server. Prompt processing on
            // large coding-agent contexts (10k-16k tokens on iGPU/CPU) plus
            // long streaming generations can easily exceed 300s total, so use
            // a per-read timeout instead of a hard total-request timeout.
            client: reqwest::Client::builder()
                .read_timeout(std::time::Duration::from_secs(600))
                .connect_timeout(std::time::Duration::from_secs(10))
                .http1_only()
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            skip_reasoning_flag: false,
            refreshed_server_bin: false,
            tried_install_libgomp: false,
            tried_install_vulkan: false,
            reasoning_enabled: true,
            sampler_defaults: SamplerDefaults::default(),
            active_draft_model: None,
            owns_watchdog: true,
            watchdog_handle: None,
            watchdog_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            unresponsive: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn find_llama_server(&self) -> Option<String> {
        // Use dirs::home_dir() which works on all platforms
        // (returns USERPROFILE on Windows, HOME on Unix)
        let home = dirs::home_dir()
            .map(|h| h.to_string_lossy().to_string())
            .unwrap_or_default();

        // Binary name with extension (llama-server.exe on Windows)
        let server_name = if std::env::consts::OS == "windows" {
            "llama-server.exe"
        } else {
            "llama-server"
        };

        // 1. Check ~/.athenas/bin first (our auto-installed version)
        let athenas_path = format!("{}/.athenas/bin/{}", home, server_name);
        if std::path::Path::new(&athenas_path).exists() {
            return Some(athenas_path);
        }

        // 2. Check PATH (which::which adds .exe automatically on Windows)
        for cmd in &["llama-server", "llama_server", "server"] {
            if let Ok(resolved) = which::which(cmd) {
                return Some(resolved.to_string_lossy().to_string());
            }
        }

        // 3. Check common install locations (Unix-only paths)
        #[cfg(unix)]
        {
            let candidates = [
                format!("{}/.local/bin/llama-server", home),
                "/usr/local/bin/llama-server".to_string(),
                "/usr/bin/llama-server".to_string(),
                "/opt/llama.cpp/build/bin/llama-server".to_string(),
            ];

            for path in &candidates {
                if std::path::Path::new(path).exists() {
                    return Some(path.clone());
                }
            }
        }

        None
    }

    async fn start_server(&mut self, config: &ModelLoadConfig) -> Result<()> {
        let server_bin = if let Some(path) = self.find_llama_server() {
            // Managed ~/.athenas installs: repair SONAME symlinks, verify the
            // binary, and re-check the preferred GPU variant cleanly.
            if is_managed_server_bin(&path) {
                let ensured =
                    crate::backend_setup::ensure_llama_server(config.auto_install_deps).await?;
                ensured.to_string_lossy().to_string()
            } else {
                // External/system install (e.g. /usr/bin/llama-server whose libs live
                // in /usr/lib, or a local build): verify it can actually resolve its
                // shared libs instead of assuming libllama* sits next to the binary.
                let outcome =
                    crate::backend_setup::verify_llama_server_binary(std::path::Path::new(&path))
                        .await;
                if matches!(
                    outcome,
                    crate::backend_setup::VerifyOutcome::MissingBundledLib { .. }
                ) {
                    info!(
                        "External llama-server at {} is missing bundled shared libs; \
                         falling back to managed Athenas install...",
                        path
                    );
                    let new_path =
                        crate::backend_setup::ensure_llama_server(config.auto_install_deps).await?;
                    new_path.to_string_lossy().to_string()
                } else {
                    path
                }
            }
        } else {
            info!("llama-server not found, auto-downloading...");
            let path = crate::backend_setup::ensure_llama_server(config.auto_install_deps).await?;
            path.to_string_lossy().to_string()
        };

        self.server_port = find_free_port();

        // Store reasoning & per-model generation defaults for chat requests
        self.reasoning_enabled = config.reasoning_enabled;
        self.sampler_defaults = SamplerDefaults {
            temperature: config.default_temperature,
            top_p: config.default_top_p,
            min_p: config.default_min_p,
            top_k: config.default_top_k,
            repeat_penalty: config.default_repeat_penalty,
            max_tokens: config.default_max_tokens,
        };

        let mut cmd = tokio::process::Command::new(&server_bin);

        // Configure LD_LIBRARY_PATH / DYLD_LIBRARY_PATH (Unix) to the directory
        // containing llama-server so it finds bundled shared libraries.
        crate::backend_setup::apply_library_path_env(&mut cmd, std::path::Path::new(&server_bin));

        // === GPU runtime and device selection ===
        // Set environment variables based on the chosen GPU runtime and
        // device index. This controls which GPU the subprocess uses.
        //
        // IMPORTANT: On Linux, there is no CUDA prebuilt binary from
        // llama.cpp releases. We download the Vulkan binary instead,
        // which works with NVIDIA, AMD, and Intel GPUs. So when auto-
        // detecting on Linux, we prefer Vulkan over CUDA even if
        // nvidia-smi is available, because the binary we have is Vulkan.
        let effective_runtime = match config.gpu_runtime {
            athenas_core::GpuRuntime::Auto => {
                if cfg!(target_os = "macos") {
                    // macOS: Metal is built into all binaries
                    athenas_core::GpuRuntime::Metal
                } else if cfg!(target_os = "linux") {
                    // Linux: we download Vulkan binary (no CUDA prebuilt)
                    // Prefer Vulkan over ROCm because:
                    // 1. We download the Vulkan binary, not ROCm
                    // 2. Many AMD APUs (Barcelo, Renoir, etc.) have rocm-smi
                    //    but don't actually support ROCm compute
                    // 3. Vulkan works with NVIDIA, AMD, and Intel
                    if self.hardware.has_vulkan {
                        athenas_core::GpuRuntime::Vulkan
                    } else if self.hardware.has_cuda {
                        // CUDA detected but no Vulkan — custom CUDA build
                        athenas_core::GpuRuntime::Cuda
                    } else if self.hardware.has_rocm {
                        // ROCm without Vulkan — unlikely but handle it
                        athenas_core::GpuRuntime::Rocm
                    } else {
                        athenas_core::GpuRuntime::Cpu
                    }
                } else {
                    // Windows and others: prefer CUDA > Vulkan > ROCm > CPU.
                    // Vulkan before ROCm: consumer AMD GPUs on Windows typically
                    // work with Vulkan, while HIP builds often list no devices.
                    if self.hardware.has_cuda {
                        athenas_core::GpuRuntime::Cuda
                    } else if self.hardware.has_vulkan {
                        athenas_core::GpuRuntime::Vulkan
                    } else if self.hardware.has_rocm {
                        athenas_core::GpuRuntime::Rocm
                    } else {
                        athenas_core::GpuRuntime::Cpu
                    }
                }
            }
            other => other,
        };

        if let Some(device) = config.gpu_device {
            match effective_runtime {
                athenas_core::GpuRuntime::Cuda => {
                    cmd.env("CUDA_VISIBLE_DEVICES", device.to_string());
                }
                athenas_core::GpuRuntime::Rocm => {
                    // ROCm uses HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES
                    cmd.env("HIP_VISIBLE_DEVICES", device.to_string());
                    cmd.env("ROCR_VISIBLE_DEVICES", device.to_string());
                }
                athenas_core::GpuRuntime::Vulkan => {
                    // Vulkan doesn't have a standard env var for device
                    // selection, but we can try GPU_SELECT_USE_FIRST_DEVICE
                    // as a hint. The llama.cpp Vulkan backend typically
                    // uses device 0 by default.
                    cmd.env("GGML_VULKAN_DEVICE", device.to_string());
                }
                _ => {}
            }
        }

        // When runtime is explicitly CPU, force gpu_layers to 0
        let effective_gpu_layers = if effective_runtime == athenas_core::GpuRuntime::Cpu {
            0
        } else {
            config.gpu_layers
        };

        tracing::info!(
            "GPU config: runtime={:?} (effective={:?}), device={:?}, gpu_layers={} (effective={})",
            config.gpu_runtime,
            effective_runtime,
            config.gpu_device,
            config.gpu_layers,
            effective_gpu_layers
        );

        cmd.arg("--model")
            .arg(&config.model_path)
            .arg("--ctx-size")
            .arg(config.context_size.to_string())
            .arg("--threads")
            .arg(config.threads.to_string())
            .arg("--port")
            .arg(self.server_port.to_string())
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--parallel")
            .arg(config.parallel_slots.to_string())
            // Server read/write timeout — allow large coding-agent prompt evals
            // (10k-30k tokens on iGPU) without dropping the connection.
            .arg("--timeout")
            .arg("600")
            // Enterprise performance flags
            .arg("--cont-batching")
            .arg("--cache-prompt")
            .arg("--warmup")
            .arg("--jinja")
            .arg("--metrics");

        add_batch_args(
            &mut cmd,
            config.batch_size,
            config.ubatch_size,
            self.embedding_mode || self.decision_mode,
        );

        if self.embedding_mode {
            cmd.arg("--embeddings");
        }

        // Reasoning/thinking mode — configurable per model.
        // Models like Qwen3.5 can hang or produce extremely long thinking
        // traces. Use --reasoning off and --reasoning-budget 0 when disabled.
        // Skip if these flags caused a previous failure (unsupported version).
        if !self.skip_reasoning_flag {
            if !config.reasoning_enabled {
                cmd.arg("--reasoning").arg("off");
                cmd.arg("--reasoning-budget").arg("0");
            } else if config.reasoning_budget >= 0 {
                cmd.arg("--reasoning-budget")
                    .arg(config.reasoning_budget.to_string());
            }
        }

        if effective_gpu_layers >= 0 {
            cmd.arg("--n-gpu-layers")
                .arg(effective_gpu_layers.to_string());
        } else if self.hardware.has_cuda
            || self.hardware.has_rocm
            || self.hardware.has_vulkan
            || self.hardware.has_metal
        {
            // Auto-offload all layers to GPU when gpu_layers is -1 and a
            // supported GPU backend (CUDA, ROCm, Vulkan, or Metal) is
            // available. The llama.cpp binary must have been compiled with
            // the corresponding backend enabled.
            cmd.arg("--n-gpu-layers").arg("999");
        }

        if config.flash_attention {
            cmd.arg("--flash-attn").arg("on");
        }

        // Several flags changed across llama.cpp versions; probe --help once
        // per binary path (cached) to pick the right syntax and capabilities.
        let caps = probe_llama_server_caps(&server_bin).await;
        let supports_spec_draft = caps.supports_spec_draft;

        // Quantized KV cache (--cache-type-k / --cache-type-v) cuts KV memory
        // and memory bandwidth pressure in half (q8_0) or 4x (q4_0). Requires
        // Flash Attention to be enabled.
        if config.flash_attention
            && caps.supports_kv_cache_type
            && config.kv_cache_type != athenas_core::KvCacheType::F16
        {
            let kv_arg = config.kv_cache_type.as_llama_arg();
            info!("KV cache quantization enabled: {}", kv_arg);
            cmd.arg("--cache-type-k")
                .arg(kv_arg)
                .arg("--cache-type-v")
                .arg(kv_arg);
        }

        // Prompt prefix cache on disk + automatic KV chunk reuse.
        if config.prompt_cache_enabled && !self.embedding_mode && !self.decision_mode {
            if caps.supports_slot_save_path {
                if let Some(ref slot_dir) = config.slot_save_path {
                    if std::fs::create_dir_all(slot_dir).is_ok() {
                        info!("Prompt slot cache directory: {}", slot_dir);
                        cmd.arg("--slot-save-path").arg(slot_dir);
                    }
                }
            }
            if caps.supports_cache_reuse {
                cmd.arg("--cache-reuse").arg("256");
            }
        }

        // MTP/nextn: qwen3next/qwen35 GGUFs declare nextn_predict_layers
        // without writing the MTP tensors (llama.cpp #26916/#24737), and
        // builds that auto-load MTP reject them in check_tensor_dims.
        // Disable MTP by default unless the user explicitly selects `draft-mtp`.
        let want_mtp = !self.embedding_mode
            && !self.decision_mode
            && config.spec_mode == athenas_core::SpeculativeMode::DraftMtp;
        if caps.supports_no_mtp && !want_mtp {
            cmd.arg("--no-mtp");
        }

        // SSD/NVMe loading mode (--load-mode, --lazy-mode) & manual MoE offload.
        add_storage_and_moe_args(&mut cmd, config, caps);

        // Multimodal projector (mmproj) for vision models
        let mmproj_path = config
            .mmproj_path
            .clone()
            .or_else(|| auto_detect_mmproj(&config.model_path));
        if let Some(mmproj) = mmproj_path {
            info!("Using mmproj: {}", mmproj);
            cmd.arg("--mmproj").arg(mmproj);
        }

        // LoRA adapters
        for lora_path in &config.lora_paths {
            if !lora_path.is_empty() {
                info!("Loading LoRA adapter: {}", lora_path);
                cmd.arg("--lora").arg(lora_path);
            }
        }

        // Speculative decoding with a draft model:
        // - None / "" / "none" / "off" → disabled (no surprise auto-activation
        //   on compute-bound iGPUs where speculative verification is slower)
        // - "auto" → opt-in sibling dspark/dflash/eagle3 auto-detection
        // - explicit path → sanitized and used directly
        self.active_draft_model = None;
        let resolved_draft = resolve_effective_draft_model(
            config.draft_model_path.as_deref(),
            &config.model_path,
            self.embedding_mode || self.decision_mode,
        );
        if let Some(draft_path) = resolved_draft {
            if std::path::Path::new(&draft_path).exists() {
                info!(
                    "Speculative decoding enabled: draft model={}, max_tokens={}, min_ctx={}",
                    draft_path, config.draft_max_tokens, config.draft_min_ctx
                );
                cmd.arg("--model-draft").arg(&draft_path);
                if supports_spec_draft {
                    // Newer llama.cpp: --draft-* was removed in favor of
                    // --spec-draft-* (and draft ctx is managed internally).
                    cmd.arg("--spec-draft-n-max")
                        .arg(config.draft_max_tokens.to_string());
                } else {
                    cmd.arg("--draft-max")
                        .arg(config.draft_max_tokens.to_string());
                    // --draft-min-ctx never existed; the draft model's
                    // context size flag is --ctx-size-draft.
                    if config.draft_min_ctx > 0 {
                        cmd.arg("--ctx-size-draft")
                            .arg(config.draft_min_ctx.to_string());
                    }
                }
                self.active_draft_model = std::path::Path::new(&draft_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(String::from)
                    .or(Some(draft_path));
            } else {
                warn!(
                    "Draft model path '{}' not found — speculative decoding disabled",
                    draft_path
                );
            }
        } else if !self.embedding_mode && !self.decision_mode && caps.supports_spec_type {
            if let Some(spec_arg) = config.spec_mode.as_llama_arg() {
                info!("Speculative decoding enabled: --spec-type {}", spec_arg);
                cmd.arg("--spec-type").arg(spec_arg);
                if config.spec_mode == athenas_core::SpeculativeMode::DraftMtp
                    && supports_spec_draft
                    && config.draft_max_tokens > 0
                {
                    cmd.arg("--spec-draft-n-max")
                        .arg(config.draft_max_tokens.to_string());
                }
            }
        }

        // Redirect llama-server stdout/stderr to a log file instead of
        // piping. When using Stdio::piped(), the pipe buffer (64KB) can
        // fill up if we don't drain it, causing the llama-server to
        // BLOCK on write() and become unresponsive. By writing to a
        // file, the llama-server can always write without blocking.
        let llama_log_path = {
            let home = dirs::home_dir()
                .map(|h| h.to_string_lossy().to_string())
                .unwrap_or_else(|| ".".to_string());
            let dir = format!("{}/.athenas", home);
            let _ = std::fs::create_dir_all(&dir);
            let launch_id = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default();
            format!(
                "{}/llama-server-{}-{}.log",
                dir, self.server_port, launch_id
            )
        };
        let llama_log = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&llama_log_path)
            .map_err(|e| {
                AthenasError::Backend(format!("Failed to open llama-server log: {}", e))
            })?;
        let llama_log_clone = llama_log
            .try_clone()
            .map_err(|e| AthenasError::Backend(format!("Failed to dup log fd: {}", e)))?;

        info!("llama-server logs: {}", llama_log_path);

        cmd.stdout(std::process::Stdio::from(llama_log))
            .stderr(std::process::Stdio::from(llama_log_clone))
            .kill_on_drop(true);

        // On Windows, prevent a console window from popping up
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        info!(
            "Starting llama-server on port {} with model: {} (gpu_layers={}, runtime={})",
            self.server_port, config.model_path, effective_gpu_layers, effective_runtime
        );

        let child = cmd
            .spawn()
            .map_err(|e| AthenasError::Backend(format!("Failed to start llama-server: {}", e)))?;

        self.server_handle = Some(child);

        // Wait for server to be ready
        tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;
        // Poll for up to 120 seconds (240 attempts * 500ms interval).
        // Large models with GPU offload can take a while to load,
        // especially on Vulkan where shader compilation is slow.
        for _attempt in 0..240 {
            // Check if process exited early
            if let Some(ref mut child) = self.server_handle {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        // Read llama-server log file for diagnostic info
                        // (stderr is now redirected to a file, not piped)
                        let stderr_msg = std::fs::read_to_string(&llama_log_path)
                            .unwrap_or_default()
                            .lines()
                            .last()
                            .unwrap_or("")
                            .to_string();

                        let mut msg = format!("llama-server exited early with status: {}", status);
                        if !stderr_msg.is_empty() {
                            msg.push_str(&format!("\nlast log line: {}", stderr_msg));
                        }

                        // Check for unsupported model architecture (whisper, tts, etc.)
                        let full_log = std::fs::read_to_string(&llama_log_path).unwrap_or_default();
                        if let Some(arch) = unknown_architecture_from_log(&full_log) {
                            if should_refresh_unknown_architecture(
                                &arch,
                                &server_bin,
                                self.refreshed_server_bin,
                            ) {
                                info!(
                                    "llama-server does not recognize architecture '{}' — \
                                     re-downloading the latest managed build...",
                                    arch
                                );
                                self.refreshed_server_bin = true;
                                self.server_handle = None;
                                match crate::backend_setup::force_redownload_llama_server(
                                    config.auto_install_deps,
                                )
                                .await
                                {
                                    Ok(_) => return self.retry_start_server(config).await,
                                    Err(e) => warn!("llama-server re-download failed: {}", e),
                                }
                            }

                            msg = if is_known_non_text_architecture(&arch) {
                                format!(
                                    "This model uses the '{}' architecture, which is not a text LLM.\n\
                                     Use the dedicated Athenas command/backend for this model type.\n\n\
                                     Last log line: {}",
                                    arch, stderr_msg
                                )
                            } else {
                                format!(
                                    "The installed llama-server does not support the '{}' architecture.\n\
                                     Update llama.cpp (for Athenas-managed installs, delete \
                                     ~/.athenas/bin/llama-server* to force a fresh download).\n\n\
                                     Last log line: {}",
                                    arch, stderr_msg
                                )
                            };
                            return Err(AthenasError::Backend(msg));
                        }

                        // A model that passed our GGUF integrity check but is
                        // rejected by llama-server's check_tensor_dims means the
                        // binary is likely too old for the architecture (e.g.
                        // qwen35 MTP/nextn, llama.cpp #26916). Re-download the
                        // managed build once. (Deliberately narrow: generic
                        // "failed to load" also fires on OOM.)
                        if full_log.contains("check_tensor_dims") {
                            if is_managed_server_bin(&server_bin) && !self.refreshed_server_bin {
                                info!(
                                    "llama-server rejected a valid model — binary may be \
                                     outdated; re-downloading latest build..."
                                );
                                self.refreshed_server_bin = true;
                                if let Some(ref mut child) = self.server_handle {
                                    let _ = child.kill().await;
                                }
                                self.server_handle = None;
                                match crate::backend_setup::force_redownload_llama_server(
                                    config.auto_install_deps,
                                )
                                .await
                                {
                                    Ok(_) => return self.retry_start_server(config).await,
                                    Err(e) => {
                                        warn!("llama-server re-download failed: {}", e)
                                    }
                                }
                            }
                            msg.push_str(
                                "\n\nHint: the model file passed integrity checks — this \
                                 llama-server build is likely too old for the model's \
                                 architecture. Update llama.cpp (for Athenas-managed installs, \
                                 delete ~/.athenas/bin/llama-server* to force a fresh download).",
                            );
                        }

                        // Check if --reasoning flags are unsupported by this version
                        if full_log.contains("reasoning")
                            && (full_log.contains("unrecognized")
                                || full_log.contains("unknown argument"))
                            && !self.skip_reasoning_flag
                        {
                            info!("--reasoning flag not supported, retrying without it...");
                            self.skip_reasoning_flag = true;
                            if let Some(ref mut child) = self.server_handle {
                                let _ = child.kill().await;
                            }
                            self.server_handle = None;
                            return self.retry_start_server(config).await;
                        }

                        if status.code() == Some(127) {
                            // Check if it's libgomp missing — try to auto-install
                            // (only with inference.auto_install_deps = true, at most once)
                            if full_log.contains("libgomp.so.1") {
                                if config.auto_install_deps && !self.tried_install_libgomp {
                                    self.tried_install_libgomp = true;
                                    info!("libgomp.so.1 missing, attempting auto-install...");
                                    let installed = try_install_libgomp().await;
                                    if installed {
                                        info!(
                                            "libgomp1 installed successfully, retrying server start..."
                                        );
                                        // Kill the failed child and retry
                                        if let Some(ref mut child) = self.server_handle {
                                            let _ = child.kill().await;
                                        }
                                        self.server_handle = None;
                                        // Retry the spawn by returning a special error
                                        // that the caller can retry, or just retry inline
                                        return self.retry_start_server(config).await;
                                    }
                                } else {
                                    msg.push_str(
                                        "\n\nHint: libgomp.so.1 is missing.\n\
                                         On Ubuntu/Debian: apt install -y libgomp1\n\
                                         On Fedora: dnf install -y libgomp\n\
                                         On Arch: pacman -S gcc-libs\n\
                                         \n\
                                         Or set inference.auto_install_deps = true in \
                                         config.toml to let Athenas install it automatically.",
                                    );
                                }
                            }
                            // Check if libvulkan is missing (Vulkan binary needs it)
                            if full_log.contains("libvulkan.so") || full_log.contains("libvulkan") {
                                if config.auto_install_deps && !self.tried_install_vulkan {
                                    self.tried_install_vulkan = true;
                                    info!("libvulkan missing, attempting auto-install...");
                                    let installed =
                                        crate::backend_setup::try_install_vulkan_libs_pub().await;
                                    if installed {
                                        info!(
                                            "Vulkan libraries installed successfully, retrying server start..."
                                        );
                                        if let Some(ref mut child) = self.server_handle {
                                            let _ = child.kill().await;
                                        }
                                        self.server_handle = None;
                                        return self.retry_start_server(config).await;
                                    }
                                }
                                msg.push_str(
                                    "\n\nHint: Vulkan library missing. The GPU-accelerated \
                                     binary needs Vulkan libraries.\n\
                                     On Ubuntu/Debian: apt install -y libvulkan1 mesa-vulkan-drivers\n\
                                     On Fedora: dnf install -y vulkan-loader\n\
                                     On Arch: pacman -S vulkan-icd-loader\n\
                                     \n\
                                     For NVIDIA: also install nvidia-vulkan-icd or ensure \
                                     your NVIDIA driver supports Vulkan (driver >= 390.x).\n\
                                     Or set inference.auto_install_deps = true in \
                                     config.toml to let Athenas install it automatically.",
                                );
                            }
                            let ldd_hint = std::path::Path::new(&server_bin)
                                .parent()
                                .filter(|p| !p.as_os_str().is_empty())
                                .map(|dir| {
                                    format!("LD_LIBRARY_PATH={} ldd {}", dir.display(), server_bin)
                                })
                                .unwrap_or_else(|| format!("ldd {}", server_bin));
                            msg.push_str(&format!(
                                "\n\nHint: exit code 127 usually means a missing shared library. \
                                 Check with: {}",
                                ldd_hint
                            ));
                        }
                        return Err(AthenasError::Backend(msg));
                    }
                    Ok(None) => {}
                    Err(_) => {}
                }
            }

            // Try health check with timeout
            let url = format!("http://127.0.0.1:{}/health", self.server_port);
            let health_req = self
                .client
                .get(&url)
                .timeout(tokio::time::Duration::from_secs(2));
            if let Ok(resp) = health_req.send().await {
                if resp.status().is_success() {
                    info!("llama-server is ready on port {}", self.server_port);
                    // Start watchdog to monitor llama-server health
                    self.start_watchdog();
                    return Ok(());
                }
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        }

        // Kill the server if it didn't start in time
        if let Some(ref mut child) = self.server_handle {
            let _ = child.kill().await;
        }
        self.server_handle = None;

        Err(AthenasError::Backend(
            "llama-server failed to start within 120 seconds".to_string(),
        ))
    }

    async fn retry_start_server(&mut self, config: &ModelLoadConfig) -> Result<()> {
        // Wait a moment for the package manager to settle
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        // Re-run start_server with the same config (boxed to allow async recursion)
        Box::pin(self.start_server(config)).await
    }

    /// Start a background watchdog task that periodically checks if
    /// the llama-server is still alive and responding. If the server
    /// becomes unresponsive (deadlock, OOM, crash), the watchdog logs
    /// an error and marks the backend as unloaded.
    fn start_watchdog(&mut self) {
        // Stop and abort any existing watchdog
        self.watchdog_stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(handle) = self.watchdog_handle.take() {
            handle.abort();
        }

        self.watchdog_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.unresponsive
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let stop_flag = self.watchdog_stop.clone();
        let unresponsive_flag = self.unresponsive.clone();
        let port = self.server_port;
        let client = self.client.clone();

        self.watchdog_handle = Some(tokio::spawn(async move {
            let mut consecutive_failures = 0u32;
            loop {
                // Check every 30 seconds
                tokio::time::sleep(tokio::time::Duration::from_secs(30)).await;

                if stop_flag.load(std::sync::atomic::Ordering::SeqCst) {
                    return;
                }

                // Health check with short timeout
                let url = format!("http://127.0.0.1:{}/health", port);
                let result = client
                    .get(&url)
                    .timeout(tokio::time::Duration::from_secs(5))
                    .send()
                    .await;

                match result {
                    Ok(resp) if resp.status().is_success() => {
                        if consecutive_failures > 0 {
                            info!(
                                "llama-server recovered after {} failures",
                                consecutive_failures
                            );
                        }
                        consecutive_failures = 0;
                        unresponsive_flag.store(false, std::sync::atomic::Ordering::SeqCst);
                    }
                    Ok(resp) => {
                        consecutive_failures += 1;
                        warn!(
                            "llama-server health check returned {} (failure #{})",
                            resp.status(),
                            consecutive_failures
                        );
                        if consecutive_failures >= 3 {
                            unresponsive_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    Err(e) => {
                        consecutive_failures += 1;
                        if consecutive_failures >= 3 {
                            unresponsive_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                            error!(
                                "llama-server unresponsive after 3 consecutive failures ({}). \
                                 Marked unhealthy — health_check() now fails fast. \
                                 It may be deadlocked or out of memory. \
                                 Consider restarting the server.",
                                e
                            );
                        } else {
                            warn!(
                                "llama-server health check failed ({}): {} (failure #{})",
                                consecutive_failures, e, consecutive_failures
                            );
                        }
                    }
                }
            }
        }));
    }

    async fn stop_server(&mut self) -> Result<()> {
        // Stop the watchdog
        self.watchdog_stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(handle) = self.watchdog_handle.take() {
            handle.abort();
        }

        if let Some(mut child) = self.server_handle.take() {
            child.kill().await.map_err(|e| {
                AthenasError::Backend(format!("Failed to kill llama-server: {}", e))
            })?;
            info!("llama-server stopped");
        }
        Ok(())
    }

    fn server_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.server_port)
    }

    /// Quick check if the llama-server is alive and can process inference.
    /// Sends a minimal completion request (1 token) with a short timeout.
    /// This is more reliable than checking /health, which responds even
    /// when all inference slots are stuck (llama.cpp issue #7071).
    async fn check_server_alive(&self) -> bool {
        if self.server_port == 0 {
            return false;
        }
        // Fail fast when the watchdog has marked the server unresponsive
        if self.unresponsive.load(std::sync::atomic::Ordering::SeqCst) {
            return false;
        }
        // Try a minimal tokenization request first (fast, doesn't need a slot)
        let url = format!("http://127.0.0.1:{}/tokenize", self.server_port);
        let body = serde_json::json!({"content": "test"});
        match self
            .client
            .post(&url)
            .json(&body)
            .timeout(tokio::time::Duration::from_secs(3))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => true,
            _ => {
                // Fallback: try /health endpoint
                let health_url = format!("http://127.0.0.1:{}/health", self.server_port);
                self.client
                    .get(&health_url)
                    .timeout(tokio::time::Duration::from_secs(2))
                    .send()
                    .await
                    .map(|r| r.status().is_success())
                    .unwrap_or(false)
            }
        }
    }
}

/// Try to install libgomp1 (GNU OpenMP) — needed by llama-server on some systems.
/// This is a Linux-only dependency; on other platforms it returns false immediately.
pub async fn try_install_libgomp() -> bool {
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
    #[cfg(target_os = "linux")]
    {
        try_install_libgomp_linux().await
    }
}

#[cfg(target_os = "linux")]
async fn try_install_libgomp_linux() -> bool {
    // Detect package manager and install
    let managers = [
        ("apt-get", vec!["apt-get", "install", "-y", "libgomp1"]),
        ("dnf", vec!["dnf", "install", "-y", "libgomp"]),
        ("yum", vec!["yum", "install", "-y", "libgomp"]),
        ("pacman", vec!["pacman", "-S", "--noconfirm", "gcc-libs"]),
        ("apk", vec!["apk", "add", "libgomp"]),
    ];

    for (name, args) in &managers {
        // Check if the package manager exists
        let check = tokio::process::Command::new("which")
            .arg(name)
            .output()
            .await;

        if let Ok(check_output) = check {
            if !check_output.status.success() {
                continue;
            }

            info!("Installing libgomp via {}...", name);
            // For apt-get, run update first
            if *name == "apt-get" {
                let _ = tokio::process::Command::new("apt-get")
                    .arg("update")
                    .arg("-qq")
                    .output()
                    .await;
            }

            let result = tokio::process::Command::new(args[0])
                .args(&args[1..])
                .output()
                .await;

            return match result {
                Ok(output) => {
                    if output.status.success() {
                        info!("libgomp installed successfully via {}", name);
                        true
                    } else {
                        tracing::warn!(
                            "Failed to install libgomp via {}: {}",
                            name,
                            String::from_utf8_lossy(&output.stderr)
                        );
                        false
                    }
                }
                Err(e) => {
                    tracing::warn!("Failed to run {}: {}", name, e);
                    false
                }
            };
        }
    }

    tracing::warn!("No supported package manager found to install libgomp");
    false
}

#[async_trait]
impl Backend for LlamaCppBackend {
    fn name(&self) -> &str {
        "llama.cpp"
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    async fn load_model(&mut self, mut config: ModelLoadConfig) -> Result<()> {
        self.stop_server().await?;
        self.loaded = false;
        self.model_path = config.model_path.clone();
        self.model_name = std::path::Path::new(&config.model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        self.gpu_layers = config.gpu_layers;
        self.refreshed_server_bin = false;
        self.tried_install_libgomp = false;
        self.tried_install_vulkan = false;
        self.embedding_mode = false;
        self.decision_mode = false;

        // Fail fast on truncated/corrupt GGUFs — otherwise llama-server
        // crash-loops with cryptic check_tensor_dims errors.
        if config.model_path.ends_with(".gguf") {
            let p = config.model_path.clone();
            tokio::task::spawn_blocking(move || {
                athenas_core::validate_gguf(std::path::Path::new(&p))
            })
            .await
            .map_err(|e| AthenasError::Backend(format!("validation task failed: {e}")))?
            .map_err(AthenasError::Backend)?;

            // Repair converters that declared MTP/nextn layers in
            // block_count without writing their tensors (qwen35,
            // llama.cpp #26916) — otherwise llama-server demands
            // blk.{n_layer}.* that doesn't exist.
            let p = config.model_path.clone();
            match tokio::task::spawn_blocking(move || {
                athenas_core::fix_gguf_phantom_mtp(std::path::Path::new(&p))
            })
            .await
            {
                Ok(Ok(true)) => {
                    info!("patched GGUF metadata: removed phantom MTP/nextn layer declaration")
                }
                Ok(Err(e)) => warn!("GGUF phantom-MTP patch skipped: {}", e),
                Err(e) => warn!("GGUF phantom-MTP patch failed: {}", e),
                _ => {}
            }

            let p = config.model_path.clone();
            if let Ok(Some(metadata)) = tokio::task::spawn_blocking(move || {
                athenas_core::read_gguf_metadata(std::path::Path::new(&p))
            })
            .await
            {
                if let Some(ref arch) = metadata.architecture {
                    if athenas_core::is_draft_only_architecture(arch) {
                        return Err(AthenasError::Backend(format!(
                            "This file uses the '{}' speculative-decoding draft architecture and \
                             cannot be loaded standalone. Load the main target model instead, and \
                             choose 'auto' or this draft file under Server → Advanced → Draft Model.",
                            arch
                        )));
                    }
                }
                self.embedding_mode = configure_embedding_model(&metadata, &mut config);
                self.decision_mode = is_decision_model(
                    &config.model_path,
                    metadata.architecture.as_deref(),
                    metadata.name.as_deref(),
                );

                if self.embedding_mode {
                    info!(
                        "Embedding model detected (architecture={}); enabling llama-server embedding mode",
                        metadata.architecture.as_deref().unwrap_or("unknown")
                    );
                }
                if self.decision_mode {
                    info!(
                        "Decision model detected (architecture={}); chat and completion are disabled, use /v1/systemone",
                        metadata.architecture.as_deref().unwrap_or("clef")
                    );
                }
            } else if is_decision_model(&config.model_path, None, None) {
                self.decision_mode = true;
                info!(
                    "Decision model detected from file name; chat and completion are disabled, use /v1/systemone"
                );
            }
        }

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
        self.active_draft_model = None;
        Ok(())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse> {
        reject_generative_request(self.decision_mode)?;
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        // Quick health check — if the llama-server is not responding,
        // fail fast instead of hanging for 120s.
        if !self.check_server_alive().await {
            error!("llama-server is not responding — inference impossible");
            return Err(AthenasError::Backend(
                "llama-server is not responding. Please restart the server.".to_string(),
            ));
        }

        // llama-server's /v1/chat/completions strips matched stop strings without
        // reporting which one triggered. When stop strings are requested, stream
        // through our incremental StopSequenceMatcher so we cancel upstream
        // immediately on hit and return the exact `stop_reason`.
        let has_stop_strings = request
            .stop
            .as_ref()
            .is_some_and(|s| s.iter().any(|item| !item.is_empty()));
        if has_stop_strings {
            let (tx, mut rx) = mpsc::channel::<StreamChunk>(64);
            let mut stream_req = request.clone();
            stream_req.stream = true;
            let stream_fut = self.chat_stream(stream_req, tx);
            let collect_fut = async {
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut stats = InferenceStats::default();
                let mut finish_reason: Option<String> = None;
                let mut stop_reason: Option<String> = None;
                let mut tool_calls_map: std::collections::BTreeMap<
                    usize,
                    (String, String, String, String),
                > = std::collections::BTreeMap::new();

                while let Some(chunk) = rx.recv().await {
                    if let Some(err) = chunk.error {
                        return Err(AthenasError::Backend(err));
                    }
                    if chunk.done {
                        if let Some(s) = chunk.stats {
                            stats = s;
                        }
                        if chunk.finish_reason.is_some() {
                            finish_reason = chunk.finish_reason;
                        }
                        if chunk.stop_reason.is_some() {
                            stop_reason = chunk.stop_reason;
                        }
                        break;
                    }
                    if chunk.is_reasoning {
                        reasoning.push_str(&chunk.text);
                    } else if !chunk.text.is_empty() {
                        content.push_str(&chunk.text);
                    }
                    if let Some(ref tc_val) = chunk.tool_calls_delta {
                        if let Some(arr) = tc_val.as_array() {
                            for item in arr {
                                let idx =
                                    item.get("index").and_then(|v| v.as_u64()).unwrap_or(0)
                                        as usize;
                                let entry = tool_calls_map.entry(idx).or_insert_with(|| {
                                    (
                                        format!("call_{}", idx),
                                        "function".to_string(),
                                        String::new(),
                                        String::new(),
                                    )
                                });
                                if let Some(id) = item
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                {
                                    entry.0 = id.to_string();
                                }
                                if let Some(ct) = item
                                    .get("type")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                {
                                    entry.1 = ct.to_string();
                                }
                                if let Some(name) = item
                                    .pointer("/function/name")
                                    .and_then(|v| v.as_str())
                                    .filter(|s| !s.is_empty())
                                {
                                    entry.2.push_str(name);
                                }
                                if let Some(args) =
                                    item.pointer("/function/arguments").and_then(|v| v.as_str())
                                {
                                    entry.3.push_str(args);
                                }
                            }
                        }
                    }
                }

                let tool_calls = if tool_calls_map.is_empty() {
                    None
                } else {
                    Some(
                        tool_calls_map
                            .into_values()
                            .map(|(id, call_type, name, arguments)| crate::types::ToolCall {
                                id,
                                call_type,
                                function: crate::types::ToolCallFunction { name, arguments },
                            })
                            .collect(),
                    )
                };

                Ok(ChatResponse {
                    model: self.model_name.clone(),
                    message: ChatMessage::assistant(content),
                    stats,
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    tool_calls,
                    finish_reason,
                    stop_reason,
                })
            };

            let (stream_res, collected) = tokio::join!(stream_fut, collect_fut);
            stream_res?;
            return collected;
        }

        let messages: Vec<serde_json::Value> = request
            .messages
            .iter()
            .map(serialize_chat_message)
            .collect();

        let mut body = serde_json::json!({
            "model": self.model_name,
            "messages": messages,
            "stream": false,
            "stop": request.stop.as_deref().unwrap_or(&[]),
        });
        apply_sampler_params(&mut body, &request, &self.sampler_defaults);
        apply_reasoning_overrides(
            &mut body,
            self.reasoning_enabled,
            request.reasoning_effort.as_deref(),
        );

        if let Some(ref tools) = request.tools {
            body["tools"] = tools.clone();
        }
        if let Some(ref tc) = request.tool_choice {
            body["tool_choice"] = tc.clone();
        }
        if let Some(ref rf) = request.response_format {
            body["response_format"] = rf.clone();
        }
        if let Some(ref grammar) = request.grammar {
            body["grammar"] = serde_json::Value::String(grammar.clone());
        }
        if let Some(seed) = request.seed {
            body["seed"] = serde_json::json!(seed);
        }

        let url = format!("{}/v1/chat/completions", self.server_url());
        tracing::info!("Sending chat request to llama-server at {}", url);
        // Use the reqwest client's built-in timeout (120s).
        // Do NOT add a shorter tokio::time::timeout here — prompt processing
        // can legitimately take 60-90s for large prompts on slow hardware
        // (e.g. 18 tokens/sec × 2000 tokens = 111s). A 30s timeout would
        // cancel requests that would have succeeded.
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                error!("llama-server chat request failed: {}", e);
                AthenasError::Backend(format!("Request failed: {}", e))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            error!("llama-server returned {} for chat: {}", status, text);
            if is_gpu_device_lost_error(&text) {
                self.unresponsive
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return Err(AthenasError::Backend(format!(
                    "GPU device lost (ErrorDeviceLost) — llama-server needs restart (try lowering UBatch Size): {}",
                    text
                )));
            }
            return Err(AthenasError::Backend(format!(
                "llama-server returned {}: {}",
                status, text
            )));
        }

        let result: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AthenasError::Backend(format!("Invalid response: {}", e)))?;

        let content = result
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        // Keep reasoning_content separated from message.content so OpenAI
        // clients (e.g. OpenCode) can render or hide thinking cleanly.
        let reasoning_content = result
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from);

        let usage = result.get("usage");
        let tokens_prompt = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let tokens_generated = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let tps = result
            .get("timings")
            .and_then(|t| t.get("tokens_per_second"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;

        let stats = InferenceStats {
            tokens_generated,
            tokens_prompt,
            time_total_ms: 0,
            tokens_per_second: tps,
        };

        // Parse tool_calls from response (function calling)
        let tool_calls = result
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("tool_calls"))
            .and_then(|tc| tc.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|tc| {
                        let id = tc
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0")
                            .to_string();
                        let call_type = tc
                            .get("type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("function")
                            .to_string();
                        let name = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let arguments = tc
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("{}")
                            .to_string();
                        crate::types::ToolCall {
                            id,
                            call_type,
                            function: crate::types::ToolCallFunction { name, arguments },
                        }
                    })
                    .collect::<Vec<_>>()
            });

        let finish_reason = result
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("finish_reason"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let stop_reason = result
            .pointer("/choices/0/stop_reason")
            .or_else(|| result.pointer("/choices/0/stopping_word"))
            .or_else(|| result.get("stopping_word"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && *s != "null")
            .map(String::from);

        Ok(ChatResponse {
            model: self.model_name.clone(),
            message: ChatMessage::assistant(content),
            stats,
            reasoning_content,
            tool_calls,
            finish_reason,
            stop_reason,
        })
    }

    async fn chat_stream(&self, request: ChatRequest, tx: mpsc::Sender<StreamChunk>) -> Result<()> {
        reject_generative_request(self.decision_mode)?;
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        // Quick health check — if the llama-server is not responding,
        // fail fast instead of hanging for 120s.
        if !self.check_server_alive().await {
            error!("llama-server is not responding — stream impossible");
            return Err(AthenasError::Backend(
                "llama-server is not responding. Please restart the server.".to_string(),
            ));
        }

        let messages: Vec<serde_json::Value> = request
            .messages
            .iter()
            .map(serialize_chat_message)
            .collect();

        let mut stop_matcher = request
            .stop
            .as_deref()
            .and_then(StopSequenceMatcher::new);
        let upstream_stop: &[String] = if stop_matcher.is_some() {
            &[]
        } else {
            request.stop.as_deref().unwrap_or(&[])
        };

        let mut body = serde_json::json!({
            "model": self.model_name,
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
            "timings_per_token": true,
            "stop": upstream_stop,
        });
        apply_sampler_params(&mut body, &request, &self.sampler_defaults);
        apply_reasoning_overrides(
            &mut body,
            self.reasoning_enabled,
            request.reasoning_effort.as_deref(),
        );

        if let Some(ref tools) = request.tools {
            body["tools"] = tools.clone();
        }
        if let Some(ref tc) = request.tool_choice {
            body["tool_choice"] = tc.clone();
        }
        if let Some(ref rf) = request.response_format {
            body["response_format"] = rf.clone();
        }
        if let Some(ref grammar) = request.grammar {
            body["grammar"] = serde_json::Value::String(grammar.clone());
        }
        if let Some(seed) = request.seed {
            body["seed"] = serde_json::json!(seed);
        }

        let url = format!("{}/v1/chat/completions", self.server_url());
        tracing::info!("Sending stream request to llama-server at {}", url);
        // Use the reqwest client's built-in timeout (120s).
        // Prompt processing can take 60-90s for large prompts — don't
        // add a shorter timeout that would cancel valid requests.
        let resp = self
            .client
            .post(&url)
            .header("Accept-Encoding", "identity")
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                error!("llama-server stream request failed: {}", e);
                AthenasError::Backend(format!("Request failed: {}", e))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            error!("llama-server returned {} for stream: {}", status, text);
            if is_gpu_device_lost_error(&text) {
                self.unresponsive
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                return Err(AthenasError::Backend(format!(
                    "GPU device lost (ErrorDeviceLost) — llama-server needs restart (try lowering UBatch Size): {}",
                    text
                )));
            }
            return Err(AthenasError::Backend(format!(
                "llama-server returned {}: {}",
                status, text
            )));
        }

        use futures::StreamExt;
        let mut stream = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let start_time = std::time::Instant::now();
        let mut token_count: u32 = 0;
        let mut observed_prompt_tokens: u32 = 0;
        let mut observed_completion_tokens: u32 = 0;
        let mut observed_tps: f32 = 0.0;
        let mut last_finish_reason: Option<String> = None;
        let mut last_stop_reason: Option<String> = None;

        while let Some(chunk_result) = stream.next().await {
            match chunk_result {
                Ok(chunk) => {
                    buffer.extend_from_slice(&chunk);
                }
                Err(e) => {
                    tracing::warn!("Stream chunk error (graceful handling): {}", e);
                    // If we received ANY tokens (content or reasoning), finalize
                    // gracefully instead of returning an error. Small models
                    // may only produce reasoning before the connection drops.
                    if token_count > 0 {
                        if let Some(ref mut matcher) = stop_matcher {
                            let tail = matcher.flush();
                            if !tail.is_empty() {
                                let _ = tx
                                    .send(StreamChunk {
                                        text: tail,
                                        done: false,
                                        is_reasoning: false,
                                        ..Default::default()
                                    })
                                    .await;
                            }
                        }
                        let elapsed = start_time.elapsed().as_secs_f32();
                        let tokens_generated = if observed_completion_tokens > 0 {
                            observed_completion_tokens
                        } else {
                            token_count
                        };
                        let tps = if observed_tps > 0.0 {
                            observed_tps
                        } else if elapsed > 0.0 {
                            tokens_generated as f32 / elapsed
                        } else {
                            0.0
                        };
                        let _ = tx
                            .send(StreamChunk {
                                text: String::new(),
                                done: true,
                                is_reasoning: false,
                                stats: Some(InferenceStats {
                                    tokens_generated,
                                    tokens_prompt: observed_prompt_tokens,
                                    time_total_ms: (elapsed * 1000.0) as u64,
                                    tokens_per_second: tps,
                                }),
                                finish_reason: last_finish_reason,
                                stop_reason: last_stop_reason,
                                ..Default::default()
                            })
                            .await;
                        return Ok(());
                    }
                    return Err(AthenasError::Backend(format!("Stream error: {}", e)));
                }
            }

            while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buffer.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes).trim().to_string();

                if line.is_empty() || !line.starts_with("data: ") {
                    continue;
                }

                let data = &line[6..];
                if data == "[DONE]" {
                    if let Some(ref mut matcher) = stop_matcher {
                        let tail = matcher.flush();
                        if !tail.is_empty() {
                            let _ = tx
                                .send(StreamChunk {
                                    text: tail,
                                    done: false,
                                    is_reasoning: false,
                                    ..Default::default()
                                })
                                .await;
                        }
                    }
                    let elapsed = start_time.elapsed().as_secs_f32();
                    let tokens_generated = if observed_completion_tokens > 0 {
                        observed_completion_tokens
                    } else {
                        token_count
                    };
                    let tps = if observed_tps > 0.0 {
                        observed_tps
                    } else if elapsed > 0.0 {
                        tokens_generated as f32 / elapsed
                    } else {
                        0.0
                    };
                    let _ = tx
                        .send(StreamChunk {
                            text: String::new(),
                            done: true,
                            is_reasoning: false,
                            stats: Some(InferenceStats {
                                tokens_generated,
                                tokens_prompt: observed_prompt_tokens,
                                time_total_ms: (elapsed * 1000.0) as u64,
                                tokens_per_second: tps,
                            }),
                            finish_reason: last_finish_reason,
                            stop_reason: last_stop_reason,
                            ..Default::default()
                        })
                        .await;
                    return Ok(());
                }

                if let Ok(json) = serde_json::from_str::<serde_json::Value>(data) {
                    // Check for mid-stream server error (e.g. ErrorDeviceLost)
                    if let Some(err_obj) = json.get("error") {
                        let err_msg = err_obj
                            .get("message")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                            .unwrap_or_else(|| err_obj.to_string());
                        if is_gpu_device_lost_error(&err_msg) {
                            self.unresponsive
                                .store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        return Err(AthenasError::Backend(err_msg));
                    }

                    // Capture prompt/completion token counts and timings from every
                    // chunk (including llama-server's trailing `choices: []` usage chunk).
                    update_stream_usage_from_chunk(
                        &json,
                        &mut observed_prompt_tokens,
                        &mut observed_completion_tokens,
                        &mut observed_tps,
                    );

                    let choices = json.get("choices").and_then(|c| c.get(0));
                    let delta = choices.and_then(|c| c.get("delta"));

                    // Read both content and reasoning_content.
                    // Qwen3.5 and similar models put thinking tokens in
                    // reasoning_content — if we only read content, the model
                    // appears to hang while it generates internal reasoning.
                    let content = delta
                        .and_then(|d| d.get("content"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let reasoning = delta
                        .and_then(|d| d.get("reasoning_content").or_else(|| d.get("reasoning")))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");

                    // Send reasoning tokens (if any) with a visual prefix
                    // so the user sees the model is working.
                    if !reasoning.is_empty() {
                        token_count += 1;
                        let elapsed = start_time.elapsed().as_secs_f32();
                        let tps = if elapsed > 0.0 {
                            token_count as f32 / elapsed
                        } else {
                            0.0
                        };
                        if tx
                            .send(StreamChunk {
                                text: reasoning.to_string(),
                                done: false,
                                is_reasoning: true,
                                stats: Some(InferenceStats {
                                    tokens_generated: token_count,
                                    tokens_prompt: observed_prompt_tokens,
                                    time_total_ms: (elapsed * 1000.0) as u64,
                                    tokens_per_second: tps,
                                }),
                                ..Default::default()
                            })
                            .await
                            .is_err()
                        {
                            return Ok(());
                        }
                    }

                    // Send actual content tokens (filtered through StopSequenceMatcher if active)
                    if !content.is_empty() {
                        token_count += 1;
                        let elapsed = start_time.elapsed().as_secs_f32();
                        let tps = if elapsed > 0.0 {
                            token_count as f32 / elapsed
                        } else {
                            0.0
                        };
                        let (emit_text, matched_stop) = match stop_matcher.as_mut() {
                            Some(matcher) => matcher.push(content),
                            None => (content.to_string(), None),
                        };
                        if !emit_text.is_empty()
                            && tx
                                .send(StreamChunk {
                                    text: emit_text,
                                    done: false,
                                    is_reasoning: false,
                                    stats: Some(InferenceStats {
                                        tokens_generated: token_count,
                                        tokens_prompt: observed_prompt_tokens,
                                        time_total_ms: (elapsed * 1000.0) as u64,
                                        tokens_per_second: tps,
                                    }),
                                    ..Default::default()
                                })
                                .await
                                .is_err()
                        {
                            return Ok(());
                        }
                        if let Some(matched) = matched_stop {
                            let tokens_generated = if observed_completion_tokens > 0 {
                                observed_completion_tokens
                            } else {
                                token_count
                            };
                            let final_tps = if observed_tps > 0.0 {
                                observed_tps
                            } else {
                                tps
                            };
                            let _ = tx
                                .send(StreamChunk {
                                    text: String::new(),
                                    done: true,
                                    is_reasoning: false,
                                    stats: Some(InferenceStats {
                                        tokens_generated,
                                        tokens_prompt: observed_prompt_tokens,
                                        time_total_ms: (elapsed * 1000.0) as u64,
                                        tokens_per_second: final_tps,
                                    }),
                                    tool_calls_delta: None,
                                    finish_reason: Some("stop".to_string()),
                                    stop_reason: Some(matched),
                                    error: None,
                                })
                                .await;
                            // Dropping `stream` cancels further upstream generation immediately.
                            return Ok(());
                        }
                    }

                    // Forward incremental tool_calls deltas (function calling in streaming mode)
                    if let Some(tool_calls) = delta
                        .and_then(|d| d.get("tool_calls"))
                        .filter(|tc| tc.as_array().map(|a| !a.is_empty()).unwrap_or(false))
                    {
                        token_count += 1;
                        let elapsed = start_time.elapsed().as_secs_f32();
                        let tps = if elapsed > 0.0 {
                            token_count as f32 / elapsed
                        } else {
                            0.0
                        };
                        if tx
                            .send(StreamChunk {
                                text: String::new(),
                                done: false,
                                is_reasoning: false,
                                stats: Some(InferenceStats {
                                    tokens_generated: token_count,
                                    tokens_prompt: observed_prompt_tokens,
                                    time_total_ms: (elapsed * 1000.0) as u64,
                                    tokens_per_second: tps,
                                }),
                                tool_calls_delta: Some(tool_calls.clone()),
                                finish_reason: None,
                                stop_reason: None,
                                error: None,
                            })
                            .await
                            .is_err()
                        {
                            return Ok(());
                        }
                    }

                    // Record finish_reason / stop_reason, but keep reading so we don't
                    // miss llama-server's trailing `choices: [], usage: {...}` chunk
                    // right before `data: [DONE]`.
                    if let Some(reason) = choices
                        .and_then(|c| c.get("finish_reason"))
                        .and_then(|v| v.as_str())
                        .filter(|r| !r.is_empty() && *r != "null")
                    {
                        last_finish_reason = Some(reason.to_string());
                    }
                    if let Some(sr) = choices
                        .and_then(|c| c.get("stop_reason").or_else(|| c.get("stopping_word")))
                        .or_else(|| json.get("stopping_word"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty() && *s != "null")
                    {
                        last_stop_reason = Some(sr.to_string());
                    }
                }
            }
        }

        if let Some(ref mut matcher) = stop_matcher {
            let tail = matcher.flush();
            if !tail.is_empty() {
                let _ = tx
                    .send(StreamChunk {
                        text: tail,
                        done: false,
                        is_reasoning: false,
                        ..Default::default()
                    })
                    .await;
            }
        }
        let elapsed = start_time.elapsed().as_secs_f32();
        let tokens_generated = if observed_completion_tokens > 0 {
            observed_completion_tokens
        } else {
            token_count
        };
        let tps = if observed_tps > 0.0 {
            observed_tps
        } else if elapsed > 0.0 {
            tokens_generated as f32 / elapsed
        } else {
            0.0
        };
        let _ = tx
            .send(StreamChunk {
                text: String::new(),
                done: true,
                is_reasoning: false,
                stats: Some(InferenceStats {
                    tokens_generated,
                    tokens_prompt: observed_prompt_tokens,
                    time_total_ms: (elapsed * 1000.0) as u64,
                    tokens_per_second: tps,
                }),
                finish_reason: last_finish_reason,
                stop_reason: last_stop_reason,
                ..Default::default()
            })
            .await;
        Ok(())
    }

    async fn complete(&self, request: CompletionRequest) -> Result<CompletionResponse> {
        reject_generative_request(self.decision_mode)?;
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        if !self.check_server_alive().await {
            error!("llama-server is not responding — completion impossible");
            return Err(AthenasError::Backend(
                "llama-server is not responding. Please restart the server.".to_string(),
            ));
        }

        let mut body = serde_json::json!({
            "prompt": request.prompt,
            "temperature": request.temperature.unwrap_or(0.7),
            "top_p": request.top_p.unwrap_or(0.9),
            "n_predict": request.max_tokens.unwrap_or(2048),
            "stream": false,
            "stop": request.stop.as_deref().unwrap_or(&[]),
        });

        if let Some(top_k) = request.top_k.or(self.sampler_defaults.top_k) {
            body["top_k"] = serde_json::json!(top_k);
        }
        if let Some(ref grammar) = request.grammar {
            body["grammar"] = serde_json::Value::String(grammar.clone());
        }
        if let Some(ref rf) = request.response_format {
            body["response_format"] = rf.clone();
        }
        if let Some(seed) = request.seed {
            body["seed"] = serde_json::json!(seed);
        }

        let url = format!("{}/completion", self.server_url());
        tracing::info!("Sending completion request to llama-server at {}", url);
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| {
                error!("llama-server completion request failed: {}", e);
                AthenasError::Backend(format!("Request failed: {}", e))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            error!("llama-server returned {} for completion: {}", status, text);
            return Err(AthenasError::Backend(format!(
                "llama-server returned {}: {}",
                status, text
            )));
        }

        let result: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| AthenasError::Backend(format!("Invalid response: {}", e)))?;

        let content = result
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let tokens_predicted = result
            .get("tokens_predicted")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let tokens_evaluated = result
            .get("tokens_evaluated")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let timings = result.get("timings");
        let tps = timings
            .and_then(|t| t.get("tokens_per_second"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let time_ms = timings
            .and_then(|t| t.get("predicted_ms"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        let stop_reason = result
            .get("stopping_word")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from);

        Ok(CompletionResponse {
            model: self.model_name.clone(),
            text: content,
            stats: InferenceStats {
                tokens_generated: tokens_predicted,
                tokens_prompt: tokens_evaluated,
                time_total_ms: time_ms,
                tokens_per_second: tps,
            },
            stop_reason,
        })
    }

    async fn complete_stream(
        &self,
        request: CompletionRequest,
        tx: mpsc::Sender<StreamChunk>,
    ) -> Result<()> {
        let chat_req = ChatRequest {
            model: request.model.clone(),
            messages: vec![ChatMessage::user(&request.prompt)],
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            max_tokens: request.max_tokens,
            stream: true,
            stop: request.stop.clone(),
            seed: request.seed,
            grammar: request.grammar.clone(),
            response_format: request.response_format.clone(),
            ..Default::default()
        };
        self.chat_stream(chat_req, tx).await
    }

    async fn systemone(&self, body: &serde_json::Value) -> Result<serde_json::Value> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }
        if !self.check_server_alive().await {
            return Err(AthenasError::Backend(
                "llama-server is not responding. Please restart the server.".to_string(),
            ));
        }

        let url = format!("{}/v1/systemone", self.server_url());
        let resp = self
            .client
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| AthenasError::Backend(format!("Decision request failed: {e}")))?;

        let status = resp.status();
        let value: serde_json::Value = resp.json().await.map_err(|e| {
            AthenasError::Backend(format!("Decision response was not JSON ({status}): {e}"))
        })?;
        if !status.is_success() {
            let detail = value
                .pointer("/error/message")
                .or_else(|| value.get("error"))
                .map(|v| v.to_string())
                .unwrap_or_else(|| value.to_string());
            return Err(AthenasError::Backend(format!(
                "llama-server rejected the decision request ({status}): {detail}"
            )));
        }
        Ok(value)
    }

    async fn embeddings(&self, request: EmbeddingRequest) -> Result<EmbeddingResponse> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        let inputs = request.input.as_vec();
        let body = serde_json::json!({
            "model": self.model_name,
            "input": inputs,
        });

        let url = format!("{}/v1/embeddings", self.server_url());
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
                "llama-server embeddings returned {}: {}",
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

    /// Tokenize text via llama-server's /tokenize endpoint,
    /// or detokenize via /detokenize.
    async fn tokenize(&self, request: TokenizeRequest) -> Result<TokenizeResponse> {
        if !self.loaded {
            return Err(AthenasError::Backend("No model loaded".to_string()));
        }

        if request.detokenize {
            // Parse comma-separated token IDs
            let tokens: Vec<u32> = request
                .text
                .split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect();

            let body = serde_json::json!({ "tokens": tokens });
            let url = format!("http://127.0.0.1:{}/detokenize", self.server_port);
            let resp = self
                .client
                .post(&url)
                .json(&body)
                .timeout(tokio::time::Duration::from_secs(10))
                .send()
                .await
                .map_err(|e| AthenasError::Backend(format!("Detokenize request failed: {}", e)))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                return Err(AthenasError::Backend(format!(
                    "llama-server detokenize returned {}: {}",
                    status, text
                )));
            }

            let result: serde_json::Value = resp.json().await.map_err(|e| {
                AthenasError::Backend(format!("Invalid detokenize response: {}", e))
            })?;

            // llama-server returns {"text": "decoded text"}
            let decoded = result
                .get("text")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_string();

            let count = tokens.len();
            Ok(TokenizeResponse {
                tokens,
                count,
                text: Some(decoded),
            })
        } else {
            let body = serde_json::json!({ "content": request.text });
            let url = format!("http://127.0.0.1:{}/tokenize", self.server_port);
            let resp = self
                .client
                .post(&url)
                .json(&body)
                .timeout(tokio::time::Duration::from_secs(10))
                .send()
                .await
                .map_err(|e| AthenasError::Backend(format!("Tokenize request failed: {}", e)))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                return Err(AthenasError::Backend(format!(
                    "llama-server tokenize returned {}: {}",
                    status, text
                )));
            }

            let result: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| AthenasError::Backend(format!("Invalid tokenize response: {}", e)))?;

            // llama-server returns {"tokens": [123, 456, ...]}
            let tokens: Vec<u32> = result
                .get("tokens")
                .and_then(|t| t.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|n| n as u32))
                        .collect()
                })
                .unwrap_or_default();

            let count = tokens.len();
            Ok(TokenizeResponse {
                tokens,
                count,
                text: None,
            })
        }
    }

    fn model_info(&self) -> Option<ModelInfo> {
        if self.loaded {
            Some(ModelInfo {
                name: self.model_name.clone(),
                context_size: self.context_size,
                gpu_layers: self.gpu_layers,
                backend_name: "llama.cpp".to_string(),
                draft_model: self.active_draft_model.clone(),
            })
        } else {
            None
        }
    }

    /// Quick health check — pings the llama-server's /health endpoint
    /// with a short timeout. Returns false if the server is unresponsive.
    async fn health_check(&self) -> Result<bool> {
        if !self.loaded || self.server_port == 0 {
            return Ok(false);
        }
        // Fail fast when the watchdog has marked the server unresponsive
        if self.unresponsive.load(std::sync::atomic::Ordering::SeqCst) {
            return Ok(false);
        }
        let url = format!("http://127.0.0.1:{}/health", self.server_port);
        let result = self
            .client
            .get(&url)
            .timeout(tokio::time::Duration::from_secs(3))
            .send()
            .await;
        match result {
            Ok(resp) => Ok(resp.status().is_success()),
            Err(_) => Ok(false),
        }
    }

    fn needs_recovery(&self) -> bool {
        self.unresponsive.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn boxed_clone(&self) -> Box<dyn Backend> {
        Box::new(LlamaCppBackend {
            hardware: self.hardware.clone(),
            loaded: self.loaded,
            model_path: self.model_path.clone(),
            model_name: self.model_name.clone(),
            context_size: self.context_size,
            gpu_layers: self.gpu_layers,
            embedding_mode: self.embedding_mode,
            decision_mode: self.decision_mode,
            server_handle: None, // Child is not Clone; not needed for streaming
            server_port: self.server_port,
            client: self.client.clone(),
            skip_reasoning_flag: self.skip_reasoning_flag,
            refreshed_server_bin: self.refreshed_server_bin,
            tried_install_libgomp: self.tried_install_libgomp,
            tried_install_vulkan: self.tried_install_vulkan,
            reasoning_enabled: self.reasoning_enabled,
            sampler_defaults: self.sampler_defaults.clone(),
            active_draft_model: self.active_draft_model.clone(),
            owns_watchdog: false,
            watchdog_handle: None, // Watchdog is not cloned
            watchdog_stop: self.watchdog_stop.clone(),
            unresponsive: self.unresponsive.clone(),
        })
    }
}

impl Drop for LlamaCppBackend {
    fn drop(&mut self) {
        // Only the primary instance owns the watchdog; dropping a boxed_clone()
        // must not kill the shared watchdog.
        if self.owns_watchdog {
            self.watchdog_stop
                .store(true, std::sync::atomic::Ordering::SeqCst);
            if let Some(handle) = self.watchdog_handle.take() {
                handle.abort();
            }
        }
        if let Some(mut child) = self.server_handle.take() {
            let _ = child.start_kill();
        }
    }
}

/// Auto-detect a multimodal projector (mmproj) file in the same directory as the model.
/// Searches for files containing "mmproj", "vision", or "projector" in the name
/// with common extensions (.gguf, .bin, .safetensors).
fn auto_detect_mmproj(model_path: &str) -> Option<String> {
    let path = std::path::Path::new(model_path);
    let dir = path.parent()?;

    let entries = std::fs::read_dir(dir).ok()?;

    let model_file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let model_canonical = std::fs::canonicalize(path).ok();

    // Patterns that indicate a multimodal projector file
    let mmproj_patterns = ["mmproj", "vision", "projector"];

    let mut candidates: Vec<(String, u64, usize)> = Vec::new();
    for entry in entries.flatten() {
        let entry_path = entry.path();
        if entry_path.is_file() {
            if let Some(name) = entry_path.file_name().and_then(|n| n.to_str()) {
                let lower = name.to_lowercase();

                // Skip the model file itself
                if lower == model_file_name {
                    continue;
                }
                if let Some(ref model_canon) = model_canonical {
                    if std::fs::canonicalize(&entry_path).ok().as_ref() == Some(model_canon) {
                        continue;
                    }
                }

                // Check for mmproj patterns
                for (idx, pattern) in mmproj_patterns.iter().enumerate() {
                    if lower.contains(pattern) {
                        // Must be a supported file extension
                        let is_valid_ext = lower.ends_with(".gguf")
                            || lower.ends_with(".bin")
                            || lower.ends_with(".safetensors");
                        if !is_valid_ext {
                            continue;
                        }
                        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                        // Prefer "mmproj" matches (idx=0) over "vision" (idx=1) over "projector" (idx=2)
                        candidates.push((entry_path.to_string_lossy().to_string(), size, idx));
                        break;
                    }
                }
            }
        }
    }

    if candidates.is_empty() {
        tracing::debug!("No mmproj file found in {}", dir.display());
        return None;
    }

    // Sort by pattern priority (mmproj first), then by size (largest first)
    candidates.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| b.1.cmp(&a.1)));

    let result = candidates.first().map(|(p, _, _)| p.clone());
    if let Some(ref p) = result {
        info!("Auto-detected mmproj: {}", p);
    }
    result
}

/// Auto-detect a dedicated speculative-decoding draft GGUF (DSpark / DFlash /
/// EAGLE-3) sitting in the same directory as the target model.
/// Resolve the effective draft model path for a `llama-server` launch:
/// - `None` / `""` / `"none"` / `"off"` → `None` (explicitly disabled)
/// - `"auto"` → sibling `dspark`/`dflash`/`eagle3` auto-detection
/// - any other non-empty string → sanitized explicit path
fn resolve_effective_draft_model(
    configured: Option<&str>,
    model_path: &str,
    disabled_for_mode: bool,
) -> Option<String> {
    if disabled_for_mode {
        return None;
    }
    let cleaned = configured?.replace(['\r', '\n'], "").trim().to_string();
    if cleaned.is_empty()
        || cleaned.eq_ignore_ascii_case("none")
        || cleaned.eq_ignore_ascii_case("off")
    {
        None
    } else if cleaned.eq_ignore_ascii_case("auto") {
        auto_detect_draft_model(model_path)
    } else {
        Some(cleaned)
    }
}

fn auto_detect_draft_model(model_path: &str) -> Option<String> {
    let path = std::path::Path::new(model_path);
    let dir = path.parent()?;
    let entries = std::fs::read_dir(dir).ok()?;

    let model_file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let model_canonical = std::fs::canonicalize(path).ok();

    let mut candidates: Vec<(String, usize, u64)> = Vec::new();
    for entry in entries.flatten() {
        let entry_path = entry.path();
        if !entry_path.is_file() {
            continue;
        }
        let Some(name) = entry_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_lowercase();
        if !lower.ends_with(".gguf") || lower == model_file_name || lower.contains("mmproj") {
            continue;
        }
        if let Some(ref model_canon) = model_canonical {
            if std::fs::canonicalize(&entry_path).ok().as_ref() == Some(model_canon) {
                continue;
            }
        }
        if !athenas_core::is_draft_only_filename(&lower) {
            continue;
        }
        let priority = if lower.contains("dspark") {
            0
        } else if lower.contains("dflash") {
            1
        } else {
            2
        };
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        candidates.push((entry_path.to_string_lossy().to_string(), priority, size));
    }

    if candidates.is_empty() {
        return None;
    }

    // Prefer dspark > dflash > eagle3, then smaller size.
    candidates.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
    let result = candidates.first().map(|(p, _, _)| p.clone());
    if let Some(ref p) = result {
        info!("Auto-detected speculative draft model: {}", p);
    }
    result
}

fn serialize_chat_message(m: &ChatMessage) -> serde_json::Value {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let content = match &m.content {
        MessageContent::Text(s) => serde_json::Value::String(s.clone()),
        MessageContent::Parts(parts) => {
            serde_json::to_value(parts).unwrap_or(serde_json::Value::Null)
        }
    };
    let mut obj = serde_json::json!({"role": role, "content": content});
    if let Some(ref name) = m.name {
        obj["name"] = serde_json::Value::String(name.clone());
    }
    if let Some(ref tool_calls) = m.tool_calls {
        obj["tool_calls"] = tool_calls.clone();
    }
    if let Some(ref tool_call_id) = m.tool_call_id {
        obj["tool_call_id"] = serde_json::Value::String(tool_call_id.clone());
    }
    obj
}

fn apply_reasoning_overrides(
    body: &mut serde_json::Value,
    default_reasoning_enabled: bool,
    reasoning_effort: Option<&str>,
) {
    let effort = reasoning_effort.map(str::trim).filter(|s| !s.is_empty());
    let enable_thinking = match effort {
        Some(e) if e.eq_ignore_ascii_case("none") || e.eq_ignore_ascii_case("off") || e == "0" => {
            false
        }
        Some(_) => true,
        None => default_reasoning_enabled,
    };
    body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": enable_thinking});
    if let Some(e) = effort {
        // "on" is an internal per-model profile sentinel to re-enable thinking
        // without sending a non-standard `reasoning_effort` value to llama-server.
        if !e.eq_ignore_ascii_case("on") {
            body["reasoning_effort"] = serde_json::Value::String(e.to_string());
        }
    }
}

fn find_free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| {
            let addr = listener.local_addr()?;
            Ok(addr.port())
        })
        .unwrap_or(9090)
}

/// Incremental UTF-8-safe stop-sequence matcher with minimal suffix holdback.
///
/// `llama-server`'s `/v1/chat/completions` strips matched stop strings without
/// reporting which one triggered. Matching stop sequences here lets Athenas
/// cancel upstream generation immediately and report the exact `stop_reason`
/// (vLLM-compatible) in both streaming and non-streaming responses.
struct StopSequenceMatcher {
    stops: Vec<String>,
    max_holdback: usize,
    pending: String,
}

impl StopSequenceMatcher {
    fn new(stops: &[String]) -> Option<Self> {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        if stops.is_empty() {
            return None;
        }
        let max_holdback = stops
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Some(Self {
            stops,
            max_holdback,
            pending: String::new(),
        })
    }

    /// Push a new content delta. Returns `(safe_text_to_emit, matched_stop_sequence)`.
    fn push(&mut self, delta: &str) -> (String, Option<String>) {
        self.pending.push_str(delta);

        let mut best: Option<(usize, usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                let replace = match best {
                    None => true,
                    Some((bpos, blen, _)) => pos < bpos || (pos == bpos && s.len() > blen),
                };
                if replace {
                    best = Some((pos, s.len(), s.as_str()));
                }
            }
        }

        if let Some((pos, _, matched)) = best {
            let emit = self.pending[..pos].to_string();
            let matched = matched.to_string();
            self.pending.clear();
            return (emit, Some(matched));
        }

        if self.pending.len() <= self.max_holdback {
            return (String::new(), None);
        }

        let mut split_at = self.pending.len() - self.max_holdback;
        while split_at > 0 && !self.pending.is_char_boundary(split_at) {
            split_at -= 1;
        }
        if split_at == 0 {
            return (String::new(), None);
        }
        let tail = self.pending.split_off(split_at);
        let emit = std::mem::replace(&mut self.pending, tail);
        (emit, None)
    }

    /// Flush any held-back bytes at stream end when no stop sequence matched.
    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

/// Extract prompt/completion token counts and throughput from a `llama-server`
/// SSE JSON chunk (both per-token `timings` and the trailing `choices: []` `usage` chunk).
fn update_stream_usage_from_chunk(
    json: &serde_json::Value,
    prompt_tokens: &mut u32,
    completion_tokens: &mut u32,
    tps: &mut f32,
) {
    if let Some(t) = json.get("timings").filter(|v| v.is_object()) {
        let cache_n = t.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
        let prompt_n = t.get("prompt_n").and_then(|v| v.as_u64()).unwrap_or(0);
        if cache_n + prompt_n > 0 {
            *prompt_tokens = (cache_n + prompt_n) as u32;
        }
        if let Some(pn) = t
            .get("predicted_n")
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
        {
            *completion_tokens = pn as u32;
        }
        if let Some(rate) = t
            .get("predicted_per_second")
            .or_else(|| t.get("tokens_per_second"))
            .and_then(|v| v.as_f64())
            .filter(|&r| r > 0.0)
        {
            *tps = rate as f32;
        }
    }
    if let Some(u) = json.get("usage").filter(|v| v.is_object()) {
        if let Some(pt) = u
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
        {
            *prompt_tokens = pt as u32;
        }
        if let Some(ct) = u
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
        {
            *completion_tokens = ct as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_profile_caps_context_and_batch() {
        let metadata = athenas_core::GgufMetadata {
            architecture: Some("gemma-embedding".to_string()),
            context_length: Some(2048),
            ..Default::default()
        };
        let mut config = ModelLoadConfig {
            context_size: 64_000,
            batch_size: 4096,
            ..Default::default()
        };

        assert!(configure_embedding_model(&metadata, &mut config));
        assert_eq!(config.context_size, 2048);
        assert_eq!(config.batch_size, 2048);
    }

    #[test]
    fn embedding_profile_preserves_smaller_requested_context() {
        let metadata = athenas_core::GgufMetadata {
            architecture: Some("gemma-embedding".to_string()),
            context_length: Some(2048),
            ..Default::default()
        };
        let mut config = ModelLoadConfig {
            context_size: 1024,
            ..Default::default()
        };

        assert!(configure_embedding_model(&metadata, &mut config));
        assert_eq!(config.context_size, 1024);
    }

    #[test]
    fn embedding_profile_resolves_auto_context() {
        let metadata = athenas_core::GgufMetadata {
            architecture: Some("gemma-embedding".to_string()),
            context_length: Some(2048),
            ..Default::default()
        };
        let mut config = ModelLoadConfig {
            context_size: 0,
            batch_size: 512,
            ..Default::default()
        };

        assert!(configure_embedding_model(&metadata, &mut config));
        assert_eq!(config.context_size, 2048);
        assert_eq!(config.batch_size, 512);
    }

    #[test]
    fn embedding_gemma2_uses_embedding_profile() {
        let metadata = athenas_core::GgufMetadata {
            architecture: Some("gemma-embedding2".to_string()),
            context_length: Some(262_144),
            ..Default::default()
        };
        let mut config = ModelLoadConfig {
            context_size: 4096,
            batch_size: 2048,
            ..Default::default()
        };

        assert!(configure_embedding_model(&metadata, &mut config));
        assert_eq!(config.context_size, 4096);
        assert_eq!(config.batch_size, 2048);
    }

    #[test]
    fn text_model_profile_is_unchanged() {
        let metadata = athenas_core::GgufMetadata {
            architecture: Some("gemma".to_string()),
            context_length: Some(8192),
            ..Default::default()
        };
        let mut config = ModelLoadConfig {
            context_size: 64_000,
            ..Default::default()
        };

        assert!(!configure_embedding_model(&metadata, &mut config));
        assert_eq!(config.context_size, 64_000);
    }

    #[test]
    fn current_unknown_architecture_wins_over_older_log_lines() {
        let log =
            "unknown model architecture: 'whisper'\nunknown model architecture: 'gemma-embedding'";
        assert_eq!(
            unknown_architecture_from_log(log).as_deref(),
            Some("gemma-embedding")
        );
    }

    #[test]
    fn only_known_non_text_architectures_get_non_text_diagnosis() {
        assert!(is_known_non_text_architecture("whisper"));
        assert!(is_known_non_text_architecture("VITS"));
        assert!(!is_known_non_text_architecture("gemma-embedding"));
        assert!(!is_known_non_text_architecture("qwen35"));
    }

    #[test]
    fn unknown_architecture_refresh_is_managed_and_one_shot() {
        let managed = dirs::home_dir()
            .unwrap()
            .join(".athenas/bin/llama-server")
            .to_string_lossy()
            .into_owned();
        assert!(should_refresh_unknown_architecture(
            "gemma-embedding2",
            &managed,
            false
        ));
        assert!(!should_refresh_unknown_architecture(
            "gemma-embedding2",
            &managed,
            true
        ));
        assert!(!should_refresh_unknown_architecture(
            "gemma-embedding2",
            "/usr/bin/llama-server",
            false
        ));
        assert!(!should_refresh_unknown_architecture(
            "whisper", &managed, false
        ));
        assert!(!should_refresh_unknown_architecture(
            "clip", &managed, false
        ));
        assert!(reject_generative_request(true).is_err());
        assert!(reject_generative_request(false).is_ok());
        assert!(should_refresh_unknown_architecture("clef", &managed, false));
        assert!(!should_refresh_unknown_architecture("clef", &managed, true));
        assert!(!should_refresh_unknown_architecture(
            "clef",
            "/usr/bin/llama-server",
            false
        ));
    }

    #[test]
    fn embedding_mode_sets_logical_and_physical_batch_size() {
        let mut command = tokio::process::Command::new("llama-server");
        add_batch_args(&mut command, 2048, 256, true);
        let args: Vec<_> = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();

        assert_eq!(args, ["--batch-size", "2048", "--ubatch-size", "2048"]);
    }

    #[test]
    fn text_mode_decouples_physical_ubatch_size() {
        let mut command = tokio::process::Command::new("llama-server");
        add_batch_args(&mut command, 2048, 512, false);
        let args: Vec<_> = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();

        assert_eq!(args, ["--batch-size", "2048", "--ubatch-size", "512"]);
    }

    #[test]
    fn gpu_device_lost_and_sampler_defaults_work() {
        assert!(is_gpu_device_lost_error(
            "decode() failed: vk::Queue::submit: ErrorDeviceLost"
        ));
        assert!(!is_gpu_device_lost_error("context length exceeded"));

        let defaults = SamplerDefaults {
            temperature: 0.3,
            top_p: 0.85,
            min_p: Some(0.05),
            top_k: Some(40),
            repeat_penalty: Some(1.1),
            max_tokens: 4096,
        };
        let req = ChatRequest::default();
        let mut body = serde_json::json!({});
        apply_sampler_params(&mut body, &req, &defaults);
        assert_eq!(body["max_tokens"], 4096);
        assert!((body["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-5);
        assert!((body["min_p"].as_f64().unwrap() - 0.05).abs() < 1e-5);
        assert_eq!(body["top_k"], 40);
    }

    #[test]
    fn clef_in_the_file_name_is_a_decision_model() {
        assert!(is_decision_model(
            "/models/athenas-guard-9b-clef-Q4_K_M.gguf",
            Some("qwen2"),
            None
        ));
        assert!(is_decision_model(
            "/models/weights.gguf",
            Some("qwen2"),
            Some("Athenas Guard Clef")
        ));
        assert!(!is_decision_model(
            "/models/qwen2-7b.gguf",
            Some("qwen2"),
            Some("Qwen2")
        ));
    }

    #[test]
    fn auto_detect_mmproj_does_not_match_itself() {
        let dir = tempfile::tempdir().unwrap();
        let vision_model = dir.path().join("llava-vision-7b-Q4_K_M.gguf");
        std::fs::write(&vision_model, b"model").unwrap();

        assert_eq!(auto_detect_mmproj(vision_model.to_str().unwrap()), None);

        let mmproj = dir.path().join("mmproj-model-f16.gguf");
        std::fs::write(&mmproj, b"proj").unwrap();
        assert_eq!(
            auto_detect_mmproj(vision_model.to_str().unwrap()),
            Some(mmproj.to_string_lossy().to_string())
        );
    }

    #[test]
    fn auto_detect_draft_model_finds_sibling_dspark_and_skips_self() {
        let dir = tempfile::tempdir().unwrap();
        let main_model = dir.path().join("Inkling-2-Mini-Ora-2.4bpw.gguf");
        std::fs::write(&main_model, b"main").unwrap();
        let mmproj = dir.path().join("mmproj-Inkling-2-Mini-BF16.gguf");
        std::fs::write(&mmproj, b"proj").unwrap();

        assert_eq!(auto_detect_draft_model(main_model.to_str().unwrap()), None);

        let dflash = dir.path().join("dflash-Inkling-2-Mini-Q8_0.gguf");
        std::fs::write(&dflash, b"dflash").unwrap();
        assert_eq!(
            auto_detect_draft_model(main_model.to_str().unwrap()),
            Some(dflash.to_string_lossy().to_string())
        );

        // dspark takes priority over dflash
        let dspark = dir.path().join("dspark-Inkling-2-Mini-Q8_0.gguf");
        std::fs::write(&dspark, b"dspark").unwrap();
        assert_eq!(
            auto_detect_draft_model(main_model.to_str().unwrap()),
            Some(dspark.to_string_lossy().to_string())
        );
        // Never matches itself
        assert_ne!(
            auto_detect_draft_model(dspark.to_str().unwrap()),
            Some(dspark.to_string_lossy().to_string())
        );

        // None / "none" / "off" keep draft strictly disabled even when a sibling dspark exists
        assert_eq!(
            resolve_effective_draft_model(None, main_model.to_str().unwrap(), false),
            None
        );
        assert_eq!(
            resolve_effective_draft_model(Some(""), main_model.to_str().unwrap(), false),
            None
        );
        assert_eq!(
            resolve_effective_draft_model(Some("none"), main_model.to_str().unwrap(), false),
            None
        );
        assert_eq!(
            resolve_effective_draft_model(Some("off"), main_model.to_str().unwrap(), false),
            None
        );
        // "auto" opts into sibling dspark/dflash detection (unless disabled for mode)
        assert_eq!(
            resolve_effective_draft_model(Some("auto"), main_model.to_str().unwrap(), false),
            Some(dspark.to_string_lossy().to_string())
        );
        assert_eq!(
            resolve_effective_draft_model(Some("auto"), main_model.to_str().unwrap(), true),
            None
        );
        // Explicit path is sanitized and preserved
        assert_eq!(
            resolve_effective_draft_model(
                Some("/models/dspark-\nQ8_0.gguf\r\n"),
                main_model.to_str().unwrap(),
                false
            ),
            Some("/models/dspark-Q8_0.gguf".to_string())
        );
    }

    #[test]
    fn dropping_boxed_clone_does_not_stop_watchdog() {
        let hw = HardwareInfo {
            cpus: 4,
            memory_total_mb: 16 * 1024,
            memory_available_mb: 16 * 1024,
            gpus: Vec::new(),
            has_cuda: false,
            has_rocm: false,
            has_vulkan: false,
            has_metal: false,
        };
        let primary = LlamaCppBackend::new(&hw);
        let stop_flag = primary.watchdog_stop.clone();
        assert!(!stop_flag.load(std::sync::atomic::Ordering::SeqCst));

        {
            let cloned = primary.boxed_clone();
            drop(cloned);
        }
        assert!(
            !stop_flag.load(std::sync::atomic::Ordering::SeqCst),
            "dropping a boxed_clone() must not set watchdog_stop"
        );

        drop(primary);
        assert!(
            stop_flag.load(std::sync::atomic::Ordering::SeqCst),
            "dropping the primary instance must set watchdog_stop"
        );
    }

    #[test]
    fn serialize_chat_message_preserves_tool_metadata() {
        let assistant = ChatMessage {
            role: Role::Assistant,
            content: MessageContent::Text(String::new()),
            name: None,
            tool_calls: Some(serde_json::json!([{"id": "call_1", "type": "function"}])),
            tool_call_id: None,
        };
        let serialized = serialize_chat_message(&assistant);
        assert_eq!(serialized["role"], "assistant");
        assert!(serialized["tool_calls"].is_array());
        assert!(serialized.get("tool_call_id").is_none());

        let tool = ChatMessage {
            role: Role::Tool,
            content: MessageContent::Text("ok".to_string()),
            name: Some("read_file".to_string()),
            tool_calls: None,
            tool_call_id: Some("call_1".to_string()),
        };
        let serialized_tool = serialize_chat_message(&tool);
        assert_eq!(serialized_tool["role"], "tool");
        assert_eq!(serialized_tool["tool_call_id"], "call_1");
        assert_eq!(serialized_tool["name"], "read_file");
    }

    #[test]
    fn apply_reasoning_overrides_respects_reasoning_effort() {
        let mut body = serde_json::json!({});
        apply_reasoning_overrides(&mut body, true, Some("none"));
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(body["reasoning_effort"], "none");

        let mut body2 = serde_json::json!({});
        apply_reasoning_overrides(&mut body2, false, Some("low"));
        assert_eq!(body2["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(body2["reasoning_effort"], "low");

        let mut body3 = serde_json::json!({});
        apply_reasoning_overrides(&mut body3, true, None);
        assert_eq!(body3["chat_template_kwargs"]["enable_thinking"], true);
        assert!(body3.get("reasoning_effort").is_none());

        let mut body4 = serde_json::json!({});
        apply_reasoning_overrides(&mut body4, false, Some("on"));
        assert_eq!(body4["chat_template_kwargs"]["enable_thinking"], true);
        assert!(body4.get("reasoning_effort").is_none());
    }

    #[test]
    fn storage_and_moe_args_emit_expected_flags_and_guard_incompatibilities() {
        let full_caps = LlamaServerCaps::from_help_text(
            "--load-mode - dio: --lazy-mode --cpu-moe --n-cpu-moe --moe-cache-mib --moe-cache-cpu-share --spec-type --spec-draft-n-max --no-mtp",
        );
        assert!(full_caps.supports_dio);
        assert!(full_caps.supports_lazy_mode);
        assert!(full_caps.supports_cpu_moe);
        assert!(full_caps.supports_n_cpu_moe);
        assert!(full_caps.supports_moe_cache_mib);
        assert!(full_caps.supports_moe_cache_cpu_share);

        let args_of = |cfg: &ModelLoadConfig, caps: LlamaServerCaps| -> Vec<String> {
            let mut cmd = tokio::process::Command::new("llama-server");
            add_storage_and_moe_args(&mut cmd, cfg, caps);
            cmd.as_std()
                .get_args()
                .map(|a| a.to_string_lossy().to_string())
                .collect()
        };

        // Defaults emit zero extra flags (100% backwards-compatible)
        assert!(args_of(&ModelLoadConfig::default(), full_caps).is_empty());

        // NVMe mmap + lazy-mode on + manual MoE offload + hot-expert GPU cache
        let cfg = ModelLoadConfig {
            load_mode: athenas_core::LoadMode::Mmap,
            lazy_mode: athenas_core::LazyMode::On,
            moe_offload: athenas_core::MoeOffloadMode::FirstNLayers,
            moe_cpu_layers: 20,
            moe_cache_mib: 4096,
            moe_cache_cpu_share: 0.75,
            ..Default::default()
        };
        assert_eq!(
            args_of(&cfg, full_caps),
            vec![
                "--load-mode",
                "mmap",
                "--lazy-mode",
                "on",
                "--n-cpu-moe",
                "20",
                "--moe-cache-mib",
                "4096",
                "--moe-cache-cpu-share",
                "0.75",
            ]
        );

        // DirectIO + lazy-mode on must skip --lazy-mode on (requires mmap)
        let dio_cfg = ModelLoadConfig {
            load_mode: athenas_core::LoadMode::DirectIo,
            lazy_mode: athenas_core::LazyMode::On,
            moe_offload: athenas_core::MoeOffloadMode::AllCpu,
            ..Default::default()
        };
        assert_eq!(
            args_of(&dio_cfg, full_caps),
            vec!["--load-mode", "dio", "--cpu-moe"]
        );

        // DirectIO falls back to mmap when binary lacks - dio:
        let no_dio_caps = LlamaServerCaps {
            supports_dio: false,
            ..full_caps
        };
        assert_eq!(
            args_of(&dio_cfg, no_dio_caps),
            vec!["--load-mode", "mmap", "--cpu-moe"]
        );
    }

    #[test]
    fn stop_sequence_matcher_handles_split_chunks_tiebreaks_and_utf8() {
        // Multi-char stop split across chunks
        let mut m = StopSequenceMatcher::new(&["</tool>".to_string(), "END".to_string()]).unwrap();
        let mut out = String::new();
        for part in ["Olá ", "mundo", "<", "/to", "ol>ignored"] {
            let (emit, hit) = m.push(part);
            out.push_str(&emit);
            if let Some(matched) = hit {
                assert_eq!(matched, "</tool>");
                assert_eq!(out, "Olá mundo");
                return;
            }
        }
        panic!("expected </tool> to match");
    }

    #[test]
    fn stop_sequence_matcher_flushes_tail_when_unmatched() {
        let mut m = StopSequenceMatcher::new(&["STOP".to_string()]).unwrap();
        let (a, hit_a) = m.push("hello ST");
        assert!(hit_a.is_none());
        let (b, hit_b) = m.push("O!");
        assert!(hit_b.is_none());
        let tail = m.flush();
        assert_eq!(format!("{}{}{}", a, b, tail), "hello STO!");
    }

    #[test]
    fn update_stream_usage_captures_timings_and_trailing_usage_chunk() {
        let mut pt = 0u32;
        let mut ct = 0u32;
        let mut tps = 0.0f32;

        // Per-token chunk with cached prompt + new prompt tokens
        let c1 = serde_json::json!({
            "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": null}],
            "timings": {"cache_n": 56, "prompt_n": 1, "predicted_n": 1, "predicted_per_second": 24.5}
        });
        update_stream_usage_from_chunk(&c1, &mut pt, &mut ct, &mut tps);
        assert_eq!(pt, 57);
        assert_eq!(ct, 1);
        assert!((tps - 24.5).abs() < 0.01);

        // Trailing OpenAI include_usage chunk (choices: [])
        let c2 = serde_json::json!({
            "choices": [],
            "usage": {"prompt_tokens": 57, "completion_tokens": 23, "total_tokens": 80}
        });
        update_stream_usage_from_chunk(&c2, &mut pt, &mut ct, &mut tps);
        assert_eq!(pt, 57);
        assert_eq!(ct, 23);
    }
}
