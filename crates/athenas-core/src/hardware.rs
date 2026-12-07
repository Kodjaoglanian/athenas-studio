use serde::{Deserialize, Serialize};
use std::process::Command;
use tracing::info;

use crate::errors::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub cpus: u32,
    pub memory_total_mb: u64,
    pub memory_available_mb: u64,
    pub gpus: Vec<GpuInfo>,
    pub has_cuda: bool,
    pub has_rocm: bool,
    pub has_vulkan: bool,
    pub has_metal: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub driver_version: String,
    pub compute_capability: Option<String>,
    /// True if this is an APU (integrated GPU with unified memory).
    /// APUs share system RAM instead of having dedicated VRAM, so the
    /// VRAM reported by the driver is typically very small (0-512 MB)
    /// while the actual available memory is the system RAM.
    #[serde(default)]
    pub is_apu: bool,
    /// Shared GTT / unified system memory mapped to the GPU (MB), when exposed
    /// by the driver (e.g. Linux `amdgpu` `mem_info_gtt_total`).
    #[serde(default)]
    pub gtt_total_mb: u64,
    /// Currently used GTT / unified GPU memory (MB).
    #[serde(default)]
    pub gtt_used_mb: u64,
}

impl GpuInfo {
    /// Total and used GPU-accessible memory (MB) for telemetry display.
    ///
    /// On APUs with unified GTT memory (e.g. AMD Ryzen `amdgpu`), returns the
    /// combined VRAM carveout + GTT pool (matching what Vulkan/llama.cpp sees).
    /// On discrete GPUs, returns dedicated VRAM.
    pub fn effective_gpu_memory_mb(&self) -> (u64, u64) {
        if self.is_apu && self.gtt_total_mb > 0 {
            (
                self.vram_total_mb.saturating_add(self.gtt_total_mb),
                self.vram_used_mb.saturating_add(self.gtt_used_mb),
            )
        } else {
            (self.vram_total_mb, self.vram_used_mb)
        }
    }
}

/// Live memory usage snapshot for a single GPU, returned by
/// `HardwareInfo::detect_memory_snapshot` for periodic UI telemetry refreshes.
#[derive(Debug, Clone)]
pub struct GpuMemorySample {
    pub index: u32,
    pub vram_total_mb: u64,
    pub vram_used_mb: u64,
    pub gtt_total_mb: u64,
    pub gtt_used_mb: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Unknown,
}

impl std::fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuVendor::Nvidia => write!(f, "NVIDIA"),
            GpuVendor::Amd => write!(f, "AMD"),
            GpuVendor::Intel => write!(f, "Intel"),
            GpuVendor::Apple => write!(f, "Apple"),
            GpuVendor::Unknown => write!(f, "Unknown"),
        }
    }
}

impl std::fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_apu && self.gtt_total_mb > 0 {
            let (total, used) = self.effective_gpu_memory_mb();
            write!(
                f,
                "[{}] {} ({} GPU: {}MB/{}MB unified — VRAM {}MB/{}MB + GTT {}MB/{}MB)",
                self.index,
                self.name,
                self.vendor,
                used,
                total,
                self.vram_used_mb,
                self.vram_total_mb,
                self.gtt_used_mb,
                self.gtt_total_mb
            )
        } else {
            write!(
                f,
                "[{}] {} ({} VRAM: {}MB/{}MB)",
                self.index, self.name, self.vendor, self.vram_used_mb, self.vram_total_mb
            )
        }
    }
}

impl HardwareInfo {
    /// Re-read system RAM and live GPU memory usage from the OS, in place.
    /// Values are only overwritten when the OS reports valid readings,
    /// so a failed read never wipes out a previous detection.
    pub fn refresh_memory(&mut self) {
        let (total, available, gpu_samples) = Self::detect_memory_snapshot(&self.gpus);
        if total > 0 {
            self.memory_total_mb = total;
        }
        if available > 0 {
            self.memory_available_mb = available;
        }
        self.apply_gpu_memory_samples(&gpu_samples);
    }

    /// Apply a batch of live GPU memory samples in place.
    pub fn apply_gpu_memory_samples(&mut self, samples: &[GpuMemorySample]) {
        for sample in samples {
            if let Some(gpu) = self.gpus.iter_mut().find(|g| g.index == sample.index) {
                if sample.vram_total_mb > 0 {
                    gpu.vram_total_mb = sample.vram_total_mb;
                }
                gpu.vram_used_mb = sample.vram_used_mb;
                if sample.gtt_total_mb > 0 {
                    gpu.gtt_total_mb = sample.gtt_total_mb;
                }
                gpu.gtt_used_mb = sample.gtt_used_mb;
            }
        }
    }

    /// Read `(ram_total_mb, ram_available_mb, gpu_samples)` from the OS.
    /// Performs blocking file/process I/O — call from `spawn_blocking`.
    pub fn detect_memory_snapshot(gpus: &[GpuInfo]) -> (u64, u64, Vec<GpuMemorySample>) {
        let (total, available) = detect_memory();
        let samples = detect_gpu_memory_samples(gpus);
        (total, available, samples)
    }
}

/// Read (total_mb, available_mb) of system memory from the OS.
/// Returns (0, 0) when detection fails. This does blocking file I/O
/// (e.g. `/proc/meminfo` on Linux) — call from a blocking context.
pub fn detect_memory_mb() -> (u64, u64) {
    detect_memory()
}

/// Rough estimate of the RAM (in MB) needed to load a model:
/// the file size (weights, mmap'd) plus a context/KV-cache overhead
/// that scales with the configured context size.
pub fn estimate_model_ram_mb(model_size_mb: u64, context_size: u32) -> u64 {
    model_size_mb + (context_size as u64 / 1024) * 64
}

/// Memory footprint estimate for loading a model, split between host
/// RAM and GPU VRAM. Shared by the TUI estimate banner, the chat loader
/// and the `/v1/models/load` pre-flight — keep the heuristic in one place.
#[derive(Debug, Clone)]
pub struct ModelMemoryEstimate {
    /// Host RAM needed (MB)
    pub ram_mb: u64,
    /// VRAM needed (MB) — Some when any layer is offloaded to a GPU
    pub vram_mb: Option<u64>,
    /// All layers offloaded to the GPU (gpu_layers < 0)
    pub full_gpu_offload: bool,
    /// Some layers offloaded to the GPU (gpu_layers > 0)
    pub partial_gpu_offload: bool,
}

impl ModelMemoryEstimate {
    /// Which resource falls short, if any: (resource name, needed MB,
    /// available MB). None when the estimate fits. Values of 0 mean
    /// "detection failed" and never block the load.
    pub fn shortfall(&self, hw: &HardwareInfo) -> Option<(&'static str, u64, u64)> {
        let avail_ram = hw.memory_available_mb;
        if avail_ram > 0 && self.ram_mb > avail_ram {
            return Some(("RAM", self.ram_mb, avail_ram));
        }
        if let Some(vram_need) = self.vram_mb {
            let dedicated_total: u64 = hw
                .gpus
                .iter()
                .filter(|g| !g.is_apu)
                .map(|g| g.vram_total_mb)
                .sum();
            let dedicated_free: u64 = hw
                .gpus
                .iter()
                .filter(|g| !g.is_apu)
                .map(|g| g.vram_total_mb.saturating_sub(g.vram_used_mb))
                .sum();
            if dedicated_total > 0 {
                if vram_need > dedicated_free {
                    return Some(("VRAM", vram_need, dedicated_free));
                }
            } else if hw.gpus.iter().any(|g| g.is_apu) {
                // APUs use unified memory — the "VRAM" share comes out of
                // system RAM, so compare against that instead.
                if avail_ram > 0 && vram_need > avail_ram {
                    return Some(("RAM", vram_need, avail_ram));
                }
            }
        }
        None
    }

    pub fn fits(&self, hw: &HardwareInfo) -> bool {
        self.shortfall(hw).is_none()
    }
}

/// Estimate where a model's memory footprint lands given the offload
/// setting. `gpu_layers` == 0 or no GPU → everything in host RAM;
/// < 0 (all layers) → weights + KV cache in VRAM, host keeps runtime
/// buffers only; > 0 → unknown split, RAM is a safe upper bound.
pub fn estimate_model_memory(
    model_size_mb: u64,
    context_size: u32,
    gpu_layers: i32,
    hw: &HardwareInfo,
) -> ModelMemoryEstimate {
    let full_ram = estimate_model_ram_mb(model_size_mb, context_size);
    let ctx_overhead = full_ram - model_size_mb;

    let gpu_offload = gpu_layers != 0 && !hw.gpus.is_empty();
    let full_gpu_offload = gpu_offload && gpu_layers < 0;
    let partial_gpu_offload = gpu_offload && gpu_layers > 0;

    let (ram_mb, vram_mb) = if full_gpu_offload {
        (512 + ctx_overhead / 4, Some(full_ram))
    } else if partial_gpu_offload {
        (full_ram, Some(model_size_mb / 2))
    } else {
        (full_ram, None)
    };

    ModelMemoryEstimate {
        ram_mb,
        vram_mb,
        full_gpu_offload,
        partial_gpu_offload,
    }
}

/// Check if a GPU name indicates an APU (integrated GPU with unified memory).
/// APUs share system RAM instead of having dedicated VRAM.
pub fn is_apu_name(name: &str) -> bool {
    let name_lower = name.to_lowercase();
    const APU_INDICATORS: &[&str] = &[
        "radeon graphics", // Generic AMD APU
        "radeon 660m",     // Rembrandt
        "radeon 680m",     // Phoenix/Raphael
        "radeon 740m",     // Phoenix
        "radeon 760m",     // Phoenix
        "radeon 780m",     // Phoenix
        "radeon 840m",     // Krackan
        "radeon 860m",     // Krackan
        "radeon 880m",     // Strix
        "radeon 890m",     // Strix Halo
        "radeon 8050s",    // Strix Halo
        "radeon 8060s",    // Strix Halo
        "radeon vega",     // Renoir/Cezanne/Barcelo
        "vega graphics",
        "radeon(tm) graphics",
        "strix",         // Strix APU codename
        "phoenix",       // Phoenix APU codename
        "hawk point",    // Hawk Point APU codename
        "krackan",       // Krackan Point APU codename
        "granite ridge", // Granite Ridge integrated GPU
        "renoir",        // Renoir APU codename
        "cezanne",       // Cezanne APU codename
        "barcelo",       // Barcelo APU codename
        "raphael",       // Raphael APU codename
        "rembrandt",     // Rembrandt APU codename
        "mendocino",     // Mendocino APU codename
        "lucien",        // Lucienne APU codename
        "lucienne",      // Lucienne APU codename
        "picasso",       // Picasso APU codename
        "raven",         // Raven Ridge APU codename
        "van gogh",      // Steam Deck APU codename
        "vangogh",       // Steam Deck APU codename
        "dragon",        // Dragon Range APU codename
        "phoenix range",
        "intel(r) iris(r) xe",   // Intel Iris Xe integrated
        "iris xe",               // Intel Iris Xe integrated (lspci)
        "iris plus",             // Intel Iris Plus integrated
        "intel(r) uhd graphics", // Intel UHD integrated
        "uhd graphics",          // Intel UHD integrated (lspci)
        "intel(r) hd graphics",  // Intel HD integrated
        "mali",                  // ARM Mali integrated
        "adreno",                // Qualcomm Adreno integrated
        "apple m",               // Apple Silicon (unified memory)
    ];
    APU_INDICATORS.iter().any(|ind| name_lower.contains(ind))
}

impl std::fmt::Display for HardwareInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "=== Hardware Info ===")?;
        writeln!(f, "CPUs: {}", self.cpus)?;
        writeln!(
            f,
            "Memory: {}MB / {}MB",
            self.memory_available_mb, self.memory_total_mb
        )?;
        writeln!(f, "CUDA: {}", if self.has_cuda { "yes" } else { "no" })?;
        writeln!(f, "ROCm: {}", if self.has_rocm { "yes" } else { "no" })?;
        writeln!(f, "Vulkan: {}", if self.has_vulkan { "yes" } else { "no" })?;
        writeln!(f, "Metal: {}", if self.has_metal { "yes" } else { "no" })?;
        if !self.gpus.is_empty() {
            writeln!(f, "GPUs:")?;
            for gpu in &self.gpus {
                writeln!(f, "  {}", gpu)?;
            }
        }
        Ok(())
    }
}

pub struct HardwareDetector;

impl HardwareDetector {
    pub fn detect() -> Result<HardwareInfo> {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4);

        let (memory_total_mb, memory_available_mb) = detect_memory();

        let mut gpus = Vec::new();
        let mut has_cuda = false;
        let mut has_rocm = false;
        let mut has_vulkan = false;
        let mut has_metal = false;

        // Detect NVIDIA GPUs via nvidia-smi
        if let Ok(nvidia_gpus) = detect_nvidia_gpus() {
            if !nvidia_gpus.is_empty() {
                has_cuda = true;
                info!(
                    "Found {} NVIDIA GPU(s) with CUDA support",
                    nvidia_gpus.len()
                );
            }
            gpus.extend(nvidia_gpus);
        }

        // Detect AMD GPUs via rocm-smi
        if let Ok(amd_gpus) = detect_amd_gpus() {
            if !amd_gpus.is_empty() {
                has_rocm = true;
                info!("Found {} AMD GPU(s) with ROCm support", amd_gpus.len());
            }
            gpus.extend(amd_gpus);
        }

        // Fallback on Linux: detect GPUs via DRM sysfs (/sys/class/drm/card*/device).
        // Covers AMD Mesa/RADV (amdgpu without ROCm), Intel Arc/Iris/UHD (i915/xe),
        // and NVIDIA without nvidia-smi, skipping vendors already discovered above.
        #[cfg(target_os = "linux")]
        {
            let drm_gpus = detect_drm_gpus_linux(&gpus);
            if !drm_gpus.is_empty() {
                info!("Found {} GPU(s) via Linux DRM sysfs", drm_gpus.len());
                gpus.extend(drm_gpus);
            }
        }

        // Detect Vulkan support
        if detect_vulkan() {
            has_vulkan = true;
            info!("Vulkan support detected");
        }

        // Detect Metal (macOS only)
        if cfg!(target_os = "macos") {
            has_metal = true;
            info!("Metal support detected (macOS)");
        }

        // Sort GPUs by index
        gpus.sort_by_key(|g| g.index);

        Ok(HardwareInfo {
            cpus,
            memory_total_mb,
            memory_available_mb,
            gpus,
            has_cuda,
            has_rocm,
            has_vulkan,
            has_metal,
        })
    }

    pub fn recommend_gpu_layers(hw: &HardwareInfo, model_size_gb: f64) -> i32 {
        if hw.gpus.is_empty() {
            return 0;
        }

        // For APU-only systems (integrated GPU with unified memory and no
        // discrete GPU), use system RAM instead of the tiny dedicated VRAM
        // reported by the driver. On hybrid GPU+APU systems, sum discrete GPUs.
        let all_apu = hw.gpus.iter().all(|g| g.is_apu);
        let total_vram_mb: u64 = if all_apu {
            // APU uses unified memory — use available system RAM
            hw.memory_available_mb
        } else {
            hw.gpus
                .iter()
                .filter(|g| !g.is_apu)
                .map(|g| g.vram_total_mb)
                .sum()
        };
        let total_vram_gb = total_vram_mb as f64 / 1024.0;
        let available_vram_gb = total_vram_gb * 0.85; // Leave 15% headroom

        if model_size_gb <= available_vram_gb {
            -1 // Full offload
        } else if model_size_gb <= total_vram_gb {
            // Partial offload — estimate layers
            let ratio = available_vram_gb / model_size_gb;
            (ratio * 100.0) as i32
        } else {
            // Model too large for VRAM, use partial
            let ratio = available_vram_gb / model_size_gb;
            (ratio * 80.0) as i32
        }
    }

    pub fn print_info(hw: &HardwareInfo) {
        println!("{}", hw);
    }
}

fn detect_memory() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            let mut total = 0u64;
            let mut available = 0u64;
            for line in content.lines() {
                if line.starts_with("MemTotal:") {
                    total = parse_meminfo_line(line);
                } else if line.starts_with("MemAvailable:") {
                    available = parse_meminfo_line(line);
                }
            }
            return (total / 1024, available / 1024);
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = std::str::from_utf8(&output.stdout) {
                let total: u64 = s.trim().parse().unwrap_or(0);
                return (total / (1024 * 1024), total / (1024 * 1024));
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

        unsafe {
            let mut mem_status: MEMORYSTATUSEX = std::mem::zeroed();
            mem_status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut mem_status) != 0 {
                let total_mb = mem_status.ullTotalPhys / (1024 * 1024);
                let avail_mb = mem_status.ullAvailPhys / (1024 * 1024);
                return (total_mb, avail_mb);
            }
        }
    }

    (0, 0)
}

#[cfg(target_os = "linux")]
fn parse_meminfo_line(line: &str) -> u64 {
    line.split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

fn detect_nvidia_gpus() -> std::result::Result<Vec<GpuInfo>, ()> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|_| ())?;

    if !output.status.success() {
        return Err(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();

    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 6 {
            gpus.push(GpuInfo {
                index: parts[0].parse().unwrap_or(0),
                name: parts[1].to_string(),
                vendor: GpuVendor::Nvidia,
                vram_total_mb: parts[2].parse().unwrap_or(0),
                vram_used_mb: parts[3].parse().unwrap_or(0),
                driver_version: parts[4].to_string(),
                compute_capability: Some(parts[5].to_string()),
                is_apu: is_apu_name(parts[1]),
                gtt_total_mb: 0,
                gtt_used_mb: 0,
            });
        }
    }

    Ok(gpus)
}

fn detect_amd_gpus() -> std::result::Result<Vec<GpuInfo>, ()> {
    #[cfg(target_os = "linux")]
    {
        detect_amd_gpus_linux()
    }
    #[cfg(target_os = "windows")]
    {
        detect_amd_gpus_windows()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Ok(Vec::new())
    }
}

#[cfg(target_os = "linux")]
fn detect_amd_gpus_linux() -> std::result::Result<Vec<GpuInfo>, ()> {
    let output = Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram", "--json"])
        .output()
        .map_err(|_| ())?;

    if !output.status.success() {
        return Err(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();

    if let Ok(json) = serde_json::from_str::<serde_json::Value>(&stdout) {
        if let Some(obj) = json.as_object() {
            for (key, value) in obj {
                let index: u32 = key
                    .strip_prefix("card")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);

                let name = value
                    .get("Card series")
                    .or_else(|| value.get("Card Series"))
                    .or_else(|| value.get("Card model"))
                    .or_else(|| value.get("Card Model"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("AMD GPU")
                    .to_string();

                let vram_total_mb = value
                    .get("VRAM Total Memory (B)")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|b| b / (1024 * 1024))
                    .unwrap_or(0);

                let vram_used_mb = value
                    .get("VRAM Total Used Memory (B)")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|b| b / (1024 * 1024))
                    .unwrap_or(0);

                gpus.push(GpuInfo {
                    index,
                    name: name.clone(),
                    vendor: GpuVendor::Amd,
                    vram_total_mb,
                    vram_used_mb,
                    driver_version: "ROCm".to_string(),
                    compute_capability: None,
                    is_apu: is_apu_name(&name) || vram_total_mb < 1024,
                    gtt_total_mb: 0,
                    gtt_used_mb: 0,
                });
            }
        }
    }

    if !gpus.is_empty() {
        let drm_gpus = detect_drm_gpus_linux(&[]);
        enrich_rocm_gpus_from_drm(&mut gpus, &drm_gpus);
    }

    Ok(gpus)
}

/// Enrich `rocm-smi` AMD GPU entries with Linux DRM sysfs data (`lspci` name,
/// `is_apu` flag, and unified GTT memory pool).
///
/// On AMD APUs (e.g. Ryzen Barcelo / Phoenix / Strix), `rocm-smi` often omits
/// `Card series`/`Card model` (falling back to `"AMD GPU"`) and reports only
/// the dedicated UMA VRAM carveout (e.g. 2–4 GiB) without GTT. Enriching from
/// DRM sysfs preserves the real PCI name and unified memory capacity so APU
/// detection and OOM checks work identically with or without ROCm installed.
#[cfg(any(test, target_os = "linux"))]
fn enrich_rocm_gpus_from_drm(rocm_gpus: &mut [GpuInfo], drm_gpus: &[GpuInfo]) {
    let drm_amd: Vec<&GpuInfo> = drm_gpus
        .iter()
        .filter(|g| g.vendor == GpuVendor::Amd)
        .collect();

    for (rocm_gpu, drm_gpu) in rocm_gpus.iter_mut().zip(drm_amd.iter()) {
        let rocm_name_generic =
            rocm_gpu.name.trim().is_empty() || rocm_gpu.name.eq_ignore_ascii_case("AMD GPU");
        let drm_name_useful =
            !drm_gpu.name.trim().is_empty() && !drm_gpu.name.eq_ignore_ascii_case("AMD GPU");

        if drm_name_useful
            && (rocm_name_generic || (!is_apu_name(&rocm_gpu.name) && is_apu_name(&drm_gpu.name)))
        {
            rocm_gpu.name = drm_gpu.name.clone();
        }

        if rocm_gpu.vram_total_mb == 0 && drm_gpu.vram_total_mb > 0 {
            rocm_gpu.vram_total_mb = drm_gpu.vram_total_mb;
            rocm_gpu.vram_used_mb = drm_gpu.vram_used_mb;
        }

        if rocm_gpu.gtt_total_mb == 0 && drm_gpu.gtt_total_mb > 0 {
            rocm_gpu.gtt_total_mb = drm_gpu.gtt_total_mb;
            rocm_gpu.gtt_used_mb = drm_gpu.gtt_used_mb;
        }

        rocm_gpu.is_apu = rocm_gpu.is_apu || drm_gpu.is_apu || is_apu_name(&rocm_gpu.name);
    }
}

#[cfg(target_os = "windows")]
fn detect_amd_gpus_windows() -> std::result::Result<Vec<GpuInfo>, ()> {
    // Use PowerShell Get-CimInstance (WMIC is deprecated on Windows 11)
    let ps_script = "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion | ConvertTo-Json";

    let output = Command::new("powershell")
        .args(["-NoProfile", "-Command", ps_script])
        .output()
        .map_err(|_| ())?;

    if !output.status.success() {
        return Err(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    if stdout.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut gpus = Vec::new();
    let mut index = 0u32;

    if let Ok(json) = serde_json::from_str::<serde_json::Value>(&stdout) {
        let controllers = if let Some(arr) = json.as_array() {
            arr.clone()
        } else {
            vec![json]
        };

        for controller in controllers {
            let name = controller
                .get("Name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();

            let name_lower = name.to_lowercase();
            if !name_lower.contains("amd") && !name_lower.contains("radeon") {
                continue;
            }

            // AdapterRAM is u32 and wraps for >4GB GPUs, but it's
            // sufficient for detection purposes
            let vram_total_mb = controller
                .get("AdapterRAM")
                .and_then(|v| v.as_u64())
                .map(|b| b / (1024 * 1024))
                .unwrap_or(0);

            let driver_version = controller
                .get("DriverVersion")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown")
                .to_string();

            gpus.push(GpuInfo {
                index,
                name: name.clone(),
                vendor: GpuVendor::Amd,
                vram_total_mb,
                vram_used_mb: 0,
                driver_version,
                compute_capability: None,
                is_apu: is_apu_name(&name) || vram_total_mb < 1024,
                gtt_total_mb: 0,
                gtt_used_mb: 0,
            });
            index += 1;
        }
    }

    Ok(gpus)
}

#[cfg(target_os = "linux")]
fn detect_drm_gpus_linux(existing: &[GpuInfo]) -> Vec<GpuInfo> {
    detect_drm_gpus_from_dir(std::path::Path::new("/sys/class/drm"), existing, |slot| {
        let output = Command::new("lspci").args(["-s", slot]).output().ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        stdout.lines().next().and_then(parse_lspci_gpu_name)
    })
}

/// Clean an `lspci -s <slot>` line into a concise GPU name.
///
/// Example:
/// `05:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Barcelo (rev c4)`
/// -> `AMD Barcelo`
#[cfg(any(test, target_os = "linux"))]
fn parse_lspci_gpu_name(line: &str) -> Option<String> {
    let (_, after_colon) = line.split_once(": ")?;
    let mut name = after_colon.trim();
    if let Some(rev_idx) = name.rfind(" (rev ") {
        if name.ends_with(')') {
            name = name[..rev_idx].trim();
        }
    }
    if name.is_empty() {
        return None;
    }
    let cleaned = if let Some(rest) = name.strip_prefix("Advanced Micro Devices, Inc. [AMD/ATI] ") {
        format!("AMD {}", rest)
    } else if let Some(rest) = name.strip_prefix("Advanced Micro Devices, Inc. ") {
        format!("AMD {}", rest)
    } else if let Some(rest) = name.strip_prefix("NVIDIA Corporation ") {
        format!("NVIDIA {}", rest)
    } else if let Some(rest) = name.strip_prefix("Intel Corporation ") {
        format!("Intel {}", rest)
    } else {
        name.to_string()
    };
    Some(cleaned)
}

#[cfg(any(test, target_os = "linux"))]
fn detect_drm_gpus_from_dir<F>(
    drm_dir: &std::path::Path,
    existing: &[GpuInfo],
    mut name_lookup: F,
) -> Vec<GpuInfo>
where
    F: FnMut(&str) -> Option<String>,
{
    const SKIP_DRIVERS: &[&str] = &[
        "simple-framebuffer",
        "vkms",
        "virtio-pci",
        "bochs-drm",
        "ast",
        "mgag200",
        "cirrus",
        "qxl",
        "vmwgfx",
    ];

    let Ok(entries) = std::fs::read_dir(drm_dir) else {
        return Vec::new();
    };

    // Collect `cardN` entries (ignoring connectors like `card1-DP-1` and `renderD128`).
    let mut cards: Vec<(u32, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(num_str) = name.strip_prefix("card") {
            if !num_str.is_empty() && num_str.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(num) = num_str.parse::<u32>() {
                    cards.push((num, entry.path()));
                }
            }
        }
    }
    cards.sort_by_key(|(num, _)| *num);

    let has_existing_nvidia = existing.iter().any(|g| g.vendor == GpuVendor::Nvidia);
    let has_existing_amd = existing.iter().any(|g| g.vendor == GpuVendor::Amd);

    let mut next_index = existing
        .iter()
        .map(|g| g.index.saturating_add(1))
        .max()
        .unwrap_or(0);
    let mut gpus = Vec::new();

    for (_card_num, card_path) in cards {
        let dev_dir = card_path.join("device");
        let Ok(vendor_raw) = std::fs::read_to_string(dev_dir.join("vendor")) else {
            continue;
        };
        let vendor = match vendor_raw.trim().to_ascii_lowercase().as_str() {
            "0x1002" => GpuVendor::Amd,
            "0x10de" => GpuVendor::Nvidia,
            "0x8086" => GpuVendor::Intel,
            _ => continue,
        };

        // Avoid duplicates when nvidia-smi or rocm-smi already reported this vendor.
        if (vendor == GpuVendor::Nvidia && has_existing_nvidia)
            || (vendor == GpuVendor::Amd && has_existing_amd)
        {
            continue;
        }

        // If PCI class is exposed, require a display controller (0x03xxxx).
        if let Ok(class_raw) = std::fs::read_to_string(dev_dir.join("class")) {
            let class_hex = class_raw.trim().to_ascii_lowercase();
            if !class_hex.starts_with("0x03") {
                continue;
            }
        }

        let uevent = std::fs::read_to_string(dev_dir.join("uevent")).unwrap_or_default();
        let mut driver = String::new();
        let mut slot = String::new();
        let mut pci_id = String::new();
        for line in uevent.lines() {
            if let Some(v) = line.strip_prefix("DRIVER=") {
                driver = v.trim().to_string();
            } else if let Some(v) = line.strip_prefix("PCI_SLOT_NAME=") {
                slot = v.trim().to_string();
            } else if let Some(v) = line.strip_prefix("PCI_ID=") {
                pci_id = v.trim().to_string();
            }
        }

        if !driver.is_empty()
            && SKIP_DRIVERS
                .iter()
                .any(|skip| driver.eq_ignore_ascii_case(skip))
        {
            continue;
        }

        let name = if !slot.is_empty() {
            name_lookup(&slot)
        } else {
            None
        }
        .unwrap_or_else(|| {
            if pci_id.is_empty() {
                format!("{} GPU", vendor)
            } else {
                format!("{} GPU ({})", vendor, pci_id)
            }
        });

        let read_mb = |filename: &str| -> u64 {
            std::fs::read_to_string(dev_dir.join(filename))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|b| b / (1024 * 1024))
                .unwrap_or(0)
        };

        let vram_total_mb = read_mb("mem_info_vram_total");
        let vram_used_mb = read_mb("mem_info_vram_used");
        let gtt_total_mb = read_mb("mem_info_gtt_total");
        let gtt_used_mb = read_mb("mem_info_gtt_used");

        let is_apu = is_apu_name(&name)
            || match vendor {
                GpuVendor::Amd => vram_total_mb > 0 && vram_total_mb < 1024,
                GpuVendor::Intel => vram_total_mb == 0,
                _ => false,
            };

        gpus.push(GpuInfo {
            index: next_index,
            name,
            vendor,
            vram_total_mb,
            vram_used_mb,
            driver_version: if driver.is_empty() {
                "DRM".to_string()
            } else {
                driver
            },
            compute_capability: None,
            is_apu,
            gtt_total_mb,
            gtt_used_mb,
        });
        next_index += 1;
    }

    gpus
}

/// Re-read live VRAM / GTT usage for already-detected GPUs.
fn detect_gpu_memory_samples(gpus: &[GpuInfo]) -> Vec<GpuMemorySample> {
    if gpus.is_empty() {
        return Vec::new();
    }

    let mut samples = Vec::new();

    if gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) {
        if let Ok(nvidia) = detect_nvidia_gpus() {
            for ng in nvidia {
                samples.push(GpuMemorySample {
                    index: ng.index,
                    vram_total_mb: ng.vram_total_mb,
                    vram_used_mb: ng.vram_used_mb,
                    gtt_total_mb: 0,
                    gtt_used_mb: 0,
                });
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        // Fast sysfs reads for AMD/Intel GPUs (no subprocesses needed).
        let already_sampled: std::collections::HashSet<u32> =
            samples.iter().map(|s| s.index).collect();
        let non_nvidia_existing: Vec<GpuInfo> = gpus
            .iter()
            .filter(|g| g.vendor == GpuVendor::Nvidia)
            .cloned()
            .collect();
        let drm_fresh = detect_drm_gpus_from_dir(
            std::path::Path::new("/sys/class/drm"),
            &non_nvidia_existing,
            |_| None,
        );
        for (fresh, target) in drm_fresh
            .into_iter()
            .zip(gpus.iter().filter(|g| !already_sampled.contains(&g.index)))
        {
            samples.push(GpuMemorySample {
                index: target.index,
                vram_total_mb: fresh.vram_total_mb,
                vram_used_mb: fresh.vram_used_mb,
                gtt_total_mb: fresh.gtt_total_mb,
                gtt_used_mb: fresh.gtt_used_mb,
            });
        }
    }

    samples
}

fn detect_vulkan() -> bool {
    if cfg!(target_os = "linux") {
        // Method 1: try vulkaninfo
        if Command::new("vulkaninfo")
            .arg("--summary")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return true;
        }
        // Method 2: check for libvulkan.so in common paths
        let lib_paths = [
            "/usr/lib/x86_64-linux-gnu/libvulkan.so",
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
            "/usr/lib/libvulkan.so",
            "/usr/lib/libvulkan.so.1",
            "/usr/lib64/libvulkan.so",
            "/usr/lib64/libvulkan.so.1",
            "/usr/local/lib/libvulkan.so",
            "/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/lib/libvulkan.so.1",
        ];
        for path in &lib_paths {
            if std::path::Path::new(path).exists() {
                return true;
            }
        }
        // Method 3: check if NVIDIA driver is installed (provides Vulkan)
        std::path::Path::new("/proc/driver/nvidia").exists()
    } else if cfg!(target_os = "windows") {
        // Method 1: try vulkaninfo (comes with Vulkan SDK)
        if Command::new("vulkaninfo")
            .arg("--summary")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return true;
        }
        // Method 2: check for vulkan-1.dll in System32/SysWOW64
        // The Vulkan loader DLL is installed by GPU drivers (AMD, NVIDIA, Intel)
        let win_dir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_string());
        let dll_paths = [
            format!("{}\\System32\\vulkan-1.dll", win_dir),
            format!("{}\\SysWOW64\\vulkan-1.dll", win_dir),
        ];
        for path in &dll_paths {
            if std::path::Path::new(path).exists() {
                return true;
            }
        }
        // Method 3: check for GPU-specific Vulkan ICD drivers
        let icd_paths = [
            format!("{}\\System32\\vulkan_radeon.dll", win_dir), // AMD
            format!("{}\\System32\\vulkan_intel.dll", win_dir),  // Intel
            format!("{}\\System32\\nvoglv64.dll", win_dir),      // NVIDIA
        ];
        for path in &icd_paths {
            if std::path::Path::new(path).exists() {
                return true;
            }
        }
        false
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(ram_avail_mb: u64, gpus: Vec<GpuInfo>) -> HardwareInfo {
        HardwareInfo {
            cpus: 8,
            memory_total_mb: ram_avail_mb,
            memory_available_mb: ram_avail_mb,
            gpus,
            has_cuda: false,
            has_rocm: false,
            has_vulkan: false,
            has_metal: false,
        }
    }

    fn gpu(vram_total_mb: u64, vram_used_mb: u64, is_apu: bool) -> GpuInfo {
        GpuInfo {
            index: 0,
            name: "Test GPU".to_string(),
            vendor: GpuVendor::Nvidia,
            vram_total_mb,
            vram_used_mb,
            driver_version: "test".to_string(),
            compute_capability: None,
            is_apu,
            gtt_total_mb: 0,
            gtt_used_mb: 0,
        }
    }

    #[test]
    fn cpu_only_counts_full_file_against_ram() {
        let est = estimate_model_memory(8192, 4096, 0, &hw(32 * 1024, vec![]));
        assert_eq!(est.ram_mb, 8192 + 256);
        assert_eq!(est.vram_mb, None);
        assert!(!est.full_gpu_offload && !est.partial_gpu_offload);
    }

    #[test]
    fn full_offload_moves_weights_to_vram() {
        let h = hw(8192, vec![gpu(24 * 1024, 0, false)]);
        let est = estimate_model_memory(8192, 4096, -1, &h);
        assert_eq!(est.vram_mb, Some(8192 + 256));
        assert!(est.ram_mb < 1024); // host keeps buffers only
        assert!(est.full_gpu_offload);
        assert!(est.fits(&h));
    }

    #[test]
    fn full_offload_fails_when_vram_short() {
        let h = hw(8192, vec![gpu(4096, 0, false)]);
        let est = estimate_model_memory(8192, 4096, -1, &h);
        let (res, _, _) = est.shortfall(&h).unwrap();
        assert_eq!(res, "VRAM");
    }

    #[test]
    fn full_offload_accounts_for_vram_already_used() {
        // 24GB GPU with 20GB used by the first loaded model → second
        // 8GB model must be rejected.
        let h = hw(64 * 1024, vec![gpu(24 * 1024, 20 * 1024, false)]);
        let est = estimate_model_memory(8192, 4096, -1, &h);
        assert_eq!(est.shortfall(&h).unwrap().0, "VRAM");
    }

    #[test]
    fn no_gpu_means_gpu_layers_ignored() {
        // gpu_layers=-1 but no GPU detected → falls back to full RAM estimate
        let est = estimate_model_memory(8192, 4096, -1, &hw(32 * 1024, vec![]));
        assert_eq!(est.vram_mb, None);
        assert_eq!(est.ram_mb, 8192 + 256);
    }

    #[test]
    fn apu_uses_system_ram_for_vram_share() {
        let h = hw(8192, vec![gpu(512, 0, true)]);
        let est = estimate_model_memory(12 * 1024, 4096, -1, &h);
        // VRAM portion (12GB+) can't fit in 8GB system RAM
        assert_eq!(est.shortfall(&h).unwrap().0, "RAM");
    }

    #[test]
    fn unknown_memory_never_blocks() {
        // Detection failure (0) must not produce a false rejection
        let est = estimate_model_memory(64 * 1024, 4096, 0, &hw(0, vec![]));
        assert!(est.fits(&hw(0, vec![])));
    }

    #[test]
    fn full_vram_zero_free_reports_vram_shortfall() {
        // 8GB discrete GPU with 8GB used -> dedicated_total=8192, dedicated_free=0.
        // Must report VRAM shortfall instead of treating 0 as detection failure.
        let h = hw(64 * 1024, vec![gpu(8192, 8192, false)]);
        let est = estimate_model_memory(4096, 4096, -1, &h);
        let (res, needed, avail) = est.shortfall(&h).unwrap();
        assert_eq!(res, "VRAM");
        assert!(needed > 0);
        assert_eq!(avail, 0);
    }

    #[test]
    fn hybrid_gpu_plus_apu_uses_discrete_vram_in_recommend_gpu_layers() {
        // Discrete 8GB GPU + integrated APU on 64GB RAM machine:
        // A 12GB model must NOT get full offload (-1) by mistakenly using 64GB RAM.
        let h = hw(64 * 1024, vec![gpu(8192, 0, false), gpu(512, 0, true)]);
        let layers = HardwareDetector::recommend_gpu_layers(&h, 12.0);
        assert!(layers > 0, "expected partial offload, got {layers}");
    }

    #[test]
    fn parse_lspci_gpu_name_normalizes_vendors_and_strips_rev() {
        assert_eq!(
            parse_lspci_gpu_name(
                "05:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Barcelo (rev c4)"
            )
            .as_deref(),
            Some("AMD Barcelo")
        );
        assert_eq!(
            parse_lspci_gpu_name(
                "00:02.0 VGA compatible controller: Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics] (rev 0c)"
            )
            .as_deref(),
            Some("Intel Alder Lake-P GT2 [Iris Xe Graphics]")
        );
        assert_eq!(
            parse_lspci_gpu_name(
                "01:00.0 3D controller: NVIDIA Corporation AD107M [GeForce RTX 4060 Max-Q / Mobile] (rev a1)"
            )
            .as_deref(),
            Some("NVIDIA AD107M [GeForce RTX 4060 Max-Q / Mobile]")
        );
    }

    #[test]
    fn detect_drm_gpus_from_dir_discovers_amd_apu_and_intel_and_skips_virtual() {
        let dir = std::env::temp_dir().join(format!("athenas-drm-test-{}", uuid::Uuid::new_v4()));
        // card1: AMD Barcelo APU (3GB UMA VRAM, amdgpu)
        let card1 = dir.join("card1/device");
        std::fs::create_dir_all(&card1).unwrap();
        std::fs::write(card1.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(card1.join("class"), "0x030000\n").unwrap();
        std::fs::write(card1.join("mem_info_vram_total"), "3221225472\n").unwrap();
        std::fs::write(card1.join("mem_info_vram_used"), "1048576000\n").unwrap();
        std::fs::write(
            card1.join("uevent"),
            "DRIVER=amdgpu\nPCI_ID=1002:15E7\nPCI_SLOT_NAME=0000:05:00.0\n",
        )
        .unwrap();

        // Connector entry that must be ignored
        std::fs::create_dir_all(dir.join("card1-DP-1/device")).unwrap();

        // card2: Intel integrated GPU (no mem_info_vram_total)
        let card2 = dir.join("card2/device");
        std::fs::create_dir_all(&card2).unwrap();
        std::fs::write(card2.join("vendor"), "0x8086\n").unwrap();
        std::fs::write(card2.join("class"), "0x030000\n").unwrap();
        std::fs::write(
            card2.join("uevent"),
            "DRIVER=i915\nPCI_ID=8086:46A6\nPCI_SLOT_NAME=0000:00:02.0\n",
        )
        .unwrap();

        // card3: Virtual QEMU/bochs adapter that must be ignored
        let card3 = dir.join("card3/device");
        std::fs::create_dir_all(&card3).unwrap();
        std::fs::write(card3.join("vendor"), "0x1234\n").unwrap();
        std::fs::write(card3.join("uevent"), "DRIVER=bochs-drm\n").unwrap();

        let gpus = detect_drm_gpus_from_dir(&dir, &[], |slot| match slot {
            "0000:05:00.0" => Some("AMD Barcelo".to_string()),
            "0000:00:02.0" => Some("Intel Alder Lake-P [Iris Xe Graphics]".to_string()),
            _ => None,
        });

        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].name, "AMD Barcelo");
        assert_eq!(gpus[0].vendor, GpuVendor::Amd);
        assert_eq!(gpus[0].vram_total_mb, 3072);
        assert_eq!(gpus[0].vram_used_mb, 1000);
        assert_eq!(gpus[0].driver_version, "amdgpu");
        assert!(gpus[0].is_apu);

        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].vendor, GpuVendor::Intel);
        assert!(gpus[1].is_apu);

        // Deduplication: if AMD was already detected via rocm-smi, skip AMD DRM card.
        let existing_amd = vec![GpuInfo {
            index: 0,
            name: "Radeon RX 7900 XTX".to_string(),
            vendor: GpuVendor::Amd,
            vram_total_mb: 24576,
            vram_used_mb: 0,
            driver_version: "ROCm".to_string(),
            compute_capability: None,
            is_apu: false,
            gtt_total_mb: 0,
            gtt_used_mb: 0,
        }];
        let deduped = detect_drm_gpus_from_dir(&dir, &existing_amd, |_| None);
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped[0].vendor, GpuVendor::Intel);
        assert_eq!(deduped[0].index, 1);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn effective_gpu_memory_combines_vram_and_gtt_for_apu_and_updates_via_samples() {
        let mut h = hw(
            28 * 1024,
            vec![GpuInfo {
                index: 0,
                name: "AMD Barcelo".to_string(),
                vendor: GpuVendor::Amd,
                vram_total_mb: 3072,
                vram_used_mb: 700,
                driver_version: "amdgpu".to_string(),
                compute_capability: None,
                is_apu: true,
                gtt_total_mb: 20758,
                gtt_used_mb: 100,
            }],
        );
        assert_eq!(h.gpus[0].effective_gpu_memory_mb(), (23830, 800));

        h.apply_gpu_memory_samples(&[GpuMemorySample {
            index: 0,
            vram_total_mb: 3072,
            vram_used_mb: 2980,
            gtt_total_mb: 20758,
            gtt_used_mb: 6200,
        }]);
        assert_eq!(h.gpus[0].effective_gpu_memory_mb(), (23830, 9180));
    }

    #[test]
    fn enrich_rocm_gpus_from_drm_identifies_apu_and_populates_gtt() {
        // Simulates rocm-smi on an AMD Barcelo APU with a 3 GiB VRAM carveout:
        // rocm-smi omits product name ("AMD GPU") and GTT, so is_apu starts false.
        let mut rocm_gpus = vec![GpuInfo {
            index: 0,
            name: "AMD GPU".to_string(),
            vendor: GpuVendor::Amd,
            vram_total_mb: 3072,
            vram_used_mb: 900,
            driver_version: "ROCm".to_string(),
            compute_capability: None,
            is_apu: false,
            gtt_total_mb: 0,
            gtt_used_mb: 0,
        }];
        let drm_gpus = vec![GpuInfo {
            index: 0,
            name: "AMD Barcelo".to_string(),
            vendor: GpuVendor::Amd,
            vram_total_mb: 3072,
            vram_used_mb: 900,
            driver_version: "amdgpu".to_string(),
            compute_capability: None,
            is_apu: true,
            gtt_total_mb: 20758,
            gtt_used_mb: 150,
        }];

        enrich_rocm_gpus_from_drm(&mut rocm_gpus, &drm_gpus);

        assert_eq!(rocm_gpus[0].name, "AMD Barcelo");
        assert!(rocm_gpus[0].is_apu);
        assert_eq!(rocm_gpus[0].gtt_total_mb, 20758);
        assert_eq!(rocm_gpus[0].gtt_used_mb, 150);
        assert_eq!(rocm_gpus[0].effective_gpu_memory_mb(), (23830, 1050));
    }

    #[test]
    fn enrich_rocm_gpus_from_drm_keeps_discrete_gpu_non_apu() {
        let mut rocm_gpus = vec![GpuInfo {
            index: 0,
            name: "Radeon RX 7900 XTX".to_string(),
            vendor: GpuVendor::Amd,
            vram_total_mb: 24576,
            vram_used_mb: 512,
            driver_version: "ROCm".to_string(),
            compute_capability: None,
            is_apu: false,
            gtt_total_mb: 0,
            gtt_used_mb: 0,
        }];
        let drm_gpus = vec![GpuInfo {
            index: 0,
            name: "AMD Navi 31".to_string(),
            vendor: GpuVendor::Amd,
            vram_total_mb: 24576,
            vram_used_mb: 512,
            driver_version: "amdgpu".to_string(),
            compute_capability: None,
            is_apu: false,
            gtt_total_mb: 16384,
            gtt_used_mb: 64,
        }];

        enrich_rocm_gpus_from_drm(&mut rocm_gpus, &drm_gpus);

        assert_eq!(rocm_gpus[0].name, "Radeon RX 7900 XTX");
        assert!(!rocm_gpus[0].is_apu);
        // Discrete GPU effective memory stays dedicated VRAM, not VRAM + GTT
        assert_eq!(rocm_gpus[0].effective_gpu_memory_mb(), (24576, 512));
    }
}
