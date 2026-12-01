use std::path::PathBuf;
use tracing::{info, warn};

use athenas_core::{AthenasError, Result};

const LLAMA_CPP_REPO: &str = "ggml-org/llama.cpp";

/// Detect the platform-appropriate asset name for llama.cpp releases.
///
/// This function checks for GPU availability and selects the correct
/// GPU-accelerated binary. If no GPU is detected, it falls back to CPU.
///
/// Priority order on Linux:
/// - Vulkan (works with NVIDIA, AMD, and Intel GPUs/APUs)
/// - ROCm (only for dedicated AMD Radeon RX/Pro/Instinct GPUs — APUs
///   like Radeon 780M/890M have rocm-smi but don't support ROCm compute)
/// - CPU-only fallback
///
/// Priority order on Windows:
/// - NVIDIA: CUDA
/// - AMD (dedicated): Vulkan (HIP/ROCm Windows builds often expose no devices
///   on consumer Radeon GPUs; Vulkan is the reliable path)
/// - AMD (APU): Vulkan
/// - Vulkan fallback
/// - CPU-only
async fn platform_asset_name(auto_install_deps: bool) -> Option<String> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    // Detect GPU capabilities
    let has_nvidia = detect_nvidia();
    let has_amd = detect_amd();
    let has_vulkan = detect_vulkan_support();

    match (os, arch) {
        // Linux x86_64
        ("linux", "x86_64") => {
            // On Linux, always prefer Vulkan because:
            // 1. There is no CUDA prebuilt for Linux from llama.cpp
            // 2. Many AMD APUs (Renoir, Strix, etc.) have rocm-smi
            //    installed but don't actually support ROCm compute
            // 3. Vulkan works with NVIDIA, AMD, and Intel GPUs
            if has_vulkan {
                if has_nvidia {
                    info!("NVIDIA GPU detected, using Vulkan binary for GPU acceleration");
                } else if has_amd {
                    info!("AMD GPU detected, using Vulkan binary for GPU acceleration");
                } else {
                    info!("Vulkan support detected, using Vulkan binary for GPU acceleration");
                }
                return Some("bin-ubuntu-vulkan-x64.tar.gz".to_string());
            }
            // No Vulkan libs installed. Check if we have an AMD GPU that
            // could benefit from Vulkan — if so, try to auto-install the
            // Vulkan libraries before falling back (opt-in only).
            if has_amd || has_nvidia {
                if auto_install_deps {
                    warn!(
                        "GPU detected but Vulkan libraries not found. \
                         Attempting to install Vulkan libraries..."
                    );
                    if try_install_vulkan_libs_pub().await {
                        info!("Vulkan libraries installed successfully, using Vulkan binary");
                        return Some("bin-ubuntu-vulkan-x64.tar.gz".to_string());
                    }
                    warn!(
                        "Failed to auto-install Vulkan libraries. \
                         Install manually — Ubuntu/Debian: apt install -y libvulkan1 mesa-vulkan-drivers | \
                         Arch: pacman -S vulkan-icd-loader | Fedora: dnf install -y vulkan-loader"
                    );
                } else {
                    warn!(
                        "GPU detected but Vulkan libraries not found. \
                         Install manually — Ubuntu/Debian: apt install -y libvulkan1 mesa-vulkan-drivers | \
                         Arch: pacman -S vulkan-icd-loader | Fedora: dnf install -y vulkan-loader \
                         (or set inference.auto_install_deps = true in config.toml)"
                    );
                }
            }
            // No Vulkan — try ROCm only for dedicated AMD GPUs (not APUs).
            // Prefix match: llama.cpp versions the ROCm toolchain in the asset
            // name (e.g. bin-ubuntu-rocm-7.14-x64.tar.gz).
            if has_amd && detect_rocm() && !is_amd_apu() {
                info!("Dedicated AMD GPU detected with ROCm (no Vulkan), using ROCm binary");
                return Some("bin-ubuntu-rocm-".to_string());
            }
            if has_amd && detect_rocm() && is_amd_apu() {
                warn!(
                    "AMD APU detected with rocm-smi, but ROCm compute is not supported \
                     on integrated GPUs. Falling back to CPU. \
                     Install Vulkan libraries for GPU acceleration \
                     (Ubuntu/Debian: libvulkan1 mesa-vulkan-drivers | Arch: vulkan-icd-loader)."
                );
            }
            // No Vulkan, no ROCm — try CUDA (custom build)
            if has_nvidia {
                warn!("NVIDIA GPU detected but no Vulkan — falling back to CPU binary");
            }
            info!("No GPU/Vulkan detected, using CPU-only binary");
            Some("bin-ubuntu-x64.tar.gz".to_string())
        }
        // Linux aarch64
        ("linux", "aarch64") => {
            if has_vulkan {
                info!("Vulkan support detected, using Vulkan binary for GPU acceleration");
                return Some("bin-ubuntu-vulkan-arm64.tar.gz".to_string());
            }
            Some("bin-ubuntu-arm64.tar.gz".to_string())
        }
        // macOS — Metal is built into all macOS binaries
        ("macos", "aarch64") => Some("bin-macos-arm64.tar.gz".to_string()),
        ("macos", "x86_64") => Some("bin-macos-x64.tar.gz".to_string()),
        // Windows x86_64
        ("windows", "x86_64") => {
            if has_nvidia {
                // CUDA 12.4 is the most widely compatible
                info!("NVIDIA GPU detected, using CUDA 12.4 binary for GPU acceleration");
                return Some("bin-win-cuda-12.4-x64.zip".to_string());
            }
            if has_amd && !is_amd_apu() {
                // Dedicated AMD GPU on Windows: prefer Vulkan.
                // Official llama.cpp HIP/ROCm Windows zips frequently report
                // "Available devices: (none)" on consumer Radeon cards
                // (e.g. RX 6000/7000), which forces silent CPU inference.
                if has_vulkan {
                    info!(
                        "Dedicated AMD GPU detected, using Vulkan binary for GPU acceleration \
                         (HIP/ROCm Windows builds often see no devices on consumer GPUs)"
                    );
                    return Some("bin-win-vulkan-x64.zip".to_string());
                }
                // No Vulkan ICD — try versioned ROCm/HIP as last GPU option
                info!(
                    "Dedicated AMD GPU without Vulkan, trying ROCm/HIP binary \
                     (may still fall back to CPU if no HIP devices are present)"
                );
                return Some("bin-win-rocm-".to_string());
            }
            if has_amd && is_amd_apu() && has_vulkan {
                // AMD APU (integrated) — HIP doesn't work, use Vulkan
                info!("AMD APU detected, using Vulkan binary for GPU acceleration");
                return Some("bin-win-vulkan-x64.zip".to_string());
            }
            if has_amd && is_amd_apu() && !has_vulkan {
                // AMD APU without Vulkan — fall back to CPU
                warn!(
                    "AMD APU detected but no Vulkan support. \
                     HIP/ROCm is not supported on integrated GPUs. \
                     Falling back to CPU. Install Vulkan drivers for GPU acceleration."
                );
                return Some("bin-win-cpu-x64.zip".to_string());
            }
            if has_vulkan {
                info!("Vulkan support detected, using Vulkan binary for GPU acceleration");
                return Some("bin-win-vulkan-x64.zip".to_string());
            }
            info!("No GPU detected, using CPU-only binary");
            Some("bin-win-cpu-x64.zip".to_string())
        }
        ("windows", "aarch64") => Some("bin-win-cpu-arm64.zip".to_string()),
        _ => {
            warn!("No prebuilt llama-server for os={} arch={}", os, arch);
            None
        }
    }
}

/// Check if an NVIDIA GPU is present.
/// Uses nvidia-smi (works on both Linux and Windows when driver is installed).
/// Falls back to PowerShell Get-CimInstance on Windows if nvidia-smi is not in PATH.
fn detect_nvidia() -> bool {
    if std::process::Command::new("nvidia-smi")
        .arg("--query-gpu=name")
        .arg("--format=csv,noheader")
        .output()
        .map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(false)
    {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        // Fallback: check via PowerShell for NVIDIA display adapters
        let ps_script =
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name";
        std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", ps_script])
            .output()
            .map(|o| {
                if !o.status.success() {
                    return false;
                }
                let stdout = String::from_utf8_lossy(&o.stdout).to_lowercase();
                stdout.contains("nvidia") || stdout.contains("geforce") || stdout.contains("quadro")
            })
            .unwrap_or(false)
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Check if an AMD GPU is present.
/// On Linux: uses rocm-smi.
/// On Windows: uses PowerShell Get-CimInstance (WMIC is deprecated on Win11).
fn detect_amd() -> bool {
    #[cfg(target_os = "linux")]
    {
        if std::process::Command::new("rocm-smi")
            .arg("--showproductname")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return true;
        }
        // Fallback: check Linux DRM sysfs for AMD PCI vendor (0x1002) so
        // Mesa/RADV systems without ROCm still recognize AMD GPUs.
        std::fs::read_dir("/sys/class/drm")
            .map(|entries| {
                entries.flatten().any(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    let is_card = name
                        .strip_prefix("card")
                        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
                    if !is_card {
                        return false;
                    }
                    std::fs::read_to_string(e.path().join("device/vendor"))
                        .map(|v| v.trim().eq_ignore_ascii_case("0x1002"))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false)
    }
    #[cfg(target_os = "windows")]
    {
        // Use PowerShell to check for AMD/Radeon display adapters
        let ps_script =
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name";
        std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", ps_script])
            .output()
            .map(|o| {
                if !o.status.success() {
                    return false;
                }
                let stdout = String::from_utf8_lossy(&o.stdout).to_lowercase();
                stdout.contains("amd") || stdout.contains("radeon")
            })
            .unwrap_or(false)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        false
    }
}

/// Check if the AMD GPU is an APU (integrated) rather than a dedicated GPU.
///
/// APUs don't support ROCm/HIP compute. They use shared system memory
/// instead of dedicated VRAM. We detect this by:
/// 1. Checking the GPU name for APU indicators (via athenas_core::is_apu_name)
/// 2. Checking if VRAM is 0 or very low (APUs report 0 or shared VRAM)
fn is_amd_apu() -> bool {
    // Get GPU names and VRAM info using platform-appropriate method
    let gpu_infos = get_amd_gpu_infos();

    for (name, vram_total_mb) in gpu_infos {
        // Method 1: check GPU name for APU indicators
        if athenas_core::is_apu_name(&name) {
            return true;
        }

        // Method 2: check VRAM — dedicated GPUs have at least 1 GB VRAM
        // APUs report 0 or very small amounts
        if vram_total_mb < 1024 {
            return true;
        }
    }

    false
}

/// Get AMD GPU information (name, VRAM in MB) using platform-appropriate tools.
/// Returns a list of (gpu_name, vram_total_mb) tuples.
fn get_amd_gpu_infos() -> Vec<(String, u64)> {
    #[cfg(target_os = "linux")]
    {
        get_amd_gpu_infos_linux()
    }
    #[cfg(target_os = "windows")]
    {
        get_amd_gpu_infos_windows()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
fn get_amd_gpu_infos_linux() -> Vec<(String, u64)> {
    let mut result = Vec::new();

    // Get GPU names from rocm-smi
    if let Ok(output) = std::process::Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram", "--json"])
        .output()
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(&stdout) {
                if let Some(obj) = json.as_object() {
                    for (_key, value) in obj {
                        let name = value
                            .get("Card series")
                            .or_else(|| value.get("Card model"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let vram_total_mb = value
                            .get("VRAM Total Memory (B)")
                            .and_then(|v| v.as_str())
                            .and_then(|s| s.parse::<u64>().ok())
                            .map(|b| b / (1024 * 1024))
                            .unwrap_or(0);
                        result.push((name, vram_total_mb));
                    }
                }
            }
        }
    }

    result
}

#[cfg(target_os = "windows")]
fn get_amd_gpu_infos_windows() -> Vec<(String, u64)> {
    let mut result = Vec::new();

    // Use PowerShell to get GPU name and VRAM via CIM/WMI
    // This works on all modern Windows versions
    let ps_script =
        "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM | ConvertTo-Json";

    if let Ok(output) = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", ps_script])
        .output()
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(&stdout) {
                // Can be a single object or an array
                let gpus = if let Some(arr) = json.as_array() {
                    arr.clone()
                } else {
                    vec![json]
                };

                for gpu in gpus {
                    let name = gpu
                        .get("Name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    // AdapterRAM is u32 and wraps for >4GB, but for APU
                    // detection it's usually 0 or small anyway
                    let vram_total_mb = gpu
                        .get("AdapterRAM")
                        .and_then(|v| v.as_u64())
                        .map(|b| b / (1024 * 1024))
                        .unwrap_or(0);
                    result.push((name, vram_total_mb));
                }
            }
        }
    }

    // Filter to only AMD/Radeon GPUs
    result
        .into_iter()
        .filter(|(name, _)| {
            let lower = name.to_lowercase();
            lower.contains("amd") || lower.contains("radeon")
        })
        .collect()
}

/// Check if ROCm is installed (rocm-smi works).
fn detect_rocm() -> bool {
    std::process::Command::new("rocm-smi")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Try to install Vulkan libraries on Linux (libvulkan1, mesa-vulkan-drivers).
/// This enables GPU acceleration on systems with AMD/NVIDIA GPUs but missing
/// Vulkan loader libraries.
pub async fn try_install_vulkan_libs_pub() -> bool {
    try_install_vulkan_libs_inner().await
}

async fn try_install_vulkan_libs_inner() -> bool {
    // Detect package manager and install Vulkan libraries
    let managers: [(&str, &[&str]); 5] = [
        (
            "apt-get",
            &[
                "apt-get",
                "install",
                "-y",
                "libvulkan1",
                "mesa-vulkan-drivers",
            ],
        ),
        (
            "dnf",
            &[
                "dnf",
                "install",
                "-y",
                "vulkan-loader",
                "mesa-vulkan-drivers",
            ],
        ),
        (
            "yum",
            &[
                "yum",
                "install",
                "-y",
                "vulkan-loader",
                "mesa-vulkan-drivers",
            ],
        ),
        (
            "pacman",
            &[
                "pacman",
                "-S",
                "--noconfirm",
                "vulkan-icd-loader",
                "vulkan-mesa-layers",
            ],
        ),
        (
            "apk",
            &["apk", "add", "vulkan-loader", "mesa-vulkan-drivers"],
        ),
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

            info!("Installing Vulkan libraries via {}...", name);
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
                        info!("Vulkan libraries installed successfully via {}", name);
                        // Verify libvulkan.so is now available
                        detect_vulkan_support()
                    } else {
                        warn!(
                            "Failed to install Vulkan libraries via {}: {}",
                            name,
                            String::from_utf8_lossy(&output.stderr)
                        );
                        false
                    }
                }
                Err(e) => {
                    warn!("Failed to run {}: {}", name, e);
                    false
                }
            };
        }
    }

    warn!("No supported package manager found to install Vulkan libraries");
    false
}

/// Check if Vulkan is available.
/// On Linux: checks for vulkaninfo, libvulkan.so, or NVIDIA driver.
/// On Windows: checks for vulkaninfo or vulkan-1.dll in System32.
fn detect_vulkan_support() -> bool {
    if cfg!(target_os = "linux") {
        // Method 1: try vulkaninfo
        if std::process::Command::new("vulkaninfo")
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
        let cuda_paths = [
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/lib/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ];
        if cuda_paths.iter().any(|p| std::path::Path::new(p).exists())
            || std::path::Path::new("/usr/lib/x86_64-linux-gnu/libnvidia-glcore.so").exists()
            || std::path::Path::new("/proc/driver/nvidia").exists()
            || detect_nvidia()
        {
            // NVIDIA driver is installed — Vulkan should work even if
            // vulkaninfo isn't installed
            return true;
        }
        false
    } else if cfg!(target_os = "windows") {
        // Method 1: try vulkaninfo (comes with Vulkan SDK)
        if std::process::Command::new("vulkaninfo")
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
            format!("{}\\System32\\nvcuda.dll", win_dir),        // NVIDIA CUDA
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

/// Whether a stored variant marker matches the desired asset pattern.
///
/// Exact suffixes must match. Versioned prefixes (ending in `-`, e.g.
/// `bin-win-rocm-`) match any concrete asset that starts with that prefix
/// (e.g. `bin-win-rocm-7.14-x64.zip`).
fn variant_matches(current: &str, desired: &str) -> bool {
    let current = current.trim();
    let desired = desired.trim();
    if current == desired {
        return true;
    }
    if desired.ends_with('-') && current.starts_with(desired) {
        return true;
    }
    false
}

/// Find a recent llama.cpp release that has an asset matching `required_asset`.
///
/// `required_asset` may be an exact suffix (`bin-win-vulkan-x64.zip`) or a
/// versioned prefix (`bin-win-rocm-`). Returns `(tag, asset_suffix)` where
/// `asset_suffix` is the concrete name after `llama-{tag}-`.
async fn find_release_asset(required_asset: &str) -> Result<(String, String)> {
    let client = reqwest::Client::builder()
        .user_agent("athenas-studio")
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| AthenasError::Backend(format!("Failed to create HTTP client: {}", e)))?;

    let url = format!(
        "https://api.github.com/repos/{}/releases?per_page=15",
        LLAMA_CPP_REPO
    );

    let resp = client
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| AthenasError::Backend(format!("GitHub API request failed: {}", e)))?;

    if !resp.status().is_success() {
        return Err(AthenasError::Backend(format!(
            "GitHub API returned {}",
            resp.status()
        )));
    }

    let releases: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| AthenasError::Backend(format!("Failed to parse GitHub response: {}", e)))?;

    let releases_arr = releases
        .as_array()
        .ok_or_else(|| AthenasError::Backend("Expected array of releases".into()))?;

    for release in releases_arr {
        let tag = release["tag_name"]
            .as_str()
            .ok_or_else(|| AthenasError::Backend("No tag_name in release".into()))?;

        if let Some(assets) = release["assets"].as_array() {
            for asset in assets {
                if let Some(name) = asset["name"].as_str() {
                    if name.contains(required_asset) {
                        let prefix = format!("llama-{}-", tag);
                        let suffix = if let Some(rest) = name.strip_prefix(&prefix) {
                            rest.to_string()
                        } else {
                            // Unexpected naming — use everything from the match onward
                            match name.find(required_asset) {
                                Some(idx) => name[idx..].to_string(),
                                None => name.to_string(),
                            }
                        };
                        info!(
                            "Found release {} with asset matching '{}' → {}",
                            tag, required_asset, suffix
                        );
                        return Ok((tag.to_string(), suffix));
                    }
                }
            }
        }
    }

    Err(AthenasError::Backend(format!(
        "No release found with asset containing '{}'. \
         The llama.cpp releases may have changed format.",
        required_asset
    )))
}

/// Get the athenas bin directory (~/.athenas/bin).
fn athenas_bin_dir() -> Result<PathBuf> {
    let home = dirs::home_dir()
        .ok_or_else(|| AthenasError::Backend("Cannot determine home directory".into()))?;

    let bin_dir = home.join(".athenas").join("bin");
    std::fs::create_dir_all(&bin_dir)
        .map_err(|e| AthenasError::Backend(format!("Failed to create bin dir: {}", e)))?;
    Ok(bin_dir)
}

/// Download a file from a URL and return the bytes.
async fn download_file(url: &str) -> Result<Vec<u8>> {
    info!("Downloading {}", url);

    let client = reqwest::Client::builder()
        .user_agent("athenas-studio")
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|e| AthenasError::Backend(format!("HTTP client error: {}", e)))?;

    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| AthenasError::Backend(format!("Download failed: {}", e)))?;

    if !resp.status().is_success() {
        return Err(AthenasError::Backend(format!(
            "Download failed with status {}",
            resp.status()
        )));
    }

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| AthenasError::Backend(format!("Failed to read response: {}", e)))?;

    Ok(bytes.to_vec())
}

/// Configure the dynamic linker search path on Unix so a subprocess finds
/// bundled shared libraries sitting alongside its executable.
///
/// - Linux / BSD: prepends the executable's directory to `LD_LIBRARY_PATH`
/// - macOS: prepends the executable's directory to `DYLD_LIBRARY_PATH`
/// - Windows: no-op (DLLs are resolved from the executable directory)
pub(crate) fn apply_library_path_env(
    cmd: &mut tokio::process::Command,
    bin_path: &std::path::Path,
) {
    #[cfg(unix)]
    {
        let Some(parent) = bin_path.parent() else {
            return;
        };
        if parent.as_os_str().is_empty() {
            return;
        }
        let lib_dir = parent.to_string_lossy();
        #[cfg(target_os = "macos")]
        let var = "DYLD_LIBRARY_PATH";
        #[cfg(not(target_os = "macos"))]
        let var = "LD_LIBRARY_PATH";

        let existing = std::env::var(var).unwrap_or_default();
        let new_val = if existing.is_empty() {
            lib_dir.into_owned()
        } else {
            format!("{}:{}", lib_dir, existing)
        };
        cmd.env(var, new_val);
    }
    #[cfg(not(unix))]
    {
        let _ = (cmd, bin_path);
    }
}

/// Validate a plain file name (no directory separators, not `.` or `..`).
#[cfg(unix)]
fn is_safe_basename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

/// Parse a dot-separated numeric version string (`"1.1.0"`) into components.
#[cfg(any(test, all(unix, not(target_os = "macos"))))]
fn parse_version_tuple(ver: &str) -> Option<Vec<u64>> {
    if ver.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for seg in ver.split('.') {
        if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts.push(seg.parse::<u64>().ok()?);
    }
    Some(parts)
}

/// Derive SONAME and unversioned `.so` symlink aliases from a versioned Linux
/// shared library file name (e.g. `libllama.so.1.1.0` -> `libllama.so.1`,
/// `libllama.so`).
#[cfg(any(test, all(unix, not(target_os = "macos"))))]
fn derive_so_aliases(filename: &str) -> Option<(Vec<u64>, Vec<String>)> {
    let (prefix, ver) = filename.split_once(".so.")?;
    if prefix.is_empty() {
        return None;
    }
    let parts = parse_version_tuple(ver)?;
    let mut aliases = Vec::new();
    if parts.len() >= 2 {
        aliases.push(format!("{}.so.{}", prefix, parts[0]));
    }
    aliases.push(format!("{}.so", prefix));
    Some((parts, aliases))
}

/// Derive versioned `.dylib` symlink aliases on macOS
/// (e.g. `libllama.1.1.0.dylib` -> `libllama.1.dylib`, `libllama.dylib`).
#[cfg(any(test, target_os = "macos"))]
fn derive_dylib_aliases(filename: &str) -> Option<(Vec<u64>, Vec<String>)> {
    let stem = filename.strip_suffix(".dylib")?;
    let mut tokens: Vec<&str> = stem.split('.').collect();
    let mut ver_rev = Vec::new();
    while tokens.len() > 1 {
        let last = *tokens.last()?;
        if !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()) {
            ver_rev.push(last.parse::<u64>().ok()?);
            tokens.pop();
        } else {
            break;
        }
    }
    if ver_rev.is_empty() {
        return None;
    }
    ver_rev.reverse();
    let prefix = tokens.join(".");
    let mut aliases = Vec::new();
    if ver_rev.len() >= 2 {
        aliases.push(format!("{}.{}.dylib", prefix, ver_rev[0]));
    }
    aliases.push(format!("{}.dylib", prefix));
    Some((ver_rev, aliases))
}

/// Read the ELF `DT_SONAME` string directly from an ELF32/ELF64 shared object
/// without relying on external tools like `readelf`.
#[cfg(all(unix, not(target_os = "macos")))]
fn read_elf_soname(path: &std::path::Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};

    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const DT_NULL: u64 = 0;
    const DT_STRTAB: u64 = 5;
    const DT_STRSZ: u64 = 10;
    const DT_SONAME: u64 = 14;

    let mut file = std::fs::File::open(path).ok()?;
    let mut ehdr = [0u8; 64];
    file.read_exact(&mut ehdr).ok()?;
    if &ehdr[0..4] != b"\x7fELF" {
        return None;
    }
    let is_64 = match ehdr[4] {
        1 => false,
        2 => true,
        _ => return None,
    };
    let is_le = match ehdr[5] {
        1 => true,
        2 => false,
        _ => return None,
    };

    let u16_at = |buf: &[u8], off: usize| -> Option<u16> {
        let bytes: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
        Some(if is_le {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let u32_at = |buf: &[u8], off: usize| -> Option<u32> {
        let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
        Some(if is_le {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    };
    let u64_at = |buf: &[u8], off: usize| -> Option<u64> {
        let bytes: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
        Some(if is_le {
            u64::from_le_bytes(bytes)
        } else {
            u64::from_be_bytes(bytes)
        })
    };

    let (phoff, phentsize, phnum) = if is_64 {
        (
            u64_at(&ehdr, 32)?,
            u16_at(&ehdr, 54)? as usize,
            u16_at(&ehdr, 56)? as usize,
        )
    } else {
        (
            u32_at(&ehdr, 28)? as u64,
            u16_at(&ehdr, 42)? as usize,
            u16_at(&ehdr, 44)? as usize,
        )
    };
    let min_phent = if is_64 { 56 } else { 32 };
    if phentsize < min_phent || phnum == 0 || phnum > 1024 {
        return None;
    }

    let ph_table_size = phentsize.checked_mul(phnum)?;
    let mut ph_buf = vec![0u8; ph_table_size];
    file.seek(SeekFrom::Start(phoff)).ok()?;
    file.read_exact(&mut ph_buf).ok()?;

    // Collect PT_LOAD segments (for vaddr -> file offset) and PT_DYNAMIC.
    let mut loads: Vec<(u64, u64, u64)> = Vec::new();
    let mut dyn_seg: Option<(u64, u64)> = None;
    for i in 0..phnum {
        let entry = &ph_buf[i * phentsize..(i + 1) * phentsize];
        let p_type = u32_at(entry, 0)?;
        let (p_offset, p_vaddr, p_filesz) = if is_64 {
            (u64_at(entry, 8)?, u64_at(entry, 16)?, u64_at(entry, 32)?)
        } else {
            (
                u32_at(entry, 4)? as u64,
                u32_at(entry, 8)? as u64,
                u32_at(entry, 16)? as u64,
            )
        };
        if p_type == PT_LOAD {
            loads.push((p_vaddr, p_offset, p_filesz));
        } else if p_type == PT_DYNAMIC {
            dyn_seg = Some((p_offset, p_filesz));
        }
    }

    let (dyn_off, dyn_sz) = dyn_seg?;
    if dyn_sz == 0 || dyn_sz > 1024 * 1024 {
        return None;
    }
    let mut dyn_buf = vec![0u8; dyn_sz as usize];
    file.seek(SeekFrom::Start(dyn_off)).ok()?;
    file.read_exact(&mut dyn_buf).ok()?;

    let dyn_entry_sz = if is_64 { 16 } else { 8 };
    let mut strtab_vaddr: Option<u64> = None;
    let mut strsz: Option<u64> = None;
    let mut soname_off: Option<u64> = None;

    for chunk in dyn_buf.chunks_exact(dyn_entry_sz) {
        let (tag, val) = if is_64 {
            (u64_at(chunk, 0)?, u64_at(chunk, 8)?)
        } else {
            (u32_at(chunk, 0)? as u64, u32_at(chunk, 4)? as u64)
        };
        if tag == DT_NULL {
            break;
        }
        match tag {
            DT_STRTAB => strtab_vaddr = Some(val),
            DT_STRSZ => strsz = Some(val),
            DT_SONAME => soname_off = Some(val),
            _ => {}
        }
    }

    let strtab_vaddr = strtab_vaddr?;
    let soname_off = soname_off?;
    if let Some(sz) = strsz {
        if soname_off >= sz {
            return None;
        }
    }

    // Translate virtual address of DT_STRTAB to file offset via PT_LOAD.
    let strtab_file_off = loads.iter().find_map(|&(vaddr, offset, filesz)| {
        if strtab_vaddr >= vaddr && strtab_vaddr < vaddr.saturating_add(filesz) {
            Some(offset.saturating_add(strtab_vaddr - vaddr))
        } else {
            None
        }
    })?;

    let read_pos = strtab_file_off.checked_add(soname_off)?;
    file.seek(SeekFrom::Start(read_pos)).ok()?;
    let mut buf = [0u8; 256];
    let n = file.read(&mut buf).ok()?;
    let nul_pos = buf[..n].iter().position(|&b| b == 0)?;
    let soname = std::str::from_utf8(&buf[..nul_pos]).ok()?.to_string();
    if is_safe_basename(&soname) {
        Some(soname)
    } else {
        None
    }
}

/// Ensure SONAME and unversioned symlinks exist for versioned shared libraries
/// inside `bin_dir` (e.g. `libllama.so.1 -> libllama.so.1.1.0`).
///
/// Repairs both fresh extractions (if an upstream tarball omits symlinks) and
/// existing installations left incomplete by older Athenas releases.
/// Never overwrites regular files; only creates missing symlinks or updates
/// broken/outdated symlinks. Returns the number of symlinks created/repaired.
pub(crate) fn ensure_soname_symlinks(bin_dir: &std::path::Path) -> usize {
    #[cfg(not(unix))]
    {
        let _ = bin_dir;
        0
    }
    #[cfg(unix)]
    {
        use std::collections::HashMap;

        let Ok(entries) = std::fs::read_dir(bin_dir) else {
            return 0;
        };

        // Map desired symlink name -> (version_tuple, target_filename).
        // When multiple versions of a library coexist, prefer the highest version.
        let mut desired: HashMap<String, (Vec<u64>, String)> = HashMap::new();

        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let file_name = entry.file_name().to_string_lossy().to_string();
            if !is_safe_basename(&file_name) {
                continue;
            }

            let mut version_hint: Vec<u64> = Vec::new();
            let mut aliases: Vec<String> = Vec::new();

            #[cfg(target_os = "macos")]
            {
                if let Some((ver, derived)) = derive_dylib_aliases(&file_name) {
                    version_hint = ver;
                    aliases.extend(derived);
                }
            }

            #[cfg(not(target_os = "macos"))]
            {
                if let Some((ver, derived)) = derive_so_aliases(&file_name) {
                    version_hint = ver;
                    aliases.extend(derived);
                }
                if file_name.contains(".so") {
                    if let Some(soname) = read_elf_soname(&entry.path()) {
                        if soname != file_name && !aliases.contains(&soname) {
                            aliases.push(soname);
                        }
                    }
                }
            }

            for alias in aliases {
                if alias == file_name || !is_safe_basename(&alias) {
                    continue;
                }
                let replace = match desired.get(&alias) {
                    None => true,
                    Some((cur_ver, cur_target)) => {
                        (&version_hint, &file_name) > (cur_ver, cur_target)
                    }
                };
                if replace {
                    desired.insert(alias, (version_hint.clone(), file_name.clone()));
                }
            }
        }

        let mut repaired = 0usize;
        for (alias, (_ver, target)) in desired {
            let link_path = bin_dir.join(&alias);
            match std::fs::symlink_metadata(&link_path) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    let target_path = bin_dir.join(&target);
                    let already_valid = std::fs::canonicalize(&link_path)
                        .ok()
                        .zip(std::fs::canonicalize(&target_path).ok())
                        .map(|(a, b)| a == b)
                        .unwrap_or(false);
                    if already_valid {
                        continue;
                    }
                    let _ = std::fs::remove_file(&link_path);
                }
                Ok(_) => {
                    // Never clobber an existing regular file.
                    continue;
                }
                Err(_) => {}
            }

            if let Err(e) = std::os::unix::fs::symlink(&target, &link_path) {
                warn!(
                    "Failed to create SONAME symlink {} -> {}: {}",
                    alias, target, e
                );
            } else {
                repaired += 1;
            }
        }

        if repaired > 0 {
            info!(
                "Created/repaired {} shared library SONAME symlink(s) in {}",
                repaired,
                bin_dir.display()
            );
        }
        repaired
    }
}

/// Extract a tar.gz archive flat into `bin_dir`, preserving symlinks/hardlinks
/// safely inside `bin_dir` and ensuring SONAME symlinks exist.
/// Returns the path to `expected_binary`.
fn extract_tar_gz_binary(
    data: &[u8],
    bin_dir: &std::path::Path,
    expected_binary: &str,
) -> Result<PathBuf> {
    use flate2::read::GzDecoder;
    use tar::Archive;

    let decoder = GzDecoder::new(data);
    let mut archive = Archive::new(decoder);

    let mut binary_path = None;
    #[cfg(unix)]
    let mut pending_symlinks: Vec<(String, String)> = Vec::new();
    #[cfg(unix)]
    let mut pending_hardlinks: Vec<(String, String)> = Vec::new();

    for entry in archive
        .entries()
        .map_err(|e| AthenasError::Backend(format!("Failed to read tar entries: {}", e)))?
    {
        let mut entry =
            entry.map_err(|e| AthenasError::Backend(format!("Failed to read tar entry: {}", e)))?;

        let entry_type = entry.header().entry_type();

        let file_name = entry
            .path()
            .map_err(|e| AthenasError::Backend(format!("Failed to get entry path: {}", e)))?
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();

        if file_name.is_empty() || file_name == "." || file_name == ".." {
            continue;
        }

        if entry_type.is_file() {
            let dest = bin_dir.join(&file_name);

            // Remove any pre-existing file or stale symlink before unpacking so
            // tar::Entry::unpack never fails with EEXIST or writes through a symlink.
            if dest.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(&dest);
            }

            #[cfg(unix)]
            {
                entry.set_preserve_permissions(true);
            }

            entry.unpack(&dest).map_err(|e| {
                AthenasError::Backend(format!("Failed to extract {}: {}", file_name, e))
            })?;

            if file_name == expected_binary {
                binary_path = Some(dest);
            }
        } else if entry_type.is_symlink() || entry_type.is_hard_link() {
            #[cfg(unix)]
            {
                if let Ok(Some(link_target)) = entry.link_name() {
                    let target_name = link_target
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("")
                        .to_string();
                    if is_safe_basename(&file_name)
                        && is_safe_basename(&target_name)
                        && file_name != target_name
                    {
                        if entry_type.is_symlink() {
                            pending_symlinks.push((file_name, target_name));
                        } else {
                            pending_hardlinks.push((file_name, target_name));
                        }
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    {
        let symlink_names: std::collections::HashSet<&str> = pending_symlinks
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();

        for (link_name, target_name) in &pending_symlinks {
            let target_path = bin_dir.join(target_name);
            // Allow chained symlinks (e.g. libllama.so -> libllama.so.1 -> libllama.so.1.1.0).
            if target_path.symlink_metadata().is_err()
                && !symlink_names.contains(target_name.as_str())
            {
                continue;
            }
            let link_path = bin_dir.join(link_name);
            if link_path.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(&link_path);
            }
            if let Err(e) = std::os::unix::fs::symlink(target_name, &link_path) {
                warn!(
                    "Failed to preserve archive symlink {} -> {}: {}",
                    link_name, target_name, e
                );
            } else if link_name == expected_binary && binary_path.is_none() {
                binary_path = Some(link_path);
            }
        }

        for (link_name, target_name) in &pending_hardlinks {
            let target_path = bin_dir.join(target_name);
            if !target_path.exists() {
                continue;
            }
            let link_path = bin_dir.join(link_name);
            if link_path.symlink_metadata().is_ok() {
                let _ = std::fs::remove_file(&link_path);
            }
            let linked = std::fs::hard_link(&target_path, &link_path)
                .or_else(|_| std::os::unix::fs::symlink(target_name, &link_path));
            if let Err(e) = linked {
                warn!(
                    "Failed to preserve archive hardlink {} -> {}: {}",
                    link_name, target_name, e
                );
            } else if link_name == expected_binary && binary_path.is_none() {
                binary_path = Some(link_path);
            }
        }
    }

    // Belt-and-suspenders: guarantee SONAME symlinks exist even if the archive
    // omitted them.
    ensure_soname_symlinks(bin_dir);

    binary_path
        .ok_or_else(|| AthenasError::Backend(format!("{} not found in archive", expected_binary)))
}

/// Extract all files from a tar.gz archive into bin_dir.
/// Returns the path to llama-server.
fn extract_tar_gz(data: &[u8], bin_dir: &std::path::Path) -> Result<PathBuf> {
    let server_name = if std::env::consts::OS == "windows" {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    extract_tar_gz_binary(data, bin_dir, server_name)
}

/// Extract all files from a zip archive into bin_dir.
/// Returns the path to llama-server.exe.
fn extract_zip(data: &[u8], bin_dir: &std::path::Path) -> Result<PathBuf> {
    let cursor = std::io::Cursor::new(data);
    let mut archive = zip::ZipArchive::new(cursor)
        .map_err(|e| AthenasError::Backend(format!("Failed to open zip: {}", e)))?;

    let server_name = "llama-server.exe";
    let mut server_path = None;

    for i in 0..archive.len() {
        let mut file = archive
            .by_index(i)
            .map_err(|e| AthenasError::Backend(format!("Failed to read zip entry: {}", e)))?;

        let name = file.name().to_string();

        // Skip directories
        if name.ends_with('/') {
            continue;
        }

        // Flatten: just take the file name (strip any directory prefix)
        let file_name = std::path::Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");

        if file_name.is_empty() {
            continue;
        }

        let dest = bin_dir.join(file_name);
        let mut out = std::fs::File::create(&dest)
            .map_err(|e| AthenasError::Backend(format!("Failed to create {}: {}", file_name, e)))?;
        std::io::copy(&mut file, &mut out)
            .map_err(|e| AthenasError::Backend(format!("Failed to write {}: {}", file_name, e)))?;

        if file_name == server_name {
            server_path = Some(dest);
        }
    }

    server_path.ok_or_else(|| AthenasError::Backend("llama-server.exe not found in zip".into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingSystemLib {
    LibGomp,
    LibVulkan,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum VerifyOutcome {
    Ok(String),
    MissingBundledLib {
        stderr: String,
        code: Option<i32>,
    },
    MissingSystemLib {
        lib: MissingSystemLib,
        stderr: String,
        code: Option<i32>,
    },
    CorruptBinary {
        stderr: String,
        code: Option<i32>,
    },
    OtherFailure {
        stdout: String,
        stderr: String,
        code: Option<i32>,
    },
}

/// Classify a failed `llama-server --version` invocation so recovery only
/// re-downloads when the managed installation itself is incomplete/corrupt,
/// never when an OS-level dependency is missing.
fn classify_verify_failure(stdout: &str, stderr: &str, code: Option<i32>) -> VerifyOutcome {
    let lower = stderr.to_ascii_lowercase();
    let is_loader_err = lower.contains("cannot open shared object file")
        || lower.contains("error while loading shared libraries")
        || lower.contains("library not loaded")
        || lower.contains("image not found");

    if is_loader_err
        && (lower.contains("libllama") || lower.contains("libggml") || lower.contains("libmtmd"))
    {
        return VerifyOutcome::MissingBundledLib {
            stderr: stderr.to_string(),
            code,
        };
    }
    if lower.contains("libgomp.so") || lower.contains("libgomp") {
        return VerifyOutcome::MissingSystemLib {
            lib: MissingSystemLib::LibGomp,
            stderr: stderr.to_string(),
            code,
        };
    }
    if lower.contains("libvulkan.so") || lower.contains("libvulkan") {
        return VerifyOutcome::MissingSystemLib {
            lib: MissingSystemLib::LibVulkan,
            stderr: stderr.to_string(),
            code,
        };
    }
    if lower.contains("exec format error") || lower.contains("syntax error") {
        return VerifyOutcome::CorruptBinary {
            stderr: stderr.to_string(),
            code,
        };
    }
    VerifyOutcome::OtherFailure {
        stdout: stdout.to_string(),
        stderr: stderr.to_string(),
        code,
    }
}

/// Run `llama-server --version` with the library search path configured and
/// classify the outcome.
pub(crate) async fn verify_llama_server_binary(server_path: &std::path::Path) -> VerifyOutcome {
    let mut cmd = tokio::process::Command::new(server_path);
    cmd.arg("--version")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    apply_library_path_env(&mut cmd, server_path);

    match cmd.output().await {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let line = stdout
                .lines()
                .next()
                .or_else(|| stderr.lines().next())
                .unwrap_or("ok")
                .to_string();
            VerifyOutcome::Ok(line)
        }
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            classify_verify_failure(&stdout, &stderr, output.status.code())
        }
        Err(e) => {
            // ENOEXEC (8 on Unix) or empty/truncated binary → CorruptBinary.
            if e.raw_os_error() == Some(8) {
                VerifyOutcome::CorruptBinary {
                    stderr: e.to_string(),
                    code: None,
                }
            } else {
                VerifyOutcome::OtherFailure {
                    stdout: String::new(),
                    stderr: format!("Cannot execute {}: {}", server_path.display(), e),
                    code: None,
                }
            }
        }
    }
}

/// Infer whether an existing managed `bin_dir` without a `.llama-server-variant`
/// marker already contains the desired backend variant (for example, an install
/// extracted by an earlier Athenas version whose verification failed before the
/// marker was written).
fn inferred_variant_matches(bin_dir: &std::path::Path, desired_asset: &str) -> bool {
    let desired = desired_asset.to_ascii_lowercase();
    let has_entry_starting_with = |prefix: &str| {
        std::fs::read_dir(bin_dir)
            .map(|entries| {
                entries.flatten().any(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .to_ascii_lowercase()
                        .starts_with(prefix)
                })
            })
            .unwrap_or(false)
    };

    if desired.contains("vulkan") {
        return has_entry_starting_with("libggml-vulkan") || has_entry_starting_with("ggml-vulkan");
    }
    if desired.contains("cuda") {
        return has_entry_starting_with("libggml-cuda") || has_entry_starting_with("ggml-cuda");
    }
    if desired.contains("rocm") {
        return has_entry_starting_with("libggml-hip") || has_entry_starting_with("ggml-hip");
    }
    if desired.contains("macos") {
        return has_entry_starting_with("libllama");
    }
    // CPU variant: any install with libllama/ggml-cpu matches.
    has_entry_starting_with("libllama") || has_entry_starting_with("llama.dll")
}

/// Format a clear, distro-aware error message for a failed verification.
fn format_verify_error(
    server_path: &std::path::Path,
    outcome: &VerifyOutcome,
    auto_install_deps: bool,
) -> AthenasError {
    let ldd_hint = server_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|dir| {
            format!(
                "LD_LIBRARY_PATH={} ldd {}",
                dir.display(),
                server_path.display()
            )
        })
        .unwrap_or_else(|| format!("ldd {}", server_path.display()));

    match outcome {
        VerifyOutcome::MissingSystemLib {
            lib: MissingSystemLib::LibGomp,
            stderr,
            code,
        } => AthenasError::Backend(format!(
            "llama-server failed to start (exit code: {:?}): libgomp.so.1 is missing.\n\
             stderr: {}\n\
             Install it manually:\n\
               Ubuntu/Debian: apt install -y libgomp1\n\
               Arch Linux:    pacman -S gcc-libs\n\
               Fedora/RHEL:   dnf install -y libgomp{}",
            code,
            stderr.trim(),
            if auto_install_deps {
                ""
            } else {
                "\nOr set inference.auto_install_deps = true in config.toml."
            }
        )),
        VerifyOutcome::MissingSystemLib {
            lib: MissingSystemLib::LibVulkan,
            stderr,
            code,
        } => AthenasError::Backend(format!(
            "llama-server failed to start (exit code: {:?}): Vulkan loader library is missing.\n\
             stderr: {}\n\
             Install it manually:\n\
               Ubuntu/Debian: apt install -y libvulkan1 mesa-vulkan-drivers\n\
               Arch Linux:    pacman -S vulkan-icd-loader\n\
               Fedora/RHEL:   dnf install -y vulkan-loader{}",
            code,
            stderr.trim(),
            if auto_install_deps {
                ""
            } else {
                "\nOr set inference.auto_install_deps = true in config.toml."
            }
        )),
        VerifyOutcome::MissingBundledLib { stderr, code } => AthenasError::Backend(format!(
            "llama-server failed to load bundled shared libraries (exit code: {:?}).\n\
             stderr: {}\n\
             Check library links with: {}",
            code,
            stderr.trim(),
            ldd_hint
        )),
        VerifyOutcome::CorruptBinary { stderr, code } => AthenasError::Backend(format!(
            "llama-server binary is unreadable or incompatible with this CPU architecture (exit code: {:?}).\n\
             stderr: {}",
            code,
            stderr.trim()
        )),
        VerifyOutcome::OtherFailure {
            stdout,
            stderr,
            code,
        } => AthenasError::Backend(format!(
            "llama-server failed to run (exit code: {:?}).\n\
             stdout: {}\n\
             stderr: {}\n\
             Check shared library dependencies with: {}",
            code,
            stdout.trim(),
            stderr.trim(),
            ldd_hint
        )),
        VerifyOutcome::Ok(_) => AthenasError::Backend("Unexpected verification state".into()),
    }
}

/// Handle a verification outcome, optionally auto-installing missing OS
/// dependencies once (when `auto_install_deps` is enabled) and re-verifying.
async fn resolve_verify_outcome(
    server_path: &std::path::Path,
    outcome: VerifyOutcome,
    auto_install_deps: bool,
) -> Result<String> {
    match outcome {
        VerifyOutcome::Ok(ver) => Ok(ver),
        VerifyOutcome::MissingSystemLib { lib, .. } if auto_install_deps => {
            #[cfg(target_os = "linux")]
            {
                let installed = match lib {
                    MissingSystemLib::LibGomp => {
                        info!(
                            "libgomp.so.1 missing during verification, attempting auto-install..."
                        );
                        crate::llama_cpp::try_install_libgomp().await
                    }
                    MissingSystemLib::LibVulkan => {
                        info!("libvulkan missing during verification, attempting auto-install...");
                        try_install_vulkan_libs_pub().await
                    }
                };
                if installed {
                    let retry = verify_llama_server_binary(server_path).await;
                    if let VerifyOutcome::Ok(ver) = retry {
                        info!("llama-server verified successfully after dependency install");
                        return Ok(ver);
                    }
                    return Err(format_verify_error(server_path, &retry, auto_install_deps));
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = lib;
            Err(format_verify_error(
                server_path,
                &outcome,
                auto_install_deps,
            ))
        }
        other => Err(format_verify_error(server_path, &other, auto_install_deps)),
    }
}

/// Auto-download and install llama-server to ~/.athenas/bin/
///
/// If `force_variant` is Some, re-downloads with the specified variant
/// even if a binary already exists. This is used when the user changes
/// GPU settings and needs a GPU-accelerated binary.
pub async fn ensure_llama_server(auto_install_deps: bool) -> Result<PathBuf> {
    ensure_llama_server_with_variant(None, auto_install_deps).await
}

/// Force re-download of llama-server with a specific GPU variant.
/// This removes the existing binary and downloads the correct one.
pub async fn force_redownload_llama_server(auto_install_deps: bool) -> Result<PathBuf> {
    ensure_llama_server_with_variant(Some(true), auto_install_deps).await
}

async fn ensure_llama_server_with_variant(
    force_redownload: Option<bool>,
    auto_install_deps: bool,
) -> Result<PathBuf> {
    let bin_dir = athenas_bin_dir()?;

    let server_name = if std::env::consts::OS == "windows" {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    let server_path = bin_dir.join(server_name);
    let variant_marker = bin_dir.join(".llama-server-variant");

    // Determine the desired asset (GPU-aware)
    let desired_asset_suffix = platform_asset_name(auto_install_deps)
        .await
        .ok_or_else(|| {
            AthenasError::Backend(format!(
                "No prebuilt llama-server available for {} {}. Please install llama.cpp manually.",
                std::env::consts::OS,
                std::env::consts::ARCH
            ))
        })?;

    // Check if an existing installation can be used or repaired in place
    // before touching the network or deleting any files:
    // 1. Force re-download requested → download (delete only after download succeeds)
    // 2. Binary doesn't exist → download
    // 3. Binary exists → repair SONAME symlinks first, verify variant & execution.
    //    Only re-download if variant differs or a bundled lib / binary is genuinely
    //    missing/corrupt. Never delete & re-download for missing system libraries.
    let needs_download = if force_redownload == Some(true) {
        info!("Force re-download requested, replacing llama-server...");
        true
    } else if !server_path.exists() {
        true
    } else {
        // Always ensure SONAME symlinks exist first (repairs older/incomplete
        // extractions in place without any download or deletion).
        ensure_soname_symlinks(&bin_dir);

        let current_variant = std::fs::read_to_string(&variant_marker).unwrap_or_default();
        let marker_matches = variant_matches(&current_variant, &desired_asset_suffix);
        let inferred_matches = current_variant.trim().is_empty()
            && inferred_variant_matches(&bin_dir, &desired_asset_suffix);

        if !marker_matches && !inferred_matches {
            info!(
                "llama-server variant mismatch: have '{}', need '{}' — re-downloading...",
                current_variant.trim(),
                desired_asset_suffix.trim()
            );
            true
        } else {
            // Verify the installed binary actually executes before returning it.
            match verify_llama_server_binary(&server_path).await {
                VerifyOutcome::Ok(ver) => {
                    if !marker_matches {
                        let _ = std::fs::write(&variant_marker, &desired_asset_suffix);
                    }
                    info!("llama-server verified: {}", ver);
                    false
                }
                VerifyOutcome::MissingBundledLib { stderr, .. } => {
                    warn!(
                        "llama-server is missing bundled shared libraries even after SONAME repair ({}); re-downloading...",
                        stderr.trim()
                    );
                    true
                }
                VerifyOutcome::CorruptBinary { stderr, .. } => {
                    warn!(
                        "Existing llama-server binary appears corrupt ({}); re-downloading...",
                        stderr.trim()
                    );
                    true
                }
                outcome @ (VerifyOutcome::MissingSystemLib { .. }
                | VerifyOutcome::OtherFailure { .. }) => {
                    // System dependency / runtime environment failure — re-downloading
                    // the same tarball cannot fix this and would cause a delete/download
                    // loop. Persist the inferred marker if needed and surface the error.
                    if !marker_matches && inferred_matches {
                        let _ = std::fs::write(&variant_marker, &desired_asset_suffix);
                    }
                    resolve_verify_outcome(&server_path, outcome, auto_install_deps).await?;
                    false
                }
            }
        }
    };

    if !needs_download {
        return Ok(server_path);
    }

    info!("llama-server not found or needs update, auto-downloading...");

    // Resolve the concrete asset. Versioned backends (ROCm) use a prefix
    // pattern; exact names (CUDA/Vulkan/CPU) resolve unchanged.
    // If a preferred ROCm prefix is still selected (no Vulkan), keep Vulkan
    // as a secondary candidate when available.
    let mut candidates = vec![desired_asset_suffix.clone()];
    if desired_asset_suffix.starts_with("bin-win-rocm-") {
        candidates.push("bin-win-vulkan-x64.zip".to_string());
    }

    let mut resolved: Option<(String, String)> = None;
    let mut last_err = None;
    for candidate in &candidates {
        match find_release_asset(candidate).await {
            Ok(found) => {
                if candidate != &desired_asset_suffix {
                    warn!(
                        "Preferred asset '{}' unavailable; falling back to '{}'",
                        desired_asset_suffix, found.1
                    );
                }
                resolved = Some(found);
                break;
            }
            Err(e) => {
                warn!("Asset lookup failed for '{}': {}", candidate, e);
                last_err = Some(e);
            }
        }
    }

    let (tag, resolved_suffix) = resolved.ok_or_else(|| {
        last_err.unwrap_or_else(|| {
            AthenasError::Backend(format!(
                "No release found with asset containing '{}'. \
                 The llama.cpp releases may have changed format.",
                desired_asset_suffix
            ))
        })
    })?;
    info!("Using llama.cpp release: {} ({})", tag, resolved_suffix);

    let asset_name = format!("llama-{}-{}", tag, resolved_suffix);
    let download_url = format!(
        "https://github.com/{}/releases/download/{}/{}",
        LLAMA_CPP_REPO, tag, asset_name
    );

    // Download completely BEFORE removing any existing binaries so a network
    // error or GitHub outage never wipes a previously installed backend.
    let data = download_file(&download_url).await?;
    info!(
        "Downloaded {} ({} MB), extracting...",
        asset_name,
        data.len() / (1024 * 1024)
    );

    cleanup_bin_dir(&bin_dir, &server_path);

    let is_zip = resolved_suffix.ends_with(".zip");
    let extracted_path = if is_zip {
        extract_zip(&data, &bin_dir)?
    } else {
        extract_tar_gz(&data, &bin_dir)?
    };

    // Make executable on Unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&extracted_path)
            .map_err(|e| AthenasError::Backend(format!("stat error: {}", e)))?
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&extracted_path, perms)
            .map_err(|e| AthenasError::Backend(format!("chmod error: {}", e)))?;
    }

    // Verify the binary actually works
    info!("Verifying llama-server binary...");
    let outcome = verify_llama_server_binary(&extracted_path).await;

    // Persist the variant marker whenever the extracted installation itself is
    // intact (including when verification only failed due to a missing OS
    // library), so subsequent launches don't wipe and re-download the archive.
    if !matches!(
        outcome,
        VerifyOutcome::MissingBundledLib { .. } | VerifyOutcome::CorruptBinary { .. }
    ) {
        let _ = std::fs::write(&variant_marker, &desired_asset_suffix);
    }

    let version = resolve_verify_outcome(&extracted_path, outcome, auto_install_deps).await?;
    info!("llama-server verified: {}", version);
    info!("llama-server installed to {}", extracted_path.display());
    Ok(extracted_path)
}

/// Remove the llama-server binary and shared libs from the bin directory.
fn cleanup_bin_dir(bin_dir: &std::path::Path, server_path: &std::path::Path) {
    let _ = std::fs::remove_file(server_path);
    if let Ok(entries) = std::fs::read_dir(bin_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let lower = name.to_ascii_lowercase();
            if name.starts_with("libllama")
                || name.starts_with("libggml")
                || name.starts_with("libmtmd")
                || lower.ends_with(".dll")
            {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

// ===========================================================================
// whisper.cpp auto-download
// ===========================================================================

const WHISPER_CPP_REPO: &str = "ggml-org/whisper.cpp";

/// Detect the platform-appropriate asset name for whisper.cpp releases.
fn whisper_platform_asset_name() -> Option<String> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    match (os, arch) {
        ("linux", "x86_64") => Some("whisper-bin-ubuntu-x64.tar.gz".to_string()),
        ("linux", "aarch64") => Some("whisper-bin-ubuntu-arm64.tar.gz".to_string()),
        ("windows", "x86_64") => Some("whisper-bin-x64.zip".to_string()),
        ("windows", "x86") => Some("whisper-bin-Win32.zip".to_string()),
        ("macos", "x86_64") | ("macos", "aarch64") => {
            // whisper.cpp doesn't ship a macOS CLI binary in releases.
            // Users need to install via Homebrew: `brew install whisper-cpp`
            // or build from source.
            None
        }
        _ => None,
    }
}

/// Query GitHub API for the latest whisper.cpp release tag.
async fn get_latest_whisper_release_tag() -> Result<String> {
    let client = reqwest::Client::builder()
        .user_agent("athenas-studio")
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| AthenasError::Backend(format!("Failed to create HTTP client: {}", e)))?;

    let url = format!(
        "https://api.github.com/repos/{}/releases/latest",
        WHISPER_CPP_REPO
    );
    let resp = client
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| AthenasError::Backend(format!("GitHub API request failed: {}", e)))?;

    if !resp.status().is_success() {
        return Err(AthenasError::Backend(format!(
            "GitHub API returned {}",
            resp.status()
        )));
    }

    let resp: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| AthenasError::Backend(format!("Failed to parse GitHub response: {}", e)))?;

    let tag = resp
        .get("tag_name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            AthenasError::Backend("No tag_name in whisper.cpp release response".into())
        })?;

    Ok(tag.to_string())
}

/// Auto-download and install whisper-cli to ~/.athenas/bin/
pub async fn ensure_whisper_cli() -> Result<PathBuf> {
    let bin_dir = athenas_bin_dir()?;

    let cli_name = if std::env::consts::OS == "windows" {
        "whisper-cli.exe"
    } else {
        "whisper-cli"
    };

    let cli_path = bin_dir.join(cli_name);

    // Already installed? Ensure shared library symlinks are intact.
    if cli_path.exists() {
        ensure_soname_symlinks(&bin_dir);
        return Ok(cli_path);
    }

    let asset_suffix = whisper_platform_asset_name().ok_or_else(|| {
        AthenasError::Backend(format!(
            "No prebuilt whisper-cli available for {} {}. \
                 On macOS, install via: brew install whisper-cpp",
            std::env::consts::OS,
            std::env::consts::ARCH
        ))
    })?;

    info!("whisper-cli not found, auto-downloading...");

    // Query the latest whisper.cpp release tag from GitHub API
    let tag = get_latest_whisper_release_tag().await?;
    info!("Using whisper.cpp release: {}", tag);

    // whisper.cpp release assets are named differently from llama.cpp.
    // They use: whisper-bin-ubuntu-x64.tar.gz (no tag prefix in the filename)
    let download_url = format!(
        "https://github.com/{}/releases/download/{}/{}",
        WHISPER_CPP_REPO, tag, asset_suffix
    );

    let data = download_file(&download_url).await?;
    info!(
        "Downloaded {} ({} MB), extracting...",
        asset_suffix,
        data.len() / (1024 * 1024)
    );

    let is_zip = asset_suffix.ends_with(".zip");
    let extracted_path = if is_zip {
        extract_zip_whisper(&data, &bin_dir)?
    } else {
        extract_tar_gz_whisper(&data, &bin_dir)?
    };

    // Make executable on Unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&extracted_path)
            .map_err(|e| AthenasError::Backend(format!("stat error: {}", e)))?
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&extracted_path, perms)
            .map_err(|e| AthenasError::Backend(format!("chmod error: {}", e)))?;
    }

    info!("whisper-cli installed to {}", extracted_path.display());
    Ok(extracted_path)
}

/// Extract whisper-cli from a tar.gz archive.
fn extract_tar_gz_whisper(data: &[u8], bin_dir: &std::path::Path) -> Result<PathBuf> {
    let cli_name = if std::env::consts::OS == "windows" {
        "whisper-cli.exe"
    } else {
        "whisper-cli"
    };
    extract_tar_gz_binary(data, bin_dir, cli_name)
}

/// Extract whisper-cli from a zip archive.
fn extract_zip_whisper(data: &[u8], bin_dir: &std::path::Path) -> Result<PathBuf> {
    let cursor = std::io::Cursor::new(data);
    let mut archive = zip::ZipArchive::new(cursor)
        .map_err(|e| AthenasError::Backend(format!("Failed to open zip: {}", e)))?;

    let cli_name = "whisper-cli.exe";
    let mut cli_path = None;

    for i in 0..archive.len() {
        let mut file = archive
            .by_index(i)
            .map_err(|e| AthenasError::Backend(format!("Failed to read zip entry: {}", e)))?;

        let name = file.name().to_string();
        if name.ends_with('/') {
            continue;
        }

        let file_name = std::path::Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");

        if file_name.is_empty() {
            continue;
        }

        let dest = bin_dir.join(file_name);
        let mut out = std::fs::File::create(&dest)
            .map_err(|e| AthenasError::Backend(format!("Failed to create {}: {}", file_name, e)))?;
        std::io::copy(&mut file, &mut out)
            .map_err(|e| AthenasError::Backend(format!("Failed to write {}: {}", file_name, e)))?;

        if file_name == cli_name {
            cli_path = Some(dest);
        }
    }

    cli_path.ok_or_else(|| AthenasError::Backend("whisper-cli.exe not found in zip".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_matches_exact() {
        assert!(variant_matches(
            "bin-win-vulkan-x64.zip",
            "bin-win-vulkan-x64.zip"
        ));
        assert!(!variant_matches(
            "bin-win-cpu-x64.zip",
            "bin-win-vulkan-x64.zip"
        ));
    }

    #[test]
    fn variant_matches_versioned_rocm_prefix() {
        assert!(variant_matches(
            "bin-win-rocm-7.14-x64.zip",
            "bin-win-rocm-"
        ));
        assert!(variant_matches("bin-win-rocm-", "bin-win-rocm-"));
        assert!(!variant_matches(
            "bin-win-hip-radeon-x64.zip",
            "bin-win-rocm-"
        ));
        assert!(!variant_matches("bin-win-vulkan-x64.zip", "bin-win-rocm-"));
    }

    #[test]
    fn variant_matches_ubuntu_rocm_prefix() {
        assert!(variant_matches(
            "bin-ubuntu-rocm-7.14-x64.tar.gz",
            "bin-ubuntu-rocm-"
        ));
    }

    #[test]
    fn derive_so_aliases_versioned_libs() {
        let (ver, aliases) = derive_so_aliases("libllama-common.so.1.1.0").unwrap();
        assert_eq!(ver, vec![1, 1, 0]);
        assert_eq!(aliases, vec!["libllama-common.so.1", "libllama-common.so"]);

        let (ver, aliases) = derive_so_aliases("libggml-base.so.1.1.1").unwrap();
        assert_eq!(ver, vec![1, 1, 1]);
        assert_eq!(aliases, vec!["libggml-base.so.1", "libggml-base.so"]);

        let (ver, aliases) = derive_so_aliases("libfoo.so.2").unwrap();
        assert_eq!(ver, vec![2]);
        assert_eq!(aliases, vec!["libfoo.so"]);

        assert!(derive_so_aliases("libggml-vulkan.so").is_none());
        assert!(derive_so_aliases("llama-server").is_none());
    }

    #[test]
    fn derive_dylib_aliases_versioned_libs() {
        let (ver, aliases) = derive_dylib_aliases("libllama.1.1.0.dylib").unwrap();
        assert_eq!(ver, vec![1, 1, 0]);
        assert_eq!(aliases, vec!["libllama.1.dylib", "libllama.dylib"]);

        assert!(derive_dylib_aliases("libllama.dylib").is_none());
    }

    #[test]
    fn classify_verify_failure_distinguishes_bundled_and_system_libs() {
        assert!(matches!(
            classify_verify_failure(
                "",
                "llama-server: error while loading shared libraries: libllama-common.so.1: cannot open shared object file: No such file or directory",
                Some(127)
            ),
            VerifyOutcome::MissingBundledLib { code: Some(127), .. }
        ));

        assert!(matches!(
            classify_verify_failure(
                "",
                "llama-server: error while loading shared libraries: libgomp.so.1: cannot open shared object file: No such file or directory",
                Some(127)
            ),
            VerifyOutcome::MissingSystemLib {
                lib: MissingSystemLib::LibGomp,
                code: Some(127),
                ..
            }
        ));

        assert!(matches!(
            classify_verify_failure(
                "",
                "llama-server: error while loading shared libraries: libvulkan.so.1: cannot open shared object file: No such file or directory",
                Some(127)
            ),
            VerifyOutcome::MissingSystemLib {
                lib: MissingSystemLib::LibVulkan,
                code: Some(127),
                ..
            }
        ));

        assert!(matches!(
            classify_verify_failure(
                "",
                "llama-server: error while loading shared libraries: libssl.so.3: cannot open shared object file",
                Some(127)
            ),
            VerifyOutcome::OtherFailure { code: Some(127), .. }
        ));
    }

    #[test]
    fn inferred_variant_matches_vulkan_without_marker() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("libggml-vulkan.so"), b"fake").unwrap();
        assert!(inferred_variant_matches(
            dir.path(),
            "bin-ubuntu-vulkan-x64.tar.gz"
        ));
        assert!(!inferred_variant_matches(
            dir.path(),
            "bin-win-cuda-12.4-x64.zip"
        ));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn read_elf_soname_parses_minimal_elf64_le() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("libcustom.so.2.3.4");

        // Construct a minimal ELF64 little-endian shared object with:
        // - 2 program headers (PT_LOAD + PT_DYNAMIC) at offset 64
        // - PT_DYNAMIC at offset 256 (3 entries: DT_STRTAB, DT_STRSZ, DT_SONAME, DT_NULL)
        // - dynstr at offset 512 containing "\0libcustom.so.2\0"
        let mut buf = vec![0u8; 640];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        // Program header 0: PT_LOAD covering [0..640] at vaddr 0x1000
        let ph0 = 64;
        buf[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        buf[ph0 + 8..ph0 + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
        buf[ph0 + 16..ph0 + 24].copy_from_slice(&0x1000u64.to_le_bytes()); // p_vaddr
        buf[ph0 + 32..ph0 + 40].copy_from_slice(&640u64.to_le_bytes()); // p_filesz

        // Program header 1: PT_DYNAMIC at file offset 256, size 64
        let ph1 = 64 + 56;
        buf[ph1..ph1 + 4].copy_from_slice(&2u32.to_le_bytes()); // PT_DYNAMIC
        buf[ph1 + 8..ph1 + 16].copy_from_slice(&256u64.to_le_bytes()); // p_offset
        buf[ph1 + 16..ph1 + 24].copy_from_slice(&0x1100u64.to_le_bytes()); // p_vaddr
        buf[ph1 + 32..ph1 + 40].copy_from_slice(&64u64.to_le_bytes()); // p_filesz

        // PT_DYNAMIC entries at 256:
        let dyn_off = 256;
        // DT_STRTAB = 5 -> vaddr 0x1200 (file offset 512)
        buf[dyn_off..dyn_off + 8].copy_from_slice(&5u64.to_le_bytes());
        buf[dyn_off + 8..dyn_off + 16].copy_from_slice(&0x1200u64.to_le_bytes());
        // DT_STRSZ = 10 -> 32
        buf[dyn_off + 16..dyn_off + 24].copy_from_slice(&10u64.to_le_bytes());
        buf[dyn_off + 24..dyn_off + 32].copy_from_slice(&32u64.to_le_bytes());
        // DT_SONAME = 14 -> offset 1 in dynstr
        buf[dyn_off + 32..dyn_off + 40].copy_from_slice(&14u64.to_le_bytes());
        buf[dyn_off + 40..dyn_off + 48].copy_from_slice(&1u64.to_le_bytes());
        // DT_NULL = 0

        // dynstr at 512: "\0libcustom.so.2\0"
        let soname_bytes = b"\0libcustom.so.2\0";
        buf[512..512 + soname_bytes.len()].copy_from_slice(soname_bytes);

        std::fs::write(&path, &buf).unwrap();
        assert_eq!(read_elf_soname(&path).as_deref(), Some("libcustom.so.2"));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn ensure_soname_symlinks_creates_and_repairs_links() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path();

        for lib in [
            "libllama-common.so.1.1.0",
            "libllama.so.1.1.0",
            "libggml.so.1.1.1",
            "libggml-base.so.1.1.1",
            "libmtmd.so.1.1.0",
        ] {
            std::fs::write(bin.join(lib), b"fake-so").unwrap();
        }
        // Plant a stale dangling symlink to verify repair.
        std::os::unix::fs::symlink("libllama.so.1.0.0", bin.join("libllama.so.1")).unwrap();

        let repaired = ensure_soname_symlinks(bin);
        assert!(repaired >= 5, "expected >= 5 symlinks, got {}", repaired);

        assert_eq!(
            std::fs::read_link(bin.join("libllama-common.so.1")).unwrap(),
            std::path::Path::new("libllama-common.so.1.1.0")
        );
        assert_eq!(
            std::fs::read_link(bin.join("libllama.so.1")).unwrap(),
            std::path::Path::new("libllama.so.1.1.0")
        );
        assert_eq!(
            std::fs::read_link(bin.join("libggml.so.1")).unwrap(),
            std::path::Path::new("libggml.so.1.1.1")
        );
        assert_eq!(
            std::fs::read_link(bin.join("libggml-base.so.1")).unwrap(),
            std::path::Path::new("libggml-base.so.1.1.1")
        );
        assert_eq!(
            std::fs::read_link(bin.join("libmtmd.so.1")).unwrap(),
            std::path::Path::new("libmtmd.so.1.1.0")
        );

        // Idempotent second run.
        assert_eq!(ensure_soname_symlinks(bin), 0);
    }

    #[cfg(unix)]
    #[test]
    fn extract_tar_gz_preserves_symlinks_and_flattens_safely() {
        use flate2::write::GzEncoder;
        use flate2::Compression;

        let mut tar_bytes = Vec::new();
        {
            let gz = GzEncoder::new(&mut tar_bytes, Compression::default());
            let mut builder = tar::Builder::new(gz);

            let add_file = |b: &mut tar::Builder<_>, path: &str, content: &[u8]| {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(content.len() as u64);
                hdr.set_mode(0o755);
                hdr.set_cksum();
                b.append_data(&mut hdr, path, content).unwrap();
            };

            add_file(&mut builder, "build/bin/llama-server", b"#!/bin/sh\n");
            add_file(&mut builder, "build/bin/libllama.so.1.1.0", b"elf-body");

            // Symlink inside archive (like official llama.cpp tarballs)
            let mut sym = tar::Header::new_gnu();
            sym.set_entry_type(tar::EntryType::Symlink);
            sym.set_size(0);
            sym.set_mode(0o777);
            builder
                .append_link(&mut sym, "build/bin/libllama.so.1", "libllama.so.1.1.0")
                .unwrap();

            // Chained symlink
            let mut sym2 = tar::Header::new_gnu();
            sym2.set_entry_type(tar::EntryType::Symlink);
            sym2.set_size(0);
            sym2.set_mode(0o777);
            builder
                .append_link(&mut sym2, "build/bin/libllama.so", "libllama.so.1")
                .unwrap();

            // Malicious traversal symlink target pointing outside bin_dir -> flattened/ignored
            let mut evil = tar::Header::new_gnu();
            evil.set_entry_type(tar::EntryType::Symlink);
            evil.set_size(0);
            evil.set_mode(0o777);
            builder
                .append_link(&mut evil, "build/bin/evil.so", "../../../etc/passwd")
                .unwrap();

            let gz = builder.into_inner().unwrap();
            gz.finish().unwrap();
        }

        let dir = tempfile::tempdir().unwrap();
        let server_path = extract_tar_gz(&tar_bytes, dir.path()).unwrap();
        assert_eq!(server_path, dir.path().join("llama-server"));
        assert!(dir.path().join("libllama.so.1.1.0").is_file());
        assert_eq!(
            std::fs::read_link(dir.path().join("libllama.so.1")).unwrap(),
            std::path::Path::new("libllama.so.1.1.0")
        );
        assert_eq!(
            std::fs::read_link(dir.path().join("libllama.so")).unwrap(),
            std::path::Path::new("libllama.so.1")
        );
        // Traversal target `passwd` doesn't exist in bin_dir, so symlink is not created.
        assert!(dir.path().join("evil.so").symlink_metadata().is_err());
    }
}
