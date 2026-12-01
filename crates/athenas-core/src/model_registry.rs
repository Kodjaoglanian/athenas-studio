use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::errors::{AthenasError, Result};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    Gguf,
    Safetensors,
    PyTorch,
    Mlx,
    Onnx,
}

impl std::fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelFormat::Gguf => write!(f, "GGUF"),
            ModelFormat::Safetensors => write!(f, "safetensors"),
            ModelFormat::PyTorch => write!(f, "PyTorch"),
            ModelFormat::Mlx => write!(f, "MLX"),
            ModelFormat::Onnx => write!(f, "ONNX"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub repo_id: String,
    pub name: String,
    pub format: ModelFormat,
    pub file_path: PathBuf,
    pub file_size_bytes: u64,
    pub quantization: Option<String>,
    pub context_length: Option<u32>,
    pub architecture: Option<String>,
    pub huggingface_url: Option<String>,
    pub license: Option<String>,
    pub tags: Vec<String>,
    pub downloaded_at: chrono::DateTime<chrono::Utc>,
    pub last_used_at: Option<chrono::DateTime<chrono::Utc>>,
    /// Model category: "llm" (text generation), "whisper" (audio transcription),
    /// "clip" (vision), or None (unknown).
    #[serde(default)]
    pub category: Option<String>,
}

impl ModelInfo {
    pub fn file_size_gb(&self) -> f64 {
        self.file_size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn file_size_mb(&self) -> f64 {
        self.file_size_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn format_size(&self) -> String {
        let gb = self.file_size_gb();
        if gb >= 1.0 {
            format!("{:.2} GB", gb)
        } else {
            format!("{:.0} MB", self.file_size_mb())
        }
    }
}

impl std::fmt::Display for ModelInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "  Name:        {}", self.name)?;
        writeln!(f, "  Repo:        {}", self.repo_id)?;
        writeln!(f, "  Format:      {}", self.format)?;
        writeln!(f, "  Size:        {}", self.format_size())?;
        if let Some(q) = &self.quantization {
            writeln!(f, "  Quantization: {}", q)?;
        }
        if let Some(ctx) = self.context_length {
            writeln!(f, "  Context:     {}", ctx)?;
        }
        if let Some(arch) = &self.architecture {
            writeln!(f, "  Architecture: {}", arch)?;
        }
        if let Some(lic) = &self.license {
            writeln!(f, "  License:     {}", lic)?;
        }
        if !self.tags.is_empty() {
            writeln!(f, "  Tags:        {}", self.tags.join(", "))?;
        }
        writeln!(
            f,
            "  Downloaded:  {}",
            self.downloaded_at.format("%Y-%m-%d %H:%M")
        )?;
        if let Some(last) = self.last_used_at {
            writeln!(f, "  Last used:   {}", last.format("%Y-%m-%d %H:%M"))?;
        }
        Ok(())
    }
}

pub struct ModelRegistry {
    models_dir: PathBuf,
}

impl ModelRegistry {
    pub fn new(models_dir: PathBuf) -> Self {
        Self { models_dir }
    }

    pub fn models_dir(&self) -> &PathBuf {
        &self.models_dir
    }

    pub fn list_local_models(&self) -> Result<Vec<ModelInfo>> {
        let mut models = Vec::new();

        if !self.models_dir.exists() {
            return Ok(models);
        }

        scan_dir_for_models(&self.models_dir, &mut models)?;
        models.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(models)
    }

    /// List local `.gguf` files eligible as speculative-decoding draft models.
    /// Includes dedicated draft files (`dspark`, `dflash`, `eagle3`) first,
    /// followed by regular `.gguf` models sorted by size ascending (smaller
    /// models make better drafts). Excludes `mmproj` projectors.
    pub fn list_draft_models(&self) -> Result<Vec<ModelInfo>> {
        let mut models = Vec::new();
        if !self.models_dir.exists() {
            return Ok(models);
        }
        scan_dir_for_draft_models_inner(&self.models_dir, &mut models, 0)?;
        models.sort_by(|a, b| {
            let a_dedicated = is_draft_only_filename(&a.name.to_lowercase())
                || a.architecture
                    .as_deref()
                    .is_some_and(is_draft_only_architecture);
            let b_dedicated = is_draft_only_filename(&b.name.to_lowercase())
                || b.architecture
                    .as_deref()
                    .is_some_and(is_draft_only_architecture);
            b_dedicated
                .cmp(&a_dedicated)
                .then_with(|| a.file_size_bytes.cmp(&b.file_size_bytes))
                .then_with(|| a.name.cmp(&b.name))
        });
        Ok(models)
    }

    pub fn find_model(&self, id_or_name: &str) -> Result<ModelInfo> {
        let models = self.list_local_models()?;
        models
            .iter()
            .find(|m| m.id == id_or_name || m.name == id_or_name || m.repo_id == id_or_name)
            .cloned()
            .ok_or_else(|| AthenasError::ModelNotFound(id_or_name.to_string()))
    }

    pub fn try_model_dir(&self, repo_id: &str) -> Result<PathBuf> {
        let safe_repo = validate_repo_id(repo_id)?;
        Ok(self.models_dir.join(safe_repo))
    }

    pub fn try_model_path(&self, repo_id: &str, filename: &str) -> Result<PathBuf> {
        let dir = self.try_model_dir(repo_id)?;
        let rel = validate_rel_path(filename, "filename")?;
        Ok(dir.join(rel))
    }

    pub fn model_path(&self, repo_id: &str, filename: &str) -> PathBuf {
        if let Ok(path) = self.try_model_path(repo_id, filename) {
            return path;
        }
        let dir = self.model_dir(repo_id);
        let safe_file = sanitize_rel_path_fallback(filename);
        dir.join(safe_file)
    }

    pub fn model_dir(&self, repo_id: &str) -> PathBuf {
        if let Ok(dir) = self.try_model_dir(repo_id) {
            return dir;
        }
        let safe_repo = sanitize_repo_id_fallback(repo_id);
        self.models_dir.join(safe_repo)
    }

    pub fn remove_model(&self, id_or_name: &str) -> Result<()> {
        let model = self.find_model(id_or_name)?;
        if model.file_path.is_dir() {
            // ONNX model dir — remove the dir itself (a variant subdir must
            // not take sibling variants with it).
            std::fs::remove_dir_all(&model.file_path)?;
        } else {
            // Remove only the specific model file — never delete sibling models
            // in the same repo directory.
            std::fs::remove_file(&model.file_path)?;
        }
        // Clean up the parent repo directory only if it is now completely empty.
        if let Some(parent) = model.file_path.parent() {
            if parent != self.models_dir {
                let _ = std::fs::remove_dir(parent);
            }
        }
        Ok(())
    }

    pub fn disk_usage(&self) -> Result<u64> {
        let mut total = 0u64;
        if self.models_dir.exists() {
            total = dir_size(&self.models_dir);
        }
        Ok(total)
    }
}

const MAX_SCAN_DEPTH: usize = 8;
const MAX_GGUF_KV_COUNT: usize = 100_000;
const MAX_GGUF_BLOCK_COUNT: usize = 65_536;
const MAX_GGUF_SKIP_DEPTH: usize = 8;

fn validate_repo_id(repo_id: &str) -> Result<String> {
    if repo_id.is_empty()
        || repo_id.starts_with('/')
        || repo_id.starts_with('\\')
        || repo_id.contains('\\')
    {
        return Err(AthenasError::Config(format!("invalid repo_id: {repo_id}")));
    }
    let mut parts = Vec::new();
    for comp in Path::new(repo_id).components() {
        match comp {
            std::path::Component::Normal(c) => parts.push(c.to_string_lossy().into_owned()),
            _ => return Err(AthenasError::Config(format!("invalid repo_id: {repo_id}"))),
        }
    }
    if parts.is_empty() {
        return Err(AthenasError::Config(format!("invalid repo_id: {repo_id}")));
    }
    Ok(parts.join("__"))
}

fn validate_rel_path(rel: &str, label: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\\') {
        return Err(AthenasError::Config(format!("invalid {label}: {rel}")));
    }
    let mut out = PathBuf::new();
    for comp in Path::new(rel).components() {
        match comp {
            std::path::Component::Normal(c) => out.push(c),
            _ => return Err(AthenasError::Config(format!("invalid {label}: {rel}"))),
        }
    }
    if out.as_os_str().is_empty() {
        return Err(AthenasError::Config(format!("invalid {label}: {rel}")));
    }
    Ok(out)
}

fn sanitize_repo_id_fallback(repo_id: &str) -> String {
    let normalized = repo_id.replace('\\', "/");
    let parts: Vec<String> = Path::new(&normalized)
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        "_invalid".to_string()
    } else {
        parts.join("__")
    }
}

fn sanitize_rel_path_fallback(rel: &str) -> PathBuf {
    let normalized = rel.replace('\\', "/");
    let mut out = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        if let std::path::Component::Normal(c) = comp {
            out.push(c);
        }
    }
    if out.as_os_str().is_empty() {
        out.push("_invalid");
    }
    out
}

fn scan_dir_for_models(dir: &PathBuf, models: &mut Vec<ModelInfo>) -> Result<()> {
    scan_dir_for_models_inner(dir, models, 0)
}

fn scan_dir_for_models_inner(
    dir: &PathBuf,
    models: &mut Vec<ModelInfo>,
    depth: usize,
) -> Result<()> {
    if depth > MAX_SCAN_DEPTH {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(AthenasError::Io)?;

    for entry in entries {
        let entry = entry.map_err(AthenasError::Io)?;
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(_) => continue,
        };
        // Skip symlinks to prevent directory traversal loops.
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();

        if file_type.is_dir() {
            // An ONNX model is a *directory*: model.onnx + .onnx_data weights
            // + tokenizer.json + genai_config.json. Register the dir itself
            // and don't descend (variant subdirs of a repo still get scanned
            // because the parent dir has no .onnx of its own).
            if is_onnx_model_dir(&path) {
                match create_model_info_from_dir(&path) {
                    Ok(model) => models.push(model),
                    Err(e) => {
                        tracing::warn!("skipping ONNX dir {}: {e}", path.display());
                    }
                }
            } else {
                scan_dir_for_models_inner(&path, models, depth + 1)?;
            }
        } else if file_type.is_file() {
            if let Some(ext) = path.extension() {
                let filename_lower = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_lowercase();

                // Skip multimodal projector files — they are not standalone
                // models and will cause "unsupported model architecture: 'clip'"
                // errors if loaded directly. They should be loaded via --mmproj.
                let is_mmproj = filename_lower.contains("mmproj")
                    || filename_lower.contains("mmproj-")
                    || filename_lower.contains("-mmproj");

                // Skip speculative-decoding-only draft files (dspark/dflash/eagle3) —
                // they cannot run standalone and must be loaded via --model-draft.
                let is_draft_only_name = is_draft_only_filename(&filename_lower);

                if ext.eq_ignore_ascii_case("gguf") && !is_mmproj && !is_draft_only_name {
                    // Read GGUF metadata (architecture, context length, license)
                    let meta = read_gguf_metadata(&path);

                    if meta
                        .as_ref()
                        .and_then(|m| m.architecture.as_deref())
                        .is_some_and(is_draft_only_architecture)
                    {
                        continue;
                    }

                    // Categorize model based on architecture
                    let category = meta
                        .as_ref()
                        .and_then(|m| m.architecture.as_ref())
                        .map(|a| categorize_model(a));

                    let mut model = create_model_info_from_file(&path, ModelFormat::Gguf)?;
                    if let Some(meta) = meta {
                        model.architecture = meta.architecture;
                        model.context_length = meta.context_length;
                        model.license = meta.license;
                    }
                    model.category = category;
                    models.push(model);
                } else if ext.eq_ignore_ascii_case("safetensors") && !is_mmproj {
                    let model = create_model_info_from_file(&path, ModelFormat::Safetensors)?;
                    models.push(model);
                } else if ext.eq_ignore_ascii_case("onnx") && !is_mmproj {
                    // Standalone .onnx file (no sibling model dir claim — dirs are
                    // handled above and never reached here).
                    let model = create_model_info_from_file(&path, ModelFormat::Onnx)?;
                    models.push(model);
                }
            }
        }
    }

    Ok(())
}

fn scan_dir_for_draft_models_inner(
    dir: &PathBuf,
    models: &mut Vec<ModelInfo>,
    depth: usize,
) -> Result<()> {
    if depth >= MAX_SCAN_DEPTH {
        return Ok(());
    }
    let entries = std::fs::read_dir(dir).map_err(AthenasError::Io)?;
    for entry in entries {
        let entry = entry.map_err(AthenasError::Io)?;
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            scan_dir_for_draft_models_inner(&path, models, depth + 1)?;
        } else if ft.is_file() {
            if let Some(ext) = path.extension() {
                if !ext.eq_ignore_ascii_case("gguf") {
                    continue;
                }
                let lower = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_lowercase();
                if lower.contains("mmproj") {
                    continue;
                }
                let meta = read_gguf_metadata(&path);
                let mut model = create_model_info_from_file(&path, ModelFormat::Gguf)?;
                if let Some(meta) = meta {
                    model.architecture = meta.architecture;
                    model.context_length = meta.context_length;
                    model.license = meta.license;
                }
                models.push(model);
            }
        }
    }
    Ok(())
}

/// True if `dir` looks like an ONNX model directory: a `genai_config.json`
/// or at least one `.onnx` file directly inside it.
fn is_onnx_model_dir(dir: &PathBuf) -> bool {
    if dir.join("genai_config.json").is_file() {
        return true;
    }
    std::fs::read_dir(dir)
        .map(|entries| {
            entries.flatten().any(|e| {
                e.path()
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
            })
        })
        .unwrap_or(false)
}

/// True when `path` points to an ONNX model: either a standalone `.onnx`
/// file or a model directory (has `genai_config.json` or at least one
/// `.onnx` file). Used to resolve `BackendType::Auto` by model format.
pub fn is_onnx_model_path(path: &std::path::Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("onnx"));
    }
    path.is_dir() && is_onnx_model_dir(&path.to_path_buf())
}

/// Register an ONNX model directory as a single model. `file_path` points at
/// the directory; `file_size_bytes` is the recursive size (model + external
/// weights + tokenizer).
fn create_model_info_from_dir(dir: &PathBuf) -> Result<ModelInfo> {
    let dir_name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();
    // Two shapes: the repo dir itself is the model dir (`user__repo/` —
    // variant downloaded flat inside), or a variant subdir
    // (`user__repo/cpu-int4-rtn-block-32/`).
    let (repo_id, name) = if dir_name.contains("__") {
        (
            dir_name.replace("__", "/"),
            dir_name.split("__").nth(1).unwrap_or(&dir_name).to_string(),
        )
    } else {
        let repo = dir
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|s| s.replace("__", "/"))
            .unwrap_or_default();
        (repo, dir_name.clone())
    };

    let cfg = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    let genai = std::fs::read_to_string(dir.join("genai_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());

    let architecture = cfg
        .as_ref()
        .and_then(|v| {
            v["architectures"]
                .as_array()?
                .first()?
                .as_str()
                .map(String::from)
        })
        .or_else(|| {
            genai
                .as_ref()
                .and_then(|v| v["model"]["type"].as_str().map(String::from))
        });
    let context_length = cfg
        .as_ref()
        .and_then(|v| {
            v["max_position_embeddings"]
                .as_u64()
                .or_else(|| v["model"]["context_length"].as_u64())
        })
        .or_else(|| {
            genai
                .as_ref()
                .and_then(|v| v["model"]["context_length"].as_u64())
        })
        .map(|n| n as u32);

    let id = if repo_id.is_empty() {
        name.clone()
    } else {
        format!("{}/{}", repo_id, name)
    };
    let hf_url = if repo_id.is_empty() {
        None
    } else {
        Some(format!("https://huggingface.co/{}", repo_id))
    };

    Ok(ModelInfo {
        id,
        repo_id,
        name: name.clone(),
        format: ModelFormat::Onnx,
        file_path: dir.clone(),
        file_size_bytes: dir_size(dir),
        quantization: detect_quantization(&name),
        context_length,
        architecture: architecture.clone(),
        huggingface_url: hf_url,
        license: None,
        tags: Vec::new(),
        downloaded_at: chrono::Utc::now(),
        last_used_at: None,
        category: architecture.as_deref().map(categorize_model),
    })
}

/// Return whether a GGUF file name belongs to a dedicated speculative-decoding
/// draft model (DSpark, DFlash, EAGLE-3) that cannot run standalone.
pub fn is_draft_only_filename(filename_lower: &str) -> bool {
    filename_lower.starts_with("dspark-")
        || filename_lower.starts_with("dspark_")
        || filename_lower.contains("-dspark-")
        || filename_lower.contains("_dspark_")
        || filename_lower.starts_with("dflash-")
        || filename_lower.starts_with("dflash_")
        || filename_lower.contains("-dflash-")
        || filename_lower.contains("_dflash_")
        || filename_lower.starts_with("eagle3-")
        || filename_lower.starts_with("eagle3_")
}

/// Return whether a GGUF architecture is a dedicated speculative-decoding
/// draft architecture that requires a target model (`--model-draft`).
pub fn is_draft_only_architecture(arch: &str) -> bool {
    matches!(
        arch.to_ascii_lowercase().as_str(),
        "dflash" | "dflash2" | "dspark" | "eagle3"
    )
}

/// Sanitize and resolve a configured draft model setting:
/// - empty / `"none"` / `"off"` → `None` (disabled)
/// - `"auto"` → `Some("auto")` (opt-in sibling dspark/dflash/eagle3 detection)
/// - relative or absolute path → resolved path (with stray CR/LF stripped)
pub fn resolve_draft_model_path(raw: &str, models_dir: &Path) -> Option<String> {
    let cleaned = raw.replace(['\r', '\n'], "");
    let trimmed = cleaned.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("off")
    {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Some("auto".to_string());
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        Some(trimmed.to_string())
    } else {
        Some(models_dir.join(path).to_string_lossy().to_string())
    }
}

/// Return whether a GGUF architecture is a decision model (Clef and the
/// same family). These models answer `/v1/systemone` and do not compute
/// next-token logits.
pub fn is_decision_architecture(arch: &str) -> bool {
    matches!(arch.to_ascii_lowercase().as_str(), "clef")
}

/// Return whether a GGUF architecture is intended for embedding generation.
pub fn is_embedding_architecture(arch: &str) -> bool {
    let arch = arch.to_ascii_lowercase();
    matches!(
        arch.as_str(),
        "bert" | "gemma-embedding" | "gemma-embedding2"
    ) || arch.starts_with("nomic-bert")
        || arch.starts_with("jina-bert")
        || arch.starts_with("modernbert")
        || arch.starts_with("modern-bert")
}

/// Categorize a model based on its architecture string.
/// Returns "llm" for text generation models, "embedding" for embedding models,
/// "whisper" for audio transcription, etc.
fn categorize_model(arch: &str) -> String {
    let arch_lower = arch.to_lowercase();
    match arch_lower.as_str() {
        arch if is_embedding_architecture(arch) => "embedding".to_string(),
        arch if is_decision_architecture(arch) => "decision".to_string(),
        "whisper" => "whisper".to_string(),
        "t5" | "speech-t5" => "tts".to_string(),
        "tts" | "vits" | "bark" | "clvp" => "tts".to_string(),
        "diffusion" => "diffusion".to_string(),
        // All other architectures are text LLMs (llama, mistral, qwen, etc.)
        _ => "llm".to_string(),
    }
}

/// Metadata extracted from a GGUF file header.
#[derive(Debug, Default)]
pub struct GgufMetadata {
    pub architecture: Option<String>,
    pub context_length: Option<u32>,
    pub license: Option<String>,
    pub name: Option<String>,
}

/// Read metadata fields from a GGUF file header.
/// Returns None if the file can't be parsed.
pub fn read_gguf_metadata(path: &Path) -> Option<GgufMetadata> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = std::io::BufReader::new(file);

    // GGUF magic: "GGUF" = 0x46554747 (little-endian)
    let magic: u32 = read_u32(&mut reader)?;
    if magic != 0x46554747 {
        return None;
    }

    let version: u32 = read_u32(&mut reader)?;

    // GGUF v2+ uses u64 counts; v1 used u32.
    let kv_count = if version >= 2 {
        let _tensor_count: u64 = read_u64(&mut reader)?;
        let count = read_u64(&mut reader)?;
        if count > MAX_GGUF_KV_COUNT as u64 {
            return None;
        }
        count as usize
    } else {
        let _tensor_count: u32 = read_u32(&mut reader)?;
        let count = read_u32(&mut reader)? as usize;
        if count > MAX_GGUF_KV_COUNT {
            return None;
        }
        count
    };
    parse_gguf_metadata(&mut reader, kv_count, version)
}

fn parse_gguf_metadata<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    kv_count: usize,
    version: u32,
) -> Option<GgufMetadata> {
    let mut meta = GgufMetadata::default();
    // Context length keys are per-architecture (e.g. "llama.context_length")
    // and may appear before general.architecture — collect them all.
    let mut ctx_lengths: std::collections::HashMap<String, u32> = std::collections::HashMap::new();

    for _ in 0..kv_count {
        // Read key (gguf string: u64 length + bytes)
        let key = read_gguf_string(reader, version)?;

        // Read value type (u32)
        let value_type: u32 = read_u32(reader)?;

        match key.as_str() {
            "general.architecture" if value_type == 8 => {
                meta.architecture = read_gguf_string(reader, version);
            }
            "general.license" if value_type == 8 => {
                meta.license = read_gguf_string(reader, version);
            }
            "general.name" if value_type == 8 => {
                meta.name = read_gguf_string(reader, version);
            }
            "general.context_length" if value_type == 4 => {
                meta.context_length = Some(read_u32(reader)?);
            }
            _ if key.ends_with(".context_length") && value_type == 4 => {
                ctx_lengths.insert(key, read_u32(reader)?);
            }
            _ => {
                // Skip the value based on its type
                skip_gguf_value(reader, value_type, version, 0)?;
            }
        }
    }

    // Prefer the architecture-specific context length
    if meta.context_length.is_none() {
        if let Some(ref arch) = meta.architecture {
            meta.context_length = ctx_lengths
                .get(&format!("{}.context_length", arch))
                .copied();
        }
        if meta.context_length.is_none() {
            meta.context_length = ctx_lengths.values().next().copied();
        }
    }

    Some(meta)
}

fn read_u32(reader: &mut impl std::io::Read) -> Option<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).ok()?;
    Some(u32::from_le_bytes(buf))
}

fn read_u64(reader: &mut impl std::io::Read) -> Option<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

fn read_gguf_string(reader: &mut impl std::io::Read, version: u32) -> Option<String> {
    let len = if version >= 2 {
        read_u64(reader)?
    } else {
        read_u32(reader)? as u64
    };
    if len > 1_000_000 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    reader.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn skip_gguf_value<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    value_type: u32,
    version: u32,
    depth: usize,
) -> Option<()> {
    if depth > MAX_GGUF_SKIP_DEPTH {
        return None;
    }
    match value_type {
        0 => {
            reader.read_exact(&mut [0u8; 1]).ok()?;
        } // UINT8
        1 => {
            reader.read_exact(&mut [0u8; 1]).ok()?;
        } // INT8
        2 => {
            reader.read_exact(&mut [0u8; 2]).ok()?;
        } // UINT16
        3 => {
            reader.read_exact(&mut [0u8; 2]).ok()?;
        } // INT16
        4 => {
            reader.read_exact(&mut [0u8; 4]).ok()?;
        } // UINT32
        5 => {
            reader.read_exact(&mut [0u8; 4]).ok()?;
        } // INT32
        6 => {
            reader.read_exact(&mut [0u8; 4]).ok()?;
        } // FLOAT32
        7 => {
            reader.read_exact(&mut [0u8; 1]).ok()?;
        } // BOOL
        8 => {
            // STRING
            let _ = read_gguf_string(reader, version)?;
        }
        9 => {
            // ARRAY
            let elem_type: u32 = read_u32(reader)?;
            let len = if version >= 2 {
                read_u64(reader)?
            } else {
                read_u32(reader)? as u64
            };
            if len > 10_000_000 {
                return None;
            }
            for _ in 0..len {
                skip_gguf_value(reader, elem_type, version, depth + 1)?;
            }
        }
        10 => {
            reader.read_exact(&mut [0u8; 8]).ok()?;
        } // UINT64
        11 => {
            reader.read_exact(&mut [0u8; 8]).ok()?;
        } // INT64
        12 => {
            reader.read_exact(&mut [0u8; 8]).ok()?;
        } // FLOAT64
        _ => {
            // Unknown type — can't skip reliably
            return None;
        }
    }
    Some(())
}

/// Structural validation of a GGUF file before handing it to llama.cpp.
///
/// Stream-reads the header (metadata KV + tensor info section) and checks:
/// - the tensor info section is fully readable (truncated header)
/// - for non-split files, every declared layer `0..block_count` (excluding
///   optional MTP/nextn tail layers) has at least one `blk.{i}.*`,
///   `enc.blk.{i}.*`, or `dec.blk.{i}.*` tensor
/// - file size covers the largest declared tensor extent (truncated weights)
///
/// Intentionally avoids requiring a single hardcoded tensor name such as
/// `blk.{i}.attn_norm.weight` on every layer, because valid hybrid and
/// non-standard architectures (`inkling2`/`inkling2_loop`, `nemotron_h`,
/// `deci`, `jamba`, `lfm2`, `qwen3next`, `mamba`, `rwkv`, etc.) legitimately
/// use per-projection norms (`attn_q_inp_norm`), SSM norms (`ssm_norm`), or
/// FFN-only/non-attention layers.
///
/// Returns Ok when the file is fine or when there's not enough info to judge
/// (unknown arch, no block_count) — llama.cpp stays the final arbiter.
pub fn validate_gguf(path: &std::path::Path) -> std::result::Result<(), String> {
    use std::io::Read;

    fn r_u16(r: &mut impl Read) -> Option<u16> {
        let mut b = [0u8; 2];
        r.read_exact(&mut b).ok()?;
        Some(u16::from_le_bytes(b))
    }
    fn r_u32(r: &mut impl Read) -> Option<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }
    fn r_u64(r: &mut impl Read) -> Option<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }
    fn r_string(r: &mut impl Read, big: bool) -> Option<String> {
        let len = if big { r_u64(r)? } else { r_u32(r)? as u64 };
        if len > 16_000_000 {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        r.read_exact(&mut buf).ok()?;
        String::from_utf8(buf).ok()
    }
    fn skip_value(r: &mut impl Read, vtype: u32, big: bool, depth: usize) -> Option<()> {
        if depth > MAX_GGUF_SKIP_DEPTH {
            return None;
        }
        match vtype {
            0 | 1 | 7 => r.read_exact(&mut [0u8; 1]).ok()?,
            2 | 3 => r.read_exact(&mut [0u8; 2]).ok()?,
            4..=6 => r.read_exact(&mut [0u8; 4]).ok()?,
            8 => {
                r_string(r, big)?;
            }
            9 => {
                let elem = r_u32(r)?;
                let len = if big { r_u64(r)? } else { r_u32(r)? as u64 };
                if len > 100_000_000 {
                    return None;
                }
                for _ in 0..len {
                    skip_value(r, elem, big, depth + 1)?;
                }
            }
            10..=12 => r.read_exact(&mut [0u8; 8]).ok()?,
            _ => return None,
        }
        Some(())
    }

    let file = std::fs::File::open(path).map_err(|e| format!("cannot open: {e}"))?;
    let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut r = std::io::BufReader::new(file);

    let corrupt = |what: &str| {
        format!(
            "GGUF file is truncated or corrupt ({what}); re-download it: {}",
            path.display()
        )
    };

    if r_u32(&mut r).ok_or_else(|| corrupt("no magic"))? != 0x46554747 {
        return Err(format!("not a GGUF file: {}", path.display()));
    }
    let version = r_u32(&mut r).ok_or_else(|| corrupt("no version"))?;
    // v2+ uses u64 counts/string lengths; v1 is ancient — skip validation.
    if version < 2 {
        return Ok(());
    }
    let tensor_count = r_u64(&mut r).ok_or_else(|| corrupt("no tensor count"))?;
    let kv_count = r_u64(&mut r).ok_or_else(|| corrupt("no metadata count"))?;
    if kv_count > 100_000 {
        return Err(corrupt("absurd metadata count"));
    }

    let mut arch = String::new();
    let mut alignment = 32u64;
    let mut nextn_layers = 0u32;
    let mut split_count = 1u32;
    let mut block_counts: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    for _ in 0..kv_count {
        let key = r_string(&mut r, true).ok_or_else(|| corrupt("bad metadata key"))?;
        let vtype = r_u32(&mut r).ok_or_else(|| corrupt("bad metadata value type"))?;
        if key == "general.architecture" && vtype == 8 {
            arch = r_string(&mut r, true).ok_or_else(|| corrupt("bad architecture"))?;
        } else if key == "general.alignment" && vtype == 4 {
            alignment = r_u32(&mut r).unwrap_or(32).max(1) as u64;
        } else if key == "split.count" && vtype == 2 {
            split_count = r_u16(&mut r).unwrap_or(1) as u32;
        } else if key == "split.count" && vtype == 4 {
            split_count = r_u32(&mut r).unwrap_or(1);
        } else if key.ends_with(".block_count") && vtype == 4 {
            block_counts.insert(key, r_u32(&mut r).unwrap_or(0));
        } else if key.ends_with(".nextn_predict_layers") && vtype == 4 {
            nextn_layers = r_u32(&mut r).unwrap_or(0);
        } else {
            skip_value(&mut r, vtype, true, 0).ok_or_else(|| corrupt("bad metadata value"))?;
        }
    }
    let block_count = block_counts
        .get(&format!("{}.block_count", arch))
        .copied()
        .or_else(|| block_counts.values().next().copied())
        .unwrap_or(0) as usize;
    if block_count > MAX_GGUF_BLOCK_COUNT {
        return Err(corrupt("absurd block_count"));
    }
    // MTP/nextn layers are counted in block_count but converters may omit
    // their tensors (e.g. qwen35: block_count=33 with only blk.0..31
    // written — llama.cpp #26916/#24737). Only the trunk is required.
    // Split GGUFs distribute layers across shards, so per-layer completeness
    // cannot be verified from a single shard.
    let check_layers = split_count <= 1;
    let required_layers = if check_layers {
        block_count.saturating_sub(nextn_layers as usize)
    } else {
        0
    };

    // Tensor infos: name, n_dims, dims[n_dims], dtype, offset.
    let mut layer_found = vec![false; required_layers];
    let mut max_end = 0u64;
    for t in 0..tensor_count {
        let name = r_string(&mut r, true)
            .ok_or_else(|| corrupt(&format!("tensor info cut at {t}/{tensor_count}")))?;
        let n_dims = r_u32(&mut r).ok_or_else(|| corrupt("tensor dims cut"))?;
        if n_dims == 0 || n_dims > 8 {
            return Err(corrupt("absurd tensor dims"));
        }
        let mut elements = 1u64;
        for _ in 0..n_dims {
            elements = elements.saturating_mul(r_u64(&mut r).ok_or_else(|| corrupt("dims cut"))?);
        }
        let dtype = r_u32(&mut r).ok_or_else(|| corrupt("dtype cut"))?;
        let offset = r_u64(&mut r).ok_or_else(|| corrupt("offset cut"))?;

        let layer_rest = name
            .strip_prefix("blk.")
            .or_else(|| name.strip_prefix("enc.blk."))
            .or_else(|| name.strip_prefix("dec.blk."));
        if let Some(rest) = layer_rest {
            if let Some(idx) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok()) {
                if idx < required_layers {
                    layer_found[idx] = true;
                }
            }
        }
        if let Some(nbytes) = ggml_type_nbytes(dtype, elements) {
            max_end = max_end.max(offset.saturating_add(nbytes));
        } else if elements > 0 {
            // Unknown/newer quant type: we don't know the exact byte size,
            // but at least the tensor's starting offset must lie inside the file.
            max_end = max_end.max(offset.saturating_add(1));
        }
    }

    // Tensor data begins at the alignment boundary after the tensor infos.
    let header_end = {
        use std::io::Seek;
        r.stream_position()
            .map_err(|_| corrupt("cannot compute header size"))?
    };
    let data_start = header_end.div_ceil(alignment) * alignment;

    if required_layers > 0 {
        let missing: Vec<usize> = (0..required_layers).filter(|i| !layer_found[*i]).collect();
        if !missing.is_empty() {
            return Err(format!(
                "GGUF declares {} layers but has no tensors for layer blk.{} — \
                 the file is truncated or corrupt; re-download it: {}",
                block_count,
                missing[0],
                path.display()
            ));
        }
    }

    if max_end > 0 {
        let expected = data_start.saturating_add(max_end);
        if file_size < expected {
            return Err(format!(
                "GGUF weights are truncated: tensors require {} bytes but file has {} — \
                 re-download it: {}",
                expected,
                file_size,
                path.display()
            ));
        }
    }

    Ok(())
}

/// Repair a GGUF whose converter declared MTP/nextn layers in
/// `block_count` but never wrote their tensors (qwen35/qwen3next:
/// `block_count=33`, `nextn_predict_layers=1`, tensors only for
/// `blk.0..31` — llama.cpp #26916/#24737).
///
/// When detected, patches the file in place:
/// - `{arch}.block_count` → `block_count - nextn`
/// - `{arch}.nextn_predict_layers` → 0
/// - any `{arch}.*` array KV whose length equals the old block_count
///   (per-layer arrays like `attention.recurrent_layers`) has its key
///   renamed so the loader ignores it and uses its computed fallback.
///
/// Returns Ok(true) when the file was patched. No-ops (Ok(false)) when
/// MTP tensors exist, nextn is 0, or the layout doesn't match.
pub fn fix_gguf_phantom_mtp(path: &std::path::Path) -> std::result::Result<bool, String> {
    use std::io::{Read, Seek, SeekFrom, Write};

    // Read wrapper that tracks the logical stream position so we can
    // record byte offsets of values to patch in place.
    struct Pos<R: Read> {
        inner: R,
        pos: u64,
    }
    impl<R: Read> Read for Pos<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.pos += n as u64;
            Ok(n)
        }
    }
    impl<R: Read> Pos<R> {
        fn r_u32(&mut self) -> Option<u32> {
            let mut b = [0u8; 4];
            self.read_exact(&mut b).ok()?;
            Some(u32::from_le_bytes(b))
        }
        fn r_u64(&mut self) -> Option<u64> {
            let mut b = [0u8; 8];
            self.read_exact(&mut b).ok()?;
            Some(u64::from_le_bytes(b))
        }
        /// Returns (offset of the string's first byte, string)
        fn r_string(&mut self) -> Option<(u64, String)> {
            let len = self.r_u64()?;
            if len > 16_000_000 {
                return None;
            }
            let off = self.pos;
            let mut buf = vec![0u8; len as usize];
            self.read_exact(&mut buf).ok()?;
            String::from_utf8(buf).ok().map(|s| (off, s))
        }
        fn skip_value(&mut self, vt: u32, depth: usize) -> Option<()> {
            if depth > MAX_GGUF_SKIP_DEPTH {
                return None;
            }
            match vt {
                0 | 1 | 7 => self.read_exact(&mut [0u8; 1]).ok()?,
                2 | 3 => self.read_exact(&mut [0u8; 2]).ok()?,
                4..=6 => self.read_exact(&mut [0u8; 4]).ok()?,
                8 => {
                    self.r_string()?;
                }
                9 => {
                    let elem = self.r_u32()?;
                    let len = self.r_u64()?;
                    if len > 100_000_000 {
                        return None;
                    }
                    for _ in 0..len {
                        self.skip_value(elem, depth + 1)?;
                    }
                }
                10..=12 => self.read_exact(&mut [0u8; 8]).ok()?,
                _ => return None,
            }
            Some(())
        }
    }

    let file = std::fs::File::open(path).map_err(|e| format!("cannot open: {e}"))?;
    let mut r = Pos {
        inner: std::io::BufReader::new(file),
        pos: 0,
    };

    let bad = |w: &str| format!("cannot inspect GGUF ({w}): {}", path.display());

    if r.r_u32().ok_or_else(|| bad("no magic"))? != 0x46554747 {
        return Ok(false);
    }
    if r.r_u32().ok_or_else(|| bad("no version"))? < 2 {
        return Ok(false);
    }
    let tensor_count = r.r_u64().ok_or_else(|| bad("no tensor count"))?;
    let kv_count = r.r_u64().ok_or_else(|| bad("no kv count"))?;
    if kv_count > MAX_GGUF_KV_COUNT as u64 {
        return Ok(false);
    }

    let mut arch = String::new();
    let mut block_counts: std::collections::HashMap<String, (u64, u32)> =
        std::collections::HashMap::new();
    let mut nextns: std::collections::HashMap<String, (u64, u32)> =
        std::collections::HashMap::new();
    // (key_byte_off, key, array_len) for every arch-scoped array —
    // resolved after the loop once block_count is known.
    let mut arrays: Vec<(u64, String, u64)> = Vec::new();

    for _ in 0..kv_count {
        let (key_off, key) = r.r_string().ok_or_else(|| bad("bad key"))?;
        let vtype = r.r_u32().ok_or_else(|| bad("bad vtype"))?;
        let val_off = r.pos;
        match key.as_str() {
            "general.architecture" if vtype == 8 => {
                arch = r.r_string().ok_or_else(|| bad("bad arch"))?.1;
            }
            _ if key.ends_with(".block_count") && vtype == 4 => {
                let val = r.r_u32().ok_or_else(|| bad("bad block_count"))?;
                block_counts.insert(key, (val_off, val));
            }
            _ if key.ends_with(".nextn_predict_layers") && vtype == 4 => {
                let val = r.r_u32().ok_or_else(|| bad("bad nextn"))?;
                nextns.insert(key, (val_off, val));
            }
            _ if vtype == 9 => {
                let elem = r.r_u32().ok_or_else(|| bad("bad array type"))?;
                let len = r.r_u64().ok_or_else(|| bad("bad array len"))?;
                if len > 100_000_000 {
                    return Ok(false);
                }
                arrays.push((key_off, key, len));
                for _ in 0..len {
                    r.skip_value(elem, 1).ok_or_else(|| bad("bad array elem"))?;
                }
            }
            _ => {
                r.skip_value(vtype, 0).ok_or_else(|| bad("bad value"))?;
            }
        }
    }

    let (block_count_off, block_count) = if !arch.is_empty() {
        block_counts
            .get(&format!("{arch}.block_count"))
            .copied()
            .or_else(|| block_counts.values().next().copied())
            .map(|(off, v)| (Some(off), v))
            .unwrap_or((None, 0))
    } else {
        block_counts
            .values()
            .next()
            .copied()
            .map(|(off, v)| (Some(off), v))
            .unwrap_or((None, 0))
    };
    let (nextn_off, nextn) = if !arch.is_empty() {
        nextns
            .get(&format!("{arch}.nextn_predict_layers"))
            .copied()
            .or_else(|| nextns.values().next().copied())
            .map(|(off, v)| (Some(off), v))
            .unwrap_or((None, 0))
    } else {
        nextns
            .values()
            .next()
            .copied()
            .map(|(off, v)| (Some(off), v))
            .unwrap_or((None, 0))
    };

    if nextn == 0 || nextn > block_count {
        return Ok(false);
    }
    let required = block_count - nextn;

    // Scan tensor infos: collect which blk.{i} layers have tensors.
    let mut layers = std::collections::HashSet::new();
    for _ in 0..tensor_count {
        let (_off, name) = match r.r_string() {
            Some(v) => v,
            None => return Ok(false), // truncated header — validate_gguf reports it
        };
        let n_dims = r.r_u32().ok_or_else(|| bad("bad dims"))?;
        for _ in 0..n_dims {
            r.r_u64().ok_or_else(|| bad("dims cut"))?;
        }
        r.r_u32().ok_or_else(|| bad("dtype cut"))?;
        r.r_u64().ok_or_else(|| bad("offset cut"))?;
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some(idx) = rest.split('.').next().and_then(|s| s.parse::<u32>().ok()) {
                layers.insert(idx);
            }
        }
    }

    // Patch only when the trunk is complete and *no* MTP-layer tensors
    // exist — the classic converter quirk. Present MTP tensors mean the
    // file is legit and llama.cpp can load it as-is.
    let trunk_ok = (0..required).all(|i| layers.contains(&i));
    let mtp_present = (required..block_count).any(|i| layers.contains(&i));
    if !trunk_ok || mtp_present {
        return Ok(false);
    }

    // Rename arch-scoped arrays whose length still counts the MTP layers.
    let prefix = format!("{}.", arch);
    let renames: Vec<(u64, u8)> = arrays
        .iter()
        .filter(|(_, k, len)| {
            !arch.is_empty() && k.starts_with(&prefix) && *len == block_count as u64
        })
        .map(|(off, k, _)| {
            let first = k.as_bytes().first().copied().unwrap_or(b'a');
            let replacement = if first == b'x' { b'z' } else { b'x' };
            (*off, replacement)
        })
        .collect();

    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("cannot open for writing: {e}"))?;
    if let Some(off) = block_count_off {
        f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        f.write_all(&required.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    if let Some(off) = nextn_off {
        f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        f.write_all(&0u32.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    for (off, replacement) in renames {
        f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        f.write_all(&[replacement]).map_err(|e| e.to_string())?;
    }
    f.flush().map_err(|e| e.to_string())?;
    Ok(true)
}

/// Byte size of `elements` values in a GGML tensor type. None for unknown
/// types (newer quants) — callers must not fail on None.
fn ggml_type_nbytes(dtype: u32, elements: u64) -> Option<u64> {
    // (block_size, type_bytes): nbytes = ceil(elements / bs) * es.
    let (bs, es): (u64, u64) = match dtype {
        0 => (1, 4),          // F32
        1 => (1, 2),          // F16
        2 => (32, 18),        // Q4_0
        3 => (32, 20),        // Q4_1
        6 => (32, 22),        // Q5_0
        7 => (32, 24),        // Q5_1
        8 => (32, 34),        // Q8_0
        9 => (32, 40),        // Q8_1
        10 => (256, 84),      // Q2_K
        11 => (256, 110),     // Q3_K
        12 => (256, 144),     // Q4_K
        13 => (256, 176),     // Q5_K
        14 => (256, 210),     // Q6_K
        15 => (256, 292),     // Q8_K
        16 => (256, 66),      // IQ2_XXS
        17 => (256, 74),      // IQ2_XS
        18 => (256, 98),      // IQ3_XXS
        19 => (256, 50),      // IQ1_S
        20 => (32, 18),       // IQ4_NL
        21 => (256, 110),     // IQ3_S
        22 => (256, 82),      // IQ2_S
        23 => (256, 136),     // IQ4_XS
        24 => (1, 1),         // I8
        25 => (1, 2),         // I16
        26 => (1, 4),         // I32
        27 => (1, 8),         // I64
        28 => (1, 8),         // F64
        29 => (256, 56),      // IQ1_M
        30 => (1, 2),         // BF16
        31..=33 => (32, 18),  // Q4_0_4_4 / Q4_0_4_8 / Q4_0_8_8
        34 => (256, 54),      // TQ1_0
        35 => (256, 66),      // TQ2_0
        36..=38 => (256, 82), // IQ4_NL_4_4/4_8/8_8 (approx IQ2_S-size)
        39 => (32, 17),       // MXFP4
        _ => return None,
    };
    Some(elements.div_ceil(bs).saturating_mul(es))
}

fn create_model_info_from_file(path: &PathBuf, format: ModelFormat) -> Result<ModelInfo> {
    let metadata = std::fs::metadata(path)?;
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();

    let repo_id = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map(|s| s.replace("__", "/"))
        .unwrap_or_default();

    let quantization = detect_quantization(&filename);
    let id = format!("{}/{}", repo_id, filename);
    let hf_url = format!("https://huggingface.co/{}", repo_id);

    Ok(ModelInfo {
        id,
        repo_id,
        name: filename,
        format,
        file_path: path.clone(),
        file_size_bytes: metadata.len(),
        quantization,
        context_length: None,
        architecture: None,
        huggingface_url: Some(hf_url),
        license: None,
        tags: Vec::new(),
        downloaded_at: chrono::Utc::now(),
        last_used_at: None,
        category: None,
    })
}

fn detect_quantization(filename: &str) -> Option<String> {
    let lower = filename.to_lowercase();
    // Ordered most-specific first: "uint4"/"uint8" before "int4"/"int8" and
    // "bf16"/"fp16"/"fp32" before "f16"/"f32" — the shorts are substrings of
    // the longs.
    let quants = [
        "q4f16", "q4f32", "q8_0_k", "q8_0", "q7_0", "q6_0", "q5_1", "q5_0", "q4_1", "q4_0",
        "q4_k_m", "q4_k_s", "q3_k_m", "q3_k_s", "q3_k_l", "q2_k", "q1_0", "uint4", "uint8", "int4",
        "int8", "iq4_xs", "iq3_xs", "q6_k", "q5_k_m", "q5_k_s", "rtn", "awq", "gptq", "fp16",
        "bf16", "fp32", "f16", "f32",
    ];

    for q in &quants {
        if lower.contains(q) {
            return Some(q.to_uppercase());
        }
    }
    None
}

/// Recursive size in bytes of a file or directory (ONNX models are dirs).
pub fn dir_size(path: &PathBuf) -> u64 {
    dir_size_inner(path, 0)
}

fn dir_size_inner(path: &PathBuf, depth: usize) -> u64 {
    if depth > MAX_SCAN_DEPTH {
        return 0;
    }
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let file_type = match entry.file_type() {
                Ok(ft) => ft,
                Err(_) => continue,
            };
            if file_type.is_symlink() {
                continue;
            }
            let path = entry.path();
            if file_type.is_dir() {
                total = total.saturating_add(dir_size_inner(&path, depth + 1));
            } else if let Ok(meta) = entry.metadata() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_detection() {
        assert_eq!(
            detect_quantization("model-Q4_K_M.gguf"),
            Some("Q4_K_M".to_string())
        );
        assert_eq!(
            detect_quantization("llama-3.2-3b-instruct-q8_0.gguf"),
            Some("Q8_0".to_string())
        );
        assert_eq!(
            detect_quantization("model-f16.gguf"),
            Some("F16".to_string())
        );
        assert_eq!(detect_quantization("model.gguf"), None);
    }

    #[test]
    fn categorize_whisper_vs_llm() {
        assert_eq!(categorize_model("whisper"), "whisper");
        assert_eq!(categorize_model("llama"), "llm");
        assert_eq!(categorize_model("qwen2"), "llm");
        assert_eq!(categorize_model("t5"), "tts");
        assert_eq!(categorize_model("gemma-embedding"), "embedding");
        assert_eq!(categorize_model("gemma-embedding2"), "embedding");
        assert_eq!(categorize_model("BERT"), "embedding");
        assert_eq!(categorize_model("jina-bert-v2"), "embedding");
        assert_eq!(categorize_model("modern-bert"), "embedding");
        assert_eq!(categorize_model("nomic-bert-moe"), "embedding");
    }

    /// Build a minimal GGUF v3 header with metadata KV pairs for testing.
    fn write_test_gguf(dir: &std::path::Path, name: &str, kvs: &[(&str, u32, &[u8])]) -> PathBuf {
        use std::io::Write;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF"); // magic
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes()); // kv_count
        for (key, vtype, val) in kvs {
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            buf.extend_from_slice(&vtype.to_le_bytes());
            buf.extend_from_slice(val);
        }
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&buf).unwrap();
        path
    }

    fn gguf_string(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&(s.len() as u64).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
        v
    }

    #[test]
    fn gguf_metadata_parsing() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let kvs: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gguf_string("llama")),
            ("general.license".into(), 8, gguf_string("apache-2.0")),
            ("general.name".into(), 8, gguf_string("Test Model")),
            (
                "llama.context_length".into(),
                4,
                8192u32.to_le_bytes().to_vec(),
            ),
        ];
        let kv_refs: Vec<(&str, u32, &[u8])> = kvs
            .iter()
            .map(|(k, t, v)| (k.as_str(), *t, v.as_slice()))
            .collect();

        let path = write_test_gguf(&dir, "test.gguf", &kv_refs);
        let meta = read_gguf_metadata(&path).unwrap();
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.license.as_deref(), Some("apache-2.0"));
        assert_eq!(meta.name.as_deref(), Some("Test Model"));
        assert_eq!(meta.context_length, Some(8192));
    }

    #[test]
    fn embedding_gemma_metadata_parsing() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let kvs: Vec<(String, u32, Vec<u8>)> = vec![
            (
                "general.architecture".into(),
                8,
                gguf_string("gemma-embedding"),
            ),
            (
                "gemma-embedding.context_length".into(),
                4,
                2048u32.to_le_bytes().to_vec(),
            ),
        ];
        let kv_refs: Vec<(&str, u32, &[u8])> = kvs
            .iter()
            .map(|(k, t, v)| (k.as_str(), *t, v.as_slice()))
            .collect();

        let path = write_test_gguf(&dir, "embeddinggemma.gguf", &kv_refs);
        let meta = read_gguf_metadata(&path).unwrap();
        assert_eq!(meta.architecture.as_deref(), Some("gemma-embedding"));
        assert_eq!(meta.context_length, Some(2048));
        assert!(is_embedding_architecture(
            meta.architecture.as_deref().unwrap()
        ));
    }

    #[test]
    fn embedding_gemma2_metadata_parsing() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let kvs: Vec<(String, u32, Vec<u8>)> = vec![
            (
                "general.architecture".into(),
                8,
                gguf_string("gemma-embedding2"),
            ),
            (
                "gemma-embedding2.context_length".into(),
                4,
                262_144u32.to_le_bytes().to_vec(),
            ),
        ];
        let kv_refs: Vec<(&str, u32, &[u8])> = kvs
            .iter()
            .map(|(k, t, v)| (k.as_str(), *t, v.as_slice()))
            .collect();

        let path = write_test_gguf(&dir, "embeddinggemma2.gguf", &kv_refs);
        let meta = read_gguf_metadata(&path).unwrap();
        assert_eq!(meta.architecture.as_deref(), Some("gemma-embedding2"));
        assert_eq!(meta.context_length, Some(262_144));
        assert!(is_embedding_architecture(
            meta.architecture.as_deref().unwrap()
        ));
    }

    #[test]
    fn clef_is_a_decision_architecture() {
        assert!(is_decision_architecture("clef"));
        assert!(is_decision_architecture("CLEF"));
        assert!(!is_decision_architecture("gemma"));
        assert!(!is_decision_architecture("whisper"));
        assert_eq!(categorize_model("clef"), "decision");
    }

    #[test]
    fn gguf_metadata_parsing_streams_past_large_values() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut large_array = Vec::with_capacity(70_012);
        large_array.extend_from_slice(&0u32.to_le_bytes());
        large_array.extend_from_slice(&70_000u64.to_le_bytes());
        large_array.resize(70_012, 0);
        let kvs: Vec<(String, u32, Vec<u8>)> = vec![
            (
                "general.architecture".into(),
                8,
                gguf_string("gemma-embedding"),
            ),
            ("tokenizer.ggml.tokens".into(), 9, large_array),
            (
                "gemma-embedding.context_length".into(),
                4,
                2048u32.to_le_bytes().to_vec(),
            ),
        ];
        let kv_refs: Vec<(&str, u32, &[u8])> = kvs
            .iter()
            .map(|(k, t, v)| (k.as_str(), *t, v.as_slice()))
            .collect();

        let path = write_test_gguf(&dir, "large-metadata.gguf", &kv_refs);
        let meta = read_gguf_metadata(&path).unwrap();
        assert_eq!(meta.architecture.as_deref(), Some("gemma-embedding"));
        assert_eq!(meta.context_length, Some(2048));
    }

    #[test]
    fn onnx_dir_detection() {
        let root = std::env::temp_dir().join(format!("athenas-onnx-test-{}", uuid::Uuid::new_v4()));
        let repo = root.join("onnx-community__TinyLlama-ONNX");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::write(repo.join("model.onnx"), b"onnx").unwrap();
        std::fs::write(repo.join("model.onnx_data"), b"weights").unwrap();
        std::fs::write(repo.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(
            repo.join("genai_config.json"),
            r#"{"model":{"type":"llama"}}"#,
        )
        .unwrap();
        std::fs::write(
            repo.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"],"max_position_embeddings":2048}"#,
        )
        .unwrap();

        let reg = ModelRegistry::new(root.clone());
        let models = reg.list_local_models().unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.format, ModelFormat::Onnx);
        assert!(m.file_path.is_dir());
        assert_eq!(m.repo_id, "onnx-community/TinyLlama-ONNX");
        assert_eq!(m.name, "TinyLlama-ONNX");
        assert_eq!(m.architecture.as_deref(), Some("LlamaForCausalLM"));
        assert_eq!(m.context_length, Some(2048));
        assert!(m.file_size_bytes >= 11); // model.onnx + onnx_data + jsons
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn onnx_variant_subdir_detection() {
        let root = std::env::temp_dir().join(format!("athenas-onnx-test-{}", uuid::Uuid::new_v4()));
        let variant = root
            .join("onnx-community__M-ONNX")
            .join("cpu-int4-rtn-block-32");
        std::fs::create_dir_all(&variant).unwrap();
        std::fs::write(variant.join("model.onnx"), b"onnx").unwrap();
        std::fs::write(variant.join("tokenizer.json"), b"{}").unwrap();

        let reg = ModelRegistry::new(root.clone());
        let models = reg.list_local_models().unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.format, ModelFormat::Onnx);
        assert_eq!(m.name, "cpu-int4-rtn-block-32");
        assert_eq!(m.repo_id, "onnx-community/M-ONNX");
        assert_eq!(m.quantization.as_deref(), Some("INT4"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn onnx_standalone_file_and_data_skip() {
        let root = std::env::temp_dir().join(format!("athenas-onnx-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("embedder.onnx"), b"onnx").unwrap();
        // external weights file — must not become a model entry
        std::fs::write(root.join("embedder.onnx_data"), b"weights").unwrap();

        let reg = ModelRegistry::new(root.clone());
        let models = reg.list_local_models().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].format, ModelFormat::Onnx);
        assert!(models[0].file_path.is_file());
        assert_eq!(models[0].name, "embedder.onnx");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn onnx_quant_detection() {
        assert_eq!(
            detect_quantization("cpu-int4-rtn-block-32"),
            Some("INT4".to_string())
        );
        assert_eq!(
            detect_quantization("model-fp16.onnx"),
            Some("FP16".to_string())
        );
        assert_eq!(
            detect_quantization("model-bf16.onnx"),
            Some("BF16".to_string())
        );
        assert_eq!(
            detect_quantization("q4f16 variant"),
            Some("Q4F16".to_string())
        );
        assert_eq!(detect_quantization("cuda-uint8"), Some("UINT8".to_string()));
    }

    #[test]
    fn gguf_bad_magic() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.gguf");
        std::fs::write(&path, b"NOTGGUF").unwrap();
        assert!(read_gguf_metadata(&path).is_none());
    }

    #[test]
    fn gguf_context_length_fallback_any_arch() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // Only a ctx key whose arch doesn't match "general.architecture"
        let kvs: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gguf_string("mistral")),
            (
                "qwen2.context_length".into(),
                4,
                32768u32.to_le_bytes().to_vec(),
            ),
        ];
        let kv_refs: Vec<(&str, u32, &[u8])> = kvs
            .iter()
            .map(|(k, t, v)| (k.as_str(), *t, v.as_slice()))
            .collect();
        let path = write_test_gguf(&dir, "m.gguf", &kv_refs);
        let meta = read_gguf_metadata(&path).unwrap();
        // Falls back to any *.context_length when arch-specific key missing
        assert_eq!(meta.context_length, Some(32768));
    }

    /// Build a GGUF v3 file with real tensor info entries + payload.
    /// `tensors` = (name, offset, dtype); each declares a single 32-elem dim.
    /// `nextn` adds `{arch}.nextn_predict_layers` to the metadata.
    /// `with_recurrent_array` adds `{arch}.attention.recurrent_layers`
    /// (bool array of `n_layers` elements) — the layout real qwen35 files
    /// carry when block_count includes the MTP layer.
    fn write_full_gguf(
        dir: &std::path::Path,
        name: &str,
        n_layers: u32,
        nextn: u32,
        tensors: &[(&str, u64, u32)],
        payload_len: usize,
        with_recurrent_array: bool,
    ) -> PathBuf {
        use std::io::Write;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kv_count = 2 + (nextn > 0) as u64 + with_recurrent_array as u64;
        buf.extend_from_slice(&kv_count.to_le_bytes());
        buf.extend_from_slice(&gguf_string("general.architecture"));
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&gguf_string("llama"));
        buf.extend_from_slice(&gguf_string("llama.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&n_layers.to_le_bytes());
        if nextn > 0 {
            buf.extend_from_slice(&gguf_string("llama.nextn_predict_layers"));
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&nextn.to_le_bytes());
        }
        if with_recurrent_array {
            buf.extend_from_slice(&gguf_string("llama.attention.recurrent_layers"));
            buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            buf.extend_from_slice(&7u32.to_le_bytes()); // elem BOOL
            buf.extend_from_slice(&(n_layers as u64).to_le_bytes());
            buf.extend(std::iter::repeat_n(1u8, n_layers as usize));
        }
        for (tname, offset, dtype) in tensors {
            buf.extend_from_slice(&gguf_string(tname));
            buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims
            buf.extend_from_slice(&32u64.to_le_bytes()); // dim = 32 elems
            buf.extend_from_slice(&dtype.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0); // align data section to 32
        }
        buf.extend(std::iter::repeat_n(0u8, payload_len));
        let path = dir.join(name);
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&buf)
            .unwrap();
        path
    }

    #[test]
    fn validate_gguf_ok() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // 2 layers, F32 tensors of 32 elems = 128 bytes each
        let path = write_full_gguf(
            &dir,
            "ok.gguf",
            2,
            0,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
            ],
            256,
            false,
        );
        assert!(validate_gguf(&path).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_missing_layer() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // declares 3 layers but only blk.0/blk.1 exist
        let path = write_full_gguf(
            &dir,
            "missing.gguf",
            3,
            0,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
            ],
            256,
            false,
        );
        let err = validate_gguf(&path).unwrap_err();
        assert!(err.contains("blk.2"), "unexpected: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_hybrid_without_uniform_attn_norm() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // Hybrid architectures (e.g. inkling2_loop, nemotron_h, deci, jamba)
        // legitimately omit blk.{i}.attn_norm.weight on some layers and use
        // per-projection norms (attn_q_inp_norm), SSM norms, or FFN-only blocks.
        let path = write_full_gguf(
            &dir,
            "hybrid.gguf",
            3,
            0,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_q_inp_norm.weight", 128, 0),
                ("blk.1.attn_k_inp_norm.weight", 256, 0),
                ("blk.1.attn_v_inp_norm.weight", 384, 0),
                ("blk.2.ffn_norm.weight", 512, 0),
            ],
            640,
            false,
        );
        assert!(validate_gguf(&path).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_encoder_decoder_layers() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_full_gguf(
            &dir,
            "encdec.gguf",
            2,
            0,
            &[
                ("enc.blk.0.attn_norm.weight", 0, 0),
                ("enc.blk.1.attn_norm.weight", 128, 0),
            ],
            256,
            false,
        );
        assert!(validate_gguf(&path).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_split_shard_allows_partial_layers_but_checks_truncation() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let build_split = |payload_len: usize, name: &str| {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor in shard 1
            buf.extend_from_slice(&3u64.to_le_bytes()); // kv_count
            buf.extend_from_slice(&gguf_string("general.architecture"));
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&gguf_string("llama"));
            buf.extend_from_slice(&gguf_string("llama.block_count"));
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&4u32.to_le_bytes()); // 4 layers total across shards
            buf.extend_from_slice(&gguf_string("split.count"));
            buf.extend_from_slice(&2u32.to_le_bytes()); // UINT16
            buf.extend_from_slice(&2u16.to_le_bytes()); // 2 shards
            buf.extend_from_slice(&gguf_string("blk.0.attn_norm.weight"));
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&32u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32 = 128 bytes
            buf.extend_from_slice(&0u64.to_le_bytes());
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            buf.extend(std::iter::repeat_n(0u8, payload_len));
            let path = dir.join(name);
            std::fs::File::create(&path)
                .unwrap()
                .write_all(&buf)
                .unwrap();
            path
        };

        let ok_shard = build_split(128, "shard-ok.gguf");
        assert!(validate_gguf(&ok_shard).is_ok());

        let trunc_shard = build_split(64, "shard-trunc.gguf");
        let err = validate_gguf(&trunc_shard).unwrap_err();
        assert!(err.contains("truncated"), "unexpected: {err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_unknown_dtype_truncation_detected() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // dtype 42 is unknown to ggml_type_nbytes, but its offset (512) exceeds payload (64)
        let path = write_full_gguf(
            &dir,
            "unknown-dtype-trunc.gguf",
            1,
            0,
            &[("blk.0.attn_q.weight", 512, 42)],
            64,
            false,
        );
        let err = validate_gguf(&path).unwrap_err();
        assert!(err.contains("truncated"), "unexpected: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_truncated_weights() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // tensors declare 256 bytes of weights but payload is only 128
        let path = write_full_gguf(
            &dir,
            "trunc.gguf",
            2,
            0,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
            ],
            128,
            false,
        );
        let err = validate_gguf(&path).unwrap_err();
        assert!(err.contains("truncated"), "unexpected: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_nextn_layers_optional() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // qwen35 layout: block_count=3 = 2 trunk + 1 MTP whose tensors
        // converters legitimately omit (llama.cpp #26916/#24737)
        let path = write_full_gguf(
            &dir,
            "mtp.gguf",
            3,
            1,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
            ],
            256,
            false,
        );
        assert!(validate_gguf(&path).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fix_gguf_phantom_mtp_patches() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // qwen35 layout: block_count=3 (2 trunk + 1 MTP), nextn=1,
        // recurrent_layers[3], tensors only for blk.0/1
        let path = write_full_gguf(
            &dir,
            "phantom.gguf",
            3,
            1,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
            ],
            256,
            true,
        );
        assert!(fix_gguf_phantom_mtp(&path).unwrap());
        // idempotent
        assert!(!fix_gguf_phantom_mtp(&path).unwrap());
        // still structurally valid and trunk-complete
        assert!(validate_gguf(&path).is_ok());
        // the stale per-layer array key was renamed away
        let raw = std::fs::read(&path).unwrap();
        assert!(!raw
            .windows(b"llama.attention.recurrent_layers".len())
            .any(|w| w == b"llama.attention.recurrent_layers"));
        assert!(raw
            .windows(b"xlama.attention.recurrent_layers".len())
            .any(|w| w == b"xlama.attention.recurrent_layers"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fix_gguf_phantom_mtp_noop_when_mtp_present() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        // MTP tensors actually exist at blk.2 — leave the file alone
        let path = write_full_gguf(
            &dir,
            "real-mtp.gguf",
            3,
            1,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
                ("blk.2.attn_norm.weight", 256, 0),
            ],
            384,
            true,
        );
        assert!(!fix_gguf_phantom_mtp(&path).unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fix_gguf_phantom_mtp_noop_normal() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_full_gguf(
            &dir,
            "normal.gguf",
            2,
            0,
            &[
                ("blk.0.attn_norm.weight", 0, 0),
                ("blk.1.attn_norm.weight", 128, 0),
            ],
            256,
            false,
        );
        assert!(!fix_gguf_phantom_mtp(&path).unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_gguf_rejects_non_gguf() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.gguf");
        std::fs::write(&path, b"definitely not a gguf file").unwrap();
        let err = validate_gguf(&path).unwrap_err();
        assert!(err.contains("not a GGUF") || err.contains("corrupt"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn remove_model_preserves_sibling_models() {
        let root = std::env::temp_dir().join(format!("athenas-rm-test-{}", uuid::Uuid::new_v4()));
        let repo = root.join("org__repo");
        std::fs::create_dir_all(&repo).unwrap();
        let m1 = repo.join("model-q4.gguf");
        let m2 = repo.join("model-q8.gguf");
        std::fs::write(&m1, b"notgguf1").unwrap();
        std::fs::write(&m2, b"notgguf2").unwrap();

        let reg = ModelRegistry::new(root.clone());
        reg.remove_model("model-q4.gguf").unwrap();
        assert!(!m1.exists(), "removed model must be deleted");
        assert!(m2.exists(), "sibling model must be preserved");
        assert!(repo.exists(), "non-empty repo dir must remain");

        // Removing the last model should also clean up the now-empty repo dir.
        reg.remove_model("model-q8.gguf").unwrap();
        assert!(!m2.exists());
        assert!(!repo.exists(), "empty repo dir should be cleaned up");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn validate_gguf_rejects_absurd_block_count() {
        let dir = std::env::temp_dir().join(format!("athenas-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_full_gguf(&dir, "huge-blocks.gguf", 100_000, 0, &[], 0, false);
        let err = validate_gguf(&path).unwrap_err();
        assert!(err.contains("block_count"), "unexpected: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn model_path_rejects_traversal() {
        let root = PathBuf::from("/tmp/athenas-models-root");
        let reg = ModelRegistry::new(root.clone());

        assert!(reg.try_model_dir("../evil").is_err());
        assert!(reg.try_model_dir("/abs/repo").is_err());
        assert!(reg.try_model_dir("a\\b").is_err());
        assert!(reg.try_model_path("org/repo", "../escape.gguf").is_err());
        assert!(reg.try_model_path("org/repo", "/etc/passwd").is_err());
        assert!(reg.try_model_path("org/repo", "sub\\file.gguf").is_err());

        // Safe fallback APIs must never escape models_dir.
        let p = reg.model_path("../evil", "../../etc/passwd");
        assert!(p.starts_with(&root), "escaped root: {}", p.display());
        let d = reg.model_dir("../evil");
        assert!(d.starts_with(&root), "escaped root: {}", d.display());
    }

    #[test]
    fn quantization_q8_0_k_matches_before_q8_0() {
        assert_eq!(
            detect_quantization("model-Q8_0_K.gguf"),
            Some("Q8_0_K".to_string())
        );
    }

    #[test]
    fn resolve_draft_model_path_strips_newlines_and_resolves_relative() {
        let models_dir = PathBuf::from("/home/user/.athenas/models");
        assert_eq!(
            resolve_draft_model_path(
                "/home/user/.athenas/models/repo/dspark-Inkling-2-Mini-Q8_\n0.gguf\r\n",
                &models_dir
            ),
            Some("/home/user/.athenas/models/repo/dspark-Inkling-2-Mini-Q8_0.gguf".to_string())
        );
        assert_eq!(
            resolve_draft_model_path("repo/dspark-model.gguf", &models_dir),
            Some("/home/user/.athenas/models/repo/dspark-model.gguf".to_string())
        );
        assert_eq!(resolve_draft_model_path(" \n\r ", &models_dir), None);
        assert_eq!(resolve_draft_model_path("none", &models_dir), None);
        assert_eq!(resolve_draft_model_path("OFF", &models_dir), None);
        assert_eq!(
            resolve_draft_model_path("auto", &models_dir),
            Some("auto".to_string())
        );
        assert_eq!(
            resolve_draft_model_path(" AUTO\n", &models_dir),
            Some("auto".to_string())
        );
    }

    #[test]
    fn list_draft_models_includes_dspark_first_and_excludes_from_main_list() {
        let root =
            std::env::temp_dir().join(format!("athenas-draft-test-{}", uuid::Uuid::new_v4()));
        let repo = root.join("org__repo");
        std::fs::create_dir_all(&repo).unwrap();
        let main = repo.join("Inkling-2-Mini.gguf");
        let draft = repo.join("dspark-Inkling-2-Mini-Q8_0.gguf");
        let mmproj = repo.join("mmproj-Inkling-2-Mini-BF16.gguf");
        std::fs::write(&main, vec![0u8; 4096]).unwrap();
        std::fs::write(&draft, vec![0u8; 1024]).unwrap();
        std::fs::write(&mmproj, vec![0u8; 2048]).unwrap();

        let reg = ModelRegistry::new(root.clone());
        let locals = reg.list_local_models().unwrap();
        assert_eq!(locals.len(), 1);
        assert_eq!(locals[0].name, "Inkling-2-Mini.gguf");

        let drafts = reg.list_draft_models().unwrap();
        assert_eq!(drafts.len(), 2);
        assert_eq!(drafts[0].name, "dspark-Inkling-2-Mini-Q8_0.gguf");
        assert_eq!(drafts[1].name, "Inkling-2-Mini.gguf");

        std::fs::remove_dir_all(&root).ok();
    }
}
