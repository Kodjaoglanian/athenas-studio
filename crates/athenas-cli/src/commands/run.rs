use athenas_core::{AppConfig, BackendType, HardwareDetector, ModelRegistry, Result};
use athenas_inference::{BackendFactory, ChatMessage, ChatRequest, ModelLoadConfig};

pub async fn run(
    model: String,
    prompt: &str,
    backend_type: BackendType,
    temperature: f32,
    max_tokens: u32,
    gpu_layers: Option<i32>,
) -> Result<()> {
    let config = AppConfig::load()?;
    config.ensure_dirs()?;

    let hardware = HardwareDetector::detect()?;

    let model_path = resolve_model(&config, &model)?;

    let mut backend = BackendFactory::create_for_model(backend_type, &hardware, &model_path)?;

    let effective_gpu_layers = gpu_layers.unwrap_or(config.inference.default_gpu_layers);

    let load_config = ModelLoadConfig {
        model_path,
        gpu_layers: effective_gpu_layers,
        gpu_runtime: config.inference.gpu_runtime,
        gpu_device: config.inference.gpu_device,
        context_size: config.inference.default_context_size,
        batch_size: config.inference.default_batch_size,
        threads: config.inference.default_threads,
        flash_attention: config.inference.flash_attention,
        use_mmap: true,
        use_mlock: false,
        reasoning_enabled: config.inference.reasoning_enabled,
        reasoning_budget: config.inference.reasoning_budget,
        mmproj_path: None,
        lora_paths: Vec::new(),
        parallel_slots: 1,
        draft_model_path: config
            .inference
            .draft_model
            .as_deref()
            .and_then(|p| athenas_core::resolve_draft_model_path(p, &config.paths.models_dir)),
        draft_max_tokens: config.inference.draft_max_tokens,
        draft_min_ctx: config.inference.draft_min_ctx,
        auto_install_deps: config.inference.auto_install_deps,
    };

    backend.load_model(load_config).await?;

    let req = ChatRequest {
        model: String::new(),
        messages: vec![ChatMessage::user(prompt)],
        temperature: Some(temperature),
        top_p: Some(config.inference.default_top_p),
        max_tokens: Some(max_tokens),
        stream: false,
        stop: None,
        seed: None,
        tools: None,
        tool_choice: None,
        response_format: None,
        grammar: None,
        reasoning_effort: None,
    };

    let response = backend.chat(req).await?;

    println!("{}", response.message.content.as_text());
    eprintln!(
        "\n--- {} tokens in {:.1} tok/s ---",
        response.stats.tokens_generated, response.stats.tokens_per_second
    );

    backend.unload_model().await?;
    Ok(())
}

fn resolve_model(config: &AppConfig, model_id: &str) -> Result<String> {
    let registry = ModelRegistry::new(config.paths.models_dir.clone());
    if let Ok(model) = registry.find_model(model_id) {
        return Ok(model.file_path.to_string_lossy().to_string());
    }
    let path = std::path::Path::new(model_id);
    if path.exists() {
        return Ok(model_id.to_string());
    }
    Err(athenas_core::AthenasError::ModelNotFound(
        model_id.to_string(),
    ))
}
