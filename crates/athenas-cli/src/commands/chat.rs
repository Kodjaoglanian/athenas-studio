use athenas_core::{AppConfig, BackendType, HardwareDetector, ModelRegistry, Result};
use athenas_inference::{BackendFactory, ChatMessage, ChatRequest, ModelLoadConfig, StreamChunk};
use tokio::sync::mpsc;

pub async fn run(
    model: Option<String>,
    backend: BackendType,
    gpu_layers: Option<i32>,
    context_size: u32,
) -> Result<()> {
    let config = AppConfig::load()?;
    config.ensure_dirs()?;

    let hardware = HardwareDetector::detect()?;

    let model_path = if let Some(m) = model {
        resolve_model(&config, &m)?
    } else {
        print_model_selector(&config)?
    };

    let mut backend = BackendFactory::create_for_model(backend, &hardware, &model_path)?;

    println!("Loading model: {}", model_path);
    // 0 = use config default (allows CLI to omit --context-size and still respect config.toml)
    let effective_context_size = if context_size == 0 {
        config.inference.default_context_size
    } else {
        context_size
    };
    let effective_gpu_layers = gpu_layers.unwrap_or(config.inference.default_gpu_layers);
    let load_config = ModelLoadConfig {
        model_path: model_path.clone(),
        gpu_layers: effective_gpu_layers,
        gpu_runtime: config.inference.gpu_runtime,
        gpu_device: config.inference.gpu_device,
        context_size: effective_context_size,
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
    println!("Model loaded! Backend: {}", backend.name());
    println!("Type your message. Use /quit to exit, /clear to reset.\n");

    let mut messages: Vec<ChatMessage> = Vec::new();

    let stdin = std::io::stdin();
    loop {
        print!(">>> ");
        std::io::Write::flush(&mut std::io::stdout()).ok();

        let mut input = String::new();
        stdin
            .read_line(&mut input)
            .map_err(|e| athenas_core::AthenasError::InvalidInput(e.to_string()))?;
        let input = input.trim().to_string();

        if input.is_empty() {
            continue;
        }

        if input.starts_with('/') {
            match input.as_str() {
                "/quit" | "/exit" => {
                    backend.unload_model().await?;
                    break;
                }
                "/clear" => {
                    messages.clear();
                    println!("\n--- Conversation cleared ---\n");
                    continue;
                }
                "/help" => {
                    println!("Commands: /quit, /clear, /help");
                    continue;
                }
                _ => {
                    println!("Unknown command: {}", input);
                    continue;
                }
            }
        }

        messages.push(ChatMessage::user(&input));

        let req = ChatRequest {
            model: String::new(),
            messages: messages.clone(),
            temperature: Some(config.inference.default_temperature),
            top_p: Some(config.inference.default_top_p),
            max_tokens: Some(config.inference.default_max_tokens),
            stream: true,
            stop: None,
            seed: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            grammar: None,
            reasoning_effort: None,
        };

        let (tx, mut rx) = mpsc::channel::<StreamChunk>(100);
        let stream_fut = backend.chat_stream(req, tx);
        let recv_fut = async {
            print!("AI: ");
            std::io::Write::flush(&mut std::io::stdout()).ok();
            let mut full_response = String::new();
            let mut tps = 0.0f32;

            while let Some(chunk) = rx.recv().await {
                if chunk.done {
                    if let Some(stats) = chunk.stats {
                        tps = stats.tokens_per_second;
                    }
                } else if !chunk.is_reasoning && !chunk.text.is_empty() {
                    print!("{}", chunk.text);
                    std::io::Write::flush(&mut std::io::stdout()).ok();
                    full_response.push_str(&chunk.text);
                }
            }
            (full_response, tps)
        };

        let (stream_res, (full_response, tps)) = tokio::join!(stream_fut, recv_fut);
        if let Err(e) = stream_res {
            eprintln!("\nError: {}", e);
        }
        println!("\n[{:.1} tok/s]\n", tps);

        if !full_response.is_empty() {
            messages.push(ChatMessage::assistant(&full_response));
        }
    }

    Ok(())
}

fn resolve_model(config: &AppConfig, model_id: &str) -> Result<String> {
    let registry = ModelRegistry::new(config.paths.models_dir.clone());

    // Try to find in local registry
    if let Ok(model) = registry.find_model(model_id) {
        return Ok(model.file_path.to_string_lossy().to_string());
    }

    // Check if it's a direct file path
    let path = std::path::Path::new(model_id);
    if path.exists() {
        return Ok(model_id.to_string());
    }

    Err(athenas_core::AthenasError::ModelNotFound(
        model_id.to_string(),
    ))
}

fn print_model_selector(config: &AppConfig) -> Result<String> {
    let registry = ModelRegistry::new(config.paths.models_dir.clone());
    let models = registry.list_local_models()?;

    if models.is_empty() {
        eprintln!("No models found. Download a model first:");
        eprintln!("  athenas models pull <repo-id>");
        return Err(athenas_core::AthenasError::ModelNotFound(
            "No models available".to_string(),
        ));
    }

    println!("Available models:");
    for (i, model) in models.iter().enumerate() {
        println!("  [{}] {} ({})", i, model.name, model.format_size());
    }
    print!("\nSelect model number: ");
    std::io::Write::flush(&mut std::io::stdout()).ok();

    let mut input = String::new();
    std::io::stdin()
        .read_line(&mut input)
        .map_err(|e| athenas_core::AthenasError::InvalidInput(e.to_string()))?;
    let idx: usize = input
        .trim()
        .parse()
        .map_err(|_| athenas_core::AthenasError::InvalidInput("Invalid number".to_string()))?;

    models
        .get(idx)
        .map(|m| m.file_path.to_string_lossy().to_string())
        .ok_or_else(|| athenas_core::AthenasError::InvalidInput("Invalid selection".to_string()))
}
