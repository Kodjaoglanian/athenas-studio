# AGENTS.md — Project Guide for AI Agents

## Build & Test Commands

```bash
# Format check
cargo fmt

# Lint
cargo clippy

# Build (debug)
cargo build

# Build (release)
cargo build --release

# Run TUI
cargo run --release

# Run tests (currently minimal)
cargo test
```

## Architecture

Cargo workspace with 6 crates:

| Crate | Path | Responsibility |
|-------|------|----------------|
| `athenas-core` | `crates/athenas-core` | Config (`config.toml`), hardware detection, model registry, error types |
| `athenas-inference` | `crates/athenas-inference` | Backend trait, llama.cpp backend, vLLM backend, RemoteBackend, llama-server auto-download |
| `athenas-hub` | `crates/athenas-hub` | HuggingFace API client, download manager, mmproj auto-download |
| `athenas-server` | `crates/athenas-server` | OpenAI-compatible API server (axum), multi-model manager, file upload, vector store, OTEL tracing/logs/metrics, W3C trace context extraction |
| `athenas-tui` | `crates/athenas-tui` | Terminal UI (ratatui + crossterm), 6 tabs (Chat, Models, Browser, Server, Settings, Logs) |
| `athenas-cli` | `crates/athenas-cli` | CLI entry point (clap), command dispatch |

## Key Files

| File | Purpose |
|------|---------|
| `crates/athenas-core/src/config.rs` | AppConfig struct, load/save to `~/.athenas/config.toml` |
| `crates/athenas-core/src/hardware.rs` | HardwareDetector — detects CPU, GPU (CUDA/ROCm/Vulkan/Metal), RAM |
| `crates/athenas-core/src/model_registry.rs` | ModelRegistry — scans `~/.athenas/models/` for .gguf/.safetensors files and ONNX model dirs (filters out mmproj) |
| `crates/athenas-inference/src/onnx.rs` | OnnxBackend — ONNX Runtime via `ort`, manual generation loop, KV cache, embeddings |
| `crates/athenas-inference/src/llama_cpp.rs` | LlamaCppBackend — starts llama-server subprocess, GPU runtime selection, health polling |
| `crates/athenas-inference/src/backend_setup.rs` | Auto-download of llama-server binary from GitHub releases (platform + GPU aware) |
| `crates/athenas-tui/src/app.rs` | TuiApp — main event loop, key handling, server start/stop, model loading |
| `crates/athenas-tui/src/server_manager.rs` | Detached server process management (start/stop/check_running) |
| `crates/athenas-tui/src/settings.rs` | SettingsState — F5 settings page state |
| `crates/athenas-tui/src/server_panel.rs` | ServerPanelState — F4 server panel state |
| `crates/athenas-tui/src/chat.rs` | ChatState, ChatMessage — chat data structures (messages, streaming, system prompt) |
| `crates/athenas-tui/src/markdown.rs` | Markdown renderer — converts markdown to styled ratatui Lines (headers, bold, code blocks, lists, etc.) |
| `crates/athenas-tui/src/components.rs` | Rendering — chat area, status bar, model list, server panel, settings, logs |
| `crates/athenas-server/src/semantic_cache.rs` | SemanticCache — cosine similarity cache with TTL, LRU eviction, disk persistence |
| `crates/athenas-inference/src/whisper.rs` | WhisperBackend — wraps whisper-cli for audio transcription (JSON/SRT/VTT parsing) |
| `crates/athenas-cli/src/commands/transcribe.rs` | `athenas transcribe` command — CLI audio transcription with Whisper |
| `crates/athenas-cli/src/commands/serve.rs` | `athenas serve` command — loads model and starts API server |
| `crates/athenas-server/src/tracing_setup.rs` | OTEL init — TracerProvider, LoggerProvider, MeterProvider with OTLP exporters, resource attributes, W3C propagator |
| `crates/athenas-server/src/trace_context.rs` | W3C trace context extraction middleware — parses `traceparent` header, creates server spans linked to caller's trace |

## Important Patterns

### Config Sync (Settings → App)

The Settings page (F5) has its own copy of `AppConfig` (`settings_state.config`). After any change, it must be synced back:
```rust
self.config = self.settings_state.config.clone();
```
Without this, `load_model()` uses stale values. This was a bug in v0.7.24.

### Detached Server

The server runs as a **separate process** (`athenas serve`), not in-process. The TUI:
1. Spawns `athenas serve` via `server_manager::start_detached()`
2. Polls `/v1/health` until the server responds (up to 5 minutes)
3. Saves state to `~/.athenas/server_state.json` for re-attachment

### GPU Binary Auto-Download

`backend_setup.rs` detects the OS and GPU, then downloads the correct llama-server binary:
- Linux: Vulkan binary (no CUDA prebuilt available)
- Windows: CUDA binary for NVIDIA, HIP for AMD
- macOS: Metal (built into all macOS binaries)

A `.llama-server-variant` marker file tracks which variant was installed.

### Blocking I/O

All file I/O (`config.save()`, `stop_by_pid()`) must use `tokio::task::spawn_blocking()` to avoid freezing the TUI.

### mmproj Files

Files with `mmproj` in the name are multimodal projectors (CLIP vision models), not standalone LLM models. They are:
- Filtered out of the model list (`scan_dir_for_models`)
- Rejected with a clear error if loaded directly
- Auto-detected and loaded via `--mmproj` flag when loading the main model

### Server Panel Status & Errors

`ServerPanelState` has an explicit `status_is_error` flag — set messages via
`set_status()` (info) / `set_error()` (red) / `clear_status()`. Never write
`status_message` directly and never infer errors from string prefixes.

### RAM/VRAM Estimate (shared heuristic)

`athenas_core::estimate_model_memory(model_size_mb, context_size, gpu_layers,
hw)` returns a `ModelMemoryEstimate` splitting the footprint between host
RAM and VRAM: `gpu_layers == 0` or no GPU → everything in RAM; `< 0` (all
layers) → weights + KV cache in VRAM, ~512MB + ctx/4 in RAM; `> 0` → RAM
upper bound + midpoint VRAM. `.fits(hw)`/`.shortfall(hw)` compare against
`memory_available_mb` and free VRAM (APUs check system RAM instead; 0 =
detection failed → never blocks). Used by the `/v1/models/load` pre-flight,
the server panel's `estimate_selected_model_load()`, and the chat loader.
`estimate_model_ram_mb` is the raw `file_size + (ctx/1024)*64` formula the
split builds on. Keep the heuristic shared — don't duplicate it.

### Editing Fields (no placeholder leakage)

`ServerPanelState::edit_value()` (not `field_value()`) pre-fills the edit
buffer. `field_value()` returns *display* strings ("(none)", "unlimited",
masked secrets) that would corrupt the config if edited literally. Any new
field with a display placeholder MUST add a matching `edit_value()` arm.

### Memory Refresh

Available RAM is stale at startup. The server panel re-reads it every 5s
while the tab is open via `poll_mem_refresh()` (spawn_blocking → `detect_memory_mb`).
Use `HardwareInfo::refresh_memory()` or `detect_memory_mb()` for fresh data;
pre-flight checks in `start_server()` read memory before the estimate verdict.

### Chat Generation & Cancellation

Chat generation runs in a `tokio::spawn` background task. The TUI polls
chunks via `poll_chat_stream()` every 100ms (non-blocking `try_recv()`).

Cancellation uses `tokio::sync::watch::channel(false)`. The background task
wraps the stream in `tokio::select!` with `cancel_rx.changed()`. When the
user presses Esc, `cancel_generation()` sends `true` via the watch sender.

**Critical:** After creating the watch channel, call `borrow_and_update()`
to mark the initial value as seen. Without this, `changed()` fires
immediately and cancels the stream before it starts (was a bug in v0.8.5).

### Markdown Rendering

Assistant messages are rendered with markdown (`markdown.rs`). User and
system messages stay as plain text. During streaming, text renders as
plain text (avoids flickering from incomplete markdown) and markdown is
applied when the message finalizes via `finalize_streaming()`.

### ONNX Backend

`OnnxBackend` (`onnx.rs`) runs `.onnx` models in-process via the `ort` crate —
no subprocess. Models are **directories**, not single files: `model.onnx` +
external `model.onnx_data` weights + `tokenizer.json` + `genai_config.json`.

- **Backend selection**: `BackendType::Auto` resolves by path via
  `BackendFactory::create_for_model()` → `athenas_core::is_onnx_model_path()`
  (`.onnx` file or dir with `genai_config.json`/`.onnx` inside). Explicit
  `"onnx"` works in config, settings, server panel and `"backend": "onnx"`
  in `POST /v1/models/load`.
- **Platform exclusions** — the `onnx` module is not compiled on x86_64
  macOS, musl, or Windows ARM64 (`aarch64-pc-windows-msvc`); `BackendFactory`
  returns a clear error for explicit `onnx` on those targets.
- **GPU execution providers are cargo features** — the default build is
  CPU-only because each EP picks a different ORT binary dist:
  `cargo build --features onnx-cuda` (also `onnx-tensorrt`, `onnx-directml`,
  `onnx-coreml`, `onnx-rocm`, `onnx-openvino`). `onnx::GPU_OFFLOAD_CAPABLE`
  tells pre-flight/estimate code whether `gpu_layers` means anything; when
  false, ONNX loads count fully against RAM.
- **Generation**: manual autoregressive loop — `tokenizers` (HF),
  minijinja chat template, KV cache fed back as `past_key_values.*` →
  `present.*`, temperature/top-p/top-k sampling, seeded RNG.
- **Downloads**: `ModelDownloader::download_model_dir(repo, rev, variant_dir)`
  fetches a whole variant subdirectory plus root-level support files,
  preserving layout, verifying `lfs.sha256` per file, with `safe_join`
  path-traversal protection. Registry registers ONNX dirs as one model and
  skips `*.onnx_data` files as standalone entries.

### Semantic Cache

The server-side semantic cache (`semantic_cache.rs`) caches chat completion
responses based on embedding similarity. It uses cosine similarity, TTL,
and LRU eviction with disk persistence to `~/.athenas/cache/`. Disabled
by default; enable via `[server.semantic_cache]` in config.toml.

### Dedicated GGUF Embeddings

GGUF embedding architectures (`gemma-embedding`, `gemma-embedding2`, BERT
variants, etc.) are
detected from GGUF metadata by `read_gguf_metadata()`. `LlamaCppBackend` starts
them with `--embeddings` and caps the effective context and batch size to the
model's declared training context. Keep this detection in the backend so every
entry point (CLI, TUI and `/v1/models/load`) behaves consistently.

For dedicated embeddings, pass the configured batch through both
`--batch-size` and `--ubatch-size`. llama.cpp requires the complete embedding
batch to fit in one physical microbatch; omitting `--ubatch-size` silently caps
the effective batch at its default of 512.

Each llama-server launch writes to an isolated `llama-server-<port>-<id>.log`.
Startup diagnostics must only inspect that launch's log; never parse the shared
historical log, because stale errors can misclassify the current model.

If the managed llama-server reports an unknown architecture that could be a
newer text or embedding model (including decision models such as `clef`),
the backend force-downloads the latest compatible release once and retries.
Never auto-replace external binaries or retry known non-text architectures
(`whisper`, TTS, `clip`).

Clef does not compute next-token logits. After it loads, chat and completion
are rejected. Decisions go to `POST /v1/systemone` (`state` + `choice` /
`score` / `noul` questions), which is proxied to llama-server. A running
server that answers slots and then logs `does not support logits computation`
already recognized the architecture — do not treat that as a stale binary.

For Clef, pass the configured batch through both `--batch-size` and
`--ubatch-size`. llama.cpp defaults physical batch to 512; omitting
`--ubatch-size` breaks `/v1/systemone` when the prompt exceeds 512 tokens
even if `batch_size` in config is higher.

### Whisper / Audio Transcription

Whisper models (architecture: "whisper") are categorized separately from
LLM models in the registry (`category: "whisper"`). They cannot be loaded
by llama-server but can be used for audio transcription via whisper-cli.

- **Auto-download**: `backend_setup::ensure_whisper_cli()` downloads the
  whisper-cli binary to `~/.athenas/bin/whisper-cli` on first use
- **CLI**: `athenas transcribe <audio> --model <whisper.gguf>` command
- **API**: `POST /v1/audio/transcriptions` (OpenAI-compatible multipart)
- **Output formats**: text, json, srt, vtt
- **macOS**: No prebuilt binary — users must `brew install whisper-cpp`

The `WhisperBackend` writes audio to a temp file, runs whisper-cli, and
parses the output (JSON, SRT, or VTT) into a `TranscriptionResponse`.

### OpenTelemetry (Traces, Logs, Metrics, Dependencies)

Athenas exports three OTEL signals via OTLP gRPC:
- **Traces** — `SdkTracerProvider` with `OTLPSpanExporter`, registered globally
  via `set_tracer_provider()` so both `tracing-opentelemetry` (for
  `#[tracing::instrument]` spans) and `opentelemetry::global::tracer()` (for
  the trace context middleware) work.
- **Logs** — `LoggerProvider` with `OTLPLogExporter`, bridged from `tracing`
  events via `opentelemetry-appender-tracing`.
- **Metrics** — `SdkMeterProvider` with `OTLPMetricExporter`, registered
  globally via `set_meter_provider()`.

Resource attributes: `service.name`, `service.version`, `host.name`,
`service.instance.id`, `service.namespace`, `deployment.environment.name`.

**W3C Trace Context (Dependency Topology):**
`trace_context.rs` middleware extracts the `traceparent` header from
incoming HTTP requests and creates a server span (`http.server.handle`)
as a child of the caller's trace. This enables observability tools (like
Autopsy) to infer service-to-service dependency edges.

**Important:** The `traceparent` header is parsed **manually** (not via
the SDK propagator) because `opentelemetry_sdk` 0.27 rejects
`trace_flags > 2` for version 0, but the Python OTEL SDK sends `flags=03`.
The manual parser accepts any flags value and masks to the `SAMPLED` bit.

The `OtelGuards` struct holds the providers and must be kept alive for
the duration of the server. On shutdown, `shutdown()` is called on each
provider to flush pending exports.

Config: `[server.otel]` in `config.toml` — `enabled`, `endpoint`,
`service_name`, `sample_ratio`, `export_logs`, `export_metrics`,
`service_namespace`, `environment`, `service_instance_id`.

### API Keys & Auth

- **Masked listings**: `GET /v1/keys` and `GET /v1/keys/:id` return
  `sk-ath-…last4` — never the full secret. The full key is only
  returned once by `POST /v1/keys`. The TUI keeps its own key in
  `~/.athenas/tui_key.json` (0600), created via loopback on first
  connect; `auth_bearer()` uses that, not the listing.
- **Client IP**: every protected handler must extract
  `ConnectInfo<SocketAddr>` and pass `client_ip_from_req(&headers,
  &state, &addr)` to `check_auth_any`/`check_auth_for_key_mgmt`.
  Passing `None` loses the loopback bypass. When
  `server.trust_proxy_headers = true` (default false), the first
  `X-Forwarded-For` entry is used instead of the TCP peer — only
  enable behind a trusted reverse proxy (XFF is spoofable).
- **Secret files** (`api_keys.json`, `key_usage.json`,
  `server_state.json`, `tui_key.json`, `config.toml`) are written with
  mode 0600 on Unix — keep it that way.
- **Public bind warning**: `ApiServer::start` logs a loud `warn!` when
  binding to a non-loopback address with zero API keys configured.

### Resource Safety

- **`inference.auto_install_deps`** (default `false`): gates all OS
  package-manager calls (`apt/dnf/pacman/apk` for libgomp/Vulkan).
  When off, errors include the manual install hint. Never call
  `try_install_*` without checking this flag — `ensure_llama_server`,
  `force_redownload_llama_server` and `ModelLoadConfig` all carry it.
- **`server.max_loaded_models`** (0 = unlimited) and
  **`server.load_ram_check`** (default true): `POST /v1/models/load`
  rejects with 507 when the count limit is hit or
  `estimate_model_ram_mb` exceeds available RAM. `"force": true` in
  the request body bypasses both checks.
- **GGUF integrity pre-flight**: `athenas_core::validate_gguf(path)` runs in
  `LlamaCppBackend::load_model` before spawning llama-server. It stream-reads
  the header and rejects truncated/corrupt files: unreadable tensor infos,
  layers declared by `{arch}.block_count` missing from the tensor list
  (accepting `blk.{i}.*`, `enc.blk.{i}.*`, and `dec.blk.{i}.*`, skipping
  per-layer completeness on multi-shard `split.count > 1` files), and file
  size below the largest declared tensor extent. It intentionally does **not**
  require uniform `blk.{i}.attn_norm.weight` across all layers because hybrid
  and non-standard architectures (`inkling2_loop`, `nemotron_h`, `deci`,
  `jamba`, `lfm2`, `qwen3next`, etc.) legitimately use per-projection norms
  (`attn_q_inp_norm`), SSM norms, or FFN-only layers. Errors tell the user to
  re-download — without it llama-server crash-loops with cryptic errors.
  MTP/nextn tail layers (`{arch}.nextn_predict_layers`) are excluded —
  converters legitimately omit them (qwen35 writes block_count=33 with only
  blk.0..31 tensors).
- **Phantom MTP repair**: `athenas_core::fix_gguf_phantom_mtp(path)` runs
  after validation in `load_model`. qwen35/qwen3next converters declare
  `nextn_predict_layers` inside `block_count` without writing the MTP
  tensors; llama.cpp then demands `blk.{n_layer}.attn_norm.weight` and
  dies. When trunk layers are complete and tail MTP tensors are absent,
  the file is patched in place: `block_count -= nextn`,
  `nextn_predict_layers = 0`, and any `{arch}.*` array KV still sized to
  the old block_count (e.g. `attention.recurrent_layers`) gets its key
  renamed so the loader's interval fallback kicks in. Idempotent;
  files that actually carry MTP tensors are left untouched.
- **Stale llama-server auto-heal**: if a GGUF passes validation but
  llama-server exits early with `check_tensor_dims`, the managed
  `~/.athenas/bin` binary is re-downloaded once and retried — that error
  on a valid file means the build predates the architecture. `--no-mtp`
  is passed when the binary supports it (probed via `--help`) since
  Athenas doesn't use MTP decoding and missing MTP tensors otherwise
  fail the load.
- **Download integrity**: use `ModelDownloader::download_model_verify`
  with `lfs.sha256` when available — it hashes in `spawn_blocking` and
  deletes the file on mismatch. `mirror_url` applies to downloads too
  (`download_url` derives the host from `base_url`).

## Release Process

1. Bump version in `Cargo.toml` and `README.md`
2. Commit with message `vX.Y.Z: <description>`
3. Tag: `git tag vX.Y.Z && git push origin vX.Y.Z`
4. GitHub Actions builds and publishes binaries for all platforms
5. Create GitHub release with `gh release create`

## Common Pitfalls

- **Don't use `std::fs` in async context** — use `spawn_blocking`
- **Don't forget to sync settings** — `self.config = self.settings_state.config.clone()`
- **Don't load mmproj files directly** — they crash llama-server with "unsupported architecture: 'clip'"
- **Check `server_health_task` before starting** — not just `server_start_task`
- **Always kill stale processes** before starting a new server
- **The latest llama.cpp release may be incomplete** — search recent releases for the required asset
- **Don't pre-fill edit buffers from `field_value()`** — use `edit_value()` or placeholders leak into config
- **Don't write `server_panel_state.status_message` directly** — use `set_status()`/`set_error()` so the status bar colors correctly
- **Don't use the SDK TraceContextPropagator for `traceparent` extraction** — it rejects `trace_flags > 2` (Python sends `03`). Use the manual `parse_traceparent()` in `trace_context.rs`
- **Don't forget `set_tracer_provider()`** — without it, `opentelemetry::global::tracer()` returns a noop tracer and middleware spans are never exported
- **Don't forget `ConnectInfo` in auth'd handlers** — without it `check_auth_*` gets no client IP and loopback bypass/XFF break
- **Don't trust X-Forwarded-For unconditionally** — only when `server.trust_proxy_headers = true`
- **Don't call `try_install_*` (apt/dnf/pacman) without checking `auto_install_deps`** — default is OFF; show the manual hint instead
- **Don't return raw `api_key` from list/detail endpoints** — only `POST /v1/keys` may return the full secret (one-time reveal)
- **Don't use `download_model` when a `lfs.sha256` is available** — prefer `download_model_verify` so corrupted/poisoned weights get rejected
- **Don't hardcode `batch_size` / `context_size` in `POST /v1/models/load`** — omitted JSON fields must come from `[inference]` in `config.toml` (re-read on each load), matching `athenas serve` and the TUI server panel
