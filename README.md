# Athenas Studio

> A powerful CLI/TUI tool for running LLM models locally with CUDA, ROCm, and vLLM support. Compatible with HuggingFace model hub and OpenAI API.

[![CI](https://github.com/Kodjaoglanian/athenas-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Kodjaoglanian/athenas-studio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg)](https://www.rust-lang.org)

**Documentation:** [GitHub Wiki](https://github.com/Kodjaoglanian/athenas-studio/wiki) (API reference, Clef decision models, configuration, deployment).

---

```
 ░▒▓██████▓▒░▒▓████████▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓████████▓▒░▒▓███████▓▒░ ░▒▓██████▓▒░ ░▒▓███████▓▒░       ░▒▓███████▓▒░▒▓████████▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓███████▓▒░░▒▓█▓▒░░▒▓██████▓▒░  
░▒▓█▓▒░░▒▓█▓▒░ ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░      ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░             ░▒▓█▓▒░         ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░ 
░▒▓█▓▒░░▒▓█▓▒░ ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░      ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░             ░▒▓█▓▒░         ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░ 
░▒▓████████▓▒░ ░▒▓█▓▒░   ░▒▓████████▓▒░▒▓██████▓▒░ ░▒▓█▓▒░░▒▓█▓▒░▒▓████████▓▒░░▒▓██████▓▒░        ░▒▓██████▓▒░   ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░ 
░▒▓█▓▒░░▒▓█▓▒░ ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░      ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░      ░▒▓█▓▒░             ░▒▓█▓▒░  ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░ 
░▒▓█▓▒░░▒▓█▓▒░ ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░      ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░      ░▒▓█▓▒░             ░▒▓█▓▒░  ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░ 
░▒▓█▓▒░░▒▓█▓▒░ ░▒▓█▓▒░   ░▒▓█▓▒░░▒▓█▓▒░▒▓████████▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓█▓▒░░▒▓█▓▒░▒▓███████▓▒░       ░▒▓███████▓▒░   ░▒▓█▓▒░    ░▒▓██████▓▒░░▒▓███████▓▒░░▒▓█▓▒░░▒▓██████▓▒░  
```

## Features

- **TUI Interface** — Interactive chat with streaming, model selection, real-time stats, and server management
- **Markdown Rendering** — Assistant messages render with markdown formatting (headers, bold, italic, code blocks, lists, blockquotes, links)
- **Multi-line Input** — Write multi-line prompts with Shift+Enter for newlines, Enter to send
- **System Prompt** — Set custom system prompts per conversation via `/system` command
- **Cancel Generation** — Press Esc to cancel ongoing generation and save resources
- **Chat Shortcuts** — PageUp/PageDown/Home/End for fast navigation, Tab to toggle reasoning
- **Semantic Cache** — Server-side response caching based on semantic similarity (cosine similarity + TTL + LRU eviction), reducing token usage and latency for repeated queries
- **Multi-Model Management** — Load, unload, and switch between multiple models simultaneously in the TUI server panel
- **Multimodal Model Support** — Automatic mmproj (multimodal projector) detection and download for vision models (llama.cpp)
- **CLI Commands** — Full command-line interface for scripting and automation
- **Multiple Backends** — llama.cpp (CUDA/ROCm/Vulkan/Metal/CPU), vLLM (CUDA/ROCm), ONNX Runtime, and [Magnitude](https://github.com/magnitudedev/magnitude) (`--backend magnitude`)
- **GPU Auto-Download** — Automatically downloads the correct GPU-accelerated llama-server binary (Vulkan for Linux, CUDA for Windows, Metal for macOS) based on detected hardware
- **HuggingFace Integration** — Search, download, and manage models from HuggingFace Hub with automatic mmproj download
- **Native MCP Server (stdio & HTTP)** — Full Model Context Protocol (JSON-RPC 2.0) server via `athenas mcp` (stdio) and `POST /mcp` / `POST /v1/mcp` (HTTP), exposing 10 tools, 4 resources, and 2 prompts so Claude Code, Cursor, OpenCode, and other MCP clients can inspect hardware, manage models/profiles, and delegate local inference
- **OpenAI & Anthropic-Compatible API Server** — Drop-in replacement for OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`) and **Anthropic (`/v1/messages` with streaming SSE, `thinking`, `tool_use`, and `x-api-key` auth)** so tools like Claude Code plug in natively
- **SSD/NVMe Streaming & Lazy Tensor Loading** — Configurable `--load-mode` (`auto`, `mmap`, `mlock`, `mmap+mlock`, `dio` DirectIO, `none`) and `--lazy-mode` (`auto`, `on`, `off`) to run models larger than RAM/VRAM directly from NVMe
- **Manual MoE Smart Offload & GPU Expert Cache** — Keep attention, KV cache, and shared experts on GPU while placing routed MoE experts in CPU RAM (`--cpu-moe` / `--n-cpu-moe N`) with an optional GPU hot-expert cache (`--moe-cache-mib`)
- **Speculative Decoding (Draft, MTP & N-gram)** — Supports dedicated draft models (`auto` or explicit path), built-in Multi-Token Prediction (`draft-mtp`), and zero-VRAM N-gram modes (`ngram-cache`, `ngram-simple`, `ngram-mod`)
- **Dedicated GGUF Embeddings** — Automatically detects embedding architectures, uses the model's trained context, and starts llama-server in embedding mode
- **Clef Decision Models** — Load Clef GGUF models and answer typed questions via `POST /v1/systemone` (choice, score, noul); chat/completions are rejected with a clear error
- **Reasoning/Thinking Mode** — Support for reasoning models (Qwen3.5, DeepSeek R1, etc.) with configurable thinking budget
- **Audio Transcription (Whisper)** — Transcribe audio files with Whisper models via CLI (`athenas transcribe`) or API (`/v1/audio/transcriptions`). Auto-downloads whisper-cli binary, supports text/JSON/SRT/VTT output formats, and language hints
- **Hardware Auto-Detection** — Automatically detects CUDA, ROCm, Vulkan, and Metal
- **Auto Resource Limits** — Automatically caps threads, context size, and batch size based on available hardware
- **RAM Pre-Flight Check** — Server panel shows live RAM/VRAM usage and blocks startup if the selected model doesn't fit (with Auto Resource Limits enabled)
- **API Key Generation** — Generate random admin keys with OS entropy directly from the TUI server panel
- **Streaming** — Real-time token streaming in both TUI and API server
- **File Upload** — Upload images and files via `/v1/files` endpoint for multimodal inference
- **Self-Update** — Built-in `athenas update` command to upgrade to the latest release
- **Model Management** — List, search, download, inspect, and remove local models
- **Backend Benchmarking** — Compare backend performance with `athenas backend benchmark`
- **LoRA Adapters** — Load multiple LoRA adapters for model customization
- **Parallel Inference Slots** — Configurable parallel decoding slots for batched inference
- **Vector Store** — Integrated vector store for RAG (retrieval-augmented generation)
- **OpenTelemetry Observability** — Full OTEL support: distributed traces, logs, and metrics via OTLP gRPC. W3C Trace Context extraction for cross-service dependency topology. Configurable resource attributes (service name, version, namespace, environment, instance ID)
- **IP Filtering** — Allowlist/denylist for IP-based access control
- **RemoteBackend** — TUI chat automatically connects to detached server via HTTP API

## Installation

### One-Line Install (Linux & macOS)

```bash
curl -fsSL https://github.com/Kodjaoglanian/athenas-studio/releases/latest/download/install.sh | bash
```

### One-Line Install (Windows PowerShell)

```powershell
irm https://github.com/Kodjaoglanian/athenas-studio/releases/latest/download/install.ps1 | iex
```

### Supported Platforms

| OS | Architecture | Target |
|----|-------------|--------|
| Linux | x86_64 | `x86_64-unknown-linux-gnu` |
| Linux | x86_64 (musl) | `x86_64-unknown-linux-musl` |
| Linux | ARM64 | `aarch64-unknown-linux-gnu` |
| Linux | ARM64 (musl) | `aarch64-unknown-linux-musl` |
| macOS (Intel) | x86_64 | `x86_64-apple-darwin` |
| macOS (Apple Silicon) | ARM64 | `aarch64-apple-darwin` |
| Windows | x86_64 | `x86_64-pc-windows-msvc` |
| Windows | ARM64 | `aarch64-pc-windows-msvc` |

The installer automatically detects your platform, downloads the latest release, verifies the SHA256 checksum, installs the binary to `~/.athenas/bin`, and adds it to your PATH.

### From Source

```bash
git clone https://github.com/Kodjaoglanian/athenas-studio.git
cd athenas-studio
cargo build --release
# Binary at target/release/athenas
```

### Prerequisites

- **Rust** 1.70+ (install via [rustup](https://rustup.rs)) — only needed for building from source
- **llama.cpp** — **Automatically downloaded** on first run. The correct GPU-accelerated binary (Vulkan/CUDA/ROCm/Metal) is selected based on your hardware. You can also install `llama-server` manually in PATH if you prefer a custom build.
- **vLLM** — `pip install vllm` (for vLLM backend, requires CUDA or ROCm)
- **Magnitude** — `curl -fsSL https://magnitude.dev/install.sh | sh` (optional pluggable backend via `magnitude serve`)

#### GPU Support on Linux

On Linux, athenas-studio downloads the **Vulkan** binary from llama.cpp releases (no CUDA prebuilt available for Linux). Vulkan works with NVIDIA, AMD, and Intel GPUs.

Make sure you have Vulkan libraries installed:
```bash
# Ubuntu/Debian
sudo apt install -y libvulkan1 mesa-vulkan-drivers

# Fedora
sudo dnf install -y vulkan-loader

# Arch
sudo pacman -S vulkan-icd-loader
```

For NVIDIA GPUs, also ensure your driver supports Vulkan (driver >= 390.x).

### Global Flags

All commands support these optional flags:

| Flag | Short | Description |
|------|-------|-------------|
| `--verbose` | `-v` | Enable info-level logging |
| `--debug` | `-d` | Enable debug-level logging |

## Usage

### Start TUI (default)
```bash
athenas
```

The TUI provides 6 tabs (F1–F6):

| Key | Tab | Description |
|-----|-----|-------------|
| F1 | Chat | Interactive chat with streaming responses |
| F2 | Models | List local models, load/unload models |
| F3 | Browser | Search and download models from HuggingFace |
| F4 | Server | Configure and manage the API server with multi-model support |
| F5 | Settings | Edit inference settings (GPU, temperature, threads, etc.) |
| F6 | Logs | Live server logs and tracing output |

You can also use **Tab** to cycle between tabs.

#### TUI Settings (F5)

The settings page lets you configure all inference parameters:
- **Device** — Toggle between CPU and GPU (Enter to toggle)
- **GPU Runtime** — Cycle through Auto/CUDA/ROCm/Vulkan/Metal/CPU (Enter to cycle)
- **GPU Layers** — Number of layers to offload to GPU (-1 = all)
- **Temperature, Top-P, Max Tokens** — Sampling parameters
- **Context Size, Batch Size, Threads** — Performance tuning
- **Flash Attention, Streaming, Reasoning** — Feature toggles

All changes are saved to `~/.athenas/config.toml` and applied immediately.

#### TUI Chat (F1)

The chat tab provides an interactive conversation interface with the loaded model:

**Keyboard shortcuts:**
| Key | Action |
|-----|--------|
| Enter | Send message |
| Shift+Enter | Insert newline (multi-line input) |
| Esc | Cancel ongoing generation |
| Tab | Toggle reasoning/thinking section |
| Up/Down | Scroll chat (single-line input) / navigate input (multi-line) |
| Ctrl+Up/Down | Always scroll chat |
| PageUp/PageDown | Jump 20 lines |
| Home/End | Jump to top/bottom |

**Chat commands:**
| Command | Description |
|---------|-------------|
| `/system <prompt>` | Set a custom system prompt for the model |
| `/system` | Show current system prompt |
| `/system clear` | Remove system prompt |
| `/clear` | Clear all messages |
| `/unload` | Unload the current model from memory |
| `/model` or `/models` | Switch to model list (F2) |
| `/browser` | Switch to HuggingFace browser (F3) |
| `/server` | Switch to server panel (F4) |
| `/settings` | Switch to settings (F5) |
| `/logs` | Switch to logs (F6) |
| `/help` | Show all commands |
| `/quit` | Show quit instructions (Ctrl+C) |

**Markdown rendering:** Assistant messages are rendered with markdown formatting — headers, bold, italic, inline code, code blocks (with language label), lists, blockquotes, horizontal rules, and links. User and system messages display as plain text.

**Reasoning/thinking:** Models that produce reasoning tokens (Qwen3.5, DeepSeek R1) show a collapsible "Thinking" section. Press Tab to expand/collapse. The section shows a preview when collapsed.

#### TUI Server Panel — Multi-Model Management (F4)

When the server is running, you can:
1. Use **Left/Right** on the **Model** field to select a different model
2. Navigate to **▶ Load Additional Model** and press **Enter** to load it alongside the existing model
3. Use **■ Unload** (Left/Right to select, Enter to unload) to remove a model from memory
4. Use **★ Default** (Left/Right to select, Enter to set) to choose which model handles requests without a `model` field
5. The **LOADED MODELS** section shows all active models with their IDs, backends, and default status (★)

#### TUI Server Panel — Enterprise Configuration (F4)

The server panel (F4) also provides full configuration for enterprise features:

- **ADVANCED:** Parallel Slots, LoRA Adapters (comma-separated paths)
- **VECTOR STORE:** Enable/disable, Max Documents, Default Top-K
- **TRACING:** OpenTelemetry enable, OTLP Endpoint, Service Name, Sample Ratio, Export Logs, Export Metrics, Service Namespace, Environment
- **SECURITY:** IP Allowlist, IP Denylist (comma-separated IPs/CIDRs)

The hardware banner shows live **free/total RAM** and **free VRAM**, plus an **Est. load** line with a colored verdict (✓ fits / ⚠ tight / ✗ does NOT fit) that updates as you cycle models — so you know whether a model will fit *before* starting the server.

When Auto Resource Limits is enabled, a **RAM pre-flight check** blocks startup with a clear message if the selected model doesn't fit in available memory.

All fields are editable (Enter to edit, Esc to cancel) or toggleable (Enter to toggle ON/OFF), and persist to `~/.athenas/config.toml`.

**Navigation shortcuts:**
- **PageUp / PageDown** — Jump 10 fields at a time
- **G** (on API Key field) — Generate a random admin key (OS-entropy UUIDv4)
- **X** (on API Key field) — Clear the API key (disables auth)

### Chat in terminal
```bash
athenas chat model.gguf
athenas chat --backend llama.cpp --gpu-layers -1 --context-size 4096
```

### One-shot inference
```bash
athenas run model.gguf "What is the meaning of life?"
athenas run model.gguf "Explain quantum computing" --temperature 0.3 --max-tokens 512
```

### Start API server
```bash
athenas serve model.gguf --port 8080
athenas serve model.gguf --host 0.0.0.0 --port 8080 --backend vllm
```

#### Production server flags

```bash
athenas serve model.gguf \
  --host 0.0.0.0 \
  --port 8080 \
  --max-concurrent 20 \
  --rate-limit 50 \
  --timeout 300 \
  --max-body-size 50
```

| Flag | Default | Description |
|------|---------|-------------|
| `--max-concurrent` | 10 | Max simultaneous inference requests (semaphore) |
| `--rate-limit` | 20 | Requests per second per IP (token bucket) |
| `--timeout` | 300 | Request timeout in seconds |
| `--max-body-size` | 10 | Max request body size in MB |

### Search HuggingFace
```bash
athenas models search "llama 3" --gguf
athenas models search "mistral" --pipeline text-generation
```

### Download a model
```bash
athenas models pull TheBloke/Llama-2-7B-Chat-GGUF
athenas models pull TheBloke/Llama-2-7B-Chat-GGUF --file llama-2-7b-chat.Q4_K_M.gguf
```

When pulling a multimodal model (e.g., Llama-3.2-Vision), the mmproj file is automatically detected and downloaded alongside the model. No manual configuration needed — the mmproj is auto-detected at load time.

### List local models
```bash
athenas models list
```

### Show model details
```bash
athenas models info llama-2-7b-chat
```

### Remove a local model
```bash
athenas models remove llama-2-7b-chat
```

### Show hardware info
```bash
athenas hardware
```

### List backends
```bash
athenas backend list
```

### Benchmark backends
```bash
athenas backend benchmark
athenas backend benchmark --model model.gguf
```

### Configuration
```bash
athenas config show
athenas config get inference.default_backend
athenas config set inference.default_backend llama.cpp
athenas config set huggingface.token hf_xxxxx
athenas config init  # reset to defaults
```

### Login to HuggingFace Hub
```bash
athenas login --token hf_xxxxx
```

### Update athenas to latest release
```bash
athenas update
```

### Transcribe audio with Whisper
```bash
# Basic transcription (text output)
athenas transcribe audio.wav --model whisper-large-v3-Q4_K_M.gguf

# With language hint and JSON output
athenas transcribe audio.mp3 --model whisper-large-v3-Q4_K_M.gguf --language pt --format json

# Translate to English with SRT subtitles
athenas transcribe audio.flac --model whisper-large-v3-turbo-Q4_K_M.gguf --translate --format srt
```

Supported audio formats: WAV, MP3, FLAC, OGG, M4A, and more (whisper.cpp handles conversion automatically).

Output formats:
- `text` — Plain text transcription (default)
- `json` — Structured JSON with segments and timestamps
- `srt` — SubRip subtitle format
- `vtt` — WebVTT subtitle format

## API Server Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completions (with SSE streaming) |
| `/v1/completions` | POST | Text completions (with SSE streaming) |
| `/v1/responses` | POST | OpenAI Responses API (with SSE streaming) |
| `/v1/messages` | POST | **Anthropic Messages API** (streaming SSE, `thinking`, `tool_use`, `x-api-key`) |
| `/mcp` & `/v1/mcp` | POST | **Model Context Protocol (MCP)** JSON-RPC 2.0 endpoint (tools, resources, prompts) |
| `/v1/embeddings` | POST | Text embeddings (OpenAI-compatible) |
| `/v1/systemone` | POST | Clef / decision models (`state` + typed `questions`; proxied to llama-server) |
| `/v1/models` | GET | List loaded models |
| `/v1/models/load` | POST | Load an additional model at runtime |
| `/v1/models/unload` | POST | Unload a model by ID |
| `/v1/models/default` | POST | Set default model for requests without `model` |
| `/v1/models/:id/profile` | GET / PUT / DELETE | Read, hot-update, or reset per-model profile (`~/.athenas/profiles/*.toml`) |
| `/v1/files` | POST | Upload files for multimodal inference (images, documents) |
| `/v1/audio/transcriptions` | POST | Transcribe audio with Whisper (multipart: file, model, language, response_format) |
| `/v1/health` | GET | Health check with model info, uptime, and backend status |
| `/v1/ready` | GET | Kubernetes readiness probe (503 if no model loaded) |
| `/health` | GET | Alias for `/v1/health` |
| `/metrics` | GET | Prometheus-compatible metrics (request count, latency, tokens, errors) |
| `/v1/cache/stats` | GET | Semantic cache statistics (hits, misses, evictions, entries) |
| `/v1/cache/clear` | POST | Clear the semantic cache |

### Multi-Model API

The server supports loading multiple models simultaneously. Each model gets a unique ID.

```bash
# Load an additional model at runtime
curl http://127.0.0.1:8080/v1/models/load \
  -H "Content-Type: application/json" \
  -d '{
    "model_path": "/path/to/second-model.gguf",
    "gpu_layers": -1,
    "context_size": 4096,
    "mmproj_path": "/path/to/mmproj.gguf",
    "set_default": false
  }'

# Unload a model by ID
curl http://127.0.0.1:8080/v1/models/unload \
  -H "Content-Type: application/json" \
  -d '{"model_id": "model-1"}'

# Hot-update per-model sampling defaults (no reload needed)
curl -X PUT http://127.0.0.1:8080/v1/models/model-1/profile \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 0.25,
    "min_p": 0.05,
    "repeat_penalty": 1.08,
    "max_tokens": 4096
  }'
```

### Multimodal API

Upload images and use them in chat completions:

```bash
# Upload an image
curl http://127.0.0.1:8080/v1/files \
  -F "file=@photo.jpg"

# Use the image in a chat completion
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.2-vision",
    "messages": [{"role": "user", "content": [
      {"type": "text", "text": "What is in this image?"},
      {"type": "image_url", "image_url": {"url": "file:photo.jpg"}}
    ]}],
    "stream": false
  }'
```

### Example: Using with curl
```bash
# Chat completion
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b-chat",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": false
  }'

# Streaming
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -N \
  -d '{
    "model": "llama-2-7b-chat",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

### Using with MCP Clients (`athenas mcp` & `POST /mcp`)

Add Athenas Studio as an MCP server in Claude Code, Cursor, OpenCode, or any MCP-compatible client:

```json
{
  "mcpServers": {
    "athenas": {
      "command": "athenas",
      "args": ["mcp"]
    }
  }
}
```

Or connect over Streamable HTTP to `http://127.0.0.1:8080/mcp` (supports `Authorization: Bearer` and `x-api-key`). See the [MCP Server Wiki](https://github.com/Kodjaoglanian/athenas-studio/wiki/MCP-Server) for all 10 tools, 4 resources, and 2 prompts.

### Using with Anthropic API / Claude Code (`/v1/messages`)

```bash
# Point Claude Code or any Anthropic SDK directly to Athenas Studio
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=local

# Direct curl test
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: local" \
  -d '{
    "model": "MiniCPM5-15B-A2.5B-Q4_K_M",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Using with OpenAI Python client
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

response = client.chat.completions.create(
    model="llama-2-7b-chat",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

### Embeddings API

Dedicated GGUF embedding models such as EmbeddingGemma and EmbeddingGemma 2 are
detected from their GGUF metadata. Athenas automatically enables llama-server's
embedding mode, caps the context to the model's trained context length, and
refreshes an outdated managed llama-server once when it lacks the architecture.
The configured batch size is passed to llama-server as both `--batch-size` and
`--ubatch-size` (physical microbatch). Without `--ubatch-size`, llama.cpp keeps
the default physical limit of 512 tokens.

```bash
curl http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer sk-ath-your-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embeddinggemma-300M-BF16",
    "input": "Text to embed"
  }'
```

The bearer token must be an Athenas key created in **F4 → Manage API Keys**.
Provider credentials such as OpenAI or OpenRouter keys are only used for their
respective remote backends.

### Decision models API (Clef)

Clef models do not generate tokens. Use **`POST /v1/systemone`** with a `state`
and a `questions` map (`choice`, `score`, or `noul`). Chat and completion
requests are rejected by Athenas instead of failing inside llama-server with a
logits error. The configured batch size is applied as both logical and physical
batch (`--ubatch-size`), which matters when the encoded prompt exceeds 512
tokens.

```bash
curl http://127.0.0.1:8080/v1/systemone \
  -H "Authorization: Bearer sk-ath-your-key" \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Checkout errors are blocking orders.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {
          "billing": "payments and refunds",
          "technical": "bugs and outages"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Is this urgent?"
      }
    }
  }'
```

See the [wiki — Decision Models](https://github.com/Kodjaoglanian/athenas-studio/wiki/Decision-Models) for question types and batch tuning.

### Audio transcription via API

```bash
# Transcribe via curl (multipart form)
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=whisper-large-v3-Q4_K_M.gguf" \
  -F "language=pt" \
  -F "response_format=json"

# Get SRT subtitles
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F "file=@audio.mp3" \
  -F "model=whisper-large-v3-turbo-Q4_K_M.gguf" \
  -F "response_format=srt"
```

## OpenTelemetry Observability

Athenas Studio exports three OpenTelemetry signals via OTLP gRPC:

| Signal | Description |
|--------|-------------|
| **Traces** | Distributed spans for inference requests, model loading, and API handlers |
| **Logs** | `tracing` events (info, warn, error) bridged to OTEL logs |
| **Metrics** | Request count, latency histograms, token throughput, error rates |

### W3C Trace Context (Dependency Topology)

The server extracts the `traceparent` HTTP header from incoming requests and creates server spans as children of the caller's trace. This enables observability platforms (Autopsy, Jaeger, Grafana Tempo, Datadog) to infer service-to-service dependency edges.

When an instrumented client (Python OTEL SDK, OpenTelemetry Java, etc.) sends a request with a `traceparent` header, the Athenas server span inherits the client's `trace_id` and `parent_span_id`, creating a cross-service trace.

### Resource Attributes

| Attribute | Source |
|-----------|--------|
| `service.name` | `service_name` config (default: `athenas-studio`) |
| `service.version` | Crate version |
| `host.name` | System hostname |
| `service.instance.id` | `hostname:PID` (auto) or `service_instance_id` config |
| `service.namespace` | `service_namespace` config |
| `deployment.environment.name` | `environment` config |

### Configuration

```toml
[server.otel]
enabled = true
endpoint = "http://10.70.41.204:4317"  # OTLP gRPC collector
service_name = "athenas-studio s0062"
sample_ratio = 1.0              # 1.0 = all traces, 0.1 = 10% sampled
export_logs = true              # bridge tracing events to OTEL logs
export_metrics = true           # export metrics via OTLP
environment = "production"
service_namespace = "athenas-cluster"
```

### Compatible Collectors

Any OTLP-compatible collector works:
- **Autopsy** — Local TUI observability platform (recommended for homelab/dev)
- **Jaeger** — Distributed tracing backend
- **Grafana Tempo / Loki / Mimir** — Full observability stack
- **Datadog Agent** — OTLP ingestion
- **OpenTelemetry Collector** — Standard collector with pipeline configuration

## Architecture

```
athenas-studio/
├── crates/
│   ├── athenas-core/        # Config, storage, hardware detection, model registry
│   ├── athenas-inference/   # Backend trait, llama.cpp, vLLM, ONNX, Magnitude & RemoteBackend
│   ├── athenas-hub/         # HuggingFace API client, download manager
│   ├── athenas-server/      # OpenAI-compatible API server (axum), multi-model manager, OTEL tracing/logs/metrics
│   ├── athenas-tui/         # Terminal UI (ratatui + crossterm), server panel with multi-model, enterprise configs
│   └── athenas-cli/         # CLI entry point (clap)
├── .github/workflows/       # CI, release & PR build pipelines
├── install.sh               # Linux/macOS installer script
├── install.ps1              # Windows installer script
├── Cargo.toml               # Workspace
├── LICENSE                  # MIT
├── CONTRIBUTING.md          # Contribution guide
└── README.md                # This file
```

## Configuration

Config file: `~/.athenas/config.toml`

Models directory: `~/.athenas/models/`

```toml
version = "0.11.0"

[paths]
models_dir = "~/.athenas/models"
cache_dir = "~/.athenas/cache"
data_dir = "~/.athenas/data"

[inference]
default_backend = "auto"        # auto, llama.cpp, vllm, onnx, magnitude
default_gpu_layers = -1         # -1 = all, 0 = CPU only
gpu_runtime = "auto"            # auto, cuda, rocm, vulkan, metal, cpu
# gpu_device = 0                # GPU index (0, 1, 2, ...). None = auto
default_context_size = 4096
default_batch_size = 512
default_ubatch_size = 512        # physical GPU microbatch (decoupled from batch_size)
default_threads = 0             # 0 = auto-detect (leaves 1 core free)
flash_attention = true
kv_cache_type = "q8_0"          # f16, q8_0 (~50% less KV RAM), q4_0 (requires flash_attention)
default_temperature = 0.7
default_top_p = 0.9
# default_min_p = 0.05          # optional min-p sampler
# default_top_k = 40            # optional top-k sampler
# default_repeat_penalty = 1.08 # optional repeat penalty
default_max_tokens = 2048
streaming_enabled = true
# Reasoning/Thinking mode (Qwen3.5, DeepSeek R1, etc.)
reasoning_enabled = true
reasoning_budget = -1           # -1 = unlimited, 0 = off, N = token limit
# Hardware protection
ram_reserve_mb = 2048           # MB reserved for OS
cpu_reserve_cores = 1           # cores to leave free
auto_resource_limits = true     # auto-cap threads/ctx/batch based on hardware
# Advanced inference
lora_paths = []                 # LoRA adapter paths (e.g. ["/path/to/adapter.gguf"])
parallel_slots = 1              # parallel decoding slots (1=safe, 4=resilient but more RAM)
# draft_model = "auto"          # none/empty=off, "auto"=sibling dspark/dflash, or GGUF path
draft_max_tokens = 4            # max tokens proposed per draft step
draft_min_ctx = 512
spec_mode = "none"              # none, draft-mtp, ngram-cache, ngram-simple, ngram-mod
prompt_cache_enabled = true     # persist KV prompt prefixes to disk (--slot-save-path + --cache-reuse)
load_mode = "auto"              # auto, mmap, mlock, mmap+mlock, dio (DirectIO NVMe), none
lazy_mode = "auto"              # auto, on, off (stream large tensors on demand from NVMe; requires mmap)
moe_offload = "off"             # off, all-cpu (--cpu-moe), first-n-layers (--n-cpu-moe)
moe_cpu_layers = 0              # first N MoE layers kept in CPU RAM when moe_offload = "first-n-layers"
moe_cache_mib = 0               # GPU cache (MiB) for hot MoE experts kept on CPU (0 = disabled)
moe_cache_cpu_share = 0.0       # fraction (0.0-1.0) of MoE cache misses computed on CPU (--moe-cache-cpu-share)
auto_install_deps = false       # allow apt/dnf/pacman to install missing libs (libgomp, Vulkan)

[server]
default_host = "127.0.0.1"
default_port = 8080
cors_enabled = true
# api_key = "your-secret-key"   # optional auth
max_concurrent_requests = 10    # max simultaneous inferences
rate_limit_per_second = 20      # token bucket per IP
request_timeout_secs = 300      # kill stuck requests (must be >= prompt processing time)
max_body_size_mb = 10           # DoS protection
enable_metrics = true           # Prometheus /metrics endpoint
enable_compression = true       # gzip response compression
# IP filtering (empty allowlist = allow all)
ip_allowlist = []               # e.g. ["10.0.0.0/8", "192.168.1.100"]
ip_denylist = []                # e.g. ["10.0.0.5"]
# trust_proxy_headers = false   # read client IP from X-Forwarded-For (only behind a trusted proxy)
# max_loaded_models = 0         # 0 = unlimited simultaneous loaded models
# load_ram_check = true         # reject /v1/models/load when estimated RAM exceeds available

[server.vector_store]
enabled = false                 # enable integrated vector store for RAG
max_documents = 0               # 0 = unlimited
default_top_k = 5               # default search results count

[server.otel]
enabled = false                 # enable OpenTelemetry (traces + logs + metrics)
# endpoint = "http://localhost:4317"  # OTLP gRPC endpoint
service_name = "athenas-studio" # service name for traces, logs, metrics
sample_ratio = 1.0              # sampling ratio 0.0-1.0
export_logs = true              # export tracing events as OTEL logs via OTLP
export_metrics = true           # export metrics (request count, latency, etc.) via OTLP
# service_namespace = "production"    # service namespace (e.g. "production", "staging")
# environment = "production"          # deployment environment name
# service_instance_id = "host-123"    # auto-generated from hostname+PID if not set

[server.semantic_cache]
enabled = false                 # enable semantic caching for chat completions
similarity_threshold = 0.85     # cosine similarity threshold (0.0-1.0, higher = stricter matching)
ttl_secs = 3600                 # cache entry time-to-live in seconds (1 hour default)
max_entries = 1000              # maximum cache entries (LRU eviction when exceeded)

[huggingface]
# token = "hf_xxxxx"            # for gated models
default_revision = "main"

[logging]
level = "info"                  # trace, debug, info, warn, error
file_logging = false
```

## Backends

### llama.cpp
- **Best for:** Single-user inference, GGUF models, CPU/GPU mix, multimodal models
- **GPU support:** CUDA, ROCm, Vulkan, Metal
- **Multimodal:** Automatically detects and uses mmproj files for vision models
- **Install:** **Automatic** — the correct GPU-accelerated `llama-server` binary is downloaded on first run based on your OS and GPU. You can also build [llama.cpp](https://github.com/ggml-org/llama.cpp) manually and add `llama-server` to PATH.
- **New architectures:** If a managed binary does not recognize a text architecture (for example `clef` decision models), Athenas downloads the latest compatible `llama-server` once and retries. External binaries and non-text architectures (Whisper, TTS, CLIP) are left unchanged.
- **Decision models:** Clef does not generate tokens. Call `POST /v1/systemone` with a `state` and typed questions (`choice`, `score`, or `noul`). Chat and completion requests are rejected instead of failing inside llama-server. The configured batch size is passed as both logical and physical (`--ubatch-size`) so large decision prompts are not capped at 512 tokens.

| Platform | GPU | Binary downloaded |
|----------|-----|--------------------|
| Linux + NVIDIA | Yes | `bin-ubuntu-vulkan-x64.tar.gz` |
| Linux + AMD | Yes | `bin-ubuntu-vulkan-x64.tar.gz` |
| Linux + Intel | Yes | `bin-ubuntu-vulkan-x64.tar.gz` |
| Linux | None | `bin-ubuntu-x64.tar.gz` (CPU-only) |
| Windows + NVIDIA | Yes | `bin-win-cuda-12.4-x64.zip` |
| Windows + AMD | Yes | `bin-win-vulkan-x64.zip` (ROCm fallback) |
| macOS | Apple Silicon | Metal (built into all macOS binaries) |

**Note:** On Linux, there is no CUDA prebuilt binary from llama.cpp. We use Vulkan instead, which works with all GPU vendors. Performance is comparable to CUDA for inference.

### vLLM
- **Best for:** High-throughput serving, multi-user, PagedAttention
- **GPU support:** CUDA, ROCm
- **Install:** `pip install vllm`

### Magnitude
- **Best for:** Running supported GGUF models through [Magnitude](https://github.com/magnitudedev/magnitude) while keeping Athenas's OpenAI/Anthropic APIs, MCP server, API keys, OTEL, and TUI on top
- **Install:** `curl -fsSL https://magnitude.dev/install.sh | sh` (Windows: `irm https://magnitude.dev/install.ps1 | iex`)
- **Usage:** `athenas serve <model> --backend magnitude` or select `magnitude` in the TUI (`Server` / `Settings` tab)
- **How it works:** Attaches to an already-running `magnitude serve` daemon on `http://127.0.0.1:10100` (override with `ATHENAS_MAGNITUDE_URL`) or starts one automatically, registers the model folder via `magnitude models folders add`, loads/stops models via `magnitude models load/stop`, and proxies chat & SSE streaming to `/inference/v1/chat/completions`.
- **Notes:** Magnitude runs as a singleton daemon per user and does not expose native `/v1/embeddings` or Clef decision endpoints.

## CI/CD

The project includes three GitHub Actions workflows:

- **CI** (`ci.yml`) — Formatting checks, clippy lints, tests, and cross-compilation for all supported targets
- **Release** (`release.yml`) — Triggered on version tags (`v*`), builds and publishes binaries for all platforms with SHA256 checksums and install scripts
- **PR Build** (`pr-build.yml`) — Build verification on pull requests

## License

MIT — See [LICENSE](LICENSE)
