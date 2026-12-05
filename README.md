# Cipanion

**Zero-Config Rust LLM Inference Engine & Local AI Studio for Consumer Hardware and Large MoE Models**  
*Part of [Tapirus Tech Lab](https://tapirusdb.com/cipanion) · Current Release: `v0.3.13` (`Apache-2.0`)*

Website & Downloads: **[tapirusdb.com/cipanion](https://tapirusdb.com/cipanion)** · Prebuilt Binaries & Installer: **[GitHub Releases](https://github.com/tapiruslab/cipanion/releases)**

Cipanion is a modular, pure-Rust LLM runtime designed to run dense and Mixture-of-Experts (MoE) GGUF models on ordinary laptops and desktops—without Python, PyTorch, or mandatory CUDA toolkits:

- **Cipanion CLI & OpenAI/Anthropic/Ollama Server (`cipanion`, ~3.2 MiB):** 6-crate pure-Rust engine with **zero external runtime dependencies** (`cipanion-core` through `cipanion-cli`), including a built-in pure-Rust `/FlateDecode` + `/ToUnicode` CMap PDF extractor, E-Means IVF topic clustering, and embedded Studio Web UI.
- **Cipanion Studio Desktop (`cipanion-studio.exe`, ~8.5 MiB on Windows x64):** Native standalone Win32 WebView2 desktop window bundling the 1-Click Model Hub, Project Folders + PDF/Web-URL/Vision attachment chat, live indexing progress bar, and embedded **TapirusDB v1.3.0** `.tapir` hybrid BM25/Vector memory & Disk IVF-EMEANS (`TPIVFE01`) RAG (or shared team **TapisaurusDB** cluster via `CIPANION_TAPISAURUS_URL`). On **macOS and Linux**, `cipanion ui` launches the identical Studio Web UI directly in your default browser.

> **Supported Model Families & Capabilities (`v0.3.13`):** Unified Dual-System AI runtime combining **System-1 TAP Decision Engine** (`POST /v1/systemone`, JEV & Laya wire-compatible, BitNet 1.58-bit ternary, `<0.15ms` / `22,000+ decisions/sec`) with **System-2 Generative GGUF** (Llama 3/4, Qwen 2/2.5/3/3.5 + MoE, Gemma 1–4 + Vision `mmproj`, DeepSeek-V2/V3/R1 MLA, Inkling-2 Looped Transformer (`inkling2_loop`), OpenAI GPT-OSS, Nemotron-H Mamba-2, SmolLM2/SmolVLM2, Phi-3, StarCoder2, OLMo2 — `31` GGML quantization types). Accelerated by Tier-1 Adaptive Hot-Weight VRAM Cache + Async 2-Stage Lookahead MoE Expert Prefetching + Persistent `CIPHOT01` Hot-Expert Profiles + Native Multi-Token Prediction (`nextn` MTP), CUDA Tensor Core WMMA PTX + CUDA Graph Capture, Multi-GPU VRAM splitting, Live Vulkan SPIR-V (8 quant types + `DEVICE_LOCAL` VRAM weight cache + GPU FlashAttention `F32`/`F16`), Apple Metal (`Q4_K`/`Q5_K`/`Q6_K` + persistent `MTLBuffer` weight cache + GPU FlashAttention), AVX-512F/AVX2/FMA/NEON SIMD + physical-core prefill/decode threading, hybrid zero-copy OS `mmap`, Radix Paged Q4_0 KV-Cache + StreamingLLM in-place KV Context Shift + Persistent Disk `.ckv` KV Snapshots, Zero-RAM N-Gram Speculative Decoding + Adaptive `K`, Embedded **TapirusDB v1.3.0** (`DiskBackedIvfEmeansIndex` `TPIVFE01` + Hybrid RRF) + Zero-Dependency Remote **TapisaurusDB v0.2.0+** (`--tapisaurus-url`), **Live HuggingFace GGUF Auto-Discovery + Engine Compatibility Guard + Smart Quant Auto-Picker** (`GET /api/models/discover`, `GET /api/models/hf-repo`), Zero-Copy Ollama & LM Studio Model Auto-Import, On-Demand Auto-Load & `keep_alive` TTL Reaper, OpenAI `/v1/responses` + Native FIM `suffix` + Built-in MCP Server/Client (`POST /mcp`, `cipanion mcp`), Native Windows System Tray Daemon, Strict JSON Schema Grammar, Real-Time Tool Call Streaming, Multi-Model Pool, Enterprise RBAC + SHA-256 Audit Logs, Runtime GGUF LoRA, and `Modelfile` CLI (`pull`/`list`/`ps`/`rm`/`create`/`run`/`bench-ppl`/`systemone`/`mcp`).

## Quick Install

- **Windows x64 (1-Line PowerShell Installer + Studio Desktop + CLI):**
  ```powershell
  irm https://tapirusdb.com/cipanion/install.ps1 | iex
  cipanion ui
  ```
  Or download `Cipanion-Studio-0.3.13-Windows-x64.zip` from [tapirusdb.com/cipanion](https://tapirusdb.com/cipanion) or run the Inno Setup `-setup.exe` installer from [GitHub Releases](https://github.com/tapiruslab/cipanion/releases). See [packaging/windows/SIGNING.md](packaging/windows/SIGNING.md) for SHA-256 verification and SmartScreen instructions on unsigned open-source builds.
- **macOS (`arm64` / Intel) & Linux (`x86_64` / `aarch64`):**
  ```sh
  curl -fsSL https://tapirusdb.com/cipanion/install.sh | sh
  cipanion ui
  ```
- **Launch Coding Agents (`Claude Code` / `Codex CLI` / `OpenCode`) locally:**
  ```sh
  cipanion launch claude     # Claude Code via local Anthropic /v1/messages
  cipanion launch codex      # Codex CLI via local OpenAI /v1
  cipanion launch opencode   # OpenCode via local OpenAI /v1
  ```

## Architecture

Cipanion's core inference engine is structured as a 6-crate pure-Rust workspace (zero external crate dependencies), plus the standalone `crates/cipanion-desktop` native shell (`tao`/`wry`/`rfd`/`lopdf`/`tapirus`):

| Crate | Phase | Responsibility | Status |
| :--- | :---: | :--- | :---: |
| `cipanion-core` | Phase 1 | Zero-weight GGUF v2/v3 parser, GGML quantization math (`Q4_0`–`Q8_K`, `IQ1`–`IQ4`, `TQ1`/`TQ2`, `MXFP4`), and per-layer SSD byte-offset planner (`ModelLayout`). | Ready |
| `cipanion-scheduler` | Phase 2 | Zero-config CPU/RAM/VRAM auto-profiler, 3-tier memory scheduler (`FullVram`, `HybridVramRam`, `ThreeTierStreaming`, `MoeSmartCaching`), double-buffered `VramRingBuffer`, and byte-budgeted O(1) `MoeExpertCache` (LRU + pinning). | Ready |
| `cipanion-io-streamer` | Phase 3 | Zero-churn 64-byte aligned buffer pool, coalesced positioned NVMe I/O (`seek_read`/`read_at`), async double-buffered `LayerPrefetcher`, MoE 3D/indexed expert slice streaming (`MoeExpertStore`), and OS page-cache / working-set eviction (`posix_fadvise` on Linux, `SetProcessWorkingSetSize` on Windows). | Ready |
| `cipanion-compute` | Phase 4, 6–12 | Zero-dependency dynamic NVIDIA CUDA Driver API (`nvcuda.dll`/`libcuda.so.1`) + PTX 7.0 JIT GPU backend (`F32`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`) with Resident VRAM Weight Cache & async CUDA streams, cross-platform Vulkan Compute probe (`vulkan-1.dll`/`libvulkan.so.1`/`libMoltenVK.dylib`), hardware AVX2 `vpmaddubsw` int8 + `F16C` + `ARM64 NEON` kernels across 22 GGML types, persistent zero-spawn CPU worker pool, batched GEMM (`matmul`), QK-Norm / Post-Norm / Gemma-2 Soft-Capping / Partial RoPE, multi-precision GQA `KvCache`, MoE Top-K router, and 8-shader WGSL catalog. | Ready |
| `cipanion-runtime` | Phase 5–15 | Pure-Rust $O(N \log N)$ priority-queue GGUF tokenizer (SentencePiece + GPT-2/Qwen/Llama-3 BPE + zero-copy symbol arena + streaming UTF-8 decoder + chat templates), deterministic sampler + `JsonConstraint` structured JSON output (`response_format: json_object`), Layer-Major Batched Prompt Prefill (`forward_tokens_batch`), automatic Prefix KV-Cache reuse, pure-Rust RFC 1950/1951 `/FlateDecode` + `/ToUnicode` CMap PDF extractor (`pdf.rs`), 3-layer intelligent semantic chunking (`chunker-v3`) + **E-Means** IVF topic clustering (`emeans.rs`), end-to-end `CipanionRuntime` orchestrator, multi-threaded OpenAI/Anthropic/Ollama HTTP/SSE server, and zero-dependency embedded **Cipanion Studio Web UI** (`GET /`, `GET /api/studio/rag/progress`, `GET /api/studio/rag/clusters`, `GET /api/status`, `POST /api/cache/clear`). | Ready |
| `cipanion-cli` | CLI | Single binary (`cipanion`) for hardware profiling, GGUF inspection, 3-tier planning, I/O, kernel & end-to-end model benchmarking (`bench-io`, `bench-compute`, `bench-model`), streaming text generation (`run`), interactive multi-turn chat REPL (`chat`), embedded browser Web UI (`ui`), Universal AI Gateway serving (`serve --open`), and 1-command coding agent launcher (`launch claude|codex|opencode`). | Ready |

## Quick Start

```bash
# Build & run tests across all workspace crates
cargo test --workspace

# Inspect host CPU, RAM, and GPU/VRAM profile
cargo run -p cipanion-cli -- hw

# Inspect a GGUF file without loading model weights into RAM
cargo run -p cipanion-cli -- inspect /path/to/model.gguf

# Compute an automatic 3-tier VRAM / RAM / NVMe execution plan
cargo run -p cipanion-cli -- plan /path/to/model.gguf

# Simulate a 4 GiB VRAM + 16 GiB RAM machine on any GGUF model
cargo run -p cipanion-cli -- plan /path/to/model.gguf --vram-gb 4 --ram-gb 16 --ctx 4096

# Benchmark async double-buffered NVMe layer prefetch streaming
cargo run -p cipanion-cli -- bench-io /path/to/model.gguf --passes 1 --ring-slots 2 --workers 2

# Benchmark multi-threaded quantized CPU SIMD matvec & batched GEMM kernels
cargo run --release -p cipanion-cli -- bench-compute --rows 2048 --cols 2048 --iters 10

# Benchmark end-to-end batched prefill, decode & prefix KV-cache reuse (real GGUF or synthetic Dense/MoE)
cargo run --release -p cipanion-cli -- bench-model --synthetic dense --prompt-tokens 32 --gen-tokens 16
cargo run --release -p cipanion-cli -- bench-model --synthetic moe --prompt-tokens 32 --gen-tokens 16

# Run end-to-end streaming inference on a local GGUF model
cargo run --release -p cipanion-cli -- run /path/to/model.gguf --prompt "Explain Rust ownership:" --max-tokens 128

# Launch interactive multi-turn terminal chat REPL (with automatic prefix KV-cache reuse)
cargo run --release -p cipanion-cli -- chat /path/to/model.gguf --system "You are a concise systems architect."

# Launch embedded zero-dependency Cipanion Studio Web UI directly in your browser
cargo run --release -p cipanion-cli -- ui /path/to/model.gguf --port 11434

# Low-RAM / Everyday PC mode (4-8 GB RAM, Q8_0 KV-cache, strict 2-slot NVMe ring)
cargo run --release -p cipanion-cli -- ui /path/to/model.gguf --profile eco

# Enterprise / HPC Server mode (OpenAI API + Web UI + Prometheus GET /metrics)
cargo run --release -p cipanion-cli -- serve /path/to/model.gguf --host 0.0.0.0 --port 11434 --profile hpc
```

## Multi-Edition Packaging & Installers

- **Windows 1-Line PowerShell, Inno Setup 6 & Portable Studio Bundle:** [packaging/windows/install.ps1](packaging/windows/install.ps1), [packaging/windows/cipanion.iss](packaging/windows/cipanion.iss), `packaging/windows/Start-Cipanion-Studio.cmd`, `packaging/windows/Start-Cipanion-Eco-LowRAM.cmd`
- **Microsoft Store (`MSIX`) Packaging Template ($0 SmartScreen-Free Route):** [packaging/windows/msix/build-msix.ps1](packaging/windows/msix/build-msix.ps1) & [packaging/windows/MSIX_AND_SIGNING_GUIDE.md](packaging/windows/MSIX_AND_SIGNING_GUIDE.md)
- **Windows SmartScreen & Code-Signing Guide:** [packaging/windows/SIGNING.md](packaging/windows/SIGNING.md)
  - Unsigned open-source Windows binaries may trigger Windows SmartScreen (*"Windows protected your PC"*). Verify integrity with `Get-FileHash <archive>.zip -Algorithm SHA256` against `SHA256SUMS.txt`, then click **More info** -> **Run anyway**.
  - Set repository secrets `WINDOWS_SIGNING_CERT_B64` and `WINDOWS_SIGNING_CERT_PASSWORD` to automatically Authenticode-sign `cipanion.exe`, `cipanion-studio.exe`, and the Inno Setup `-setup.exe` installer in CI, or `MS_STORE_IDENTITY_NAME` + `MS_STORE_PUBLISHER_ID` to generate a Microsoft Store `.msix`.
- **Linux & macOS Universal Installer:** `packaging/install.sh` (auto-detects `x86_64`/`aarch64`, verifies SHA-256, and falls back cleanly to Cargo source build if no prebuilt archive exists)
- **Linux Enterprise / HPC `systemd` Unit:** `packaging/systemd/cipanion.service`
- **Minimal Container Image (`FROM scratch`):** `Dockerfile` (~5 MiB static musl runtime exposing port `11434` and `/metrics`)
- **Automated CI & Multi-Platform Release Workflows:** `.github/workflows/ci.yml` (Clippy + Workspace + Windows Studio Desktop tests on every push/PR) and `.github/workflows/release.yml` (Windows Studio ZIP + Inno Setup installer + Linux GNU/musl + macOS `arm64`/`x86_64` + `SHA256SUMS.txt`)

## Author & License

Copyright (c) 2026 Ahmad Faiz (<faiz@tapirusdb.com>)  
Licensed under the [Apache License, Version 2.0](LICENSE).
