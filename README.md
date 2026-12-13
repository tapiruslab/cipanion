# Cipanion

**Zero-Config Rust LLM Inference Engine & Local AI Studio for Consumer Hardware and Large MoE Models**  
*Part of [Tapirus Tech Lab](https://tapirusdb.com/cipanion) · Current Release: `v0.3.27` (`Apache-2.0`)*

Website & Downloads: **[tapirusdb.com/cipanion](https://tapirusdb.com/cipanion)** · Prebuilt Binaries & Installer: **[GitHub Releases](https://github.com/tapiruslab/cipanion/releases)**

Cipanion is a modular, pure-Rust LLM runtime designed to run dense and Mixture-of-Experts (MoE) GGUF models on ordinary laptops and desktops—without Python, PyTorch, or mandatory CUDA toolkits:

- **Cipanion CLI & OpenAI/Anthropic/Ollama Server (`cipanion`, ~6.9 MiB on Windows x64):** 6-crate pure-Rust engine with **zero external runtime dependencies** (`cipanion-core` through `cipanion-cli`), including a built-in pure-Rust `/FlateDecode` + `/ToUnicode` CMap PDF extractor, pure-Rust `.docx`/`.pptx`/`.xlsx` Office document extractor, offline Whisper STT audio transcription engine (`POST /v1/audio/transcriptions` + `cipanion transcribe`), built-in `cipanion quantize` (`GgufWriter` + K/IQ encoders), E-Means IVF topic clustering, and embedded Studio Web UI.
- **Cipanion Studio Desktop (`cipanion-studio.exe`, ~8.5 MiB on Windows x64):** Native standalone Win32 WebView2 desktop window bundling the 1-Click Model Hub, Voice STT Mic & Read Aloud, Project Folders + Word/PPT/Excel/PDF/Web-URL/Vision attachment chat, live indexing progress bar, and embedded **TapirusDB v1.3.0** `.tapir` hybrid BM25/Vector memory & Disk IVF-EMEANS (`TPIVFE01`) RAG (or shared team **TapisaurusDB** cluster via `CIPANION_TAPISAURUS_URL`). On **macOS and Linux**, `cipanion ui` launches the identical Studio Web UI directly in your default browser.

> **Supported Model Families & Capabilities (`v0.3.27`):** Unified Dual-System AI runtime combining **System-1 TAP Decision Engine** (`POST /v1/systemone`, JEV & Laya wire-compatible, BitNet 1.58-bit ternary, `<0.15ms` / `22,000+ decisions/sec`) with **System-2 Generative GGUF** (Llama 3/4, Qwen 2/2.5/3/3.5 + MoE + Vision `mmproj`, Gemma 1–4 + Vision `mmproj`, OLMoE, DeepSeek-V2/V3/R1 MLA, Inkling-2 Looped Transformer (`inkling2_loop`), OpenAI GPT-OSS, Nemotron-H Mamba-2, SmolLM2/SmolVLM2, Phi-3, StarCoder2, OLMo2, plus native 2026 architectures `qwen4exp`, `deepseek32`/`4`/`41`, `glm4`/`4moe`/`-dsa`/`5-next`, `mistral4`/`-large4`, `kimi-linear`/`-k3`/`-k31`, `minimax-m2`/`-m3`, `mimo2`, and `step35` — `31` GGML quantization types, plus built-in Whisper STT GGML audio models). Accelerated by Tier-1 Adaptive Hot-Weight VRAM Cache + Async 2-Stage Lookahead MoE Expert Prefetching + Persistent `CIPHOT01` Hot-Expert Profiles + Native Multi-Token Prediction (`nextn` MTP), CUDA Dual FP16/FP32-acc 64×128 Pipelined WMMA Tensor Core + `dp4a` + FlashDecoding Split-4 + Full Single CUDA Graph Capture + Multi-GPU VRAM splitting, Live Vulkan SPIR-V (`13` quant types + `DEVICE_LOCAL` VRAM weight cache + GPU FlashAttention `F32`/`F16`), Apple Metal (batched 2D `matmul` + persistent `MTLBuffer` weight cache + GPU FlashAttention), Native AMD ROCm/HIP (`amdhip64` + `hiprtc`, batched 2D `matmul` + GPU FlashAttention + persistent VRAM weight cache), AVX-512F/AVX2/FMA/NEON SIMD (incl. `IQ4_XS` multi-accumulator kernels) + physical-core prefill/decode threading, hybrid zero-copy OS `mmap`, Radix Paged Q4_0 KV-Cache + StreamingLLM in-place KV Context Shift + Persistent Disk `.ckv` KV Snapshots, Zero-RAM N-Gram Speculative Decoding + Adaptive `K`, Embedded **TapirusDB v1.3.0** (`DiskBackedIvfEmeansIndex` `TPIVFE01` + Hybrid RRF) + Zero-Dependency Remote **TapisaurusDB v0.2.0+** (`--tapisaurus-url`), Pure-Rust Office Document RAG (`.docx`/`.pptx`/`.xlsx`) + Same-Domain Multi-Page Web Crawler (`sitemap.xml`, `llms.txt`, GitHub repo docs) + Global Multilingual BM25F/MMR Hybrid RAG + Smart Search (`CIPNVEC1`) & Knowledge Graph + Intelligent Session Memory for large files, Optional Perplexity-Style Live Multilingual Web Search (`POST /api/studio/web-search`, OFF by default, `Auto`/SearXNG/Brave/Tavily with global Unicode script routing & clickable citations), Offline Whisper STT (`/v1/audio/transcriptions`, `cipanion transcribe`, Studio Mic & Read Aloud), Built-In GGUF/SafeTensors Quantizer (`cipanion quantize`), **Live HuggingFace GGUF Auto-Discovery + Streaming SHA-256 Verification + Engine Compatibility Guard + Smart Quant Auto-Picker** (`GET /api/models/discover`, `GET /api/models/hf-repo`), Zero-Copy Ollama & LM Studio Model Auto-Import, On-Demand Auto-Load & `keep_alive` TTL Reaper, 30-minute idle SHA-256 auto-update checks, OpenAI `/v1/responses` + Native FIM `suffix` + Built-in MCP Server/Client (`POST /mcp`, `cipanion mcp`), Native Windows System Tray Daemon, Strict JSON Schema Grammar, Real-Time Tool Call Streaming, Multi-Model Pool, Enterprise RBAC + SHA-256 Audit Logs, Runtime GGUF LoRA, and `Modelfile` CLI (`pull`/`list`/`ps`/`rm`/`create`/`run`/`verify`/`bench-ppl`/`quantize`/`transcribe`/`systemone`/`mcp`).

## Quick Install

- **Windows x64 (1-Line PowerShell Installer + Studio Desktop + CLI):**
  ```powershell
  irm https://tapirusdb.com/cipanion/install.ps1 | iex
  cipanion ui
  ```
  Or download `Cipanion-Studio-0.3.27-Windows-x64.zip` from [tapirusdb.com/cipanion](https://tapirusdb.com/cipanion) or run the Inno Setup `-setup.exe` installer from [GitHub Releases](https://github.com/tapiruslab/cipanion/releases). See [packaging/windows/SIGNING.md](packaging/windows/SIGNING.md) for SHA-256 verification and SmartScreen instructions on unsigned open-source builds.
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
| `cipanion-compute` | Phase 4, 6–12 | Zero-dependency dynamic NVIDIA CUDA Driver API (`nvcuda.dll`/`libcuda.so.1`) + PTX JIT GPU backend (12 quant types: `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0`/`Q5_0`/`Q5_1`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/`IQ4_XS`, Dual FP16/FP32-acc Software-Pipelined 64×128 WMMA Tensor Core GEMM, `dp4a` Q8_1 matvec, FlashAttention-2 TC prefill + FlashDecoding Split-4 decode, Full-Model Single CUDA Graph capture/replay, and GPU-resident multi-slot batched serving), cross-platform Vulkan SPIR-V Compute (13 quant types + `DEVICE_LOCAL` VRAM cache + GPU FlashAttention), Apple Metal (13 quant types + persistent `MTLBuffer` cache + GPU FlashAttention), Native AMD ROCm/HIP (`amdhip64` + `hiprtc`, 13 quant types + FlashAttention), hardware AVX-512F/AVX2/FMA/F16C/ARM64 NEON SIMD across 31 GGML types, persistent zero-spawn CPU worker pool, GQA/MLA/Gated DeltaNet/Mamba-2, and multi-precision `KvCache`. | Ready |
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

# Benchmark end-to-end batched prefill, decode & concurrent multi-user serving
cargo run --release -p cipanion-cli -- bench-model /path/to/model.gguf --prompt-tokens 512 --gen-tokens 128 --no-spec
cargo run --release -p cipanion-cli -- bench-model /path/to/model.gguf --batch 8 --prompt-tokens 64 --gen-tokens 64

# Verify CPU vs GPU numerical parity (cosine similarity, KL divergence, top-1/top-5 match)
cargo run --release -p cipanion-cli -- verify /path/to/model.gguf --steps 16

# Measure real-text perplexity on any local GGUF model
cargo run --release -p cipanion-cli -- bench-ppl /path/to/model.gguf

# Run end-to-end streaming inference (text or multimodal Vision with --mmproj & --image)
cargo run --release -p cipanion-cli -- run /path/to/model.gguf --prompt "Explain Rust ownership:" --max-tokens 128
cargo run --release -p cipanion-cli -- run /path/to/qwen35.gguf --mmproj /path/to/mmproj-F16.gguf --image photo.png -p "Describe this image."

# Launch interactive multi-turn terminal chat REPL (with automatic prefix KV-cache reuse)
cargo run --release -p cipanion-cli -- chat /path/to/model.gguf --system "You are a concise systems architect."

# Launch embedded zero-dependency Cipanion Studio Web UI directly in your browser
cargo run --release -p cipanion-cli -- ui /path/to/model.gguf --port 11434

# Low-RAM / Everyday PC mode (4-8 GB RAM, Q8_0 KV-cache, strict 2-slot NVMe ring)
cargo run --release -p cipanion-cli -- ui /path/to/model.gguf --profile eco

# Enterprise / HPC Server mode (OpenAI API + Web UI + Prometheus GET /metrics)
cargo run --release -p cipanion-cli -- serve /path/to/model.gguf --host 0.0.0.0 --port 11434 --profile hpc
```

## Verified Benchmarks & Backend Matrix

Measured on Windows 11 x64 (`AMD Ryzen 5 7640HS` + `NVIDIA GeForce RTX 3050 6GB Laptop GPU`, full LTO release binary `6.94 MiB`, `--no-spec` unassisted throughput):

| Workload (`Qwen3-0.6B-Q4_K_M.gguf`) | Cipanion (`v0.3.18`) | Reference (`llama.cpp` b13002 Vulkan) | Notes |
| :--- | :---: | :---: | :--- |
| **Pure Decode (`tg128`, pos 1..128)** | **239.0 tok/s** | 237.5 tok/s | 100.6% parity · `dp4a` + Full-Model Single CUDA Graph (`1` exec) |
| **Long-Context Decode (`tg128`, ctx=512)** | **206.9 tok/s** | — | FlashDecoding Split-4 (`16` warps/head across all SMs) |
| **Warm Prompt Prefill (`pp512`)** | **7,405.1 tok/s** (`69.1 ms` TTFT) | 9,176.5 tok/s | 80.7% parity · Dual FP16/FP32-acc 64×128 Pipelined WMMA TC GEMM |
| **Concurrent Multi-User (`x4` / `x8` / `x16`)** | **194.0 / 307.2 / 305.3 agg tok/s** | — | 100% GPU-resident partitioned VRAM KV-cache (zero PCIe bounce) |
| **CPU vs GPU Parity (`verify`, 16 steps)** | **PASS** (`min_cos=0.99935`, `max_KL=0.00533`) | — | 28-layer dense verification |

### Multi-Architecture Real-GGUF Verification (End-to-End Measured)

| Real Model (GGUF on Disk) | Architecture & Quant | Perplexity (`bench-ppl`) | CPU vs GPU Parity (`cipanion verify`) | Throughput / Notes |
| :--- | :--- | :---: | :--- | :--- |
| **`Meta-Llama-3.1-8B-Instruct`** (`4.58 GiB`) | `llama` 32L Dense (`Q4_K`/`Q6_K`) | **8.71** | **PASS** (`min_cos=0.999865`, `max_KL=0.000705`, `top1=9/9`, `top5=100%`) | `Full-VRAM` on 6GB GPU · **CUDA Graph `1` exec** · **`23.9 tok/s`** decode · `311 tok/s` `pp128` |
| **`Qwen3.5-4B`** (`2.55 GiB`) + **`mmproj-F16`** (`0.63 GiB`) | `qwen35` 32L Hybrid Gated DeltaNet 3:1 + 24L Qwen3.5-VL ViT | **4.85** | **PASS** (`min_cos=0.999987`, `max_KL=0.000053`, `top1=9/9`, `top5=100%`) | Text (EN/BM + `<think>`) & **Live Vision (PNG + JPEG)** (`13.9–15.0 tok/s`) |
| **`OLMoE-1B-7B-0924-Instruct`** (`3.46 GiB`) | `olmoe` 16L **64-Expert Sparse MoE** (`IQ4_XS`) | **4.68** | **PASS** (`min_cos=0.999160`, `max_KL=0.002510`, `top1=9/9`, `top5=97.8%`) | Live Top-8 MoE routing + LRU expert cache (`IQ4_XS` end-to-end) |
| **`Qwen3-0.6B`** (`0.37 GiB`) | `qwen3` 28L Dense (`Q4_K`/`Q6_K`) | **11.21** | **PASS** (`min_cos=0.999350`, `max_KL=0.005329`, `top1=16/17`) | **`239.0 tok/s`** `tg128` · **`7,405 tok/s`** `pp512` · **`307.2 agg tok/s`** `x8` |

### Backend & Quantization Coverage

| Backend | Quantization Types | Key Optimizations |
| :--- | :--- | :--- |
| **NVIDIA CUDA (PTX JIT)** | **12** (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) | Dual FP16/FP32-acc Pipelined 64×128 WMMA TC GEMM, `dp4a` Q8_1 matvec, FlashAttention-2 + FlashDecoding Split-4, Full Single CUDA Graph, Multi-GPU VRAM split |
| **Vulkan Compute (SPIR-V)** | **13** (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) | All 13 shaders live-verified vs CPU · `DEVICE_LOCAL` VRAM weight cache + GPU FlashAttention (`F32`/`F16`) |
| **Apple Metal (MSL)** | **13** (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) | Persistent `MTLBuffer` weight cache + GPU FlashAttention (`F32`/`F16`) · *new 5 quants source-level only; not yet tested on Apple Silicon* |
| **AMD ROCm / HIP (`amdhip64` + `hiprtc`)** | **13** (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) | Zero-dependency dynamic HIP/hiprtc loader + persistent VRAM weight cache + FlashAttention (`F32`/`F16`) · *experimental: compiles and unit-tests on all hosts; not yet benchmarked on AMD hardware* |
| **CPU SIMD** | **31** (all standard `Q`, `K`, `IQ`, `TQ`, `MXFP4`, `F16`, `BF16`, `F32`) | AVX-512F / AVX2 `vpmaddubsw` / F16C / ARM64 NEON + physical-core pool |

### Architecture Verification Status

- **Real-GGUF End-to-End Verified (`run` + `verify` + `bench-ppl`):** `llama` (`Meta-Llama-3.1-8B-Instruct`), `qwen3` (`Qwen3-0.6B`), `qwen35` Hybrid Gated DeltaNet + Vision (`Qwen3.5-4B` + `mmproj-F16`), `olmoe` 64-Expert MoE (`OLMoE-1B-7B-0924-Instruct` `IQ4_XS`).
- **Implemented & Synthetic/Unit-Tested:** `llama4`, `qwen2` / `qwen2moe` / `qwen3moe` / `qwen35moe` / `qwen3next`, `gemma` / `gemma2` / `gemma3` / `gemma4` (+ Vision `mmproj`), `deepseek2` MLA, `inkling2_loop`, `gpt-oss`, `nemotron_h` / `mamba2`, `phi3`, `starcoder2`, `olmo2`, `bitnet` (System-1 TAP).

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
