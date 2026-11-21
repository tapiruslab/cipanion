# Cipanion

**Zero-Config Rust LLM Inference Engine for Consumer Hardware & Large MoE Models**  
*Part of Tapirus Lab*

Cipanion is a modular, pure-Rust LLM runtime designed to run massive dense and Mixture-of-Experts (MoE) GGUF models on ordinary laptops and desktops—without Python, PyTorch, or mandatory CUDA toolkits.

## Architecture

Cipanion is structured as a 6-crate pure-Rust workspace (zero external crate dependencies):

| Crate | Phase | Responsibility | Status |
| :--- | :---: | :--- | :---: |
| `cipanion-core` | Phase 1 | Zero-weight GGUF v2/v3 parser, GGML quantization math (`Q4_0`–`Q8_K`, `IQ1`–`IQ4`, `TQ1`/`TQ2`, `MXFP4`), and per-layer SSD byte-offset planner (`ModelLayout`). | Ready |
| `cipanion-scheduler` | Phase 2 | Zero-config CPU/RAM/VRAM auto-profiler, 3-tier memory scheduler (`FullVram`, `HybridVramRam`, `ThreeTierStreaming`, `MoeSmartCaching`), double-buffered `VramRingBuffer`, and byte-budgeted O(1) `MoeExpertCache` (LRU + pinning). | Ready |
| `cipanion-io-streamer` | Phase 3 | Zero-churn 64-byte aligned buffer pool, coalesced positioned NVMe I/O (`seek_read`/`read_at`), async double-buffered `LayerPrefetcher`, MoE 3D/indexed expert slice streaming (`MoeExpertStore`), and OS page-cache hinting. | Ready |
| `cipanion-compute` | Phase 4 & 6 | Vectorized `AVX2+FMA` & `ARM64 NEON` quantized dot-product & dequant kernels (`F32`/`F16`/`BF16`/`Q4_0`/`Q4_1`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`), persistent zero-spawn CPU worker thread pool, multi-precision GQA `KvCache` (`F32`/`F16`/`Q8_0`), MoE Top-K router & Transformer block executor, and cross-platform WGSL GPU shader catalog. | Ready |
| `cipanion-runtime` | Phase 5 & 6 | Pure-Rust GGUF tokenizer (SentencePiece + GPT-2/Qwen/Llama-3 BPE + streaming UTF-8 decoder + chat templates), deterministic sampler (Greedy/Temp/Top-K/Top-P/Min-P/Repeat Penalty), automatic Prefix KV-Cache reuse, end-to-end `CipanionRuntime` orchestrator, and local OpenAI-compatible HTTP/SSE server. | Ready |
| `cipanion-cli` | CLI | Single binary (`cipanion`) for hardware profiling, GGUF inspection, 3-tier planning, I/O & compute benchmarking, streaming text generation (`run`), interactive multi-turn chat REPL (`chat`), and OpenAI-compatible serving (`serve`). | Ready |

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

# Benchmark multi-threaded quantized CPU SIMD matvec kernels (Q4_0, Q8_0, Q4_K, Q6_K, F32)
cargo run --release -p cipanion-cli -- bench-compute --rows 2048 --cols 2048 --iters 10

# Run end-to-end streaming inference on a local GGUF model
cargo run --release -p cipanion-cli -- run /path/to/model.gguf --prompt "Explain Rust ownership:" --max-tokens 128

# Launch interactive multi-turn terminal chat REPL (with automatic prefix KV-cache reuse)
cargo run --release -p cipanion-cli -- chat /path/to/model.gguf --system "You are a concise systems architect."

# Start a local OpenAI-compatible API server (with SSE streaming)
cargo run --release -p cipanion-cli -- serve /path/to/model.gguf --host 127.0.0.1 --port 11434
```

## Author & License

Copyright (c) 2026 Ahmad Faiz (<faiz@tapirusdb.com>)  
Licensed under the [Apache License, Version 2.0](LICENSE).
