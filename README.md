# Cipanion

**Zero-Config Rust LLM Inference Engine for Consumer Hardware & Large MoE Models**  
*Part of Tapirus Lab*

Cipanion is a modular, pure-Rust LLM runtime designed to run massive dense and Mixture-of-Experts (MoE) GGUF models on ordinary laptops and desktops—without Python, PyTorch, or mandatory CUDA toolkits.

## Architecture

Cipanion is structured as a 5-crate Rust workspace:

| Crate | Phase | Responsibility | Status |
| :--- | :---: | :--- | :---: |
| `cipanion-core` | Phase 1 | Zero-weight GGUF v2/v3 parser, GGML quantization math (`Q4_0`–`Q8_K`, `IQ1`–`IQ4`, `TQ1`/`TQ2`, `MXFP4`), and per-layer SSD byte-offset planner (`ModelLayout`). | Ready |
| `cipanion-scheduler` | Phase 2 | Zero-config CPU/RAM/VRAM auto-profiler, 3-tier memory scheduler (`FullVram`, `HybridVramRam`, `ThreeTierStreaming`, `MoeSmartCaching`), double-buffered `VramRingBuffer`, and byte-budgeted O(1) `MoeExpertCache` (LRU + pinning). | Ready |
| `cipanion-io-streamer` | Phase 3 | Zero-churn 64-byte aligned buffer pool, coalesced positioned NVMe I/O (`seek_read`/`read_at`), async double-buffered `LayerPrefetcher`, MoE 3D/indexed expert slice streaming (`MoeExpertStore`), and OS page-cache hinting. | Ready |
| `cipanion-compute` | Phase 4 | Cross-platform `wgpu`/WGSL compute shaders and multi-threaded CPU SIMD fallback. | Planned |
| `cipanion-cli` | CLI | Single binary (`cipanion`) for hardware profiling, GGUF inspection, 3-tier planning, and local inference. | Active |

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
```

## Author & License

Copyright (c) 2026 Ahmad Faiz (<faiz@tapirusdb.com>)  
Licensed under the [Apache License, Version 2.0](LICENSE).
