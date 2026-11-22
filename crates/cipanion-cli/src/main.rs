use std::env;
use std::io::{self, Write};
use std::process;
use std::thread;
use std::time::{Duration, Instant};

use cipanion_compute::{
    ComputeConfig, ComputeEngine, GgmlType, KvCachePrecision, WGSL_KERNEL_CATALOG, f32_to_f16,
    quantize_f32_to_q4_0, quantize_f32_to_q8_0, row_byte_size,
};
use cipanion_core::{GgufIndex, ModelLayout, ParseOptions};
use cipanion_io_streamer::{LayerPrefetcher, PrefetchConfig};
use cipanion_runtime::{
    ChatMessage, ChatRole, CipanionRuntime, GenerationParams, RuntimeConfig, RuntimeProfile,
    SamplingParams, ServerConfig, models_dir, serve_http_optional,
};
use cipanion_scheduler::{HardwareProfile, SchedulerConfig, plan_execution};

const MIB: f64 = 1024.0 * 1024.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

fn main() {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("inspect") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion inspect <model.gguf>");
                process::exit(2);
            };
            if let Err(err) = cmd_inspect(&path) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("hw") => cmd_hw(),
        Some("plan") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion plan <model.gguf> [--vram-gb <N>] [--ram-gb <N>] [--ctx <N>]");
                process::exit(2);
            };
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_plan(&path, &rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("bench-io") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion bench-io <model.gguf> [--passes <N>] [--ring-slots <N>] [--workers <N>] [--compute-ms <N>] [--keep-cache]");
                process::exit(2);
            };
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_bench_io(&path, &rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("bench-compute") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_bench_compute(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("bench-model") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_bench_model(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("run") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion run <model.gguf> --prompt \"...\" [--system \"...\"] [--max-tokens N] [--temp F] [--top-k N] [--top-p F] [--ctx N] [--kv-prec f32|f16|q8] [--threads N] [--ring-slots N] [--seed N]");
                process::exit(2);
            };
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_run(&path, &rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("chat") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion chat <model.gguf> [--system \"...\"] [--max-tokens N] [--temp F] [--top-k N] [--top-p F] [--ctx N] [--kv-prec f16|q8|f32] [--threads N] [--ring-slots N]");
                process::exit(2);
            };
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_chat(&path, &rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("serve") => {
            let rest: Vec<String> = args.collect();
            let (path_opt, flags) = split_optional_model_arg(&rest);
            if let Err(err) = cmd_serve(path_opt, flags, false) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("ui") => {
            let rest: Vec<String> = args.collect();
            let (path_opt, flags) = split_optional_model_arg(&rest);
            if let Err(err) = cmd_serve(path_opt, flags, true) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        None => {
            println!(
                "Cipanion v{} — No CLI subcommand given; launching Cipanion Studio Web UI (run `cipanion --help` for CLI usage)...",
                env!("CARGO_PKG_VERSION")
            );
            if let Err(err) = cmd_serve(None, &[], true) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some(_) => {
            println!("Cipanion v{}", env!("CARGO_PKG_VERSION"));
            println!("Usage:");
            println!("  cipanion                                          Launch zero-CLI Cipanion Studio Web UI in browser");
            println!("  cipanion hw                                       Auto-profile host CPU, RAM, and GPU/VRAM");
            println!("  cipanion inspect <model.gguf>                     Inspect GGUF metadata & per-layer SSD offsets");
            println!("  cipanion plan <model.gguf> [--vram-gb N] [--ram-gb N] [--ctx N]");
            println!("                                                    Compute 3-tier VRAM/RAM/NVMe execution plan");
            println!("  cipanion bench-io <model.gguf> [--passes N] [--ring-slots N] [--workers N] [--compute-ms N]");
            println!("                                                    Benchmark async NVMe layer prefetch streaming");
            println!("  cipanion bench-compute [--rows N] [--cols N] [--iters N] [--threads N]");
            println!("                                                    Benchmark quantized CPU SIMD matvec & matmul kernels");
            println!("  cipanion bench-model [<model.gguf> | --synthetic dense|moe] [--prompt-tokens N] [--gen-tokens N]");
            println!("                                                    Benchmark end-to-end batched prefill, decode & KV reuse");
            println!("  cipanion run <model.gguf> --prompt \"...\" [--profile eco|balanced|hpc] [options]");
            println!("                                                    Run end-to-end streaming LLM text generation");
            println!("  cipanion chat <model.gguf> [--profile eco|balanced|hpc] [options]");
            println!("                                                    Interactive multi-turn chat REPL with KV reuse");
            println!("  cipanion ui [<model.gguf>] [--profile eco|balanced|hpc] [--port 11434] [--api-key KEY]");
            println!("                                                    Launch zero-CLI Cipanion Studio Web UI & Model Hub");
            println!("  cipanion serve [<model.gguf>] [--profile eco|balanced|hpc] [--open] [--api-key KEY]");
            println!("                                                    Start Universal AI Gateway (OpenAI + Anthropic + Ollama + Studio)");
        }
    }
}

fn cmd_hw() {
    let hw = HardwareProfile::detect();
    println!("Cipanion Hardware Profile ({})", hw.detected_via);
    println!("  CPU logical cores : {}", hw.cpu_cores);
    println!(
        "  System RAM        : {:.2} GiB total | {:.2} GiB available",
        hw.ram_total_bytes as f64 / GIB,
        hw.ram_available_bytes as f64 / GIB
    );
    if hw.gpus.is_empty() {
        println!("  GPU adapters      : none detected (CPU SIMD / RAM fallback)");
    } else {
        for (i, gpu) in hw.gpus.iter().enumerate() {
            println!(
                "  GPU [{i}]           : {} ({}) | {:.2} GiB total | {:.2} GiB free{}",
                gpu.name,
                gpu.vendor,
                gpu.vram_total_bytes as f64 / GIB,
                gpu.vram_free_bytes as f64 / GIB,
                if gpu.unified_memory { " [Unified]" } else { "" }
            );
        }
    }
}

fn cmd_inspect(path: &str) -> cipanion_core::Result<()> {
    let index = GgufIndex::from_file(path, &ParseOptions::default())?;
    let layout = ModelLayout::from_gguf(&index);

    println!(
        "GGUF v{} | shards={} | alignment={} B | data_offset={} B",
        index.header.version,
        index.shard_count(),
        index.alignment,
        index.tensor_data_offset
    );
    println!(
        "Architecture: {} | Name: {}",
        layout.arch.architecture,
        layout.arch.model_name.as_deref().unwrap_or("n/a")
    );
    println!(
        "Tensors: {} | Layers: {} | Total weights: {:.2} GiB",
        index.tensors.len(),
        layout.layers.len(),
        layout.total_weight_bytes as f64 / GIB
    );
    println!(
        "Max layer size: {:.2} MiB | Avg layer size: {:.2} MiB | MoE: {}",
        layout.max_layer_bytes as f64 / MIB,
        layout.avg_layer_bytes as f64 / MIB,
        layout.arch.is_moe()
    );
    let mut type_counts: std::collections::BTreeMap<String, (usize, u64)> =
        std::collections::BTreeMap::new();
    for t in &index.tensors {
        let entry = type_counts.entry(t.dtype.to_string()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.byte_size;
    }
    let summary: Vec<String> = type_counts
        .into_iter()
        .map(|(k, (cnt, bytes))| format!("{k}={cnt} ({:.1} MiB)", bytes as f64 / MIB))
        .collect();
    println!("Quant types: {}", summary.join(" | "));
    Ok(())
}

fn cmd_plan(path: &str, flags: &[String]) -> cipanion_core::Result<()> {
    let mut cfg = SchedulerConfig::default();
    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--vram-gb" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.vram_override_bytes = Some((val.max(0.0) * GIB) as u64);
                    i += 2;
                    continue;
                }
            }
            "--ram-gb" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    cfg.ram_override_bytes = Some((val.max(0.0) * GIB) as u64);
                    i += 2;
                    continue;
                }
            }
            "--ctx" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<u32>().ok()) {
                    cfg.kv_cache_context_len = Some(val);
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let index = GgufIndex::from_file(path, &ParseOptions::default())?;
    let layout = ModelLayout::from_gguf(&index);
    let hw = HardwareProfile::detect();
    let plan = plan_execution(&layout, &hw, &cfg);

    let (vram_layers, ram_layers, nvme_layers) = plan.layer_tier_counts();
    println!(
        "Model     : {} ({}) | {:.2} GiB | MoE: {}",
        layout.arch.model_name.as_deref().unwrap_or("n/a"),
        layout.arch.architecture,
        layout.total_weight_bytes as f64 / GIB,
        layout.arch.is_moe()
    );
    println!("Strategy  : {}", plan.strategy);
    println!(
        "Budget    : Usable VRAM {:.2} GiB (planned {:.2} GiB) | Usable RAM {:.2} GiB (planned {:.2} GiB)",
        plan.usable_vram_bytes as f64 / GIB,
        plan.vram_used_bytes as f64 / GIB,
        plan.usable_ram_bytes as f64 / GIB,
        plan.ram_used_bytes as f64 / GIB
    );
    println!(
        "KV-Cache  : {:.2} MiB (ctx={}) -> {}",
        plan.kv_cache_budget_bytes as f64 / MIB,
        plan.kv_cache_context_len,
        plan.kv_cache_tier
    );
    println!(
        "Globals   : {:.2} MiB -> {}",
        plan.global_tensors_bytes as f64 / MIB,
        plan.global_tensors_tier
    );
    println!(
        "Layers    : {} VRAM | {} RAM | {} NVMe-Stream (total {})",
        vram_layers,
        ram_layers,
        nvme_layers,
        plan.layers.len()
    );
    if plan.vram_ring_slots > 0 {
        println!(
            "Ring Buf  : {} slots x {:.2} MiB in {}",
            plan.vram_ring_slots,
            plan.vram_ring_slot_bytes as f64 / MIB,
            plan.vram_ring_tier
                .map(|t| t.to_string())
                .unwrap_or_else(|| "n/a".to_owned())
        );
    }
    if plan.moe_cache_budget_bytes > 0 {
        println!(
            "MoE Cache : {:.2} GiB LRU budget in {} ({} streamed expert layers)",
            plan.moe_cache_budget_bytes as f64 / GIB,
            plan.moe_cache_tier
                .map(|t| t.to_string())
                .unwrap_or_else(|| "n/a".to_owned()),
            plan.moe_streamed_layer_count()
        );
    }
    if plan.nvme_stream_bytes_per_token > 0 {
        println!(
            "NVMe I/O  : ~{:.2} GiB/token theoretical stream (before MoE cache hits)",
            plan.nvme_stream_bytes_per_token as f64 / GIB
        );
    }
    for warn in &plan.warnings {
        println!("Warning   : {warn}");
    }
    Ok(())
}

fn cmd_bench_io(path: &str, flags: &[String]) -> cipanion_io_streamer::Result<()> {
    let mut passes = 1usize;
    let mut cfg = PrefetchConfig::default();
    let mut compute_ms = 0u64;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--passes" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    passes = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--ring-slots" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.ring_slots = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--workers" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.io_workers = val.clamp(1, 8);
                    i += 2;
                    continue;
                }
            }
            "--compute-ms" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    compute_ms = val;
                    i += 2;
                    continue;
                }
            }
            "--keep-cache" => {
                cfg.evict_os_page_cache = false;
            }
            _ => {}
        }
        i += 1;
    }

    let index = GgufIndex::from_file(path, &ParseOptions::default())?;
    let layout = ModelLayout::from_gguf(&index);
    if layout.layers.is_empty() {
        println!("No Transformer layers (`blk.{{i}}.*`) found in {path}.");
        return Ok(());
    }

    let mut prefetcher = LayerPrefetcher::open(path, &index, &layout, cfg.clone())?;
    let layer_ids: Vec<u32> = layout.layers.iter().map(|l| l.layer_index).collect();

    let wall_start = Instant::now();
    for _ in 0..passes {
        if let Some(&first) = layer_ids.first() {
            let _ = prefetcher.prefetch_layer(first)?;
        }
        for (pos, &layer_id) in layer_ids.iter().enumerate() {
            let loaded = prefetcher.take_layer(layer_id)?;
            if let Some(&next_id) = layer_ids.get(pos + 1) {
                let _ = prefetcher.prefetch_layer(next_id)?;
            }
            if compute_ms > 0 {
                thread::sleep(Duration::from_millis(compute_ms));
            }
            prefetcher.release_layer(loaded, false)?;
        }
    }
    let wall_elapsed = wall_start.elapsed();
    let telem = prefetcher.telemetry();

    let secs = wall_elapsed.as_secs_f64().max(1e-9);
    let gib_per_sec = (telem.total_bytes_read as f64 / GIB) / secs;
    let mib_per_sec = (telem.total_bytes_read as f64 / MIB) / secs;

    println!(
        "Model      : {} ({}) | {} layers x {} pass(es)",
        layout.arch.model_name.as_deref().unwrap_or("n/a"),
        layout.arch.architecture,
        layer_ids.len(),
        passes
    );
    println!(
        "Config     : ring_slots={} | io_workers={} | evict_os_cache={} | sim_compute={} ms/layer",
        cfg.ring_slots, cfg.io_workers, cfg.evict_os_page_cache, compute_ms
    );
    println!(
        "Streamed   : {:.2} GiB in {:.3} s ({:.2} GiB/s | {:.1} MiB/s)",
        telem.total_bytes_read as f64 / GIB,
        secs,
        gib_per_sec,
        mib_per_sec
    );
    println!(
        "Coalescing : {} OS read syscalls across {} layers",
        telem.total_read_syscalls, telem.layers_loaded
    );
    println!(
        "Overlap    : worker_io={:.2} ms | compute_wait={:.2} ms",
        telem.total_io_duration.as_secs_f64() * 1000.0,
        telem.total_wait_duration.as_secs_f64() * 1000.0
    );
    println!(
        "BufferPool : {} heap alloc(s) | {} reuse(s) (64-byte aligned)",
        telem.pool_stats.heap_allocations, telem.pool_stats.buffer_reuses
    );
    Ok(())
}

fn cmd_bench_compute(flags: &[String]) -> cipanion_compute::Result<()> {
    let mut rows = 2048usize;
    let mut cols = 2048usize;
    let mut iters = 10usize;
    let mut threads = 0usize;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--rows" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rows = val.max(256);
                    i += 2;
                    continue;
                }
            }
            "--cols" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cols = val.max(256).next_multiple_of(256);
                    i += 2;
                    continue;
                }
            }
            "--iters" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    iters = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--threads" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    threads = val;
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let engine = ComputeEngine::new(ComputeConfig {
        num_threads: threads,
        ..ComputeConfig::default()
    });

    let gpu_status = match engine.cuda_accelerator() {
        Some(cuda) => format!(
            "{} ({:.2} GiB VRAM, PTX JIT Active)",
            cuda.device_name(),
            cuda.vram_total_bytes() as f64 / GIB
        ),
        None => {
            let reason = cipanion_compute::CudaAccelerator::try_init_diagnostic()
                .err()
                .unwrap_or_else(|| "unavailable".to_owned());
            format!("none ({reason})")
        }
    };
    let vk_status = match engine
        .vulkan_accelerator()
        .and_then(|v| v.primary_device())
    {
        Some(dev) => format!(
            "{} [{}] ({:.2} GiB VRAM, Queue {})",
            dev.device_name,
            dev.vendor_name(),
            dev.device_local_vram_bytes as f64 / GIB,
            dev.compute_queue_family
        ),
        None => "none".to_owned(),
    };

    println!(
        "Cipanion Compute Benchmark | SIMD: {} | Threads: {} | CUDA: {} | Vulkan: {} | WGSL: {}",
        engine.simd_isa(),
        engine.num_threads(),
        gpu_status,
        vk_status,
        WGSL_KERNEL_CATALOG.len()
    );
    println!("Matrix     : {rows} x {cols} | {iters} iteration(s) per quantization");

    let x: Vec<f32> = (0..cols).map(|k| ((k as f32) * 0.013).sin()).collect();
    let sample_row: Vec<f32> = (0..cols).map(|k| ((k as f32) * 0.017).cos()).collect();
    let mut out = vec![0.0f32; rows];

    let formats = [
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q6_K,
        GgmlType::Q8_K,
        GgmlType::IQ4_NL,
        GgmlType::MXFP4,
        GgmlType::F32,
    ];

    for ty in formats {
        let stride = row_byte_size(ty, cols)?;
        let mut row_buf = vec![0u8; stride];
        match ty {
            GgmlType::Q4_0 => quantize_f32_to_q4_0(&sample_row, &mut row_buf)?,
            GgmlType::Q8_0 => quantize_f32_to_q8_0(&sample_row, &mut row_buf)?,
            GgmlType::F32 => {
                for (&v, chunk) in sample_row.iter().zip(row_buf.chunks_exact_mut(4)) {
                    chunk.copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::Q2_K => {
                let d = f32_to_f16(0.02).to_le_bytes();
                let dmin = f32_to_f16(0.01).to_le_bytes();
                for blk in row_buf.chunks_exact_mut(84) {
                    for (idx, b) in blk[..80].iter_mut().enumerate() {
                        *b = ((idx * 23 + 5) & 0x3F) as u8;
                    }
                    blk[80..82].copy_from_slice(&d);
                    blk[82..84].copy_from_slice(&dmin);
                }
            }
            GgmlType::Q3_K => {
                let d = f32_to_f16(0.02).to_le_bytes();
                for blk in row_buf.chunks_exact_mut(110) {
                    for (idx, b) in blk[..108].iter_mut().enumerate() {
                        *b = ((idx * 29 + 9) & 0x3F) as u8;
                    }
                    blk[108..110].copy_from_slice(&d);
                }
            }
            GgmlType::Q4_K => {
                let d = f32_to_f16(0.02).to_le_bytes();
                let dmin = f32_to_f16(0.01).to_le_bytes();
                for blk in row_buf.chunks_exact_mut(144) {
                    blk[0..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&dmin);
                    for (idx, b) in blk[4..].iter_mut().enumerate() {
                        *b = ((idx * 31 + 7) & 0x3F) as u8;
                    }
                }
            }
            GgmlType::Q6_K => {
                let d = f32_to_f16(0.02).to_le_bytes();
                for blk in row_buf.chunks_exact_mut(210) {
                    for (idx, b) in blk[..208].iter_mut().enumerate() {
                        *b = ((idx * 29 + 11) & 0x3F) as u8;
                    }
                    blk[208..210].copy_from_slice(&d);
                }
            }
            GgmlType::Q8_K => {
                let d = 0.02f32.to_le_bytes();
                for blk in row_buf.chunks_exact_mut(292) {
                    blk[0..4].copy_from_slice(&d);
                    for (idx, b) in blk[4..260].iter_mut().enumerate() {
                        *b = (((idx * 17 + 5) % 90) as i8 - 45) as u8;
                    }
                }
            }
            GgmlType::IQ4_NL => {
                let d = f32_to_f16(0.015).to_le_bytes();
                for blk in row_buf.chunks_exact_mut(18) {
                    blk[0..2].copy_from_slice(&d);
                    for (idx, b) in blk[2..18].iter_mut().enumerate() {
                        *b = ((idx * 19 + 7) & 0xFF) as u8;
                    }
                }
            }
            GgmlType::MXFP4 => {
                for blk in row_buf.chunks_exact_mut(17) {
                    blk[0] = 124; // 2^-3 scale in E8M0
                    for (idx, b) in blk[1..17].iter_mut().enumerate() {
                        *b = ((idx * 13 + 3) & 0xFF) as u8;
                    }
                }
            }
            _ => {
                for (idx, b) in row_buf.iter_mut().enumerate() {
                    *b = ((idx * 31 + 7) & 0x7F) as u8;
                }
            }
        }

        let mut weights = Vec::with_capacity(rows * stride);
        for _ in 0..rows {
            weights.extend_from_slice(&row_buf);
        }

        // Warmup
        engine.matvec(&weights, ty, rows, cols, &x, &mut out)?;

        let start = Instant::now();
        for _ in 0..iters {
            engine.matvec(&weights, ty, rows, cols, &x, &mut out)?;
        }
        let elapsed = start.elapsed();
        let secs = elapsed.as_secs_f64().max(1e-9);
        let bytes_moved = (weights.len() as f64) * (iters as f64);
        let gbps = (bytes_moved / GIB) / secs;
        let gflops = (2.0 * (rows as f64) * (cols as f64) * (iters as f64) / 1e9) / secs;
        let ms_per_op = (secs * 1000.0) / (iters as f64);

        println!(
            "  {:<6} : {:6.2} ms/op | {:6.2} GiB/s eff. weight BW | {:6.2} GFLOP/s (checksum={:.3})",
            ty.as_str(),
            ms_per_op,
            gbps,
            gflops,
            out[0]
        );
    }

    // Batched Prefill GEMM (`matmul`) benchmark with batch_size=16 on Q8_0.
    let batch_size = 16usize;
    let q8_stride = row_byte_size(GgmlType::Q8_0, cols)?;
    let mut q8_row = vec![0u8; q8_stride];
    quantize_f32_to_q8_0(&sample_row, &mut q8_row)?;
    let mut q8_weights = Vec::with_capacity(rows * q8_stride);
    for _ in 0..rows {
        q8_weights.extend_from_slice(&q8_row);
    }
    let mut x_batch = Vec::with_capacity(batch_size * cols);
    for _ in 0..batch_size {
        x_batch.extend_from_slice(&x);
    }
    let mut out_batch = vec![0.0f32; batch_size * rows];
    engine.matmul(
        &q8_weights,
        GgmlType::Q8_0,
        rows,
        cols,
        &x_batch,
        batch_size,
        &mut out_batch,
    )?;
    let start = Instant::now();
    for _ in 0..iters {
        engine.matmul(
            &q8_weights,
            GgmlType::Q8_0,
            rows,
            cols,
            &x_batch,
            batch_size,
            &mut out_batch,
        )?;
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let gflops =
        (2.0 * (batch_size as f64) * (rows as f64) * (cols as f64) * (iters as f64) / 1e9) / secs;
    let ms_per_batch = (secs * 1000.0) / (iters as f64);
    println!(
        "  Q8_0x{batch_size:<2}: {:6.2} ms/batch ({:.2} ms/tok) | {:6.2} GFLOP/s batched prefill GEMM",
        ms_per_batch,
        ms_per_batch / (batch_size as f64),
        gflops
    );

    // AVX2 Integer Dot-Product (`_mm256_maddubs_epi16` / `vpmaddubsw`) benchmark on Q8_0 x Q8_0.
    engine.matvec_int8(&q8_weights, GgmlType::Q8_0, rows, cols, &x, &mut out)?;
    let start_i8 = Instant::now();
    for _ in 0..iters {
        engine.matvec_int8(&q8_weights, GgmlType::Q8_0, rows, cols, &x, &mut out)?;
    }
    let secs_i8 = start_i8.elapsed().as_secs_f64().max(1e-9);
    let gflops_i8 = (2.0 * (rows as f64) * (cols as f64) * (iters as f64) / 1e9) / secs_i8;
    let gbps_i8 = ((q8_weights.len() as f64) * (iters as f64) / GIB) / secs_i8;
    println!(
        "  Q8xQ8i : {:6.2} ms/op | {:6.2} GiB/s eff. weight BW | {:6.2} GFLOP/s AVX2 vpmaddubsw int8 (checksum={:.3})",
        (secs_i8 * 1000.0) / (iters as f64),
        gbps_i8,
        gflops_i8,
        out[0]
    );

    // Live NVIDIA CUDA Driver + PTX JIT GPU benchmark (Q8_0 & Q4_K Resident VRAM Cache).
    if let Some(cuda) = engine.cuda_accelerator() {
        engine.matvec_gpu(&q8_weights, GgmlType::Q8_0, rows, cols, &x, &mut out)?;
        let start_gpu = Instant::now();
        for _ in 0..iters {
            engine.matvec_gpu(&q8_weights, GgmlType::Q8_0, rows, cols, &x, &mut out)?;
        }
        let secs_gpu = start_gpu.elapsed().as_secs_f64().max(1e-9);
        let gflops_gpu = (2.0 * (rows as f64) * (cols as f64) * (iters as f64) / 1e9) / secs_gpu;
        let gbps_gpu = ((q8_weights.len() as f64) * (iters as f64) / GIB) / secs_gpu;
        let (hits, misses, vram_res) = cuda.vram_cache_stats();
        println!(
            "  CUDA-Q8: {:6.2} ms/op | {:6.2} GiB/s eff. weight BW | {:6.2} GFLOP/s PTX GPU [VRAM cache hits={hits}/{}, {:.2} MiB]",
            (secs_gpu * 1000.0) / (iters as f64),
            gbps_gpu,
            gflops_gpu,
            hits + misses,
            vram_res as f64 / MIB
        );

        let q4k_stride = row_byte_size(GgmlType::Q4_K, cols)?;
        let mut q4k_row = vec![0u8; q4k_stride];
        let d = f32_to_f16(0.02).to_le_bytes();
        let dmin = f32_to_f16(0.01).to_le_bytes();
        for blk in q4k_row.chunks_exact_mut(144) {
            blk[0..2].copy_from_slice(&d);
            blk[2..4].copy_from_slice(&dmin);
            for (idx, b) in blk[4..].iter_mut().enumerate() {
                *b = ((idx * 31 + 7) & 0x3F) as u8;
            }
        }
        let mut q4k_weights = Vec::with_capacity(rows * q4k_stride);
        for _ in 0..rows {
            q4k_weights.extend_from_slice(&q4k_row);
        }
        engine.matvec_gpu(&q4k_weights, GgmlType::Q4_K, rows, cols, &x, &mut out)?;
        let start_q4k = Instant::now();
        for _ in 0..iters {
            engine.matvec_gpu(&q4k_weights, GgmlType::Q4_K, rows, cols, &x, &mut out)?;
        }
        let secs_q4k = start_q4k.elapsed().as_secs_f64().max(1e-9);
        let gflops_q4k = (2.0 * (rows as f64) * (cols as f64) * (iters as f64) / 1e9) / secs_q4k;
        let gbps_q4k = ((q4k_weights.len() as f64) * (iters as f64) / GIB) / secs_q4k;
        println!(
            "  CUDA-4K: {:6.2} ms/op | {:6.2} GiB/s eff. weight BW | {:6.2} GFLOP/s PTX Q4_K [{}]",
            (secs_q4k * 1000.0) / (iters as f64),
            gbps_q4k,
            gflops_q4k,
            cuda.device_name()
        );
    }

    Ok(())
}

fn cmd_bench_model(flags: &[String]) -> cipanion_runtime::Result<()> {
    let mut model_path: Option<String> = None;
    let mut synthetic_kind = "dense".to_owned();
    let mut prompt_tokens = 16usize;
    let mut gen_tokens = 8usize;
    let mut rt_cfg = RuntimeConfig::default();

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--synthetic" => {
                if let Some(val) = flags.get(i + 1) {
                    synthetic_kind = val.to_ascii_lowercase();
                    i += 2;
                    continue;
                }
            }
            "--prompt-tokens" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    prompt_tokens = val.max(2);
                    i += 2;
                    continue;
                }
            }
            "--gen-tokens" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    gen_tokens = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--threads" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.num_threads = val;
                    i += 2;
                    continue;
                }
            }
            "--ring-slots" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.ring_slots = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--kv-prec" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| parse_kv_precision(s)) {
                    rt_cfg.kv_precision = val;
                    i += 2;
                    continue;
                }
            }
            arg if !arg.starts_with("--") && model_path.is_none() => {
                model_path = Some(arg.to_owned());
            }
            _ => {}
        }
        i += 1;
    }

    let mut temp_file: Option<std::path::PathBuf> = None;
    let target_path = if let Some(p) = model_path {
        std::path::PathBuf::from(p)
    } else {
        let is_moe = synthetic_kind == "moe";
        let path = std::env::temp_dir().join(format!(
            "cipanion_bench_synthetic_{}_{}.gguf",
            synthetic_kind,
            std::process::id()
        ));
        write_bench_synthetic_gguf(&path, is_moe)?;
        temp_file = Some(path.clone());
        path
    };

    let open_start = Instant::now();
    let mut runtime = CipanionRuntime::open(&target_path, rt_cfg)?;
    let open_ms = open_start.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Cipanion End-to-End Model Benchmark | {} ({})",
        runtime.model_id(),
        runtime.arch().architecture
    );
    println!(
        "  Startup    : {:.2} ms | Strategy: {} | SIMD: {} ({} threads) | Mode: {} | GPU-Resident: {}",
        open_ms,
        runtime.execution_plan().strategy,
        runtime.compute_engine().simd_isa(),
        runtime.compute_engine().num_threads(),
        if runtime.keep_layers_warm() {
            "resident-warm"
        } else {
            "nvme-streaming"
        },
        runtime.gpu_resident_status()
    );

    let vocab_limit = runtime.tokenizer().vocab_size().max(4) as u32;
    let prompt_seq_1: Vec<u32> = (0..prompt_tokens)
        .map(|idx| 3 + ((idx as u32) % (vocab_limit - 3)))
        .collect();
    let mut prompt_seq_2 = prompt_seq_1.clone();
    prompt_seq_2.push(3);
    prompt_seq_2.push(4.min(vocab_limit - 1));

    let params = GenerationParams {
        max_tokens: gen_tokens,
        sampling: SamplingParams::greedy(),
        stop_sequences: Vec::new(),
        add_bos: Some(false),
        json_mode: false,
    };

    // Turn 1: Cold Batched Prompt Prefill + Autoregressive Decode
    let stats1 = runtime.generate_from_tokens(&prompt_seq_1, &params, |_| true)?;
    println!(
        "  Turn 1 (Cold Batched Prefill) : prompt={} tok @ {:7.1} tok/s (TTFT={:.2} ms) | decode={} tok @ {:6.2} tok/s | NVMe={:.2} MiB | MoE hits={}/{}",
        stats1.prompt_tokens,
        stats1.prefill_tok_per_sec(),
        stats1.prefill_duration.as_secs_f64() * 1000.0,
        stats1.generated_tokens,
        stats1.decode_tok_per_sec(),
        stats1.nvme_bytes_read as f64 / MIB,
        stats1.moe_cache_hits,
        stats1.moe_cache_hits + stats1.moe_cache_misses
    );

    // Turn 2: Warm Prefix KV-Cache Reuse + Follow-up Decode
    let stats2 = runtime.generate_from_tokens(&prompt_seq_2, &params, |_| true)?;
    println!(
        "  Turn 2 (Warm Prefix KV-Cache) : prompt={} tok (cached={} tok | {:.2} ms) | decode={} tok @ {:6.2} tok/s | NVMe={:.2} MiB | MoE hits={}/{}",
        stats2.prompt_tokens,
        stats2.prefix_cache_tokens,
        stats2.prefill_duration.as_secs_f64() * 1000.0,
        stats2.generated_tokens,
        stats2.decode_tok_per_sec(),
        stats2.nvme_bytes_read as f64 / MIB,
        stats2.moe_cache_hits,
        stats2.moe_cache_hits + stats2.moe_cache_misses
    );

    if let Some(tmp) = temp_file {
        let _ = std::fs::remove_file(tmp);
    }
    Ok(())
}

fn write_bench_synthetic_gguf(
    path: &std::path::Path,
    is_moe: bool,
) -> cipanion_runtime::Result<()> {
    let hidden = 256usize;
    let ffn = 512usize;
    let n_heads = 8u32;
    let n_kv_heads = 4u32;
    let kv_dim = (hidden / n_heads as usize) * n_kv_heads as usize;
    let n_layers = 4usize;
    let vocab_size = 32usize;

    let q8_mat = |rows: usize, cols: usize, seed: f32| -> Vec<u8> {
        let row_bytes = (cols / 32) * 34;
        let mut out = vec![0u8; rows * row_bytes];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = (((r * 19 + c * 7) as f32) * 0.05 + seed).sin() * 0.25;
            }
            quantize_f32_to_q8_0(&row, &mut out[r * row_bytes..(r + 1) * row_bytes])
                .expect("valid Q8_0 row");
        }
        out
    };
    let q4_mat = |rows: usize, cols: usize, seed: f32| -> Vec<u8> {
        let row_bytes = (cols / 32) * 18;
        let mut out = vec![0u8; rows * row_bytes];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = (((r * 13 + c * 5) as f32) * 0.04 + seed).cos() * 0.25;
            }
            quantize_f32_to_q4_0(&row, &mut out[r * row_bytes..(r + 1) * row_bytes])
                .expect("valid Q4_0 row");
        }
        out
    };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let ones = f32_bytes(&vec![1.0f32; hidden]);
    let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    tensors.push((
        "token_embd.weight".to_owned(),
        vec![hidden as u64, vocab_size as u64],
        GgmlType::Q8_0,
        q8_mat(vocab_size, hidden, 0.1),
    ));

    for l in 0..n_layers {
        let s = (l + 1) as f32 * 0.25;
        tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden as u64],
            GgmlType::F32,
            ones.clone(),
        ));
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![hidden as u64, hidden as u64],
            GgmlType::Q4_0,
            q4_mat(hidden, hidden, s),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![hidden as u64, kv_dim as u64],
            GgmlType::Q8_0,
            q8_mat(kv_dim, hidden, s + 0.1),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![hidden as u64, kv_dim as u64],
            GgmlType::Q8_0,
            q8_mat(kv_dim, hidden, s + 0.2),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![hidden as u64, hidden as u64],
            GgmlType::Q4_0,
            q4_mat(hidden, hidden, s + 0.3),
        ));
        tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden as u64],
            GgmlType::F32,
            ones.clone(),
        ));
        if is_moe {
            let n_experts = 4usize;
            tensors.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_bytes(
                    &(0..n_experts * hidden)
                        .map(|i| ((i as f32) * 0.13).sin())
                        .collect::<Vec<_>>(),
                ),
            ));
            let mut gate_exps = Vec::new();
            let mut up_exps = Vec::new();
            let mut down_exps = Vec::new();
            for e in 0..n_experts {
                let es = s + (e as f32) * 0.17;
                gate_exps.extend_from_slice(&q4_mat(ffn, hidden, es));
                up_exps.extend_from_slice(&q4_mat(ffn, hidden, es + 0.05));
                down_exps.extend_from_slice(&q4_mat(hidden, ffn, es + 0.09));
            }
            tensors.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::Q4_0,
                gate_exps,
            ));
            tensors.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::Q4_0,
                up_exps,
            ));
            tensors.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![ffn as u64, hidden as u64, n_experts as u64],
                GgmlType::Q4_0,
                down_exps,
            ));
        } else {
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::Q4_0,
                q4_mat(ffn, hidden, s + 0.4),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::Q4_0,
                q4_mat(ffn, hidden, s + 0.5),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![ffn as u64, hidden as u64],
                GgmlType::Q4_0,
                q4_mat(hidden, ffn, s + 0.6),
            ));
        }
    }
    tensors.push((
        "output_norm.weight".to_owned(),
        vec![hidden as u64],
        GgmlType::F32,
        ones,
    ));

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let write_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        write_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(buf, v);
    };
    let write_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        write_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    let kv_count: u64 = if is_moe { 10 } else { 8 };
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());

    write_kv_str(&mut buf, "general.architecture", "llama");
    write_kv_str(
        &mut buf,
        "general.name",
        if is_moe {
            "Cipanion-Bench-MoE-4x256"
        } else {
            "Cipanion-Bench-Dense-256"
        },
    );
    write_kv_u32(&mut buf, "llama.block_count", n_layers as u32);
    write_kv_u32(&mut buf, "llama.context_length", 256);
    write_kv_u32(&mut buf, "llama.embedding_length", hidden as u32);
    write_kv_u32(&mut buf, "llama.attention.head_count", n_heads);
    write_kv_u32(&mut buf, "llama.attention.head_count_kv", n_kv_heads);
    write_kv_u32(&mut buf, "llama.feed_forward_length", ffn as u32);
    if is_moe {
        write_kv_u32(&mut buf, "llama.expert_count", 4);
        write_kv_u32(&mut buf, "llama.expert_used_count", 2);
    }

    let alignment = 32usize;
    let mut data_section = Vec::new();
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    for (_, _, _, payload) in &tensors {
        let aligned = data_section.len().next_multiple_of(alignment);
        data_section.resize(aligned, 0);
        rel_offsets.push(data_section.len() as u64);
        data_section.extend_from_slice(payload);
    }
    for ((name, dims, ty, _), rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        write_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(*ty as u32).to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
    }
    let aligned_hdr = buf.len().next_multiple_of(alignment);
    buf.resize(aligned_hdr, 0);
    buf.extend_from_slice(&data_section);
    std::fs::write(path, &buf)?;
    Ok(())
}

fn parse_kv_precision(raw: &str) -> Option<KvCachePrecision> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f32" => Some(KvCachePrecision::F32),
        "f16" => Some(KvCachePrecision::F16),
        "q8" | "q8_0" => Some(KvCachePrecision::Q8_0),
        _ => None,
    }
}

fn runtime_config_from_profile_flag(flags: &[String]) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::default();
    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--profile" => {
                if let Some(profile) = flags.get(i + 1).and_then(|s| RuntimeProfile::parse(s)) {
                    let existing_mmproj = cfg.mmproj_path.take();
                    let existing_draft = cfg.draft_model_path.take();
                    let existing_draft_tokens = cfg.draft_tokens;
                    cfg = RuntimeConfig::for_profile(profile);
                    cfg.mmproj_path = existing_mmproj;
                    cfg.draft_model_path = existing_draft;
                    cfg.draft_tokens = existing_draft_tokens;
                    i += 2;
                    continue;
                }
            }
            "--mmproj" => {
                if let Some(val) = flags.get(i + 1) {
                    cfg.mmproj_path = Some(std::path::PathBuf::from(val));
                    i += 2;
                    continue;
                }
            }
            "--draft-model" => {
                if let Some(val) = flags.get(i + 1) {
                    cfg.draft_model_path = Some(std::path::PathBuf::from(val));
                    i += 2;
                    continue;
                }
            }
            "--draft-tokens" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.draft_tokens = val.clamp(1, 16);
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    cfg
}

fn cmd_run(path: &str, flags: &[String]) -> cipanion_runtime::Result<()> {
    let mut rt_cfg = runtime_config_from_profile_flag(flags);
    let mut sampling = SamplingParams::default();
    let mut max_tokens = 128usize;
    let mut prompt = String::new();
    let mut system_prompt: Option<String> = None;
    let mut chat_mode = false;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--prompt" | "-p" => {
                if let Some(val) = flags.get(i + 1) {
                    prompt = val.clone();
                    i += 2;
                    continue;
                }
            }
            "--system" => {
                if let Some(val) = flags.get(i + 1) {
                    system_prompt = Some(val.clone());
                    chat_mode = true;
                    i += 2;
                    continue;
                }
            }
            "--chat" => {
                chat_mode = true;
            }
            "--max-tokens" | "-n" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    max_tokens = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--temp" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.temperature = val.max(0.0);
                    i += 2;
                    continue;
                }
            }
            "--top-k" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    sampling.top_k = val;
                    i += 2;
                    continue;
                }
            }
            "--top-p" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.top_p = val;
                    i += 2;
                    continue;
                }
            }
            "--min-p" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.min_p = val;
                    i += 2;
                    continue;
                }
            }
            "--repeat-penalty" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.repeat_penalty = val;
                    i += 2;
                    continue;
                }
            }
            "--seed" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    sampling.seed = val;
                    i += 2;
                    continue;
                }
            }
            "--ctx" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.context_len = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--kv-prec" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| parse_kv_precision(s)) {
                    rt_cfg.kv_precision = val;
                    i += 2;
                    continue;
                }
            }
            "--threads" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.num_threads = val;
                    i += 2;
                    continue;
                }
            }
            "--ring-slots" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.ring_slots = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--profile" => {
                i += 2;
                continue;
            }
            "--no-gpu" => {
                rt_cfg.use_gpu = false;
            }
            _ => {}
        }
        i += 1;
    }

    if prompt.is_empty() {
        eprintln!("Usage: cipanion run <model.gguf> --prompt \"Your prompt here\"");
        process::exit(2);
    }

    let load_start = Instant::now();
    let mut runtime = CipanionRuntime::open(path, rt_cfg)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "Loaded {} ({}) in {:.1} ms | Profile: {} | Strategy: {} | SIMD: {} ({} threads) | KV: {:.2} MiB (ctx={}) | Mode: {}",
        runtime.model_id(),
        runtime.arch().architecture,
        load_ms,
        runtime.profile(),
        runtime.execution_plan().strategy,
        runtime.compute_engine().simd_isa(),
        runtime.compute_engine().num_threads(),
        runtime.kv_cache_bytes() as f64 / MIB,
        runtime.max_seq_len(),
        if runtime.keep_layers_warm() {
            "resident-warm"
        } else {
            "nvme-streaming"
        }
    );

    let gen_params = GenerationParams {
        max_tokens,
        sampling,
        stop_sequences: Vec::new(),
        add_bos: None,
        json_mode: false,
    };

    let mut stdout = io::stdout().lock();
    let stats = if chat_mode {
        let mut msgs = Vec::new();
        if let Some(sys) = system_prompt {
            msgs.push(ChatMessage {
                role: ChatRole::System,
                content: sys,
            });
        }
        msgs.push(ChatMessage {
            role: ChatRole::User,
            content: prompt,
        });
        runtime.generate_chat(&msgs, &gen_params, |tok| {
            let _ = stdout.write_all(tok.text.as_bytes());
            let _ = stdout.flush();
            true
        })?
    } else {
        runtime.generate(&prompt, &gen_params, |tok| {
            let _ = stdout.write_all(tok.text.as_bytes());
            let _ = stdout.flush();
            true
        })?
    };
    let _ = writeln!(stdout);
    drop(stdout);

    let spec_note = if stats.speculative_rounds > 0 {
        format!(
            " | Speculative={}/{} ({:.0}% acc, {} rounds)",
            stats.speculative_accepted,
            stats.speculative_drafted,
            stats.speculative_acceptance_rate() * 100.0,
            stats.speculative_rounds,
        )
    } else {
        String::new()
    };
    eprintln!(
        "\n[Cipanion] prompt={} tok (cached={} tok | {:.1} tok/s) | gen={} tok ({:.2} tok/s) | TTFT={:.0} ms | NVMe={:.2} MiB | MoE hits={}/{}{}",
        stats.prompt_tokens,
        stats.prefix_cache_tokens,
        stats.prefill_tok_per_sec(),
        stats.generated_tokens,
        stats.decode_tok_per_sec(),
        stats.prefill_duration.as_secs_f64() * 1000.0,
        stats.nvme_bytes_read as f64 / MIB,
        stats.moe_cache_hits,
        stats.moe_cache_hits + stats.moe_cache_misses,
        spec_note,
    );

    Ok(())
}

fn cmd_chat(path: &str, flags: &[String]) -> cipanion_runtime::Result<()> {
    let mut rt_cfg = runtime_config_from_profile_flag(flags);
    let mut sampling = SamplingParams::default();
    let mut max_tokens = 256usize;
    let mut system_prompt: Option<String> = None;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--system" => {
                if let Some(val) = flags.get(i + 1) {
                    system_prompt = Some(val.clone());
                    i += 2;
                    continue;
                }
            }
            "--max-tokens" | "-n" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    max_tokens = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--temp" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.temperature = val.max(0.0);
                    i += 2;
                    continue;
                }
            }
            "--top-k" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    sampling.top_k = val;
                    i += 2;
                    continue;
                }
            }
            "--top-p" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.top_p = val;
                    i += 2;
                    continue;
                }
            }
            "--min-p" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.min_p = val;
                    i += 2;
                    continue;
                }
            }
            "--repeat-penalty" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    sampling.repeat_penalty = val;
                    i += 2;
                    continue;
                }
            }
            "--seed" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    sampling.seed = val;
                    i += 2;
                    continue;
                }
            }
            "--ctx" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.context_len = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--kv-prec" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| parse_kv_precision(s)) {
                    rt_cfg.kv_precision = val;
                    i += 2;
                    continue;
                }
            }
            "--threads" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.num_threads = val;
                    i += 2;
                    continue;
                }
            }
            "--ring-slots" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.ring_slots = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--profile" => {
                i += 2;
                continue;
            }
            "--no-gpu" => {
                rt_cfg.use_gpu = false;
            }
            _ => {}
        }
        i += 1;
    }

    let load_start = Instant::now();
    let mut runtime = CipanionRuntime::open(path, rt_cfg)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Cipanion Interactive Chat | {} ({}) [profile={}] loaded in {:.1} ms",
        runtime.model_id(),
        runtime.arch().architecture,
        runtime.profile(),
        load_ms
    );
    println!(
        "  Strategy : {} | SIMD: {} ({} threads) | KV: {:.2} MiB (ctx={}) | Commands: /clear, /stats, /exit",
        runtime.execution_plan().strategy,
        runtime.compute_engine().simd_isa(),
        runtime.compute_engine().num_threads(),
        runtime.kv_cache_bytes() as f64 / MIB,
        runtime.max_seq_len()
    );

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(ref sys) = system_prompt {
        messages.push(ChatMessage {
            role: ChatRole::System,
            content: sys.clone(),
        });
    }

    let gen_params = GenerationParams {
        max_tokens,
        sampling,
        stop_sequences: Vec::new(),
        add_bos: None,
        json_mode: false,
    };

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\n> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.read_line(&mut line)? == 0 {
            println!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/exit" | "/quit" => break,
            "/clear" | "/reset" => {
                messages.clear();
                if let Some(ref sys) = system_prompt {
                    messages.push(ChatMessage {
                        role: ChatRole::System,
                        content: sys.clone(),
                    });
                }
                runtime.clear_kv_cache();
                println!("[Cipanion] Conversation history and prefix KV-cache cleared.");
                continue;
            }
            "/stats" => {
                let ct = runtime.compute_engine().telemetry();
                let st = runtime.stream_telemetry();
                let secs = ct.total_matvec_duration.as_secs_f64().max(1e-9);
                println!(
                    "[Cipanion] KV cached={}/{} tok | matvec_calls={} ({:.2} GFLOP/s) | NVMe streamed={:.2} GiB",
                    runtime.cached_token_count(),
                    runtime.max_seq_len(),
                    ct.matvec_calls,
                    (ct.total_flops as f64 / 1e9) / secs,
                    st.total_bytes_read as f64 / GIB
                );
                continue;
            }
            _ => {}
        }

        messages.push(ChatMessage {
            role: ChatRole::User,
            content: input.to_owned(),
        });

        let mut stdout = io::stdout().lock();
        let stats = runtime.generate_chat(&messages, &gen_params, |tok| {
            let _ = stdout.write_all(tok.text.as_bytes());
            let _ = stdout.flush();
            true
        })?;
        let _ = writeln!(stdout);
        drop(stdout);

        messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: stats.text.clone(),
        });

        eprintln!(
            "  [prompt={} tok (cached={} tok | {:.1} tok/s) | gen={} tok ({:.2} tok/s) | TTFT={:.0} ms]",
            stats.prompt_tokens,
            stats.prefix_cache_tokens,
            stats.prefill_tok_per_sec(),
            stats.generated_tokens,
            stats.decode_tok_per_sec(),
            stats.prefill_duration.as_secs_f64() * 1000.0
        );
    }

    Ok(())
}

fn split_optional_model_arg(args: &[String]) -> (Option<&str>, &[String]) {
    if let Some(first) = args.first()
        && !first.starts_with('-')
    {
        (Some(first.as_str()), &args[1..])
    } else {
        (None, args)
    }
}

fn cmd_serve(
    path: Option<&str>,
    flags: &[String],
    auto_open: bool,
) -> cipanion_runtime::Result<()> {
    let mut rt_cfg = runtime_config_from_profile_flag(flags);
    let mut srv_cfg = ServerConfig::default();
    let mut open_ui = auto_open;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--open" => {
                open_ui = true;
                i += 1;
                continue;
            }
            "--profile" => {
                i += 2;
                continue;
            }
            "--no-gpu" => {
                rt_cfg.use_gpu = false;
                i += 1;
                continue;
            }
            "--host" => {
                if let Some(val) = flags.get(i + 1) {
                    srv_cfg.host = val.clone();
                    i += 2;
                    continue;
                }
            }
            "--port" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<u16>().ok()) {
                    srv_cfg.port = val;
                    i += 2;
                    continue;
                }
            }
            "--api-key" => {
                if let Some(val) = flags.get(i + 1)
                    && !val.trim().is_empty()
                {
                    srv_cfg.api_key = Some(val.trim().to_owned());
                    i += 2;
                    continue;
                }
            }
            "--ctx" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.context_len = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--kv-prec" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| parse_kv_precision(s)) {
                    rt_cfg.kv_precision = val;
                    i += 2;
                    continue;
                }
            }
            "--threads" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.num_threads = val;
                    i += 2;
                    continue;
                }
            }
            "--ring-slots" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.ring_slots = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let default_profile = rt_cfg.profile;
    let runtime_opt = if let Some(p) = path {
        Some(CipanionRuntime::open(p, rt_cfg)?)
    } else {
        None
    };

    let browse_host = if srv_cfg.host == "0.0.0.0" || srv_cfg.host == "::" {
        "127.0.0.1"
    } else {
        srv_cfg.host.as_str()
    };
    let ui_url = format!("http://{browse_host}:{}/", srv_cfg.port);

    println!(
        "Cipanion Universal AI Gateway listening on http://{}:{}",
        srv_cfg.host, srv_cfg.port
    );
    println!("  Web UI   : {ui_url}");
    println!(
        "  Security : {}",
        if srv_cfg.api_key.is_some() {
            "API Key Required (Bearer / x-api-key)"
        } else {
            "Local Open (set CIPANION_API_KEY or --api-key to protect APIs)"
        }
    );
    if let Some(ref runtime) = runtime_opt {
        println!(
            "  Model    : {} ({}) | Profile: {} | Strategy: {}",
            runtime.model_id(),
            runtime.arch().architecture,
            runtime.profile(),
            runtime.execution_plan().strategy
        );
        println!(
            "  Compute  : {} ({} threads) | KV-Cache: {:.2} MiB (ctx={})",
            runtime.compute_engine().simd_isa(),
            runtime.compute_engine().num_threads(),
            runtime.kv_cache_bytes() as f64 / MIB,
            runtime.max_seq_len()
        );
    } else {
        println!(
            "  Model    : Standby (Zero-CLI Model Hub active | Profile: {default_profile} | Models dir: {})",
            models_dir().display()
        );
    }
    println!("  Protocols: OpenAI (/v1/chat/completions + tools, /v1/models, /v1/embeddings) | Anthropic (/v1/messages for Claude Code) | Ollama (/api/chat, /api/generate, /api/tags, /api/ps, /api/show) | Prometheus (/metrics)");

    if open_ui {
        let url_clone = ui_url.clone();
        let _ = thread::spawn(move || {
            thread::sleep(Duration::from_millis(180));
            open_browser(&url_clone);
        });
    }

    serve_http_optional(runtime_opt, default_profile, srv_cfg)
}

fn open_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = process::Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = process::Command::new("xdg-open").arg(url).spawn();
    }
}
