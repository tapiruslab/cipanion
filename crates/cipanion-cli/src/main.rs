use std::env;
use std::process;
use std::thread;
use std::time::{Duration, Instant};

use cipanion_compute::{
    ComputeConfig, ComputeEngine, GgmlType, WGSL_KERNEL_CATALOG, f32_to_f16, quantize_f32_to_q4_0,
    quantize_f32_to_q8_0, row_byte_size,
};
use cipanion_core::{GgufIndex, ModelLayout, ParseOptions};
use cipanion_io_streamer::{LayerPrefetcher, PrefetchConfig};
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
        _ => {
            println!("Cipanion v{}", env!("CARGO_PKG_VERSION"));
            println!("Usage:");
            println!("  cipanion hw                                       Auto-profile host CPU, RAM, and GPU/VRAM");
            println!("  cipanion inspect <model.gguf>                     Inspect GGUF metadata & per-layer SSD offsets");
            println!("  cipanion plan <model.gguf> [--vram-gb N] [--ram-gb N] [--ctx N]");
            println!("                                                    Compute 3-tier VRAM/RAM/NVMe execution plan");
            println!("  cipanion bench-io <model.gguf> [--passes N] [--ring-slots N] [--workers N] [--compute-ms N]");
            println!("                                                    Benchmark async NVMe layer prefetch streaming");
            println!("  cipanion bench-compute [--rows N] [--cols N] [--iters N] [--threads N]");
            println!("                                                    Benchmark quantized CPU SIMD matvec kernels");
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
        "GGUF v{} | alignment={} B | data_offset={} B",
        index.header.version, index.alignment, index.tensor_data_offset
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

    println!(
        "Cipanion Compute Benchmark | SIMD: {} | Threads: {} | WGSL Kernels: {}",
        engine.simd_isa(),
        engine.num_threads(),
        WGSL_KERNEL_CATALOG.len()
    );
    println!("Matrix     : {rows} x {cols} | {iters} iteration(s) per quantization");

    let x: Vec<f32> = (0..cols).map(|k| ((k as f32) * 0.013).sin()).collect();
    let sample_row: Vec<f32> = (0..cols).map(|k| ((k as f32) * 0.017).cos()).collect();
    let mut out = vec![0.0f32; rows];

    let formats = [
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q6_K,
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
            "  {:<5} : {:6.2} ms/op | {:6.2} GiB/s eff. weight BW | {:6.2} GFLOP/s (checksum={:.3})",
            ty.as_str(),
            ms_per_op,
            gbps,
            gflops,
            out[0]
        );
    }

    Ok(())
}
