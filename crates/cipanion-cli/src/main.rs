use std::env;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use cipanion_compute::{
    ComputeConfig, ComputeEngine, CudaAccelerator, GgmlType, KvCachePrecision, WGSL_KERNEL_CATALOG,
    default_autotune_path, dequantize_row, f32_to_f16, load_or_run_autotune, quantize_f32_to_q4_0,
    quantize_f32_to_q8_0, quantize_row, row_byte_size,
};
use cipanion_core::{
    GGUF_DEFAULT_ALIGNMENT, GgufIndex, GgufTensorSpec, GgufWriter, MetadataValue, ModelLayout,
    ParseOptions, SafetensorsIndex,
};
use cipanion_io_streamer::{LayerPrefetcher, PrefetchConfig};
use cipanion_runtime::{
    CURATED_MODELS, ChatMessage, ChatRole, CipanionRuntime, ClusterRouterConfig, ClusterSupervisor,
    CodingAgentKind, DownloadManager, EDITION_NAME, GenerationParams, LocalJsonMemoryBank,
    McpHostBridge, Modelfile, MultimodalMessage, RuntimeConfig, RuntimeProfile, SamplingParams,
    ServerConfig, StressConfig, StudioMemoryBackend, StudioProjectRagBackend, TapSystemOneEngine,
    TapisaurusClientConfig, TapisaurusRemoteMemoryBank, TapisaurusRemoteProjectRagStore,
    check_for_updates_live, connect_agent, delete_model_alias, detect_installed_agents,
    disconnect_agent, is_update_check_disabled, json_string, list_model_aliases, models_dir,
    offload_local_model, resolve_local_model_spec, run_http_stress_test, run_mcp_stdio_loop,
    save_model_alias, scan_local_models, serve_cluster_on_listener,
    serve_http_optional_with_backends, trigger_self_update,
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
        Some("bench-ppl") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion bench-ppl <model.gguf> [--text \"...\" | --file <path>] [--ctx N] [--stride N] [--kv-prec f16|q8|q4|f32] [--profile eco|balanced|hpc]");
                process::exit(2);
            };
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_bench_ppl(&path, &rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("verify") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_verify(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("pull") => {
            let Some(target) = args.next() else {
                eprintln!("Usage: cipanion pull <catalog-id | hf://owner/repo/file.gguf>");
                process::exit(2);
            };
            if let Err(err) = cmd_pull(&target) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("list") | Some("ls") => cmd_list(),
        Some("ps") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_ps(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("rm") => {
            let Some(target) = args.next() else {
                eprintln!("Usage: cipanion rm <model-alias-or-filename>");
                process::exit(2);
            };
            if let Err(err) = cmd_rm(&target) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("create") => {
            let Some(name) = args.next() else {
                eprintln!("Usage: cipanion create <name> -f <Modelfile>");
                process::exit(2);
            };
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_create(&name, &rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("run") => {
            let Some(path) = args.next() else {
                eprintln!("Usage: cipanion run <model-or-path.gguf> [--prompt \"...\"] [--system \"...\"] [--lora adapter.gguf[:scale]] [--max-tokens N] [--temp F] [--ctx N] [--kv-prec f32|f16|q8|q4]");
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
        Some("launch") => {
            let rest: Vec<String> = args.collect();
            match cmd_launch(&rest) {
                Ok(code) if code != 0 => process::exit(code),
                Ok(_) => {}
                Err(err) => {
                    eprintln!("error: {err}");
                    process::exit(1);
                }
            }
        }
        Some("connect") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_connect(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("autotune") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_autotune(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("advise") | Some("advisor") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_advise(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("systemone") | Some("tap") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_systemone(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("mcp") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_mcp(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("update") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_update(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("cluster") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_cluster(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("stress") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_stress(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("transcribe") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_transcribe(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("quantize") => {
            let rest: Vec<String> = args.collect();
            if let Err(err) = cmd_quantize(&rest) {
                eprintln!("error: {err}");
                process::exit(1);
            }
        }
        Some("--version") | Some("-V") => {
            if EDITION_NAME == "standard" {
                println!("Cipanion v{}", env!("CARGO_PKG_VERSION"));
            } else {
                println!("Cipanion v{} ({})", env!("CARGO_PKG_VERSION"), EDITION_NAME);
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
            if EDITION_NAME == "standard" {
                println!("Cipanion v{}", env!("CARGO_PKG_VERSION"));
            } else {
                println!("Cipanion v{} ({})", env!("CARGO_PKG_VERSION"), EDITION_NAME);
            }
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
            println!("  cipanion bench-ppl <model.gguf> [--text \"...\" | --file <path>] [--ctx N] [--stride N] [--kv-prec f16|q8|q4|f32]");
            println!("  cipanion verify <model.gguf> [--prompt \"...\"] [--steps N] [--ctx N]");
            println!("                                                    Verify CPU vs GPU numerical parity (cosine, KL, top-1 & CUDA Graph)");
            println!("                                                    Benchmark end-to-end batched prefill, decode & KV reuse");
            println!("  cipanion pull <id | hf://org/repo/file.gguf>      Pull a GGUF model into local Model Hub");
            println!("  cipanion list (ls)                                List local GGUF models & Modelfile aliases");
            println!("  cipanion ps [--port 11434]                        Show active models loaded in Cipanion server");
            println!("  cipanion rm <name>                                Remove a saved alias or local GGUF model");
            println!("  cipanion create <name> -f <Modelfile>             Create a custom model alias from a Modelfile");
            println!("  cipanion run <model> [--prompt \"...\"] [--lora p]  Run 1-shot generation or interactive chat REPL");
            println!("  cipanion chat <model> [--profile eco|balanced|hpc] [options]");
            println!("                                                    Interactive multi-turn chat REPL with KV reuse");
            println!("  cipanion ui [<model>] [--app|--tab] [--profile eco|balanced|hpc] [--port 11434] [--api-key KEY]");
            println!("                                                    Launch Cipanion Studio in a standalone app window (or --tab for browser tab)");
            println!("  cipanion serve [<model>] [--tapisaurus-url URL] [--tapisaurus-token JWT] [--rbac-file F] [--audit-log F] [--max-loaded-models N] [--parallel N] [--max-workers N] [--max-queue N] [--max-pending-conns N] [--tp-size N|auto] [--gpu N]");
            println!("                                                    Start Enterprise AI Gateway (OpenAI + Anthropic + Ollama + TAP System-1 + TapisaurusDB)");
            println!("  cipanion cluster [<model>] [--backends H:P,...] [--gpus auto|0,1,...] [--replicas N] [--tp-size N] [--port 11434] [--host 0.0.0.0] [--parallel 64] [--max-workers 256] [--profile hpc]");
            println!("                                                    Launch Multi-GPU Prefix-Aware Cluster Router & GPU-pinned replicas");
            println!("  cipanion stress [--url http://127.0.0.1:11434] [--concurrency 1000] [--requests 1000] [--endpoint /health|/v1/chat/completions] [--prompt \"...\"] [--max-tokens 16] [--api-key KEY]");
            println!("                                                    Run synchronized concurrent HTTP/LLM load & latency (p50/p95/p99, tok/s) stress test");
            println!("  cipanion systemone [--state S --questions JSON | --file F | --route PROMPT | --bench N]");
            println!("                                                    Run sub-ms TAP System-1 decisions (JEV & Laya wire-compatible)");
            println!("  cipanion launch <claude|codex|opencode> [<model.gguf>] [--profile ...] [--port 11434] [-- <agent args>]");
            println!("                                                    Launch a coding agent pre-wired to local Cipanion");
            println!("  cipanion connect [claude|codex|cline|cursor|opencode|all|--list] [--model M] [--dry-run] [--disconnect]");
            println!("                                                    1-click configure coding agents & IDEs to Cipanion");
            println!("  cipanion autotune [--force]                       Benchmark & cache optimal SIMD/GPU kernel tuning");
            println!("  cipanion advise [--json]                          Smart hardware advisor (top 1-2 models, quant & 32K-64K KV)");
            println!("  cipanion transcribe <audio.wav> [--model <path|alias>] [--lang auto|ms|en] [--json]");
            println!("                                                    Offline speech-to-text transcription using local Whisper GGML model");
            println!("  cipanion quantize <in.gguf|dir> <out.gguf> [--type q4_k_m|q5_k_m|q6_k|q8_0|iq4_xs|f16] [--threads N]");
            println!("                                                    Quantize F32/F16 GGUF or SafeTensors checkpoint directly into GGUF");
            println!("  cipanion mcp [<model.gguf>] [--profile eco|balanced|hpc]");
            println!("                                                    Run native Model Context Protocol (MCP) JSON-RPC 2.0 stdio server");
            println!("  cipanion update [--check] [--force] [--version X.Y.Z]");
            println!("                                                    Check for newer Cipanion releases or self-update with SHA-256 verification");
        }
    }
}

fn cmd_hw() {
    let hw = HardwareProfile::detect();
    println!("Cipanion Hardware Profile ({})", hw.detected_via);
    println!(
        "  CPU cores         : {} physical / {} logical (prefill={}, decode={})",
        hw.physical_cpu_cores,
        hw.cpu_cores,
        hw.recommended_prefill_threads(),
        hw.recommended_decode_threads()
    );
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
    let p = std::path::Path::new(path);
    let lower = path.to_ascii_lowercase();
    let is_safetensors = lower.ends_with(".safetensors")
        || lower.ends_with(".index.json")
        || (p.is_dir()
            && (p.join("model.safetensors.index.json").is_file()
                || p.join("model.safetensors").is_file()
                || std::fs::read_dir(p)
                    .ok()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .any(|e| {
                        e.path().extension().and_then(|s| s.to_str()) == Some("safetensors")
                    })));
    if is_safetensors {
        let st = cipanion_core::SafetensorsIndex::from_path(p)?;
        let summary = st.summarize_layout();
        println!(
            "Safetensors | shards={} | tensors={} | layers={} | Total weights: {:.2} GiB",
            st.shard_count(),
            st.tensors.len(),
            summary.layer_count,
            summary.total_weight_bytes as f64 / GIB
        );
        if let Some(ref arch) = st.arch {
            println!(
                "Architecture: {} | Name: {} | Context: {} | Hidden: {} | Heads: {}/{}",
                arch.architecture,
                arch.model_name.as_deref().unwrap_or("n/a"),
                arch.context_length.unwrap_or(0),
                arch.embedding_length.unwrap_or(0),
                arch.head_count.unwrap_or(0),
                arch.head_count_kv.unwrap_or(0),
            );
        }
        let dtypes: Vec<String> = summary
            .dtype_breakdown
            .iter()
            .map(|(dt, (cnt, bytes))| format!("{dt}={cnt} ({:.1} MiB)", *bytes as f64 / MIB))
            .collect();
        println!("Dtypes: {}", dtypes.join(" | "));
        return Ok(());
    }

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

fn cmd_bench_ppl(path: &str, flags: &[String]) -> cipanion_runtime::Result<()> {
    let mut rt_cfg = runtime_config_from_profile_flag(flags);
    let mut text: Option<String> = None;
    let mut stride: Option<usize> = None;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--text" => {
                if let Some(val) = flags.get(i + 1) {
                    text = Some(val.clone());
                    i += 2;
                    continue;
                }
            }
            "--file" => {
                if let Some(val) = flags.get(i + 1) {
                    let content = std::fs::read_to_string(val).map_err(|e| {
                        cipanion_runtime::RuntimeError::Io(std::io::Error::new(
                            e.kind(),
                            format!("failed to read --file {val}: {e}"),
                        ))
                    })?;
                    text = Some(content);
                    i += 2;
                    continue;
                }
            }
            "--ctx" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    rt_cfg.context_len = Some(val.max(16));
                    i += 2;
                    continue;
                }
            }
            "--stride" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    stride = Some(val.max(1));
                    i += 2;
                    continue;
                }
            }
            "--kv-prec" => {
                if let Some(p) = flags.get(i + 1).and_then(|s| parse_kv_precision(s)) {
                    rt_cfg.kv_precision = p;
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
            "--no-gpu" => {
                rt_cfg.use_gpu = false;
                i += 1;
                continue;
            }
            _ => {}
        }
        i += 1;
    }

    let resolved = resolve_local_model_spec(path)
        .map(|(p, _)| p)
        .unwrap_or_else(|| std::path::PathBuf::from(path));
    let open_start = Instant::now();
    let mut runtime = CipanionRuntime::open(&resolved, rt_cfg)?;
    let load_ms = open_start.elapsed().as_secs_f64() * 1000.0;

    let sample = text.unwrap_or_else(|| {
        "Local inference engines optimize memory bandwidth, KV-cache quantization, prefix reuse, and speculative decoding so large language models run efficiently on ordinary personal computers without cloud latency."
            .to_owned()
    });
    let tokens = runtime.tokenizer().encode(&sample, None);
    let eff_stride = stride.unwrap_or_else(|| (runtime.max_seq_len() / 2).max(1));
    let report = runtime.evaluate_perplexity(&tokens, eff_stride)?;

    println!("Cipanion Perplexity & Quality Benchmark");
    println!(
        "  Model             : {} ({}, {} layers)",
        runtime.model_id(),
        runtime.arch().architecture,
        runtime.execution_plan().layers.len()
    );
    println!(
        "  Hardware          : {} | prefill={} decode={} threads | load={:.1} ms",
        runtime.compute_engine().simd_isa(),
        runtime.compute_engine().num_threads(),
        runtime.decode_threads(),
        load_ms
    );
    println!(
        "  Context / KV RAM  : ctx={} | KV cache={:.2} MiB",
        report.context_len,
        report.kv_cache_bytes as f64 / MIB
    );
    println!(
        "  Perplexity (PPL)  : {:.4} (mean NLL = {:.4} nats over {}/{} tokens)",
        report.perplexity,
        report.mean_nll,
        report.evaluated_tokens,
        report.total_tokens
    );
    println!(
        "  Throughput        : {:.2} tok/s ({:.2} s total)",
        report.tokens_per_sec,
        report.eval_duration.as_secs_f64()
    );
    Ok(())
}

fn cmd_bench_model(flags: &[String]) -> cipanion_runtime::Result<()> {
    let mut model_path: Option<String> = None;
    let mut synthetic_kind = "dense".to_owned();
    let mut prompt_tokens = 16usize;
    let mut gen_tokens = 8usize;
    let mut concurrent_batch = 1usize;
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
            "--no-spec" => {
                rt_cfg.ngram_speculative = false;
                i += 1;
                continue;
            }
            "--batch" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    concurrent_batch = val.clamp(1, 32);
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
        ..GenerationParams::default()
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

    // Turn 2: Warm Full Prompt Prefill (weights hot in RAM/VRAM, KV-cache cleared — apples-to-apples with llama-bench)
    runtime.clear_kv_cache();
    if let Some(cuda) = runtime.compute_engine().cuda_accelerator() {
        let _ = cuda.take_gpu_profile();
    }
    let stats_warm = runtime.generate_from_tokens(&prompt_seq_1, &params, |_| true)?;
    println!(
        "  Turn 2 (Warm Full Prefill)    : prompt={} tok @ {:7.1} tok/s (TTFT={:.2} ms) | decode={} tok @ {:6.2} tok/s | NVMe={:.2} MiB",
        stats_warm.prompt_tokens,
        stats_warm.prefill_tok_per_sec(),
        stats_warm.prefill_duration.as_secs_f64() * 1000.0,
        stats_warm.generated_tokens,
        stats_warm.decode_tok_per_sec(),
        stats_warm.nvme_bytes_read as f64 / MIB
    );
    if let Some(cuda) = runtime.compute_engine().cuda_accelerator() {
        let p = cuda.take_gpu_profile();
        if p.layer_calls > 0 {
            println!(
                "  GPU Profile (Warm Prefill+Decode, {} layer calls): rmsnorm={:.1}ms qkv={:.1}ms qk+rope={:.1}ms kv_app={:.1}ms flash_attn={:.1}ms post+ffn={:.1}ms lm_head={:.1}ms",
                p.layer_calls,
                p.rmsnorm_us as f64 / 1000.0,
                p.qkv_us as f64 / 1000.0,
                p.qk_norm_rope_us as f64 / 1000.0,
                p.kv_append_us as f64 / 1000.0,
                p.flash_attn_us as f64 / 1000.0,
                p.post_attn_ffn_us as f64 / 1000.0,
                p.lm_head_us as f64 / 1000.0,
            );
        }
    }
    if let Some(hpc) = runtime.compute_engine().cuda_hpc_stats() {
        println!(
            "  GPU HPC    : kv_mode={} | graphs={}/{} (argmax_fast={}) | fused_norm_q8={} | pinned_dma={} | moe_direct_hits={}",
            hpc.kv_mode,
            hpc.graph_captures,
            hpc.graph_launches,
            hpc.argmax_graph_launches,
            hpc.fused_norm_q8_active,
            hpc.pinned_staging_active,
            hpc.packed_moe_direct_hits,
        );
    }

    // Turn 3: Warm Prefix KV-Cache Reuse + Follow-up Decode
    let stats2 = runtime.generate_from_tokens(&prompt_seq_2, &params, |_| true)?;
    println!(
        "  Turn 3 (Warm Prefix KV-Cache) : prompt={} tok (cached={} tok | {:.2} ms) | decode={} tok @ {:6.2} tok/s | NVMe={:.2} MiB | MoE hits={}/{}",
        stats2.prompt_tokens,
        stats2.prefix_cache_tokens,
        stats2.prefill_duration.as_secs_f64() * 1000.0,
        stats2.generated_tokens,
        stats2.decode_tok_per_sec(),
        stats2.nvme_bytes_read as f64 / MIB,
        stats2.moe_cache_hits,
        stats2.moe_cache_hits + stats2.moe_cache_misses
    );
    if concurrent_batch > 1 {
        let base_prompts = [
            "Write a detailed explanation of how operating systems schedule threads on multi-core CPUs:",
            "Describe the architecture of modern GPU memory hierarchies and why bandwidth limits LLM decode:",
            "Explain how B-trees and LSM-trees differ in database storage engines with concrete examples:",
            "Summarize the key principles of TCP congestion control and packet retransmission:",
            "Explain how SIMD vector instructions accelerate matrix multiplication in Rust:",
            "Describe how garbage collection compares to ownership and borrowing in systems languages:",
            "Explain how attention mechanisms work inside decoder-only Transformer neural networks:",
            "Describe the trade-offs between FP16, INT8, and 4-bit quantization for neural network weights:",
        ];
        let mut req_prompts: Vec<Vec<u32>> = Vec::with_capacity(concurrent_batch);
        for slot_i in 0..concurrent_batch {
            let text = base_prompts[slot_i % base_prompts.len()];
            let mut toks = runtime.tokenizer().encode(text, None);
            if toks.is_empty() {
                toks = prompt_seq_1.clone();
            }
            req_prompts.push(toks);
        }
        let reqs: Vec<(&[u32], GenerationParams)> = req_prompts
            .iter()
            .map(|s| (s.as_slice(), params.clone()))
            .collect();
        let batch_t0 = Instant::now();
        let batch_stats = runtime.generate_batch_concurrent(&reqs)?;
        let batch_secs = batch_t0.elapsed().as_secs_f64().max(1e-6);
        let total_gen: usize = batch_stats.iter().map(|s| s.generated_tokens).sum();
        let total_prompt: usize = batch_stats.iter().map(|s| s.prompt_tokens).sum();
        let total_reused: usize = batch_stats.iter().map(|s| s.prefix_cache_tokens).sum();
        let max_decode_s = batch_stats
            .iter()
            .map(|s| s.decode_duration.as_secs_f64())
            .fold(0.0f64, f64::max)
            .max(1e-6);
        println!(
            "  Turn 4 (Concurrent x{:<2} Batch) : prompts={} tok (radix reused={}) | decode={} tok @ {:6.2} agg tok/s ({:.2} tok/s/user) | wall={:.2} ms",
            concurrent_batch,
            total_prompt,
            total_reused,
            total_gen,
            total_gen as f64 / max_decode_s,
            (total_gen as f64 / max_decode_s) / concurrent_batch as f64,
            batch_secs * 1000.0,
        );
    }

    if let Some(cuda) = runtime.compute_engine().cuda_accelerator() {
        let (hits, misses, cached_bytes) = cuda.vram_cache_stats();
        let (g_cap, g_launch) = cuda.cuda_graph_stats();
        println!(
            "  CUDA Stats : device={} | VRAM cache={:.1} MiB (hits={hits}, misses={misses}) | Graphs captured={g_cap}, launches={g_launch}",
            cuda.device_name(),
            cached_bytes as f64 / MIB
        );
    }

    if let Some(tmp) = temp_file {
        let _ = std::fs::remove_file(tmp);
    }
    Ok(())
}

fn cmd_verify(args: &[String]) -> cipanion_runtime::Result<()> {
    let mut model_path: Option<String> = None;
    let mut prompt = String::from(
        "Explain how a Transformer language model uses key-value caching during autoregressive decoding, \
         and why quantized matrix multiplication accelerates single-token generation on modern GPUs. \
         Provide a concise technical summary covering prefill versus decode bottlenecks:",
    );
    let mut steps: usize = 16;
    let mut ctx_len: usize = 1024;
    let mut min_cos: f64 = 0.995;
    let mut max_kl_limit: f64 = 0.05;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" | "-p" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
                continue;
            }
            "--steps" | "-n" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap_or(16).clamp(1, 256);
                i += 2;
                continue;
            }
            "--ctx" if i + 1 < args.len() => {
                ctx_len = args[i + 1].parse().unwrap_or(1024).max(128);
                i += 2;
                continue;
            }
            "--min-cos" if i + 1 < args.len() => {
                min_cos = args[i + 1].parse().unwrap_or(0.995);
                i += 2;
                continue;
            }
            "--max-kl" if i + 1 < args.len() => {
                max_kl_limit = args[i + 1].parse().unwrap_or(0.05);
                i += 2;
                continue;
            }
            arg if !arg.starts_with("--") && model_path.is_none() => {
                model_path = Some(arg.to_owned());
            }
            _ => {}
        }
        i += 1;
    }

    let Some(path_str) = model_path else {
        return Err(cipanion_runtime::RuntimeError::InvalidConfig(
            "Usage: cipanion verify <model.gguf> [--prompt \"...\"] [--steps N] [--ctx N]",
        ));
    };

    let gpu_cfg = RuntimeConfig {
        use_gpu: true,
        context_len: Some(ctx_len),
        ngram_speculative: false,
        ..Default::default()
    };
    let mut gpu_rt = CipanionRuntime::open(&path_str, gpu_cfg)?;
    if !gpu_rt.compute_engine().has_cuda_gpu() {
        return Err(cipanion_runtime::RuntimeError::InvalidConfig(
            "cipanion verify requires an active CUDA GPU to compare against CPU reference",
        ));
    }

    let cpu_cfg = RuntimeConfig {
        use_gpu: false,
        context_len: Some(ctx_len),
        kv_precision: KvCachePrecision::Q8_0,
        ngram_speculative: false,
        ..Default::default()
    };
    let mut cpu_rt = CipanionRuntime::open(&path_str, cpu_cfg)?;

    let prompt_tokens = cpu_rt.tokenizer().encode(&prompt, None);
    if prompt_tokens.is_empty() {
        return Err(cipanion_runtime::RuntimeError::InvalidConfig(
            "Prompt encoded to zero tokens",
        ));
    }

    println!(
        "Cipanion Cross-Backend Numerical Parity Verification | {} ({})",
        gpu_rt.model_id(),
        gpu_rt.arch().architecture
    );
    println!(
        "  Backends : CPU {} vs GPU-Resident ({}) | prompt={} tok | decode_steps={}",
        cpu_rt.compute_engine().simd_isa(),
        gpu_rt.gpu_resident_status(),
        prompt_tokens.len(),
        steps
    );

    let compare_logits = |cpu: &[f32], gpu: &[f32]| -> (f64, f64, f32, f32, usize, usize, usize) {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let (mut max_abs, mut sum_abs) = (0.0f32, 0.0f64);
        let (mut cpu_max, mut gpu_max) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut cpu_top1, mut gpu_top1) = (0usize, 0usize);
        for (idx, (&c, &g)) in cpu.iter().zip(gpu.iter()).enumerate() {
            dot += (c as f64) * (g as f64);
            na += (c as f64) * (c as f64);
            nb += (g as f64) * (g as f64);
            let d = (c - g).abs();
            max_abs = max_abs.max(d);
            sum_abs += d as f64;
            if c > cpu_max {
                cpu_max = c;
                cpu_top1 = idx;
            }
            if g > gpu_max {
                gpu_max = g;
                gpu_top1 = idx;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let mean_abs = (sum_abs / cpu.len().max(1) as f64) as f32;

        let mut z_cpu = 0.0f64;
        let mut z_gpu = 0.0f64;
        for (&c, &g) in cpu.iter().zip(gpu.iter()) {
            z_cpu += ((c - cpu_max) as f64).exp();
            z_gpu += ((g - gpu_max) as f64).exp();
        }
        let log_z_cpu = z_cpu.ln();
        let log_z_gpu = z_gpu.ln();
        let mut kl = 0.0f64;
        for (&c, &g) in cpu.iter().zip(gpu.iter()) {
            let log_p = (c - cpu_max) as f64 - log_z_cpu;
            let log_q = (g - gpu_max) as f64 - log_z_gpu;
            let p = log_p.exp();
            if p > 1e-12 {
                kl += p * (log_p - log_q);
            }
        }

        let top5 = |arr: &[f32]| -> [usize; 5] {
            let mut best = [(0usize, f32::NEG_INFINITY); 5];
            for (idx, &v) in arr.iter().enumerate() {
                if v > best[4].1 {
                    best[4] = (idx, v);
                    let mut j = 4;
                    while j > 0 && best[j].1 > best[j - 1].1 {
                        best.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            [best[0].0, best[1].0, best[2].0, best[3].0, best[4].0]
        };
        let t5_c = top5(cpu);
        let t5_g = top5(gpu);
        let overlap = t5_c.iter().filter(|id| t5_g.contains(id)).count();

        (cos, kl.max(0.0), max_abs, mean_abs, cpu_top1, gpu_top1, overlap)
    };

    // 1. Batched Prefill Parity
    cpu_rt.forward_tokens_batch(&prompt_tokens, 0, true)?;
    gpu_rt.forward_tokens_batch(&prompt_tokens, 0, true)?;
    let (p_cos, p_kl, p_max, p_mean, p_c1, p_g1, p_ov5) =
        compare_logits(cpu_rt.last_logits(), gpu_rt.last_logits());
    println!(
        "  [Prefill {} tok] cos={:.6} | KL={:.6} | max_abs={:.4} | mean_abs={:.4} | top1={} ({} vs {}) | top5={}/5",
        prompt_tokens.len(),
        p_cos,
        p_kl,
        p_max,
        p_mean,
        if p_c1 == p_g1 { "MATCH" } else { "DIFF" },
        p_c1,
        p_g1,
        p_ov5
    );

    let mut worst_cos = p_cos;
    let mut worst_kl = p_kl;
    let mut top1_matches = usize::from(p_c1 == p_g1);
    let mut top5_total = p_ov5;
    let mut total_checks = 1usize;

    // 2. Teacher-Forced Multi-Step Decode Parity (exercises normal decode + Full CUDA Graph capture & replay)
    let mut next_tok = p_c1 as u32;
    for step in 0..steps {
        let pos = prompt_tokens.len() + step;
        cpu_rt.forward_token(next_tok, pos, true)?;
        gpu_rt.forward_token(next_tok, pos, true)?;
        let (cos, kl, max_a, mean_a, c1, g1, ov5) =
            compare_logits(cpu_rt.last_logits(), gpu_rt.last_logits());
        worst_cos = worst_cos.min(cos);
        worst_kl = worst_kl.max(kl);
        if c1 == g1 {
            top1_matches += 1;
        }
        top5_total += ov5;
        total_checks += 1;
        if step < 4 || step + 1 == steps || c1 != g1 {
            println!(
                "  [Decode step {:2} pos {:3}] cos={:.6} | KL={:.6} | max_abs={:.4} | mean_abs={:.4} | top1={} ({} vs {}) | top5={}/5",
                step + 1,
                pos,
                cos,
                kl,
                max_a,
                mean_a,
                if c1 == g1 { "MATCH" } else { "DIFF" },
                c1,
                g1,
                ov5
            );
        }
        next_tok = c1 as u32;
    }

    if let Some(cuda) = gpu_rt.compute_engine().cuda_accelerator() {
        let (g_cap, g_launch) = cuda.cuda_graph_stats();
        println!("  CUDA Graphs : captured={g_cap}, launches={g_launch}");
    }
    let top1_pct = (top1_matches as f64 / total_checks as f64) * 100.0;
    let top5_pct = (top5_total as f64 / (total_checks * 5) as f64) * 100.0;
    let passed = worst_cos >= min_cos && worst_kl <= max_kl_limit;
    println!(
        "  Summary  : min_cos={:.6} (req>={:.4}) | max_KL={:.6} (req<={:.4}) | top1={}/{} ({:.1}%) | top5={:.1}% | RESULT={}",
        worst_cos,
        min_cos,
        worst_kl,
        max_kl_limit,
        top1_matches,
        total_checks,
        top1_pct,
        top5_pct,
        if passed { "PASS" } else { "FAIL" }
    );
    if !passed {
        return Err(cipanion_runtime::RuntimeError::InvalidConfig(
            "CPU vs GPU parity check failed tolerance threshold",
        ));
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
        "fp8" | "e4m3" => Some(KvCachePrecision::Fp8),
        "q8" | "q8_0" => Some(KvCachePrecision::Q8_0),
        "q4" | "q4_0" => Some(KvCachePrecision::Q4_0),
        "turboquant" | "turbo" | "tq" | "tq4" => Some(KvCachePrecision::TurboQuant),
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
                    let existing_decode_threads = cfg.decode_threads;
                    let existing_kv_shift_sinks = cfg.kv_shift_sinks;
                    let existing_ngram = cfg.ngram_speculative;
                    cfg = RuntimeConfig::for_profile(profile);
                    cfg.mmproj_path = existing_mmproj;
                    cfg.draft_model_path = existing_draft;
                    cfg.draft_tokens = existing_draft_tokens;
                    cfg.decode_threads = existing_decode_threads;
                    cfg.kv_shift_sinks = existing_kv_shift_sinks;
                    cfg.ngram_speculative = existing_ngram;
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
            "--decode-threads" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.decode_threads = val;
                    i += 2;
                    continue;
                }
            }
            "--kv-shift-sinks" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    cfg.kv_shift_sinks = val;
                    i += 2;
                    continue;
                }
            }
            "--no-ngram-speculative" => {
                cfg.ngram_speculative = false;
                i += 1;
                continue;
            }
            "--ngram-speculative" => {
                cfg.ngram_speculative = true;
                i += 1;
                continue;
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

    let mut lora_specs: Vec<(String, f32)> = Vec::new();
    let mut image_paths: Vec<String> = Vec::new();
    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--image" | "-i" => {
                if let Some(val) = flags.get(i + 1) {
                    image_paths.push(val.clone());
                    chat_mode = true;
                    i += 2;
                    continue;
                }
            }
            "--lora" => {
                if let Some(val) = flags.get(i + 1) {
                    if let Some((lp, sc)) = val.rsplit_once(':')
                        && let Ok(scale) = sc.parse::<f32>()
                    {
                        lora_specs.push((lp.to_owned(), scale));
                    } else {
                        lora_specs.push((val.clone(), 1.0));
                    }
                    i += 2;
                    continue;
                }
            }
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

    // Resolve model alias, local GGUF name, or explicit file path seamlessly (Ollama 1-line UX).
    let (resolved_path, alias_mf) = resolve_local_model_spec(path)
        .unwrap_or_else(|| (PathBuf::from(path), None));
    if let Some(ref mf) = alias_mf {
        if system_prompt.is_none()
            && let Some(ref sys) = mf.system
        {
            system_prompt = Some(sys.clone());
            chat_mode = true;
        }
        if let Some(t) = mf.temperature {
            sampling.temperature = t;
        }
        if let Some(p) = mf.top_p {
            sampling.top_p = p;
        }
        if let Some(k) = mf.top_k {
            sampling.top_k = k;
        }
        if let Some(rp) = mf.repeat_penalty {
            sampling.repeat_penalty = rp;
        }
        if rt_cfg.context_len.is_none()
            && let Some(ctx) = mf.num_ctx
        {
            rt_cfg.context_len = Some(ctx);
        }
        for ad in &mf.adapters {
            lora_specs.push((ad.clone(), 1.0));
        }
    }

    // If `--prompt` was omitted, launch the interactive streaming Terminal Chat REPL (Ollama style)!
    if prompt.is_empty() {
        let resolved_str = resolved_path.to_string_lossy().into_owned();
        return cmd_chat(&resolved_str, flags);
    }

    let load_start = Instant::now();
    let mut runtime = CipanionRuntime::open(&resolved_path, rt_cfg)?;
    for (lp, sc) in &lora_specs {
        let n_adapted = runtime.attach_lora_adapter(lp, *sc)?;
        eprintln!("Attached LoRA `{lp}` (scale={sc:.2}, {n_adapted} adapted projections)");
    }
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
        ..GenerationParams::default()
    };

    let mut stdout = io::stdout().lock();
    let stats = if !image_paths.is_empty() {
        let mut image_urls = Vec::with_capacity(image_paths.len());
        for img_path in &image_paths {
            let bytes = std::fs::read(img_path)?;
            let mime = if img_path.to_ascii_lowercase().ends_with(".jpg")
                || img_path.to_ascii_lowercase().ends_with(".jpeg")
            {
                "image/jpeg"
            } else if img_path.to_ascii_lowercase().ends_with(".bmp") {
                "image/bmp"
            } else {
                "image/png"
            };
            const B64: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut b64 = String::with_capacity(bytes.len().div_ceil(3) * 4);
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let n = (b0 << 16) | (b1 << 8) | b2;
                b64.push(B64[((n >> 18) & 63) as usize] as char);
                b64.push(B64[((n >> 12) & 63) as usize] as char);
                b64.push(if chunk.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
                b64.push(if chunk.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
            }
            image_urls.push(format!("data:{mime};base64,{b64}"));
        }
        let mut msgs = Vec::new();
        if let Some(sys) = system_prompt {
            msgs.push(MultimodalMessage {
                role: ChatRole::System,
                content: sys,
                images: Vec::new(),
            });
        }
        msgs.push(MultimodalMessage {
            role: ChatRole::User,
            content: prompt,
            images: image_urls,
        });
        runtime.generate_multimodal_chat(&msgs, &gen_params, |tok| {
            let _ = stdout.write_all(tok.text.as_bytes());
            let _ = stdout.flush();
            true
        })?
    } else if chat_mode {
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
    let shift_note = if stats.kv_context_shifts > 0 {
        format!(" | KV shifts={}", stats.kv_context_shifts)
    } else {
        String::new()
    };
    eprintln!(
        "\n[Cipanion] prompt={} tok (cached={} tok | {:.1} tok/s) | gen={} tok ({:.2} tok/s) | TTFT={:.0} ms | NVMe={:.2} MiB | MoE hits={}/{}{}{}",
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
        shift_note,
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
        ..GenerationParams::default()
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
            "/exit" | "/quit" | "/bye" => break,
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
    let mut app_window = true;
    let mut tapisaurus_cfg = TapisaurusClientConfig::from_env();
    let mut tapisaurus_url_flag: Option<String> = None;
    let mut tapisaurus_token_flag: Option<String> = None;
    let mut tapisaurus_ns_flag: Option<String> = None;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--open" => {
                open_ui = true;
                i += 1;
                continue;
            }
            "--app" | "--pwa" => {
                open_ui = true;
                app_window = true;
                i += 1;
                continue;
            }
            "--tab" | "--browser" => {
                open_ui = true;
                app_window = false;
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
            "--tapisaurus-url" => {
                if let Some(val) = flags.get(i + 1)
                    && !val.trim().is_empty()
                {
                    tapisaurus_url_flag = Some(val.trim().to_owned());
                    i += 2;
                    continue;
                }
            }
            "--tapisaurus-token" => {
                if let Some(val) = flags.get(i + 1)
                    && !val.trim().is_empty()
                {
                    tapisaurus_token_flag = Some(val.trim().to_owned());
                    i += 2;
                    continue;
                }
            }
            "--tapisaurus-namespace" => {
                if let Some(val) = flags.get(i + 1)
                    && !val.trim().is_empty()
                {
                    tapisaurus_ns_flag = Some(val.trim().to_owned());
                    i += 2;
                    continue;
                }
            }
            "--rbac-file" => {
                if let Some(val) = flags.get(i + 1)
                    && !val.trim().is_empty()
                {
                    srv_cfg.rbac_file = Some(PathBuf::from(val.trim()));
                    i += 2;
                    continue;
                }
            }
            "--audit-log" => {
                if let Some(val) = flags.get(i + 1)
                    && !val.trim().is_empty()
                {
                    srv_cfg.audit_log = Some(PathBuf::from(val.trim()));
                    i += 2;
                    continue;
                }
            }
            "--max-loaded-models" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    srv_cfg.max_loaded_models = val.max(1);
                    i += 2;
                    continue;
                }
            }
            "--parallel" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    srv_cfg.num_parallel = val.clamp(1, 512);
                    i += 2;
                    continue;
                }
            }
            "--max-workers" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    srv_cfg.max_http_workers = val.clamp(8, 1024);
                    i += 2;
                    continue;
                }
            }
            "--max-queue" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    srv_cfg.max_queue_depth = val.clamp(8, 8192);
                    i += 2;
                    continue;
                }
            }
            "--max-pending-conns" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    srv_cfg.max_pending_connections = val.clamp(16, 8192);
                    i += 2;
                    continue;
                }
            }
            "--tp-size" => {
                if let Some(val) = flags.get(i + 1) {
                    if val.trim().eq_ignore_ascii_case("auto") {
                        rt_cfg.tp_size = 0;
                    } else if let Ok(n) = val.trim().parse::<usize>() {
                        rt_cfg.tp_size = n.max(1);
                    }
                    i += 2;
                    continue;
                }
            }
            "--gpu" => {
                if let Some(val) = flags.get(i + 1).and_then(|s| s.trim().parse::<i32>().ok())
                    && val >= 0
                {
                    // SAFETY: `cmd_serve` flag parsing runs single-threaded before server workers spawn.
                    unsafe { env::set_var("CIPANION_CUDA_DEVICE", val.to_string()) };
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

    if let Some(url) = tapisaurus_url_flag {
        let mut cfg = TapisaurusClientConfig::new(url, tapisaurus_token_flag.clone());
        if let Some(ns) = tapisaurus_ns_flag.clone() {
            cfg.namespace = ns;
        }
        tapisaurus_cfg = Some(cfg);
    } else if let Some(ref mut cfg) = tapisaurus_cfg {
        if let Some(tok) = tapisaurus_token_flag {
            cfg.token = Some(tok);
        }
        if let Some(ns) = tapisaurus_ns_flag {
            cfg.namespace = ns;
        }
    }

    let mut memory_backend: Option<Arc<dyn StudioMemoryBackend>> = None;
    let mut rag_backend: Option<Arc<dyn StudioProjectRagBackend>> = None;
    let storage_banner = if let Some(cfg) = tapisaurus_cfg {
        cfg.validate()?;
        let mem = TapisaurusRemoteMemoryBank::connect(cfg.clone())?;
        let rag = TapisaurusRemoteProjectRagStore::connect(cfg.clone())?;
        let health_note = match mem.health_check() {
            Ok(_) => "connected",
            Err(_) => "unreachable at startup — will retry on request",
        };
        let banner = format!(
            "TapisaurusDB Remote ({} | ns={} | {health_note})",
            cfg.base_url, cfg.namespace
        );
        memory_backend = Some(Arc::new(mem));
        rag_backend = Some(Arc::new(rag));
        banner
    } else {
        "Local JSON (~/.cipanion/ | pass --tapisaurus-url <URL> for shared TapisaurusDB)"
            .to_owned()
    };

    let browse_host = if srv_cfg.host == "0.0.0.0" || srv_cfg.host == "::" {
        "127.0.0.1"
    } else {
        srv_cfg.host.as_str()
    };
    let ui_url = format!("http://{browse_host}:{}/", srv_cfg.port);

    // Single-instance guard: if an engine is already listening on this port and no explicit model
    // file was requested, enable LAN access on it if `--host 0.0.0.0` was requested, optionally
    // open the Studio window, and exit cleanly (keeps `cipanion://start` and Startup idempotent).
    if path.is_none() && is_local_engine_reachable(browse_host, srv_cfg.port) {
        let wants_lan = !matches!(
            srv_cfg.host.trim().to_ascii_lowercase().as_str(),
            "" | "127.0.0.1" | "localhost" | "::1" | "[::1]"
        );
        if wants_lan {
            match enable_lan_on_running_engine(
                browse_host,
                srv_cfg.port,
                srv_cfg.api_key.as_deref(),
            ) {
                Ok(msg) => println!("Cipanion Studio already running — {msg}"),
                Err(err) => eprintln!(
                    "Note: Cipanion is already running on {ui_url} and could not toggle Wi-Fi LAN live ({err}).\n      Stop the running instance first, then re-run `cipanion ui --host 0.0.0.0`."
                ),
            }
        }
        if open_ui {
            if !wants_lan {
                println!("Cipanion Studio engine already running at {ui_url} — opening window...");
            }
            open_ui_window(&ui_url, app_window);
        } else if !wants_lan {
            println!("Cipanion engine already running at {ui_url}");
        }
        return Ok(());
    }

    let default_profile = rt_cfg.profile;
    let runtime_opt = if let Some(p) = path {
        Some(CipanionRuntime::open(p, rt_cfg)?)
    } else {
        None
    };

    println!(
        "Cipanion Universal AI Gateway listening on http://{}:{}",
        srv_cfg.host, srv_cfg.port
    );
    println!(
        "  Web UI   : {ui_url} ({})",
        if app_window {
            "Standalone App Window"
        } else {
            "Browser Tab"
        }
    );
    println!("  Storage  : {storage_banner}");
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
            open_ui_window(&url_clone, app_window);
        });
    }

    if !is_update_check_disabled() {
        let _ = thread::spawn(|| {
            let info = check_for_updates_live();
            if info.update_available {
                println!(
                    "  Update   : v{} available (current v{}) — run `cipanion update` or click Update in Studio UI",
                    info.latest_version, info.current_version
                );
            }
        });
    }

    serve_http_optional_with_backends(
        runtime_opt,
        default_profile,
        srv_cfg,
        memory_backend,
        rag_backend,
    )
}

fn cmd_update(flags: &[String]) -> cipanion_runtime::Result<()> {
    let mut check_only = false;
    let mut force = false;
    let mut target_version: Option<String> = None;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--check" | "-c" => {
                check_only = true;
                i += 1;
            }
            "--force" | "-f" => {
                force = true;
                i += 1;
            }
            "--version" | "-v" => {
                if let Some(val) = flags.get(i + 1) {
                    target_version = Some(val.trim().to_owned());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("Checking for Cipanion updates (current: v{})...", env!("CARGO_PKG_VERSION"));
    let info = check_for_updates_live();
    if let Some(ref err) = info.error {
        eprintln!("Warning: could not reach update feed ({err}).");
        if target_version.is_none() {
            return Ok(());
        }
    } else {
        println!("  Current version : v{}", info.current_version);
        println!("  Latest version  : v{} (source: {})", info.latest_version, info.source);
        if !info.notes_en.is_empty() {
            println!("  Release notes   : {}", info.notes_en);
        }
        println!("  Release page    : {}", info.release_url);
    }

    if check_only {
        if info.update_available {
            println!("\nUpdate available! Run `cipanion update` to upgrade with SHA-256 verification.");
        } else {
            println!("\nYou are already running the latest version of Cipanion.");
        }
        return Ok(());
    }

    if !force && target_version.is_none() && !info.update_available {
        println!("\nAlready up to date (v{}). Pass `--force` to reinstall.", info.current_version);
        return Ok(());
    }

    let ver_to_install = target_version
        .as_deref()
        .unwrap_or(info.latest_version.as_str());
    println!("\nInstalling Cipanion v{ver_to_install} (SHA-256 verified)...");
    let report = trigger_self_update(Some(ver_to_install), false, false)?;
    println!("{}", report.message);
    Ok(())
}

fn is_local_engine_reachable(host: &str, port: u16) -> bool {
    let Ok(mut addrs) = (host, port).to_socket_addrs() else {
        return false;
    };
    let Some(addr) = addrs.next() else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let text = String::from_utf8_lossy(&buf[..n]);
            text.contains("\"engine\":\"cipanion\"") || text.starts_with("HTTP/1.1 200")
        }
        _ => false,
    }
}

fn enable_lan_on_running_engine(
    host: &str,
    port: u16,
    api_key: Option<&str>,
) -> std::result::Result<String, String> {
    let mut addrs = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve {host}:{port}: {e}"))?;
    let addr = addrs
        .next()
        .ok_or_else(|| format!("no address for {host}:{port}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(400))
        .map_err(|e| format!("connect {host}:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
    let body = r#"{"enabled":true}"#;
    let auth_hdr = match api_key {
        Some(k) if !k.trim().is_empty() => format!("Authorization: Bearer {}\r\n", k.trim()),
        _ => String::new(),
    };
    let req = format!(
        "POST /api/system/network/lan HTTP/1.1\r\nHost: {host}:{port}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write request: {e}"))?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    if resp.starts_with("HTTP/1.1 200") {
        Ok("Wi-Fi LAN access enabled on live engine.".to_owned())
    } else if resp.starts_with("HTTP/1.1 404") {
        Err("running engine is an older version without live LAN toggle".to_owned())
    } else {
        Err(resp
            .lines()
            .next()
            .unwrap_or("unexpected response")
            .to_owned())
    }
}

fn open_ui_window(url: &str, app_mode: bool) {
    if app_mode && try_open_chromium_app_window(url) {
        return;
    }
    open_browser(url);
}

fn try_open_chromium_app_window(url: &str) -> bool {
    let app_arg = format!("--app={url}");

    #[cfg(target_os = "windows")]
    {
        let mut candidates: Vec<PathBuf> = Vec::new();
        for env_var in ["ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"] {
            if let Ok(base) = env::var(env_var) {
                candidates.push(PathBuf::from(&base).join(r"Microsoft\Edge\Application\msedge.exe"));
                candidates.push(PathBuf::from(&base).join(r"Google\Chrome\Application\chrome.exe"));
                candidates.push(
                    PathBuf::from(&base).join(r"BraveSoftware\Brave-Browser\Application\brave.exe"),
                );
            }
        }
        for bin in candidates {
            if bin.is_file()
                && process::Command::new(&bin)
                    .args([&app_arg, "--window-size=1320,860"])
                    .spawn()
                    .is_ok()
            {
                return true;
            }
        }
        for bin_name in ["msedge.exe", "chrome.exe", "brave.exe"] {
            if process::Command::new(bin_name)
                .args([&app_arg, "--window-size=1320,860"])
                .spawn()
                .is_ok()
            {
                return true;
            }
        }
        false
    }

    #[cfg(target_os = "macos")]
    {
        let candidates = [
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ];
        for bin in candidates {
            if Path::new(bin).is_file()
                && process::Command::new(bin)
                    .args([&app_arg, "--window-size=1320,860"])
                    .spawn()
                    .is_ok()
            {
                return true;
            }
        }
        false
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let candidates = [
            "microsoft-edge",
            "microsoft-edge-stable",
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "brave-browser",
        ];
        for bin in candidates {
            if process::Command::new(bin)
                .args([&app_arg, "--window-size=1320,860"])
                .spawn()
                .is_ok()
            {
                return true;
            }
        }
        false
    }
}

fn open_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = process::Command::new("cmd");
        cmd.creation_flags(0x0800_0000);
        let _ = cmd.args(["/C", "start", "", url]).spawn();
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaunchAgent {
    Claude,
    Codex,
    OpenCode,
}

impl LaunchAgent {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claudecode" => Some(Self::Claude),
            "codex" | "codex-cli" | "openai-codex" => Some(Self::Codex),
            "opencode" | "open-code" => Some(Self::OpenCode),
            _ => None,
        }
    }

    fn bin_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::OpenCode => "opencode",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex CLI",
            Self::OpenCode => "OpenCode",
        }
    }

    fn install_hint(self) -> &'static str {
        match self {
            Self::Claude => "npm install -g @anthropic-ai/claude-code",
            Self::Codex => "npm install -g @openai/codex",
            Self::OpenCode => "npm install -g opencode-ai",
        }
    }
}

#[derive(Debug, Clone)]
struct LaunchOptions {
    agent: LaunchAgent,
    model: Option<String>,
    server_flags: Vec<String>,
    host: String,
    port: u16,
    api_key: String,
    print_env: bool,
    agent_args: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LaunchSpec {
    envs: Vec<(String, String)>,
    args: Vec<String>,
}

fn parse_launch_args(args: &[String]) -> std::result::Result<LaunchOptions, String> {
    let Some(first) = args.first() else {
        return Err(
            "missing agent name. Usage: cipanion launch <claude|codex|opencode> [<model.gguf>] [--profile eco|balanced|hpc] [--port 11434] [--print-env] [-- <agent args>]"
                .to_owned(),
        );
    };
    let agent = LaunchAgent::parse(first).ok_or_else(|| {
        format!(
            "unsupported coding agent `{first}` (expected `claude`, `codex`, or `opencode`)"
        )
    })?;

    let mut model: Option<String> = None;
    let mut server_flags: Vec<String> = Vec::new();
    let mut host = "127.0.0.1".to_owned();
    let mut port = 11434u16;
    let mut api_key = env::var("CIPANION_API_KEY")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "cipanion".to_owned());
    let mut print_env = false;
    let mut agent_args: Vec<String> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        let cur = &args[i];
        if cur == "--" {
            agent_args.extend_from_slice(&args[i + 1..]);
            break;
        }
        match cur.as_str() {
            "--print-env" => {
                print_env = true;
                i += 1;
            }
            "--model" | "-m" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(format!("missing value after `{cur}`"));
                };
                model = Some(val.clone());
                i += 2;
            }
            "--host" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("missing value after `--host`".to_owned());
                };
                host = val.clone();
                server_flags.push(cur.clone());
                server_flags.push(val.clone());
                i += 2;
            }
            "--port" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("missing value after `--port`".to_owned());
                };
                port = val
                    .parse::<u16>()
                    .map_err(|_| format!("invalid `--port` value `{val}`"))?;
                server_flags.push(cur.clone());
                server_flags.push(val.clone());
                i += 2;
            }
            "--api-key" => {
                let Some(val) = args.get(i + 1) else {
                    return Err("missing value after `--api-key`".to_owned());
                };
                api_key = val.trim().to_owned();
                server_flags.push(cur.clone());
                server_flags.push(val.clone());
                i += 2;
            }
            "--profile" | "--ctx" | "--kv-prec" | "--threads" | "--ring-slots" => {
                let Some(val) = args.get(i + 1) else {
                    return Err(format!("missing value after `{cur}`"));
                };
                server_flags.push(cur.clone());
                server_flags.push(val.clone());
                i += 2;
            }
            "--no-gpu" => {
                server_flags.push(cur.clone());
                i += 1;
            }
            other if !other.starts_with('-') && model.is_none() => {
                model = Some(other.to_owned());
                i += 1;
            }
            other => {
                agent_args.push(other.to_owned());
                i += 1;
            }
        }
    }

    Ok(LaunchOptions {
        agent,
        model,
        server_flags,
        host,
        port,
        api_key,
        print_env,
        agent_args,
    })
}

fn find_executable_in_path(bin: &str) -> Option<PathBuf> {
    let direct = Path::new(bin);
    if direct.components().count() > 1 && direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    #[cfg(target_os = "windows")]
    let candidates: Vec<String> = if Path::new(bin).extension().is_some() {
        vec![bin.to_owned()]
    } else {
        vec![
            format!("{bin}.exe"),
            format!("{bin}.cmd"),
            format!("{bin}.bat"),
            bin.to_owned(),
        ]
    };
    #[cfg(not(target_os = "windows"))]
    let candidates: Vec<String> = vec![bin.to_owned()];

    for dir in env::split_paths(&path_var) {
        for cand in &candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

fn resolve_connect_host(host: &str) -> &str {
    if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    }
}

fn is_tcp_listening(host: &str, port: u16) -> bool {
    let target = format!("{}:{port}", resolve_connect_host(host));
    let Ok(addrs) = target.to_socket_addrs() else {
        return false;
    };
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok() {
            return true;
        }
    }
    false
}

fn query_loaded_model_id(host: &str, port: u16) -> Option<String> {
    let target = format!("{}:{port}", resolve_connect_host(host));
    let addr: SocketAddr = target.to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let req = format!("GET /v1/models HTTP/1.1\r\nHost: {target}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    let (_, body) = buf.split_once("\r\n\r\n")?;
    let json = cipanion_runtime::parse_json(body).ok()?;
    let id = json
        .get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()?
        .trim()
        .to_owned();
    (!id.is_empty()).then_some(id)
}

fn resolve_launch_model_path(explicit: Option<&str>) -> std::result::Result<Option<PathBuf>, String> {
    let hw = HardwareProfile::detect();
    let local = scan_local_models(&hw);

    if let Some(raw) = explicit {
        let trimmed = raw.trim();
        let direct = PathBuf::from(trimmed);
        if direct.is_file() {
            return Ok(Some(direct));
        }
        let in_models = models_dir().join(trimmed);
        if in_models.is_file() {
            return Ok(Some(in_models));
        }
        let stripped = trimmed.strip_suffix(":latest").unwrap_or(trimmed);
        if let Some(found) = local.iter().find(|m| {
            m.filename.eq_ignore_ascii_case(stripped)
                || m.name.eq_ignore_ascii_case(stripped)
                || m.catalog_id.is_some_and(|id| id.eq_ignore_ascii_case(stripped))
        }) {
            return Ok(Some(PathBuf::from(&found.path)));
        }
        return Err(format!(
            "local GGUF model `{trimmed}` not found (checked path and `{}`)",
            models_dir().display()
        ));
    }

    Ok(local.first().map(|m| PathBuf::from(&m.path)))
}

fn build_launch_spec(
    agent: LaunchAgent,
    base_url: &str,
    api_key: &str,
    model_id: &str,
    user_args: &[String],
) -> LaunchSpec {
    let base = base_url.trim_end_matches('/');
    let mut envs = Vec::new();
    let mut args = Vec::new();

    match agent {
        LaunchAgent::Claude => {
            envs.push(("ANTHROPIC_BASE_URL".to_owned(), base.to_owned()));
            envs.push(("ANTHROPIC_API_KEY".to_owned(), api_key.to_owned()));
            envs.push(("ANTHROPIC_AUTH_TOKEN".to_owned(), api_key.to_owned()));
            let has_model_flag = user_args
                .iter()
                .any(|a| a == "--model" || a.starts_with("--model="));
            if !has_model_flag && !model_id.is_empty() {
                args.push("--model".to_owned());
                args.push(model_id.to_owned());
            }
        }
        LaunchAgent::Codex => {
            let v1 = format!("{base}/v1");
            envs.push(("OPENAI_BASE_URL".to_owned(), v1.clone()));
            envs.push(("OPENAI_API_KEY".to_owned(), api_key.to_owned()));
            let has_provider = user_args
                .iter()
                .any(|a| a.contains("model_provider"));
            if !has_provider {
                args.push("-c".to_owned());
                args.push("model_provider=\"cipanion\"".to_owned());
                args.push("-c".to_owned());
                args.push("model_providers.cipanion.name=\"Cipanion\"".to_owned());
                args.push("-c".to_owned());
                args.push(format!("model_providers.cipanion.base_url=\"{v1}\""));
                args.push("-c".to_owned());
                args.push("model_providers.cipanion.env_key=\"OPENAI_API_KEY\"".to_owned());
            }
            let has_model_flag = user_args
                .iter()
                .any(|a| a == "-m" || a == "--model" || a.starts_with("--model="));
            if !has_model_flag && !model_id.is_empty() {
                args.push("-m".to_owned());
                args.push(model_id.to_owned());
            }
        }
        LaunchAgent::OpenCode => {
            let v1 = format!("{base}/v1");
            envs.push(("OPENAI_BASE_URL".to_owned(), v1.clone()));
            envs.push(("OPENAI_API_KEY".to_owned(), api_key.to_owned()));
            let cfg = format!(
                r#"{{"$schema":"https://opencode.ai/config.json","model":{},"provider":{{"cipanion":{{"npm":"@ai-sdk/openai-compatible","name":"Cipanion Local","options":{{"baseURL":{},"apiKey":{}}},"models":{{{}:{{"name":{}}}}}}}}}}}"#,
                json_string(&format!("cipanion/{model_id}")),
                json_string(&v1),
                json_string(api_key),
                json_string(model_id),
                json_string(model_id),
            );
            envs.push(("OPENCODE_CONFIG_CONTENT".to_owned(), cfg));
        }
    }

    args.extend_from_slice(user_args);
    LaunchSpec { envs, args }
}

fn cmd_launch(raw_args: &[String]) -> std::result::Result<i32, String> {
    let opts = parse_launch_args(raw_args)?;
    let connect_host = resolve_connect_host(&opts.host).to_owned();
    let base_url = format!("http://{connect_host}:{}", opts.port);

    if opts.print_env {
        let model_id = opts
            .model
            .clone()
            .or_else(|| {
                resolve_launch_model_path(None)
                    .ok()
                    .flatten()
                    .and_then(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
            })
            .unwrap_or_else(|| "cipanion".to_owned());
        let spec = build_launch_spec(
            opts.agent,
            &base_url,
            &opts.api_key,
            &model_id,
            &opts.agent_args,
        );
        for (k, v) in &spec.envs {
            println!("{k}={v}");
        }
        println!(
            "COMMAND={} {}",
            opts.agent.bin_name(),
            spec.args.join(" ")
        );
        return Ok(0);
    }

    let Some(agent_exe) = find_executable_in_path(opts.agent.bin_name()) else {
        return Err(format!(
            "{} (`{}`) was not found in PATH.\nInstall it first: {}\nOr inspect the gateway env with: cipanion launch {} --print-env",
            opts.agent.display_name(),
            opts.agent.bin_name(),
            opts.agent.install_hint(),
            opts.agent.bin_name()
        ));
    };

    let already_running = is_tcp_listening(&connect_host, opts.port);
    let model_id = if already_running {
        println!(
            "Cipanion gateway already active at {base_url}; connecting {}...",
            opts.agent.display_name()
        );
        opts.model
            .clone()
            .or_else(|| query_loaded_model_id(&connect_host, opts.port))
            .unwrap_or_else(|| "cipanion".to_owned())
    } else {
        let model_path = resolve_launch_model_path(opts.model.as_deref())?;
        let derived_id = model_path
            .as_ref()
            .and_then(|p| p.file_stem().and_then(|s| s.to_str()))
            .map(str::to_owned)
            .unwrap_or_else(|| "cipanion".to_owned());

        let path_str = model_path.map(|p| p.to_string_lossy().into_owned());
        let flags = opts.server_flags.clone();
        thread::spawn(move || {
            let _ = cmd_serve(path_str.as_deref(), &flags, false);
        });

        let deadline = Instant::now() + Duration::from_secs(30);
        while !is_tcp_listening(&connect_host, opts.port) {
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out waiting for Cipanion gateway on {base_url}"
                ));
            }
            thread::sleep(Duration::from_millis(120));
        }
        println!(
            "Launching {} connected to Cipanion ({base_url}, model `{derived_id}`)...",
            opts.agent.display_name()
        );
        derived_id
    };

    let spec = build_launch_spec(
        opts.agent,
        &base_url,
        &opts.api_key,
        &model_id,
        &opts.agent_args,
    );
    let mut cmd = process::Command::new(&agent_exe);
    cmd.args(&spec.args);
    for (k, v) in &spec.envs {
        cmd.env(k, v);
    }

    let status = cmd
        .status()
        .map_err(|e| format!("failed to launch `{}`: {e}", agent_exe.display()))?;
    Ok(status.code().unwrap_or(1))
}

fn cmd_pull(target: &str) -> std::result::Result<(), String> {
    let clean = target.trim().strip_suffix(":latest").unwrap_or(target.trim());
    let (model_id, filename, url, size_bytes, companion) = if let Some(cat) = CURATED_MODELS
        .iter()
        .find(|c| {
            c.id.eq_ignore_ascii_case(clean)
                || c.name.eq_ignore_ascii_case(clean)
                || c.filename.eq_ignore_ascii_case(clean)
        }) {
        let comp = match (cat.mmproj_filename, cat.mmproj_url) {
            (Some(mf), Some(mu)) => Some((mf, mu, cat.mmproj_size_bytes)),
            _ => None,
        };
        (
            cat.id.to_owned(),
            cat.filename.to_owned(),
            cat.url.to_owned(),
            cat.size_bytes,
            comp,
        )
    } else if let Some(hf_rest) = clean
        .strip_prefix("hf://")
        .or_else(|| clean.strip_prefix("hf.co/"))
    {
        let parts: Vec<&str> = hf_rest.split('/').collect();
        if parts.len() < 3 || !parts.last().is_some_and(|f| f.ends_with(".gguf")) {
            return Err("hf:// spec must be hf://<owner>/<repo>/<file.gguf>".to_owned());
        }
        let repo = format!("{}/{}", parts[0], parts[1]);
        let file = parts[2..].join("/");
        let fname = parts.last().unwrap().to_string();
        let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
        (clean.to_owned(), fname, url, 0, None)
    } else {
        let ids: Vec<&str> = CURATED_MODELS.iter().map(|c| c.id).collect();
        return Err(format!(
            "unknown model `{clean}`. Available catalog IDs: {} — or pass hf://<owner>/<repo>/<file.gguf>",
            ids.join(", ")
        ));
    };

    println!("Pulling {model_id} -> {}/{}", models_dir().display(), filename);
    let mgr = DownloadManager::new();
    let dest = mgr.start_download_pair(&model_id, &filename, &url, size_bytes, companion)?;
    loop {
        thread::sleep(Duration::from_millis(250));
        let snap = mgr.snapshot_json();
        if snap.contains("\"active\":false") {
            if snap.contains("\"error\":null") {
                println!("Pulled successfully: {}", dest.display());
                return Ok(());
            }
            return Err(format!("download failed: {snap}"));
        }
        print!(".");
        let _ = io::stdout().flush();
    }
}

fn cmd_list() {
    let hw = HardwareProfile::detect();
    let locals = scan_local_models(&hw);
    let aliases = list_model_aliases();

    println!("{:<42} {:<12} {:<10} STATUS", "NAME", "ARCH", "SIZE");
    for m in &locals {
        let stem = Path::new(&m.filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&m.filename);
        println!(
            "{:<42} {:<12} {:>7.2} GB  {} ({})",
            stem,
            m.architecture,
            m.size_bytes as f64 / GIB,
            m.strategy,
            m.recommended_profile
        );
    }
    for a in &aliases {
        println!(
            "{:<42} {:<12} {:>10}  Modelfile (FROM {})",
            a.name, "alias", "-", a.modelfile.from
        );
    }
    if locals.is_empty() && aliases.is_empty() {
        println!("(no local models in {}; run `cipanion pull <id>` or `cipanion ui`)", models_dir().display());
    }
}

fn cmd_ps(flags: &[String]) -> std::result::Result<(), String> {
    let mut port = 11434u16;
    for w in flags.windows(2) {
        if w[0] == "--port"
            && let Ok(p) = w[1].parse::<u16>()
        {
            port = p;
        }
    }
    let addr = format!("127.0.0.1:{port}");
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("cannot connect to Cipanion server at http://{addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let req = format!("GET /api/ps HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write error: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read error: {e}"))?;
    let body = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(&resp);
    println!("{body}");
    Ok(())
}

fn cmd_rm(target: &str) -> std::result::Result<(), String> {
    if delete_model_alias(target) {
        println!("Removed model alias `{target}`.");
        return Ok(());
    }
    let report = offload_local_model(target)?;
    println!(
        "Removed {} file(s), freed {:.2} MiB.",
        report.removed_files.len(),
        report.freed_bytes as f64 / MIB
    );
    Ok(())
}

fn cmd_create(name: &str, flags: &[String]) -> std::result::Result<(), String> {
    let mut file_path: Option<&str> = None;
    let mut i = 0;
    while i < flags.len() {
        if (flags[i] == "-f" || flags[i] == "--file")
            && let Some(p) = flags.get(i + 1)
        {
            file_path = Some(p.as_str());
            i += 2;
            continue;
        }
        i += 1;
    }
    let mf_path = file_path.unwrap_or("Modelfile");
    let raw = std::fs::read_to_string(mf_path)
        .map_err(|e| format!("failed to read `{mf_path}`: {e}"))?;
    let mf = Modelfile::parse(&raw).map_err(|e| e.to_string())?;
    let saved = save_model_alias(name, &mf).map_err(|e| e.to_string())?;
    println!("Created model `{name}` (FROM {}) -> {}", mf.from, saved.display());
    Ok(())
}

fn cmd_systemone(flags: &[String]) -> std::result::Result<(), String> {
    let mut state_arg: Option<String> = None;
    let mut questions_arg: Option<String> = None;
    let mut file_arg: Option<String> = None;
    let mut route_arg: Option<String> = None;
    let mut adapter_arg: Option<String> = None;
    let mut bench_iters: Option<usize> = None;
    let mut ground = false;

    let mut i = 0;
    while i < flags.len() {
        match flags[i].as_str() {
            "--state" | "-s" => {
                if let Some(v) = flags.get(i + 1) {
                    state_arg = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--questions" | "-q" => {
                if let Some(v) = flags.get(i + 1) {
                    questions_arg = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--file" | "-f" => {
                if let Some(v) = flags.get(i + 1) {
                    file_arg = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--route" => {
                if let Some(v) = flags.get(i + 1) {
                    route_arg = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--adapter" => {
                if let Some(v) = flags.get(i + 1) {
                    adapter_arg = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--bench" => {
                let n = flags
                    .get(i + 1)
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1000);
                bench_iters = Some(n.max(1));
                i += if flags.get(i + 1).and_then(|v| v.parse::<usize>().ok()).is_some() {
                    2
                } else {
                    1
                };
                continue;
            }
            "--ground" => {
                ground = true;
            }
            _ => {}
        }
        i += 1;
    }

    let engine = TapSystemOneEngine::default();
    if let Some(ref p) = adapter_arg {
        engine.load_tapmodel(p).map_err(|e| e.to_string())?;
    }

    if let Some(iters) = bench_iters {
        let sample = r#"{
            "model": "tap-system1-v1",
            "state": "My server database crashed during backup at 3am, need urgent support!",
            "questions": {
                "is_urgent": {"type": "noul", "instructions": "Does this require urgent escalation?"},
                "team": {"type": "choice", "instructions": "Assign team", "criteria": {"infra": "server and database", "billing": "invoice and payment", "sales": "pricing and quotes"}},
                "severity": {"type": "score", "instructions": "Rate severity", "criteria": ["Low", "Medium", "Critical"]}
            }
        }"#;
        let req = engine.parse_request_json(sample).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = engine.evaluate(&req, None).map_err(|e| e.to_string())?;
        }
        let elapsed = t0.elapsed();
        let total_ms = elapsed.as_secs_f64() * 1000.0;
        let avg_us = (elapsed.as_secs_f64() * 1_000_000.0) / iters as f64;
        let dec_per_sec = (iters as f64 * 3.0) / elapsed.as_secs_f64().max(1e-9);
        println!("TAP System-1 Benchmark (BitNet 1.58-bit Ternary + JEV/Laya Wire)");
        println!("  Batches run       : {iters} ({} total decisions)", iters * 3);
        println!("  Total wall time   : {total_ms:.2} ms");
        println!("  Avg batch latency : {avg_us:.1} us ({:.3} ms)", avg_us / 1000.0);
        println!("  Throughput        : {dec_per_sec:.0} decisions/sec");
        return Ok(());
    }

    if let Some(prompt) = route_arg {
        let resp = engine
            .decide_dual_system_path(&prompt)
            .map_err(|e| e.to_string())?;
        println!("{}", resp.to_json_string());
        return Ok(());
    }

    let raw_payload = if let Some(path) = file_arg {
        std::fs::read_to_string(&path).map_err(|e| format!("failed to read `{path}`: {e}"))?
    } else if let (Some(state), Some(questions)) = (state_arg, questions_arg) {
        format!(
            r#"{{"state":{},"questions":{questions},"ground":{ground}}}"#,
            json_string(&state)
        )
    } else {
        return Err(
            "Usage: cipanion systemone --state \"...\" --questions '{\"q\":{\"type\":\"noul\",\"instructions\":\"...\"}}' | --file payload.json | --route \"prompt\" | --bench [N]"
                .to_owned(),
        );
    };

    let req = engine
        .parse_request_json(&raw_payload)
        .map_err(|e| e.to_string())?;
    let mem = if req.ground {
        LocalJsonMemoryBank::open_default()
            .ok()
            .map(|b| std::sync::Arc::new(b) as std::sync::Arc<dyn StudioMemoryBackend>)
    } else {
        None
    };
    let resp = engine
        .evaluate(&req, mem.as_ref())
        .map_err(|e| e.to_string())?;
    println!("{}", resp.to_json_string());
    Ok(())
}

struct CliMcpBridge {
    hw: HardwareProfile,
    profile: RuntimeProfile,
    runtime: std::sync::Mutex<Option<CipanionRuntime>>,
    memory: Option<std::sync::Arc<dyn StudioMemoryBackend>>,
    tap: TapSystemOneEngine,
}

impl McpHostBridge for CliMcpBridge {
    fn tool_list_models(&self) -> std::result::Result<String, String> {
        let local = scan_local_models(&self.hw);
        let items = local
            .iter()
            .map(|m| {
                format!(
                    r#"{{"name":{},"source":{},"architecture":{},"size_bytes":{},"path":{}}}"#,
                    json_string(&m.name),
                    json_string(m.source),
                    json_string(&m.architecture),
                    m.size_bytes,
                    json_string(&m.path),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!(r#"{{"models":[{items}]}}"#))
    }

    fn tool_generate(
        &self,
        prompt: &str,
        model: Option<&str>,
        max_tokens: usize,
        temperature: f32,
    ) -> std::result::Result<String, String> {
        let mut guard = self.runtime.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none()
            && let Some(req) = model
            && let Some((path, _)) = resolve_local_model_spec(req)
        {
            let rt = CipanionRuntime::open(&path, RuntimeConfig::for_profile(self.profile))
                .map_err(|e| e.to_string())?;
            *guard = Some(rt);
        }
        let Some(rt) = guard.as_mut() else {
            return Err("no model loaded; pass `cipanion mcp <model.gguf>` or specify `model`".to_owned());
        };
        let params = GenerationParams {
            max_tokens,
            sampling: SamplingParams {
                temperature,
                ..SamplingParams::default()
            },
            ..GenerationParams::default()
        };
        let stats = rt
            .generate(prompt, &params, |_| true)
            .map_err(|e| e.to_string())?;
        Ok(stats.text)
    }

    fn tool_memory_recall(
        &self,
        query: &str,
        scope: Option<&str>,
        top_k: usize,
    ) -> std::result::Result<String, String> {
        let Some(ref mem) = self.memory else {
            return Err("Memory Bank unavailable".to_owned());
        };
        let items = mem
            .recall_scoped(query, scope, true, top_k)
            .map_err(|e| e.to_string())?;
        let rows = items
            .iter()
            .map(|m| {
                format!(
                    r#"{{"id":{},"topic":{},"scope":{},"content":{}}}"#,
                    m.id,
                    json_string(&m.topic),
                    json_string(&m.scope),
                    json_string(&m.content),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!(r#"{{"memories":[{rows}]}}"#))
    }

    fn tool_memory_store(
        &self,
        fact: &str,
        category: &str,
        scope: Option<&str>,
    ) -> std::result::Result<String, String> {
        let Some(ref mem) = self.memory else {
            return Err("Memory Bank unavailable".to_owned());
        };
        let sc = scope.unwrap_or("global");
        let tags = vec![
            format!("scope:{sc}"),
            format!("topic:{category}"),
            "source:mcp".to_owned(),
        ];
        let id = mem.remember(fact, 0.8, &tags).map_err(|e| e.to_string())?;
        Ok(format!(
            r#"{{"stored":true,"id":{id},"content":{}}}"#,
            json_string(fact),
        ))
    }

    fn tool_rag_query(
        &self,
        _project_id: &str,
        _query: &str,
        _top_k: usize,
    ) -> std::result::Result<String, String> {
        Err("Project RAG queries via MCP require the HTTP Studio server (`POST /mcp` on port 11434)".to_owned())
    }

    fn tool_systemone_decide(
        &self,
        raw_args: &cipanion_runtime::JsonValue,
    ) -> std::result::Result<String, String> {
        let req = self
            .tap
            .parse_request_json(&raw_args.to_json_string())
            .map_err(|e| e.to_string())?;
        let resp = self
            .tap
            .evaluate(&req, self.memory.as_ref())
            .map_err(|e| e.to_string())?;
        Ok(resp.to_json_string())
    }
}

fn cmd_mcp(args: &[String]) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut profile = RuntimeProfile::recommended_for_current_hardware();
    let mut model_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--profile" && i + 1 < args.len() {
            if let Some(p) = RuntimeProfile::parse(&args[i + 1]) {
                profile = p;
            }
            i += 2;
        } else if !args[i].starts_with("--") && model_arg.is_none() {
            model_arg = Some(args[i].clone());
            i += 1;
        } else {
            i += 1;
        }
    }

    let initial_rt = if let Some(spec) = model_arg {
        let resolved = resolve_local_model_spec(&spec)
            .map(|(p, _)| p)
            .unwrap_or_else(|| PathBuf::from(&spec));
        Some(CipanionRuntime::open(
            &resolved,
            RuntimeConfig::for_profile(profile),
        )?)
    } else {
        None
    };

    let bridge = CliMcpBridge {
        hw: HardwareProfile::detect(),
        profile,
        runtime: std::sync::Mutex::new(initial_rt),
        memory: LocalJsonMemoryBank::open_default()
            .ok()
            .map(|b| std::sync::Arc::new(b) as std::sync::Arc<dyn StudioMemoryBackend>),
        tap: TapSystemOneEngine::default(),
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    run_mcp_stdio_loop(&bridge, stdin.lock(), stdout.lock())?;
    Ok(())
}

fn cmd_connect(args: &[String]) -> std::result::Result<(), String> {
    let mut target: Option<String> = None;
    let mut list_only = false;
    let mut dry_run = false;
    let mut disconnect = false;
    let mut model: Option<String> = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 11434;
    let mut api_key = "cipanion".to_owned();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--list" | "-l" => list_only = true,
            "--dry-run" => dry_run = true,
            "--disconnect" => disconnect = true,
            "--model" | "-m" => {
                i += 1;
                model = Some(
                    args.get(i)
                        .ok_or_else(|| "missing value for --model".to_owned())?
                        .clone(),
                );
            }
            "--host" => {
                i += 1;
                host = args
                    .get(i)
                    .ok_or_else(|| "missing value for --host".to_owned())?
                    .clone();
            }
            "--port" | "-p" => {
                i += 1;
                let p = args
                    .get(i)
                    .ok_or_else(|| "missing value for --port".to_owned())?;
                port = p.parse::<u16>().map_err(|_| format!("invalid port `{p}`"))?;
            }
            "--api-key" => {
                i += 1;
                api_key = args
                    .get(i)
                    .ok_or_else(|| "missing value for --api-key".to_owned())?
                    .clone();
            }
            "--help" | "-h" => {
                println!(
                    "Usage: cipanion connect [claude|codex|cline|cursor|opencode|all|--list] [--model M] [--host H] [--port P] [--api-key K] [--dry-run] [--disconnect]"
                );
                return Ok(());
            }
            arg if !arg.starts_with('-') && target.is_none() => {
                target = Some(arg.to_owned());
            }
            other => {
                return Err(format!("unknown flag or extra argument `{other}`"));
            }
        }
        i += 1;
    }

    let connect_host = resolve_connect_host(&host);
    let base_url = format!("http://{connect_host}:{port}");

    if list_only || target.is_none() {
        let statuses = detect_installed_agents(&base_url);
        println!("Cipanion Coding Agent Connector ({base_url}):");
        println!(
            "  {:<10} {:<16} {:<24} {:<11} {:<11} CONFIG PATH",
            "ID", "AGENT", "PROTOCOL", "DETECTED", "CONFIGURED"
        );
        for a in statuses {
            println!(
                "  {:<10} {:<16} {:<24} {:<11} {:<11} {}",
                a.id,
                a.name,
                a.protocol,
                if a.installed { "yes" } else { "no" },
                if a.configured { "yes" } else { "no" },
                a.config_path
            );
        }
        println!("\nTip: Run `cipanion connect claude` or `cipanion connect all` for 1-click setup.");
        return Ok(());
    }

    let target_str = target.unwrap_or_default();
    let agents: Vec<CodingAgentKind> = if target_str.eq_ignore_ascii_case("all") {
        CodingAgentKind::ALL.to_vec()
    } else if let Some(kind) = CodingAgentKind::parse(&target_str) {
        vec![kind]
    } else {
        return Err(format!(
            "unknown agent `{target_str}` (supported: claude, codex, cline, cursor, opencode, all)"
        ));
    };

    let model_id = model
        .or_else(|| query_loaded_model_id(connect_host, port))
        .or_else(|| {
            resolve_launch_model_path(None)
                .ok()
                .flatten()
                .and_then(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
        })
        .unwrap_or_else(|| "cipanion".to_owned());

    for agent in agents {
        let res = if disconnect {
            disconnect_agent(agent, dry_run)?
        } else {
            connect_agent(agent, &base_url, &api_key, &model_id, dry_run)?
        };
        println!("{}", res.message);
        if let Some(bak) = res.backup_path {
            println!("  Backup saved: {bak}");
        }
        if dry_run && !res.preview.is_empty() {
            println!("--- {} preview ---\n{}", res.config_path, res.preview);
        }
    }
    Ok(())
}

fn cmd_autotune(args: &[String]) -> std::result::Result<(), String> {
    let mut force = false;
    for arg in args {
        match arg.as_str() {
            "--force" | "-f" => force = true,
            "--help" | "-h" => {
                println!("Usage: cipanion autotune [--force]");
                return Ok(());
            }
            other => return Err(format!("unknown flag `{other}`")),
        }
    }

    let engine = ComputeEngine::new(ComputeConfig::default());
    let profile = load_or_run_autotune(&engine, force);
    println!("Cipanion Kernel Auto-Tuner:");
    println!("  Backend            : {}", profile.backend);
    println!("  Fingerprint        : {}", profile.hardware_fingerprint);
    println!("  Winning CPU Decode : {} threads (chunk_rows={})", profile.cpu_decode_threads, if profile.cpu_rows_per_chunk == 0 { "balanced".to_owned() } else { profile.cpu_rows_per_chunk.to_string() });
    if profile.cuda_measured_gbps > 0.0 {
        println!(
            "  Winning CUDA PTX   : {} warps/CTA ({}x{} threads) | dp4a={} | tc_min_batch={} | tc_strip={} MiB | {:.2} GB/s",
            profile.cuda_warps_per_cta,
            profile.cuda_warps_per_cta,
            32,
            profile.cuda_prefer_dp4a,
            profile.cuda_tc_min_batch,
            profile.cuda_tc_strip_mib,
            profile.cuda_measured_gbps
        );
    }
    if engine.metal_accelerator().is_some() {
        println!("  Metal Threadgroup  : {} threads (SIMD-group)", profile.metal_threads_per_tg);
    }
    println!("  Measured Bandwidth : {:.2} GB/s ({} ms)", profile.measured_gbps, profile.tuned_in_ms);
    if !profile.candidates.is_empty() {
        println!("  Candidates:");
        for c in &profile.candidates {
            println!("    - {:<18} {:>7.2} GB/s ({:.2} ms)", c.label, c.gbps, c.elapsed_ms);
        }
    }
    println!("  Saved profile      : {}", default_autotune_path().display());
    Ok(())
}

fn cmd_advise(args: &[String]) -> std::result::Result<(), String> {
    let as_json = args.iter().any(|a| a == "--json");
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: cipanion advise [--json]");
        return Ok(());
    }
    let hw = HardwareProfile::detect();
    let rep = cipanion_runtime::build_hardware_advice(&hw);
    if as_json {
        println!("{}", cipanion_runtime::format_hardware_advice_json(&rep));
        return Ok(());
    }
    println!("Cipanion Smart Hardware Advisor:");
    println!("  Tier               : {}", rep.tier.display_label());
    println!("  GPU                : {} ({}x, {:.2} GiB VRAM)", rep.gpu_name, rep.gpu_count, rep.vram_total_bytes as f64 / GIB);
    println!("  System RAM         : {:.2} GiB total ({:.2} GiB free)", rep.ram_total_bytes as f64 / GIB, rep.ram_available_bytes as f64 / GIB);
    let devs = cipanion_compute::CudaAccelerator::enumerate_devices();
    if !devs.is_empty() {
        let cluster_vram: u64 = devs.iter().map(|d| d.total_vram_bytes).sum();
        let has_nccl = cipanion_compute::NcclProbe::probe().is_some();
        let has_cublaslt = cipanion_compute::CublasLtProbe::probe().is_some();
        println!(
            "  CUDA Cluster       : {} device(s) ({:.2} GiB VRAM total) | NCCL={} | cuBLASLt={}",
            devs.len(),
            cluster_vram as f64 / GIB,
            has_nccl,
            has_cublaslt
        );
    }
    println!(
        "  Recommended KV     : {} | Prefix Disk Swap={} | Default Ctx={} | Coding Agent Max Ctx={}",
        rep.default_kv_precision,
        rep.prefix_disk_swap_recommended,
        rep.recommended_context_len,
        rep.coding_agent_max_context
    );
    println!("  Top Picks:");
    for (i, pick) in rep.recommendations.iter().enumerate() {
        println!(
            "    {}. {} [{} · {} · profile={} · kv={} · ctx={}..{}]",
            i + 1,
            pick.name,
            pick.source,
            pick.fit_label,
            pick.recommended_profile,
            pick.recommended_kv_precision,
            pick.recommended_context_len,
            pick.coding_agent_max_context
        );
        println!("       {}", pick.reason);
        if let Some(p) = &pick.path {
            println!(
                "       Run: cipanion serve \"{}\" --profile {} --kv-prec {} --ctx {}",
                p, pick.recommended_profile, pick.recommended_kv_precision, pick.recommended_context_len
            );
        } else if let Some(cid) = pick.catalog_id {
            println!("       Pull: cipanion pull {cid}");
        }
    }
    if !rep.auxiliary_drafts.is_empty() {
        println!("  Auxiliary Draft Heads Detected (attach via --draft-model, not standalone):");
        for d in &rep.auxiliary_drafts {
            println!("    - {} ({})", d.name, d.path);
        }
    }
    Ok(())
}

fn cmd_cluster(args: &[String]) -> cipanion_runtime::Result<()> {
    let mut model_spec: Option<String> = None;
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 11434;
    let mut backends_arg: Vec<String> = Vec::new();
    let mut gpus_arg: Option<Vec<i32>> = None;
    let mut replicas_opt: Option<usize> = None;
    let mut tp_size: usize = 1;
    let mut num_parallel: usize = 64;
    let mut max_workers: usize = 256;
    let mut max_pending: usize = 2048;
    let mut profile = "hpc".to_owned();
    let mut api_key: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                if let Ok(p) = args[i + 1].parse::<u16>() {
                    port = p;
                }
                i += 2;
            }
            "--backends" if i + 1 < args.len() => {
                for item in args[i + 1].split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        backends_arg.push(t.to_owned());
                    }
                }
                i += 2;
            }
            "--gpus" if i + 1 < args.len() => {
                let raw = args[i + 1].trim();
                if !raw.eq_ignore_ascii_case("auto") {
                    let parsed: Vec<i32> = raw
                        .split(',')
                        .filter_map(|s| s.trim().parse::<i32>().ok())
                        .collect();
                    if !parsed.is_empty() {
                        gpus_arg = Some(parsed);
                    }
                }
                i += 2;
            }
            "--replicas" if i + 1 < args.len() => {
                if let Ok(r) = args[i + 1].parse::<usize>() {
                    replicas_opt = Some(r.max(1));
                }
                i += 2;
            }
            "--tp-size" if i + 1 < args.len() => {
                if let Ok(t) = args[i + 1].parse::<usize>() {
                    tp_size = t.max(1);
                }
                i += 2;
            }
            "--parallel" if i + 1 < args.len() => {
                if let Ok(n) = args[i + 1].parse::<usize>() {
                    num_parallel = n.clamp(1, 512);
                }
                i += 2;
            }
            "--max-workers" if i + 1 < args.len() => {
                if let Ok(w) = args[i + 1].parse::<usize>() {
                    max_workers = w.clamp(8, 1024);
                }
                i += 2;
            }
            "--max-pending-conns" if i + 1 < args.len() => {
                if let Ok(m) = args[i + 1].parse::<usize>() {
                    max_pending = m.clamp(16, 8192);
                }
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = args[i + 1].clone();
                i += 2;
            }
            "--api-key" if i + 1 < args.len() => {
                api_key = Some(args[i + 1].clone());
                i += 2;
            }
            other if !other.starts_with('-') && model_spec.is_none() => {
                model_spec = Some(other.to_owned());
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let _supervisor = if backends_arg.is_empty() {
        let gpu_ordinals = gpus_arg.unwrap_or_else(|| {
            let devs = CudaAccelerator::enumerate_devices();
            if devs.is_empty() {
                Vec::new()
            } else {
                (0..devs.len() as i32).collect()
            }
        });
        let replica_count = replicas_opt.unwrap_or_else(|| {
            if gpu_ordinals.is_empty() {
                2
            } else {
                (gpu_ordinals.len() / tp_size.max(1)).max(1)
            }
        });
        let exe = env::current_exe().map_err(cipanion_runtime::RuntimeError::Io)?;
        let first_backend_port = port.saturating_add(100);
        println!(
            "Spawning {replica_count} GPU-pinned Cipanion replica(s) (TP={tp_size}, GPUs={gpu_ordinals:?}, parallel={num_parallel}/replica)..."
        );
        let sup = ClusterSupervisor::spawn_replicas(
            &exe,
            model_spec.as_deref(),
            &gpu_ordinals,
            tp_size,
            replica_count,
            first_backend_port,
            num_parallel,
            max_workers,
            &profile,
            api_key.as_deref(),
        )?;
        backends_arg = sup.backends.clone();
        Some(sup)
    } else {
        None
    };

    let bind_addr = format!("{host}:{port}");
    let listener = std::net::TcpListener::bind(&bind_addr)?;
    println!("Cipanion Multi-GPU Cluster Router listening on http://{bind_addr}");
    println!("  Backends: {}", backends_arg.join(", "));
    println!("  Cluster Status: http://{bind_addr}/v1/cluster/status");
    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    serve_cluster_on_listener(
        listener,
        ClusterRouterConfig {
            host,
            port,
            backends: backends_arg,
            max_http_workers: max_workers,
            max_pending_connections: max_pending,
            ..ClusterRouterConfig::default()
        },
        shutdown,
    )
}

fn cmd_stress(args: &[String]) -> cipanion_runtime::Result<()> {
    let mut cfg = StressConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--url" if i + 1 < args.len() => {
                cfg.base_url = args[i + 1].clone();
                i += 2;
            }
            "--concurrency" | "-c" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.concurrency = v.max(1);
                }
                i += 2;
            }
            "--requests" | "-n" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.total_requests = v.max(1);
                }
                i += 2;
            }
            "--endpoint" if i + 1 < args.len() => {
                cfg.endpoint = args[i + 1].clone();
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                cfg.prompt = args[i + 1].clone();
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.max_tokens = v.max(1);
                }
                i += 2;
            }
            "--timeout-ms" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<u64>() {
                    cfg.timeout_ms = v.max(1000);
                }
                i += 2;
            }
            "--api-key" if i + 1 < args.len() => {
                cfg.api_key = Some(args[i + 1].clone());
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!(
        "Running synchronized Cipanion stress test: {} total requests @ {} concurrent connections -> {}{}",
        cfg.total_requests, cfg.concurrency, cfg.base_url, cfg.endpoint
    );
    let rep = run_http_stress_test(&cfg)?;
    println!("Cipanion Stress Benchmark Results:");
    println!(
        "  Status Counts : 200 OK = {}, 503 Backpressure = {}, Other = {}, Transport Errors = {}",
        rep.ok_200, rep.rejected_503, rep.other_http, rep.transport_errors
    );
    println!(
        "  Latency (ms)  : p50 = {:.2} ms | p95 = {:.2} ms | p99 = {:.2} ms | max = {:.2} ms",
        rep.p50_ms, rep.p95_ms, rep.p99_ms, rep.max_ms
    );
    println!(
        "  Throughput    : {:.1} req/s | {:.1} agg tok/s ({} completion tokens in {:.1} ms)",
        rep.req_per_sec,
        rep.aggregate_tok_per_sec,
        rep.total_completion_tokens,
        rep.total_duration_ms
    );
    Ok(())
}

fn cmd_transcribe(args: &[String]) -> std::result::Result<(), String> {
    let mut audio_path: Option<String> = None;
    let mut model_arg: Option<String> = None;
    let mut lang_arg: Option<String> = None;
    let mut json_mode = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                if i < args.len() {
                    model_arg = Some(args[i].clone());
                }
            }
            "--lang" | "-l" => {
                i += 1;
                if i < args.len() {
                    lang_arg = Some(args[i].clone());
                }
            }
            "--json" => json_mode = true,
            flag if !flag.starts_with('-') && audio_path.is_none() => {
                audio_path = Some(flag.to_owned());
            }
            other => {
                return Err(format!("unknown or unexpected argument `{other}`"));
            }
        }
        i += 1;
    }

    let wav_file = audio_path
        .ok_or_else(|| "usage: cipanion transcribe <audio.wav> [--model <path|alias>] [--lang auto|ms|en] [--json]".to_owned())?;
    let wav_bytes = std::fs::read(&wav_file)
        .map_err(|e| format!("failed to read `{wav_file}`: {e}"))?;
    let pcm16k = cipanion_runtime::decode_wav_to_16k_mono(&wav_bytes)
        .map_err(|e| format!("WAV decode failed: {e}"))?;

    let local = cipanion_runtime::discover_local_whisper_models(&cipanion_runtime::models_dir());
    let (model_path, audio_mmproj) = if let Some(ref req) = model_arg {
        let p = std::path::Path::new(req);
        if p.is_file() {
            let mm = if cipanion_runtime::is_qwen3_asr_filename(req) {
                cipanion_runtime::model_hub::find_companion_audio_mmproj(p)
            } else {
                None
            };
            (p.to_path_buf(), mm)
        } else {
            let low = req.to_ascii_lowercase();
            local
                .iter()
                .find(|m| {
                    m.id.eq_ignore_ascii_case(&low)
                        || m.filename.eq_ignore_ascii_case(&low)
                        || m.variant.eq_ignore_ascii_case(&low)
                        || m.filename.to_ascii_lowercase().contains(&low)
                })
                .map(|m| (PathBuf::from(&m.path), m.mmproj_path.as_ref().map(PathBuf::from)))
                .ok_or_else(|| {
                    format!(
                        "Voice STT model `{req}` not found. Download one first: `cipanion pull qwen3-asr-0.6b` or `cipanion pull whisper-small`"
                    )
                })?
        }
    } else {
        local
            .iter()
            .find(|m| m.id == "qwen3-asr-1.7b")
            .or_else(|| local.iter().find(|m| m.id == "qwen3-asr-0.6b"))
            .or_else(|| local.iter().find(|m| m.id == "whisper-large-v3-turbo"))
            .or_else(|| local.iter().find(|m| m.id == "whisper-small"))
            .or_else(|| local.last())
            .map(|m| (PathBuf::from(&m.path), m.mmproj_path.as_ref().map(PathBuf::from)))
            .ok_or_else(|| {
                "No offline Voice STT model found in ~/.cipanion/models. Install one with: `cipanion pull qwen3-asr-0.6b`"
                    .to_owned()
            })?
    };

    let res = if let Some(mm_path) = audio_mmproj.as_ref() {
        let mut model = cipanion_runtime::Qwen3AsrModel::from_files(&model_path, mm_path)
            .map_err(|e| format!("failed to load Qwen3-ASR model `{}`: {e}", model_path.display()))?;
        model
            .transcribe_pcm16k(&pcm16k, lang_arg.as_deref())
            .map_err(|e| format!("transcription error: {e}"))?
    } else {
        let model = cipanion_runtime::WhisperModel::from_file(&model_path)
            .map_err(|e| format!("failed to load Whisper model `{}`: {e}", model_path.display()))?;
        model
            .transcribe_pcm16k(&pcm16k, lang_arg.as_deref(), None)
            .map_err(|e| format!("transcription error: {e}"))?
    };

    if json_mode {
        println!(
            r#"{{"text":{},"language":{},"duration":{:.2},"transcribe_ms":{},"rtf":{:.3},"model":{}}}"#,
            cipanion_runtime::json_string(&res.text),
            cipanion_runtime::json_string(&res.language),
            res.duration_secs,
            res.transcribe_ms,
            res.rtf,
            cipanion_runtime::json_string(&res.model_name),
        );
    } else {
        println!(
            "[{}] lang={} | {:.1}s audio -> {} ms (RTF {:.2}x)",
            res.model_name, res.language, res.duration_secs, res.transcribe_ms, res.rtf
        );
        println!("{}", res.text);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantPreset {
    F16,
    Q8_0,
    Q4_0,
    Q4KM,
    Q4KS,
    Q5KM,
    Q6K,
    Iq4Xs,
}

impl QuantPreset {
    fn parse(raw: &str) -> std::result::Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" => Ok(Self::Q4_0),
            "q4_k_m" | "q4km" => Ok(Self::Q4KM),
            "q4_k_s" | "q4ks" | "q4_k" => Ok(Self::Q4KS),
            "q5_k_m" | "q5km" | "q5_k" => Ok(Self::Q5KM),
            "q6_k" | "q6k" => Ok(Self::Q6K),
            "iq4_xs" | "iq4xs" => Ok(Self::Iq4Xs),
            other => Err(format!(
                "unsupported quant preset `{other}` (expected: f16, q8_0, q4_0, q4_k_m, q4_k_s, q5_k_m, q6_k, iq4_xs)"
            )),
        }
    }

    const fn file_type_code(self) -> u32 {
        match self {
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 7,
            Self::Q4KS => 14,
            Self::Q4KM => 15,
            Self::Q5KM => 17,
            Self::Q6K => 18,
            Self::Iq4Xs => 30,
        }
    }

    fn choose_tensor_type(self, name: &str, dims: &[u64], layer_idx_hint: usize) -> GgmlType {
        let lower = name.to_ascii_lowercase();
        let n_cols = dims.first().copied().unwrap_or(0) as usize;
        if dims.len() <= 1
            || lower.contains("norm")
            || lower.ends_with(".bias")
            || lower.contains("rope_freqs")
            || lower.contains("gate_inp")
            || lower.contains("ffn_gate_inp")
        {
            return GgmlType::F32;
        }
        let base_ty = match self {
            Self::F16 => GgmlType::F16,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q4KM | Self::Q4KS => GgmlType::Q4_K,
            Self::Q5KM => GgmlType::Q5_K,
            Self::Q6K => GgmlType::Q6_K,
            Self::Iq4Xs => GgmlType::IQ4_XS,
        };
        let target = match self {
            Self::Q4KM => {
                if lower.contains("output.weight")
                    || lower.contains("lm_head")
                    || lower.contains("token_embd")
                    || lower.contains("embed_tokens")
                {
                    if n_cols % 256 == 0 {
                        GgmlType::Q6_K
                    } else {
                        GgmlType::Q8_0
                    }
                } else if (lower.contains("attn_v")
                    || lower.contains("v_proj")
                    || lower.contains("ffn_down")
                    || lower.contains("down_proj"))
                    && layer_idx_hint % 2 == 0
                {
                    GgmlType::Q6_K
                } else {
                    base_ty
                }
            }
            Self::Q5KM => {
                if (lower.contains("output.weight")
                    || lower.contains("lm_head")
                    || lower.contains("token_embd")
                    || lower.contains("attn_v")
                    || lower.contains("ffn_down"))
                    && layer_idx_hint % 2 == 0
                {
                    GgmlType::Q6_K
                } else {
                    base_ty
                }
            }
            _ => base_ty,
        };

        let bs = target.block_size() as usize;
        if bs > 0 && n_cols > 0 && n_cols % bs == 0 {
            return target;
        }
        if n_cols >= 32 && n_cols % 32 == 0 {
            return GgmlType::Q8_0;
        }
        GgmlType::F16
    }
}

fn quantize_rows_parallel(
    src_bytes: &[u8],
    src_ty: GgmlType,
    dst_ty: GgmlType,
    n_rows: usize,
    n_cols: usize,
    threads: usize,
) -> std::result::Result<Vec<u8>, String> {
    let src_stride = row_byte_size(src_ty, n_cols)
        .map_err(|e| format!("source row stride error ({src_ty:?}, cols={n_cols}): {e}"))?;
    let dst_stride = row_byte_size(dst_ty, n_cols)
        .map_err(|e| format!("target row stride error ({dst_ty:?}, cols={n_cols}): {e}"))?;
    let mut dst_bytes = vec![0u8; n_rows * dst_stride];
    if n_rows == 0 || n_cols == 0 {
        return Ok(dst_bytes);
    }

    let n_workers = threads.max(1).min(n_rows);
    if n_workers == 1 || n_rows < 64 {
        let mut f32_buf = vec![0.0f32; n_cols];
        for r in 0..n_rows {
            let s = &src_bytes[r * src_stride..(r + 1) * src_stride];
            let d = &mut dst_bytes[r * dst_stride..(r + 1) * dst_stride];
            dequantize_row(s, src_ty, &mut f32_buf)
                .map_err(|e| format!("dequantize row {r} error: {e}"))?;
            quantize_row(&f32_buf, d, dst_ty)
                .map_err(|e| format!("quantize row {r} error: {e}"))?;
        }
        return Ok(dst_bytes);
    }

    let chunk_rows = n_rows.div_ceil(n_workers);
    let err_slot = std::sync::Mutex::new(None::<String>);
    std::thread::scope(|scope| {
        for (worker_idx, dst_chunk) in dst_bytes.chunks_mut(chunk_rows * dst_stride).enumerate() {
            let start_row = worker_idx * chunk_rows;
            let count = dst_chunk.len() / dst_stride;
            let src_chunk =
                &src_bytes[start_row * src_stride..(start_row + count) * src_stride];
            let err_ref = &err_slot;
            scope.spawn(move || {
                let mut f32_buf = vec![0.0f32; n_cols];
                for local_r in 0..count {
                    let s = &src_chunk[local_r * src_stride..(local_r + 1) * src_stride];
                    let d = &mut dst_chunk[local_r * dst_stride..(local_r + 1) * dst_stride];
                    if let Err(e) = dequantize_row(s, src_ty, &mut f32_buf)
                        .and_then(|()| quantize_row(&f32_buf, d, dst_ty))
                    {
                        if let Ok(mut g) = err_ref.lock()
                            && g.is_none()
                        {
                            *g = Some(e.to_string());
                        }
                        break;
                    }
                }
            });
        }
    });
    if let Ok(g) = err_slot.lock()
        && let Some(ref msg) = *g
    {
        return Err(msg.clone());
    }
    Ok(dst_bytes)
}

fn quantize_gguf_file(
    input_path: &Path,
    output_path: &Path,
    preset: QuantPreset,
    threads: usize,
    quiet: bool,
) -> std::result::Result<(usize, u64, u64), String> {
    let idx = GgufIndex::from_file(input_path, &ParseOptions::default())
        .map_err(|e| format!("failed to parse input GGUF: {e}"))?;
    let mut specs = Vec::with_capacity(idx.tensors.len());
    let mut target_types = Vec::with_capacity(idx.tensors.len());
    for (ti, t) in idx.tensors.iter().enumerate() {
        let shape = t.shape().to_vec();
        let target_ty = preset.choose_tensor_type(&t.name, &shape, ti);
        let spec = GgufTensorSpec::new(t.name.clone(), shape, target_ty)
            .map_err(|e| format!("tensor `{}` spec error: {e}", t.name))?;
        specs.push(spec);
        target_types.push(target_ty);
    }

    let meta = GgufWriter::<std::fs::File>::clone_metadata_with_quant(
        &idx,
        preset.file_type_code(),
        GGUF_DEFAULT_ALIGNMENT,
    );
    let shard0_path = idx
        .shard_paths
        .first()
        .map(PathBuf::as_path)
        .unwrap_or(input_path);
    let mut meta_src = std::fs::File::open(shard0_path)
        .map_err(|e| format!("failed to open source GGUF `{}`: {e}", shard0_path.display()))?;
    let out_file = std::fs::File::create(output_path)
        .map_err(|e| format!("failed to create `{}`: {e}", output_path.display()))?;
    let buf_out = std::io::BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    let mut writer = GgufWriter::start_with_source(
        buf_out,
        &meta,
        specs,
        GGUF_DEFAULT_ALIGNMENT,
        Some(&mut meta_src),
    )
    .map_err(|e| format!("failed to write GGUF header: {e}"))?;

    let mut shard_files: Vec<std::fs::File> = Vec::with_capacity(idx.shard_paths.len().max(1));
    if idx.shard_paths.is_empty() {
        shard_files.push(
            std::fs::File::open(input_path)
                .map_err(|e| format!("open input shard: {e}"))?,
        );
    } else {
        for sp in &idx.shard_paths {
            shard_files.push(
                std::fs::File::open(sp)
                    .map_err(|e| format!("open shard `{}`: {e}", sp.display()))?,
            );
        }
    }

    use std::io::Seek;
    let total_src_bytes: u64 = idx.tensors.iter().map(|t| t.byte_size).sum();
    let mut total_dst_bytes = 0u64;
    let n_tensors = idx.tensors.len();
    for (ti, (t, target_ty)) in idx.tensors.iter().zip(target_types).enumerate() {
        let mut src_raw = vec![0u8; t.byte_size as usize];
        let sf = &mut shard_files[t.shard_index as usize];
        sf.seek(std::io::SeekFrom::Start(t.abs_offset))
            .map_err(|e| format!("seek tensor `{}`: {e}", t.name))?;
        sf.read_exact(&mut src_raw)
            .map_err(|e| format!("read tensor `{}`: {e}", t.name))?;

        let out_bytes = if t.dtype == target_ty {
            src_raw
        } else {
            let shape = t.shape();
            let n_cols = shape.first().copied().unwrap_or(1) as usize;
            let total_elems: usize = shape.iter().product::<u64>().max(1) as usize;
            let n_rows = (total_elems / n_cols.max(1)).max(1);
            quantize_rows_parallel(&src_raw, t.dtype, target_ty, n_rows, n_cols, threads)?
        };
        total_dst_bytes += out_bytes.len() as u64;
        writer
            .write_next_tensor(&out_bytes)
            .map_err(|e| format!("write tensor `{}`: {e}", t.name))?;
        if !quiet && ((ti + 1) % 24 == 0 || ti + 1 == n_tensors) {
            eprintln!(
                "  [{}/{}] {} ({:?} -> {:?})",
                ti + 1,
                n_tensors,
                t.name,
                t.dtype,
                target_ty
            );
        }
    }
    writer
        .finish()
        .map_err(|e| format!("finalize output GGUF: {e}"))?;
    Ok((n_tensors, total_src_bytes, total_dst_bytes))
}

fn quantize_safetensors_path(
    input_path: &Path,
    output_path: &Path,
    preset: QuantPreset,
    threads: usize,
    quiet: bool,
) -> std::result::Result<(usize, u64, u64), String> {
    let idx = SafetensorsIndex::from_path(input_path)
        .map_err(|e| format!("failed to parse SafeTensors checkpoint: {e}"))?;
    let mut meta: std::collections::BTreeMap<String, MetadataValue> =
        std::collections::BTreeMap::new();
    let arch_name = idx
        .arch
        .as_ref()
        .map(|a| a.architecture.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("llama")
        .to_owned();
    meta.insert(
        "general.architecture".to_owned(),
        MetadataValue::String(arch_name.clone()),
    );
    meta.insert(
        "general.file_type".to_owned(),
        MetadataValue::U32(preset.file_type_code()),
    );
    meta.insert(
        "general.quantization_version".to_owned(),
        MetadataValue::U32(2),
    );
    if let Some(ref a) = idx.arch {
        if let Some(bc) = a.block_count
            && bc > 0
        {
            meta.insert(
                format!("{arch_name}.block_count"),
                MetadataValue::U32(bc),
            );
        }
        if let Some(emb) = a.embedding_length
            && emb > 0
        {
            meta.insert(
                format!("{arch_name}.embedding_length"),
                MetadataValue::U32(emb),
            );
        }
        if let Some(h) = a.head_count {
            meta.insert(
                format!("{arch_name}.attention.head_count"),
                MetadataValue::U32(h),
            );
        }
        if let Some(kvh) = a.head_count_kv {
            meta.insert(
                format!("{arch_name}.attention.head_count_kv"),
                MetadataValue::U32(kvh),
            );
        }
        if let Some(ctx) = a.context_length {
            meta.insert(
                format!("{arch_name}.context_length"),
                MetadataValue::U32(ctx),
            );
        }
        if let Some(eps) = a.rms_norm_eps {
            meta.insert(
                format!("{arch_name}.attention.layer_norm_rms_epsilon"),
                MetadataValue::F32(eps),
            );
        }
        if let Some(rope) = a.rope_freq_base {
            meta.insert(
                format!("{arch_name}.rope.freq_base"),
                MetadataValue::F32(rope),
            );
        }
    }

    let mut valid_tensors = Vec::new();
    let mut specs = Vec::new();
    for (ti, t) in idx.tensors.iter().enumerate() {
        let Some(src_ty) = t.dtype.to_ggml_type() else {
            continue;
        };
        let gguf_dims: Vec<u64> = t.shape.iter().copied().rev().collect();
        if gguf_dims.is_empty() {
            continue;
        }
        let target_ty = preset.choose_tensor_type(&t.name, &gguf_dims, ti);
        let spec = GgufTensorSpec::new(t.name.clone(), gguf_dims, target_ty)
            .map_err(|e| format!("tensor `{}` spec error: {e}", t.name))?;
        valid_tensors.push((t, src_ty, target_ty));
        specs.push(spec);
    }

    let out_file = std::fs::File::create(output_path)
        .map_err(|e| format!("failed to create `{}`: {e}", output_path.display()))?;
    let buf_out = std::io::BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    let mut writer = GgufWriter::start(buf_out, &meta, specs, GGUF_DEFAULT_ALIGNMENT)
        .map_err(|e| format!("failed to write GGUF header: {e}"))?;

    let mut shard_files = Vec::with_capacity(idx.shard_paths.len());
    for sp in &idx.shard_paths {
        shard_files.push(
            std::fs::File::open(sp)
                .map_err(|e| format!("open safetensors shard `{}`: {e}", sp.display()))?,
        );
    }

    use std::io::Seek;
    let total_src_bytes = idx.total_weight_bytes;
    let mut total_dst_bytes = 0u64;
    let n_tensors = valid_tensors.len();
    for (ti, (t, src_ty, target_ty)) in valid_tensors.into_iter().enumerate() {
        let mut src_raw = vec![0u8; t.byte_size as usize];
        let sf = &mut shard_files[t.shard_index as usize];
        sf.seek(std::io::SeekFrom::Start(t.abs_offset))
            .map_err(|e| format!("seek `{}`: {e}", t.name))?;
        sf.read_exact(&mut src_raw)
            .map_err(|e| format!("read `{}`: {e}", t.name))?;

        let out_bytes = if src_ty == target_ty {
            src_raw
        } else {
            let n_cols = t.shape.last().copied().unwrap_or(1) as usize;
            let total_elems: usize = t.shape.iter().product::<u64>().max(1) as usize;
            let n_rows = (total_elems / n_cols.max(1)).max(1);
            quantize_rows_parallel(&src_raw, src_ty, target_ty, n_rows, n_cols, threads)?
        };
        total_dst_bytes += out_bytes.len() as u64;
        writer
            .write_next_tensor(&out_bytes)
            .map_err(|e| format!("write `{}`: {e}", t.name))?;
        if !quiet && ((ti + 1) % 24 == 0 || ti + 1 == n_tensors) {
            eprintln!(
                "  [{}/{}] {} ({:?} -> {:?})",
                ti + 1,
                n_tensors,
                t.name,
                src_ty,
                target_ty
            );
        }
    }
    writer
        .finish()
        .map_err(|e| format!("finalize GGUF output: {e}"))?;
    Ok((n_tensors, total_src_bytes, total_dst_bytes))
}

fn cmd_quantize(args: &[String]) -> std::result::Result<(), String> {
    let mut positional = Vec::new();
    let mut quant_str = "q4_k_m".to_owned();
    let mut threads = HardwareProfile::detect().cpu_cores.max(1);

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--type" | "-t" => {
                i += 1;
                if i < args.len() {
                    quant_str = args[i].clone();
                }
            }
            "--threads" | "-j" => {
                i += 1;
                if i < args.len()
                    && let Ok(n) = args[i].parse::<usize>()
                {
                    threads = n.max(1);
                }
            }
            flag if !flag.starts_with('-') => positional.push(flag.to_owned()),
            other => return Err(format!("unknown quantize flag `{other}`")),
        }
        i += 1;
    }

    if positional.len() < 2 {
        return Err(
            "usage: cipanion quantize <input.gguf|safetensors_dir> <output.gguf> --type <f16|q8_0|q4_0|q4_k_m|q4_k_s|q5_k_m|q6_k|iq4_xs> [--threads N]"
                .to_owned(),
        );
    }
    let input_path = Path::new(&positional[0]);
    let output_path = Path::new(&positional[1]);
    let preset = QuantPreset::parse(&quant_str)?;
    let t0 = Instant::now();

    println!(
        "Quantizing `{}` -> `{}` (preset={quant_str}, threads={threads})...",
        input_path.display(),
        output_path.display()
    );
    let is_gguf_in = input_path.is_file()
        && input_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let (n_tensors, src_b, dst_b) = if is_gguf_in {
        quantize_gguf_file(input_path, output_path, preset, threads, false)?
    } else {
        quantize_safetensors_path(input_path, output_path, preset, threads, false)?
    };
    let ratio = if dst_b > 0 {
        src_b as f64 / dst_b as f64
    } else {
        1.0
    };
    println!(
        "Done in {:.2}s: {n_tensors} tensors | {:.2} MiB -> {:.2} MiB ({ratio:.2}x compression)",
        t0.elapsed().as_secs_f64(),
        src_b as f64 / MIB,
        dst_b as f64 / MIB,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_launch_args_supports_agent_model_flags_and_passthrough() {
        let args = svec(&[
            "claude",
            "qwen3-8b.gguf",
            "--profile",
            "eco",
            "--port",
            "11435",
            "--print-env",
            "--",
            "-p",
            "Explain repo",
        ]);
        let opts = parse_launch_args(&args).expect("valid launch args");
        assert_eq!(opts.agent, LaunchAgent::Claude);
        assert_eq!(opts.model.as_deref(), Some("qwen3-8b.gguf"));
        assert_eq!(opts.port, 11435);
        assert!(opts.print_env);
        assert_eq!(opts.server_flags, svec(&["--profile", "eco", "--port", "11435"]));
        assert_eq!(opts.agent_args, svec(&["-p", "Explain repo"]));
    }

    #[test]
    fn build_launch_spec_generates_clean_env_and_args_for_all_agents() {
        let claude = build_launch_spec(
            LaunchAgent::Claude,
            "http://127.0.0.1:11434",
            "cipanion",
            "Qwen3-8B",
            &svec(&["-p", "hi"]),
        );
        assert!(claude.envs.contains(&(
            "ANTHROPIC_BASE_URL".to_owned(),
            "http://127.0.0.1:11434".to_owned()
        )));
        assert_eq!(claude.args, svec(&["--model", "Qwen3-8B", "-p", "hi"]));

        let codex = build_launch_spec(
            LaunchAgent::Codex,
            "http://127.0.0.1:11434/",
            "cipanion",
            "Qwen3-8B",
            &[],
        );
        assert!(codex.envs.contains(&(
            "OPENAI_BASE_URL".to_owned(),
            "http://127.0.0.1:11434/v1".to_owned()
        )));
        assert!(codex.args.contains(&"model_provider=\"cipanion\"".to_owned()));
        assert!(codex.args.windows(2).any(|w| w == ["-m", "Qwen3-8B"]));

        let opencode = build_launch_spec(
            LaunchAgent::OpenCode,
            "http://127.0.0.1:11434",
            "cipanion",
            "Qwen3-8B",
            &[],
        );
        let cfg = opencode
            .envs
            .iter()
            .find(|(k, _)| k == "OPENCODE_CONFIG_CONTENT")
            .map(|(_, v)| v.as_str())
            .expect("opencode config env");
        assert!(cfg.contains("\"http://127.0.0.1:11434/v1\""));
        assert!(cfg.contains("\"cipanion/Qwen3-8B\""));
    }

    #[test]
    fn quantizes_synthetic_f32_gguf_to_q4_k_q8_0_and_iq4_xs_cleanly() {
        let dir = std::env::temp_dir().join(format!("cip_q_cli_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let in_path = dir.join("model-f32.gguf");

        let mut meta = std::collections::BTreeMap::new();
        meta.insert(
            "general.architecture".to_owned(),
            MetadataValue::String("llama".to_owned()),
        );
        meta.insert("llama.block_count".to_owned(), MetadataValue::U32(1));
        meta.insert("llama.embedding_length".to_owned(), MetadataValue::U32(256));

        let rows = 8usize;
        let cols = 256usize;
        let mut weights = Vec::with_capacity(rows * cols * 4);
        for i in 0..(rows * cols) {
            let v = (((i * 29 + 7) % 200) as f32 - 100.0) * 0.01;
            weights.extend_from_slice(&v.to_le_bytes());
        }
        let mut norm = Vec::with_capacity(cols * 4);
        for _ in 0..cols {
            norm.extend_from_slice(&1.0f32.to_le_bytes());
        }

        let specs = vec![
            GgufTensorSpec::new("blk.0.attn_q.weight", vec![cols as u64, rows as u64], GgmlType::F32).unwrap(),
            GgufTensorSpec::new("blk.0.attn_norm.weight", vec![cols as u64], GgmlType::F32).unwrap(),
        ];
        let mut w = GgufWriter::start(
            std::fs::File::create(&in_path).unwrap(),
            &meta,
            specs,
            GGUF_DEFAULT_ALIGNMENT,
        )
        .unwrap();
        w.write_next_tensor(&weights).unwrap();
        w.write_next_tensor(&norm).unwrap();
        w.finish().unwrap();

        for (preset_name, expect_ty) in [
            ("q4_k_m", GgmlType::Q4_K),
            ("q8_0", GgmlType::Q8_0),
            ("iq4_xs", GgmlType::IQ4_XS),
        ] {
            let out_path = dir.join(format!("model-{preset_name}.gguf"));
            let preset = QuantPreset::parse(preset_name).unwrap();
            let (cnt, src_b, dst_b) =
                quantize_gguf_file(&in_path, &out_path, preset, 2, true).unwrap();
            assert_eq!(cnt, 2);
            assert!(dst_b < src_b);

            let reloaded = GgufIndex::from_file(&out_path, &ParseOptions::full()).unwrap();
            assert_eq!(reloaded.get_str("general.architecture"), Some("llama"));
            assert_eq!(reloaded.get_u32("llama.block_count"), Some(1));
            assert_eq!(reloaded.tensor("blk.0.attn_q.weight").unwrap().dtype, expect_ty);
            assert_eq!(reloaded.tensor("blk.0.attn_norm.weight").unwrap().dtype, GgmlType::F32);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
