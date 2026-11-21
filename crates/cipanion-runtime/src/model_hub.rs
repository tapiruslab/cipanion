//! Zero-dependency local GGUF model scanner, Smart Hardware Fit advisor, curated HuggingFace
//! Model Hub catalog, and background curl downloader for Cipanion Studio (`Phase 15`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

use cipanion_core::{GgufIndex, ModelLayout, ParseOptions, is_secondary_gguf_shard};
use cipanion_scheduler::{HardwareProfile, SchedulerConfig, plan_execution};

use crate::json::json_string;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Curated GGUF model entry in the built-in Cipanion Model Hub.
#[derive(Debug, Clone)]
pub struct CatalogModel {
    pub id: &'static str,
    pub name: &'static str,
    pub filename: &'static str,
    pub category: &'static str, // "edge" | "latest" | "embedding" | "vision" | "frontier"
    pub architecture: &'static str,
    pub params: &'static str,
    pub quant: &'static str,
    pub size_bytes: u64,
    pub url: &'static str,
    pub mmproj_filename: Option<&'static str>,
    pub mmproj_url: Option<&'static str>,
    pub mmproj_size_bytes: u64,
    pub tier_en: &'static str,
    pub tier_bm: &'static str,
}

impl CatalogModel {
    #[inline]
    pub const fn has_vision(&self) -> bool {
        self.mmproj_url.is_some()
    }

    #[inline]
    pub const fn total_download_bytes(&self) -> u64 {
        self.size_bytes + self.mmproj_size_bytes
    }
}

pub const CURATED_MODELS: &[CatalogModel] = &[
    // --- Edge & Ultra-Lite Models (2-4 GB RAM, Instant Startup) ---
    CatalogModel {
        id: "smollm2-135m",
        name: "SmolLM2 135M Instruct",
        filename: "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        category: "edge",
        architecture: "llama",
        params: "135M",
        quant: "Q4_K_M",
        size_bytes: 105_400_000,
        url: "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Ultra-Lite Edge • Instant on any 2–4 GB RAM PC",
        tier_bm: "Edge Ultra-Ringan • Pantas pada mana-mana PC 2–4 GB RAM",
    },
    CatalogModel {
        id: "gemma3-270m",
        name: "Gemma 3 270M Instruct",
        filename: "gemma-3-270m-it-Q4_K_M.gguf",
        category: "edge",
        architecture: "gemma3",
        params: "270M",
        quant: "Q4_K_M",
        size_bytes: 253_115_424,
        url: "https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Google Edge Micro • Ultra-fast on-device text & classification",
        tier_bm: "Google Edge Mikro • Sangat pantas untuk teks & klasifikasi setempat",
    },
    CatalogModel {
        id: "qwen3-0.6b",
        name: "Qwen3 0.6B",
        filename: "Qwen3-0.6B-Q4_K_M.gguf",
        category: "edge",
        architecture: "qwen3",
        params: "0.6B",
        quant: "Q4_K_M",
        size_bytes: 396_705_472,
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Latest Qwen3 Edge • Fast reasoning & chat on 4 GB RAM",
        tier_bm: "Qwen3 Edge Terkini • Penaakulan & sembang pantas pada 4 GB RAM",
    },
    CatalogModel {
        id: "qwen2.5-0.5b",
        name: "Qwen2.5 0.5B Instruct",
        filename: "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        category: "edge",
        architecture: "qwen2",
        params: "0.5B",
        quant: "Q4_K_M",
        size_bytes: 416_000_000,
        url: "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Compact Edge Assistant • Everyday 4 GB+ RAM laptops",
        tier_bm: "Pembantu Edge Padat • Sesuai untuk laptop biasa 4 GB+ RAM",
    },
    CatalogModel {
        id: "gemma3-1b",
        name: "Gemma 3 1B Instruct",
        filename: "google_gemma-3-1b-it-Q4_K_M.gguf",
        category: "edge",
        architecture: "gemma3",
        params: "1.0B",
        quant: "Q4_K_M",
        size_bytes: 806_058_496,
        url: "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Google Gemma 3 Edge • 140+ languages on 4–8 GB RAM laptops",
        tier_bm: "Google Gemma 3 Edge • 140+ bahasa pada laptop 4–8 GB RAM",
    },
    CatalogModel {
        id: "llama3.2-1b",
        name: "Llama 3.2 1B Instruct",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        category: "edge",
        architecture: "llama",
        params: "1.2B",
        quant: "Q4_K_M",
        size_bytes: 808_000_000,
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Meta Edge Compact • Fast English reasoning on 4–8 GB RAM",
        tier_bm: "Meta Edge Padat • Penaakulan Inggeris pantas pada 4–8 GB RAM",
    },
    // --- Vision & Multimodal Models (On-Demand SigLIP / ViT mmproj) ---
    CatalogModel {
        id: "smolvlm-256m",
        name: "SmolVLM 256M Vision",
        filename: "SmolVLM-256M-Instruct-Q8_0.gguf",
        category: "vision",
        architecture: "llama",
        params: "256M + SigLIP",
        quant: "Q8_0 + F16",
        size_bytes: 175_054_528,
        url: "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/SmolVLM-256M-Instruct-Q8_0.gguf",
        mmproj_filename: Some("mmproj-SmolVLM-256M-Instruct-f16.gguf"),
        mmproj_url: Some("https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-256M-Instruct-f16.gguf"),
        mmproj_size_bytes: 190_031_616,
        tier_en: "Ultra-Lite Vision • Image Q&A & captioning on any 2–4 GB RAM PC",
        tier_bm: "Vision Ultra-Ringan • Soal jawab gambar pada mana-mana PC 2–4 GB RAM",
    },
    CatalogModel {
        id: "smolvlm2-500m",
        name: "SmolVLM2 500M Vision",
        filename: "SmolVLM2-500M-Video-Instruct-Q8_0.gguf",
        category: "vision",
        architecture: "llama",
        params: "500M + SigLIP",
        quant: "Q8_0 + F16",
        size_bytes: 436_808_704,
        url: "https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF/resolve/main/SmolVLM2-500M-Video-Instruct-Q8_0.gguf",
        mmproj_filename: Some("mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf"),
        mmproj_url: Some("https://huggingface.co/ggml-org/SmolVLM2-500M-Video-Instruct-GGUF/resolve/main/mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf"),
        mmproj_size_bytes: 199_470_624,
        tier_en: "Edge Multimodal Vision • OCR, screenshots & document understanding",
        tier_bm: "Vision Multimodal Edge • OCR, tangkapan skrin & pemahaman dokumen",
    },
    // --- Embeddings (RAG & Semantic Search via POST /v1/embeddings) ---
    CatalogModel {
        id: "embeddinggemma-300m",
        name: "EmbeddingGemma 300M",
        filename: "embeddinggemma-300M-Q8_0.gguf",
        category: "embedding",
        architecture: "gemma-embedding",
        params: "300M",
        quant: "Q8_0",
        size_bytes: 333_590_944,
        url: "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Google Edge Embedding • RAG & vector search (POST /v1/embeddings)",
        tier_bm: "Google Edge Embedding • RAG & carian vektor (POST /v1/embeddings)",
    },
    CatalogModel {
        id: "qwen3-embedding-0.6b",
        name: "Qwen3 Embedding 0.6B",
        filename: "Qwen3-Embedding-0.6B-Q8_0.gguf",
        category: "embedding",
        architecture: "qwen3",
        params: "0.6B",
        quant: "Q8_0",
        size_bytes: 639_150_592,
        url: "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "SOTA Multilingual Embedding • 100+ langs RAG & semantic search",
        tier_bm: "Embedding Pelbagai Bahasa Terkini • RAG 100+ bahasa & carian semantik",
    },
    // --- Latest Chat, Vision, Multilingual & Reasoning Models ---
    CatalogModel {
        id: "qwen3-1.7b",
        name: "Qwen3 1.7B",
        filename: "Qwen3-1.7B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen3",
        params: "1.7B",
        quant: "Q4_K_M",
        size_bytes: 1_107_409_472,
        url: "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Latest Qwen3 • Fluent BM/EN + Coding • Ideal for 4–8 GB VRAM/RAM",
        tier_bm: "Qwen3 Terkini • Fasih BM/EN + Kod • Ideal untuk 4–8 GB VRAM/RAM",
    },
    CatalogModel {
        id: "deepseek-r1-1.5b",
        name: "DeepSeek-R1 Distill 1.5B",
        filename: "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen2",
        params: "1.5B",
        quant: "Q4_K_M",
        size_bytes: 1_117_321_312,
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "DeepSeek-R1 Reasoning • Step-by-step math & logic on laptops",
        tier_bm: "Penaakulan DeepSeek-R1 • Matematik & logik langkah demi langkah",
    },
    CatalogModel {
        id: "gemma3-4b",
        name: "Gemma 3 4B Vision",
        filename: "gemma-3-4b-it-Q4_K_M.gguf",
        category: "vision",
        architecture: "gemma3",
        params: "4.0B + SigLIP",
        quant: "Q4_K_M + F16",
        size_bytes: 2_489_894_016,
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf",
        mmproj_filename: Some("mmproj-gemma-3-4b-it-F16.gguf"),
        mmproj_url: Some("https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/mmproj-F16.gguf"),
        mmproj_size_bytes: 851_251_328,
        tier_en: "Google Gemma 3 4B Multimodal • Vision + 140+ languages daily driver",
        tier_bm: "Google Gemma 3 4B Multimodal • Vision + 140+ bahasa kegunaan harian",
    },
    CatalogModel {
        id: "qwen3-4b",
        name: "Qwen3 4B",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen3",
        params: "4.0B",
        quant: "Q4_K_M",
        size_bytes: 2_497_281_312,
        url: "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Latest Qwen3 4B • Best daily driver for 6 GB VRAM / 8–16 GB RAM",
        tier_bm: "Qwen3 4B Terkini • Pilihan harian terbaik untuk 6 GB VRAM / 8–16 GB RAM",
    },
    CatalogModel {
        id: "deepseek-r1-7b",
        name: "DeepSeek-R1 Distill 7B",
        filename: "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen2",
        params: "7.6B",
        quant: "Q4_K_M",
        size_bytes: 4_683_073_248,
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "DeepSeek-R1 7B • Deep reasoning & coding (8 GB VRAM or 16 GB RAM)",
        tier_bm: "DeepSeek-R1 7B • Penaakulan mendalam & kod (8 GB VRAM / 16 GB RAM)",
    },
    CatalogModel {
        id: "qwen3-8b",
        name: "Qwen3 8B",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen3",
        params: "8.2B",
        quant: "Q4_K_M",
        size_bytes: 5_027_784_512,
        url: "https://huggingface.co/unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Latest Qwen3 8B • Pro BM/EN fluency, coding & deep analysis",
        tier_bm: "Qwen3 8B Terkini • Kefasihan BM/EN tahap pro, kod & analisis",
    },
    // --- Heavy MoE & Frontier Models (Live Hardware Capability Warnings) ---
    CatalogModel {
        id: "deepseek-r1-14b",
        name: "DeepSeek-R1 Distill 14B",
        filename: "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        category: "frontier",
        architecture: "qwen2",
        params: "14.8B",
        quant: "Q4_K_M",
        size_bytes: 8_988_109_984,
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Heavy Reasoning 14B • Needs 16–32 GB RAM or 3-Tier NVMe Stream",
        tier_bm: "Penaakulan Berat 14B • Perlukan 16–32 GB RAM atau Aliran 3-Tier NVMe",
    },
    CatalogModel {
        id: "qwen3-30b-a3b-moe",
        name: "Qwen3 30B-A3B (MoE)",
        filename: "Qwen3-30B-A3B-Q4_K_M.gguf",
        category: "frontier",
        architecture: "qwen3moe",
        params: "30B (3B active)",
        quant: "Q4_K_M",
        size_bytes: 18_556_686_912,
        url: "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Sparse MoE Flagship • 30B knowledge, 3B active via Smart LRU Cache",
        tier_bm: "MoE Jarang Terkini • Ilmu 30B, aktif 3B menerusi Smart LRU Cache",
    },
    CatalogModel {
        id: "kimi-dev-72b",
        name: "Kimi-Dev 72B (Moonshot AI)",
        filename: "moonshotai_Kimi-Dev-72B-Q3_K_M.gguf",
        category: "frontier",
        architecture: "qwen2",
        params: "72B",
        quant: "Q3_K_M",
        size_bytes: 37_698_725_312,
        url: "https://huggingface.co/bartowski/moonshotai_Kimi-Dev-72B-GGUF/resolve/main/moonshotai_Kimi-Dev-72B-Q3_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Moonshot Frontier 72B SWE • Workstation / 3-Tier NVMe Streaming",
        tier_bm: "Moonshot Frontier 72B SWE • Stesen Kerja / Aliran 3-Tier NVMe",
    },
];

/// Returns the default Cipanion local models directory (`~/.cipanion/models` or `CIPANION_MODELS_DIR`).
pub fn models_dir() -> PathBuf {
    if let Ok(custom) = env::var("CIPANION_MODELS_DIR")
        && !custom.trim().is_empty()
    {
        let p = PathBuf::from(custom);
        let _ = fs::create_dir_all(&p);
        return p;
    }

    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    let dir = home.join(".cipanion").join("models");
    let _ = fs::create_dir_all(&dir);
    dir
}

/// Discovered local `.gguf` file with zero-weight inspected metadata and 3-tier fit assessment.
#[derive(Debug, Clone)]
pub struct LocalModelInfo {
    pub name: String,
    pub filename: String,
    pub path: String,
    pub size_bytes: u64,
    pub architecture: String,
    pub layers: usize,
    pub is_moe: bool,
    pub has_vision: bool,
    pub mmproj_path: Option<String>,
    pub strategy: String,
    pub recommended_profile: &'static str,
    pub lang_badge: &'static str,
}

/// Returns `true` if `filename` looks like a vision projector (`mmproj`) companion file rather
/// than a standalone LLM checkpoint.
fn is_mmproj_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("mmproj") || lower.contains("-mmproj") || lower.contains("_mmproj")
}

/// Automatically discovers a matching companion `mmproj-*.gguf` vision projector in the same
/// directory as `model_path` (checking curated catalog pairs first, then stem similarity).
pub fn find_companion_mmproj(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let fname = model_path.file_name()?.to_str()?;

    // 1. Exact catalog pairing.
    if let Some(cat) = CURATED_MODELS
        .iter()
        .find(|c| c.filename.eq_ignore_ascii_case(fname))
        && let Some(mm_name) = cat.mmproj_filename
    {
        let candidate = dir.join(mm_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    // 2. Scan sibling directory for `mmproj*.gguf` files.
    let entries = fs::read_dir(dir).ok()?;
    let mut mmprojs: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.to_ascii_lowercase().ends_with(".gguf") && is_mmproj_filename(name) {
            mmprojs.push(p);
        }
    }
    if mmprojs.is_empty() {
        return None;
    }

    let lower_model = fname.to_ascii_lowercase();
    // 2a. Match key family/size tokens between LLM filename and mmproj filename.
    for token in [
        "gemma-3-4b",
        "gemma-3-12b",
        "gemma-3-27b",
        "smolvlm2-500m",
        "smolvlm-256m",
        "smolvlm-500m",
        "qwen2.5-vl-3b",
        "qwen2.5-vl-7b",
        "llava",
    ] {
        if lower_model.contains(token)
            && let Some(found) = mmprojs.iter().find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains(token))
            })
        {
            return Some(found.clone());
        }
    }

    // 2b. Single generic `mmproj-F16.gguf` alongside a vision-capable model.
    if mmprojs.len() == 1
        && (lower_model.contains("vlm")
            || lower_model.contains("-vl-")
            || lower_model.contains("llava")
            || lower_model.contains("gemma-3-4b")
            || lower_model.contains("gemma-3-12b")
            || lower_model.contains("gemma-3-27b"))
    {
        return Some(mmprojs.remove(0));
    }

    None
}

/// Infers the model's multilingual & Bahasa Melayu capability from its family and parameter size.
pub fn infer_language_capability(name: &str, arch: &str, size_bytes: u64) -> &'static str {
    let lower = format!("{name} {arch}").to_ascii_lowercase();
    if lower.contains("embedding") {
        "Vector Embedding • 100+ Langs (BM & EN)"
    } else if lower.contains("smolvlm") {
        "Vision Multimodal (SigLIP) • EN Image Q&A & OCR"
    } else if lower.contains("smollm") || size_bytes < 220 * MIB {
        "EN Only • Ultra-Lite"
    } else if lower.contains("kimi") {
        "Frontier SWE & Code • EN / ZH / Multilingual"
    } else if lower.contains("deepseek") {
        "Deep Reasoning (R1) • EN / ZH / BM + Math & Code"
    } else if lower.contains("qwen") {
        if size_bytes < 700 * MIB {
            "EN + Basic BM/SEA (Edge)"
        } else if size_bytes < 1700 * MIB {
            "Fluent BM & EN (29+ Langs) + Code"
        } else {
            "Strong BM & EN (100+ Langs) + Code"
        }
    } else if lower.contains("gemma") || lower.contains("sea-lion") || lower.contains("sailor") {
        if size_bytes < 450 * MIB {
            "Edge EN + Basic Multilingual (270M)"
        } else if lower.contains("vision") || lower.contains("4b") {
            "Vision + Fluent BM/SEA & EN (140+ Langs)"
        } else {
            "Fluent BM/SEA & EN (140+ Langs)"
        }
    } else if lower.contains("llama") || lower.contains("mistral") {
        if size_bytes < 1200 * MIB {
            "Strong EN • Basic Multilingual"
        } else {
            "Strong EN & Multilingual"
        }
    } else {
        "Multilingual GGUF"
    }
}

/// Scans `models_dir()` and the current working directory for `.gguf` files,
/// inspecting each file's GGUF header without loading tensor weights.
pub fn scan_local_models(hw: &HardwareProfile) -> Vec<LocalModelInfo> {
    let mut dirs = vec![models_dir()];
    if let Ok(cwd) = env::current_dir()
        && !dirs.iter().any(|d| d == &cwd)
    {
        dirs.push(cwd);
    }

    let mut out = Vec::new();
    let mut seen_paths = Vec::new();

    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if !ext.eq_ignore_ascii_case("gguf") {
                continue;
            }
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_owned();
            // Skip companion vision projector files and secondary split GGUF shards (`-00002-of-...`).
            if is_mmproj_filename(&filename) || is_secondary_gguf_shard(&path) {
                continue;
            }
            let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if seen_paths.contains(&canonical) {
                continue;
            }
            seen_paths.push(canonical);

            let single_file_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let path_str = path.to_string_lossy().into_owned();
            let mmproj = find_companion_mmproj(&path);
            let has_vision = mmproj.is_some();
            let mmproj_path = mmproj.map(|p| p.to_string_lossy().into_owned());

            if let Ok(index) = GgufIndex::from_file(&path, &ParseOptions::default()) {
                let size_bytes = index.file_size.unwrap_or(single_file_bytes);
                let layout = ModelLayout::from_gguf(&index);
                if layout.arch.architecture.eq_ignore_ascii_case("clip") {
                    continue;
                }
                let plan = plan_execution(&layout, hw, &SchedulerConfig::default());
                let name = layout
                    .arch
                    .model_name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| filename.clone());
                let is_moe = layout.layers.iter().any(|l| l.has_moe_experts());
                let recommended_profile = recommend_profile(size_bytes, hw);
                let lang_badge =
                    infer_language_capability(&name, &layout.arch.architecture, size_bytes);
                out.push(LocalModelInfo {
                    name,
                    filename,
                    path: path_str,
                    size_bytes,
                    architecture: layout.arch.architecture,
                    layers: layout.layers.len(),
                    is_moe,
                    has_vision,
                    mmproj_path,
                    strategy: plan.strategy.to_string(),
                    recommended_profile,
                    lang_badge,
                });
            } else {
                let size_bytes = single_file_bytes;
                let recommended_profile = recommend_profile(size_bytes, hw);
                let lang_badge = infer_language_capability(&filename, "gguf", size_bytes);
                out.push(LocalModelInfo {
                    name: filename.clone(),
                    filename,
                    path: path_str,
                    size_bytes,
                    architecture: "gguf".to_owned(),
                    layers: 0,
                    is_moe: false,
                    has_vision,
                    mmproj_path,
                    strategy: "Auto-3-Tier".to_owned(),
                    recommended_profile,
                    lang_badge,
                });
            }
        }
    }

    out.sort_by_key(|a| a.size_bytes);
    out
}

pub fn recommend_profile(model_bytes: u64, hw: &HardwareProfile) -> &'static str {
    let vram_free = hw
        .gpus
        .iter()
        .map(|g| g.vram_free_bytes)
        .max()
        .unwrap_or(0);
    if hw.ram_total_bytes <= 8 * GIB || model_bytes + 512 * MIB > hw.ram_available_bytes {
        "eco"
    } else if vram_free >= 12 * GIB && hw.ram_total_bytes >= 32 * GIB {
        "hpc"
    } else {
        "balanced"
    }
}

/// Evaluates how a model of `model_bytes` fits on `hw`, returning
/// `(fit_badge, fit_level, recommended_profile, fit_warning)`.
pub fn evaluate_hardware_fit(
    model_bytes: u64,
    hw: &HardwareProfile,
) -> (&'static str, &'static str, &'static str, String) {
    let vram_free = hw
        .gpus
        .iter()
        .map(|g| g.vram_free_bytes)
        .max()
        .unwrap_or(0);
    let usable_vram = (vram_free as f64 * 0.85) as u64;
    let usable_ram = (hw.ram_available_bytes as f64 * 0.80) as u64;
    let total_mem = usable_vram.saturating_add(usable_ram);
    let kv_overhead = 256 * MIB;
    let prof = recommend_profile(model_bytes, hw);
    let model_gib = model_bytes as f64 / GIB as f64;
    let ram_gib = hw.ram_total_bytes as f64 / GIB as f64;
    let vram_gib = vram_free as f64 / GIB as f64;

    if usable_vram > 0 && model_bytes + kv_overhead <= usable_vram {
        ("Full-VRAM", "optimal", prof, String::new())
    } else if model_bytes + kv_overhead <= total_mem {
        if usable_vram > 0 {
            ("Hybrid-VRAM+RAM", "good", prof, String::new())
        } else {
            ("RAM-Resident", "good", prof, String::new())
        }
    } else if model_bytes <= total_mem.saturating_mul(2) {
        (
            "3-Tier-NVMe-Eco",
            "eco_stream",
            "eco",
            format!(
                "Exceeds your free RAM/VRAM ({vram_gib:.1} GiB VRAM, {ram_gib:.1} GiB RAM). Will stream {model_gib:.1} GiB from NVMe SSD in Eco mode (slower than VRAM)."
            ),
        )
    } else {
        (
            "Heavy • NVMe Stream",
            "heavy_warning",
            "eco",
            format!(
                "Heavy for this PC ({model_gib:.1} GiB model vs {vram_gib:.1} GiB VRAM / {ram_gib:.1} GiB RAM). Runs without OOM via 3-Tier NVMe Streaming, but expect slow token speeds and ensure >= {:.1} GiB free SSD space.",
                model_gib + 2.0
            ),
        )
    }
}

/// Live state of an active or completed background model download.
#[derive(Debug, Clone, Default)]
pub struct DownloadProgress {
    pub active: bool,
    pub model_id: String,
    pub filename: String,
    pub dest_path: String,
    pub part_path: String,
    pub completed_base_bytes: u64,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub status: String,
    pub error: Option<String>,
}

/// Thread-safe background model downloader using OS `curl` with `.part` resume and atomic rename.
#[derive(Clone, Default)]
pub struct DownloadManager {
    state: Arc<Mutex<DownloadProgress>>,
}

impl DownloadManager {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(DownloadProgress {
                status: "idle".to_owned(),
                ..DownloadProgress::default()
            })),
        }
    }

    /// Starts downloading `url` into `models_dir()/filename` if no download is currently active.
    pub fn start_download(
        &self,
        model_id: &str,
        filename: &str,
        url: &str,
        expected_bytes: u64,
    ) -> std::result::Result<PathBuf, String> {
        self.start_download_pair(model_id, filename, url, expected_bytes, None)
    }

    /// Starts downloading a model `.gguf` and an optional companion vision projector `mmproj.gguf`
    /// sequentially under one unified progress bar.
    pub fn start_download_pair(
        &self,
        model_id: &str,
        filename: &str,
        url: &str,
        expected_bytes: u64,
        companion: Option<(&str, &str, u64)>,
    ) -> std::result::Result<PathBuf, String> {
        let safe_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| s.ends_with(".gguf"))
            .ok_or_else(|| "filename must end with .gguf".to_owned())?
            .to_owned();

        let dir = models_dir();
        let dest = dir.join(&safe_name);
        let part = dir.join(format!("{safe_name}.part"));

        let mut queue: Vec<(String, String, PathBuf, PathBuf)> = Vec::new();
        if !dest.is_file() {
            queue.push((safe_name.clone(), url.to_owned(), dest.clone(), part.clone()));
        }
        let mut total_expected = if dest.is_file() { 0 } else { expected_bytes };

        if let Some((mm_file, mm_url, mm_bytes)) = companion {
            let safe_mm = Path::new(mm_file)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| s.ends_with(".gguf"))
                .ok_or_else(|| "mmproj filename must end with .gguf".to_owned())?
                .to_owned();
            let mm_dest = dir.join(&safe_mm);
            let mm_part = dir.join(format!("{safe_mm}.part"));
            if !mm_dest.is_file() {
                queue.push((safe_mm, mm_url.to_owned(), mm_dest, mm_part));
                total_expected = total_expected.saturating_add(mm_bytes);
            }
        }

        if queue.is_empty() {
            return Ok(dest);
        }

        let first_name = queue[0].0.clone();
        let first_part = queue[0].3.clone();
        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "download lock poisoned".to_owned())?;
            if guard.active {
                return Err(format!("Download already in progress: {}", guard.filename));
            }
            *guard = DownloadProgress {
                active: true,
                model_id: model_id.to_owned(),
                filename: first_name,
                dest_path: dest.to_string_lossy().into_owned(),
                part_path: first_part.to_string_lossy().into_owned(),
                completed_base_bytes: 0,
                downloaded_bytes: fs::metadata(&first_part).map(|m| m.len()).unwrap_or(0),
                total_bytes: total_expected,
                status: "downloading".to_owned(),
                error: None,
            };
        }

        let state_cl = Arc::clone(&self.state);
        thread::spawn(move || {
            let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
            let total_steps = queue.len();
            let mut base_bytes = 0u64;

            for (idx, (step_name, step_url, step_dest, step_part)) in queue.into_iter().enumerate() {
                {
                    let mut guard = state_cl
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.filename = if total_steps > 1 {
                        format!("[{}/{}] {}", idx + 1, total_steps, step_name)
                    } else {
                        step_name.clone()
                    };
                    guard.part_path = step_part.to_string_lossy().into_owned();
                    guard.completed_base_bytes = base_bytes;
                }

                let status = Command::new(curl_bin)
                    .args(["-fL", "--retry", "3", "-o"])
                    .arg(&step_part)
                    .arg(&step_url)
                    .status();

                match status {
                    Ok(s) if s.success() => {
                        let final_len = fs::metadata(&step_part).map(|m| m.len()).unwrap_or(0);
                        if let Err(e) = fs::rename(&step_part, &step_dest) {
                            let mut guard = state_cl
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            guard.active = false;
                            guard.status = "error".to_owned();
                            guard.error = Some(format!("failed to finalize downloaded file: {e}"));
                            return;
                        }
                        base_bytes = base_bytes.saturating_add(final_len);
                    }
                    Ok(s) => {
                        let mut guard = state_cl
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard.active = false;
                        guard.status = "error".to_owned();
                        guard.error = Some(format!("curl exited with status {s} on {step_name}"));
                        return;
                    }
                    Err(e) => {
                        let mut guard = state_cl
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard.active = false;
                        guard.status = "error".to_owned();
                        guard.error = Some(format!("failed to spawn curl: {e}"));
                        return;
                    }
                }
            }

            let mut guard = state_cl
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.active = false;
            guard.completed_base_bytes = base_bytes;
            guard.downloaded_bytes = base_bytes;
            if guard.total_bytes < base_bytes {
                guard.total_bytes = base_bytes;
            }
            guard.status = "completed".to_owned();
        });

        Ok(dest)
    }

    /// Returns a live snapshot of current download progress (polling `.part` file size on disk).
    pub fn snapshot_json(&self) -> String {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.active && !guard.part_path.is_empty() {
            if let Ok(meta) = fs::metadata(&guard.part_path) {
                guard.downloaded_bytes = guard.completed_base_bytes.saturating_add(meta.len());
            }
        }
        let err_json = guard
            .error
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        format!(
            r#"{{"active":{},"model_id":{},"filename":{},"dest_path":{},"downloaded_bytes":{},"total_bytes":{},"status":{},"error":{err_json}}}"#,
            guard.active,
            json_string(&guard.model_id),
            json_string(&guard.filename),
            json_string(&guard.dest_path),
            guard.downloaded_bytes,
            guard.total_bytes,
            json_string(&guard.status),
        )
    }
}

/// Serializes the full local models list + curated catalog with live hardware fit badges.
pub fn format_models_hub_json(hw: &HardwareProfile, downloader: &DownloadManager) -> String {
    let dir = models_dir();
    let local = scan_local_models(hw);

    let local_json = local
        .iter()
        .map(|m| {
            let (_fit_badge, fit_level, _rec_prof, fit_warning) =
                evaluate_hardware_fit(m.size_bytes, hw);
            let mm_json = m
                .mmproj_path
                .as_deref()
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            format!(
                r#"{{"name":{},"filename":{},"path":{},"size_bytes":{},"architecture":{},"layers":{},"is_moe":{},"has_vision":{},"mmproj_path":{mm_json},"strategy":{},"recommended_profile":{},"lang_badge":{},"fit_level":{},"fit_warning":{}}}"#,
                json_string(&m.name),
                json_string(&m.filename),
                json_string(&m.path),
                m.size_bytes,
                json_string(&m.architecture),
                m.layers,
                m.is_moe,
                m.has_vision,
                json_string(&m.strategy),
                json_string(m.recommended_profile),
                json_string(m.lang_badge),
                json_string(fit_level),
                json_string(&fit_warning),
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let catalog_json = CURATED_MODELS
        .iter()
        .map(|c| {
            let local_file = dir.join(c.filename);
            let installed_match = local.iter().find(|l| l.filename.eq_ignore_ascii_case(c.filename));
            let main_installed = installed_match.is_some() || local_file.is_file();
            let mmproj_installed = match c.mmproj_filename {
                Some(mm) => dir.join(mm).is_file(),
                None => true,
            };
            let installed = main_installed && mmproj_installed;
            let path_str = installed_match
                .map(|l| l.path.clone())
                .unwrap_or_else(|| local_file.to_string_lossy().into_owned());
            let (fit_badge, fit_level, rec_prof, fit_warning) =
                evaluate_hardware_fit(c.size_bytes, hw);
            let lang_badge = infer_language_capability(c.name, c.architecture, c.size_bytes);
            format!(
                r#"{{"id":{},"name":{},"filename":{},"category":{},"architecture":{},"params":{},"quant":{},"size_bytes":{},"mmproj_size_bytes":{},"has_vision":{},"url":{},"tier_en":{},"tier_bm":{},"lang_badge":{},"installed":{},"main_installed":{},"mmproj_installed":{},"local_path":{},"fit_badge":{},"fit_level":{},"fit_warning":{},"recommended_profile":{}}}"#,
                json_string(c.id),
                json_string(c.name),
                json_string(c.filename),
                json_string(c.category),
                json_string(c.architecture),
                json_string(c.params),
                json_string(c.quant),
                c.total_download_bytes(),
                c.mmproj_size_bytes,
                c.has_vision(),
                json_string(c.url),
                json_string(c.tier_en),
                json_string(c.tier_bm),
                json_string(lang_badge),
                installed,
                main_installed,
                mmproj_installed,
                json_string(&path_str),
                json_string(fit_badge),
                json_string(fit_level),
                json_string(&fit_warning),
                json_string(rec_prof),
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    format!(
        r#"{{"models_dir":{},"local_models":[{}],"catalog":[{}],"download":{}}}"#,
        json_string(&dir.to_string_lossy()),
        local_json,
        catalog_json,
        downloader.snapshot_json()
    )
}
