//! Zero-dependency local GGUF model scanner, Smart Hardware Fit advisor, curated HuggingFace
//! Model Hub catalog, and background curl downloader for Cipanion Studio (`Phase 15`).

use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use cipanion_core::{
    GgufIndex, ModelLayout, ParseOptions, discover_gguf_shards, is_auxiliary_draft_arch,
    is_secondary_gguf_shard,
};
use cipanion_scheduler::{HardwareProfile, SchedulerConfig, plan_execution};

use crate::json::{JsonValue, json_string, parse_json};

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
    pub const fn is_audio(&self) -> bool {
        matches!(self.category.as_bytes(), b"audio")
    }

    #[inline]
    pub const fn has_vision(&self) -> bool {
        self.mmproj_url.is_some() && !self.is_audio()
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
        id: "embeddinggemma-2",
        name: "EmbeddingGemma 2 (Google)",
        filename: "embeddinggemma-2-Q8_0.gguf",
        category: "embedding",
        architecture: "gemma-embedding2",
        params: "300M (PLE)",
        quant: "Q8_0",
        size_bytes: 309_855_456,
        url: "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-Q8_0.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Latest Google EmbeddingGemma 2 • Bidirectional PLE + 768-dim RAG",
        tier_bm: "Google EmbeddingGemma 2 Terkini • Bidirectional PLE + RAG 768-dim",
    },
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
    CatalogModel {
        id: "qwen3-embedding-4b",
        name: "Qwen3 Embedding 4B",
        filename: "Qwen3-Embedding-4B-Q4_K_M.gguf",
        category: "embedding",
        architecture: "qwen3",
        params: "4.0B",
        quant: "Q4_K_M",
        size_bytes: 2_496_703_776,
        url: "https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/main/Qwen3-Embedding-4B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Top MTEB Multilingual Pro • 32K ctx, BM/EN/Arabic & Code retrieval",
        tier_bm: "Embedding Pro MTEB Terbaik • Konteks 32K, carian BM/EN/Arab & Kod",
    },
    CatalogModel {
        id: "qwen3-embedding-8b",
        name: "Qwen3 Embedding 8B",
        filename: "Qwen3-Embedding-8B-Q4_K_M.gguf",
        category: "embedding",
        architecture: "qwen3",
        params: "8.2B",
        quant: "Q4_K_M",
        size_bytes: 4_676_804_928,
        url: "https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF/resolve/main/Qwen3-Embedding-8B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Flagship #1 MTEB Embedding • Maximum enterprise RAG & code accuracy",
        tier_bm: "Embedding Flagship #1 MTEB • Ketepatan RAG perusahaan & kod tertinggi",
    },
    // --- Latest Chat, Vision, Multilingual & Reasoning Models ---
    CatalogModel {
        id: "qwen3.5-2b",
        name: "Qwen3.5 2B (DeltaNet Hybrid)",
        filename: "Qwen3.5-2B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen35",
        params: "2.0B",
        quant: "Q4_K_M",
        size_bytes: 1_280_835_840,
        url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Next-Gen Qwen3.5 • Hybrid Gated DeltaNet 3:1 • Ultra-fast long context",
        tier_bm: "Qwen3.5 Generasi Baharu • Hibrid Gated DeltaNet 3:1 • Konteks panjang pantas",
    },
    CatalogModel {
        id: "qwen3.5-4b",
        name: "Qwen3.5 4B (DeltaNet Hybrid)",
        filename: "Qwen3.5-4B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen35",
        params: "4.0B",
        quant: "Q4_K_M",
        size_bytes: 2_740_937_888,
        url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Next-Gen Qwen3.5 4B • Hybrid DeltaNet + BM/EN/Code • Best 2026 daily driver",
        tier_bm: "Qwen3.5 4B Terkini • Hibrid DeltaNet + BM/EN/Kod • Pilihan harian 2026 terbaik",
    },
    CatalogModel {
        id: "gemma4-e2b",
        name: "Gemma 4 E2B Instruct",
        filename: "gemma-4-E2B-it-Q4_K_M.gguf",
        category: "latest",
        architecture: "gemma4",
        params: "E2B (PLE)",
        quant: "Q4_K_M",
        size_bytes: 3_106_738_272,
        url: "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Google Gemma 4 Edge • Per-Layer Embeddings + Shared KV + 140+ langs",
        tier_bm: "Google Gemma 4 Edge • Per-Layer Embeddings + Shared KV + 140+ bahasa",
    },
    CatalogModel {
        id: "gemma4-e4b",
        name: "Gemma 4 E4B Instruct",
        filename: "gemma-4-E4B-it-Q4_K_M.gguf",
        category: "latest",
        architecture: "gemma4",
        params: "E4B (PLE)",
        quant: "Q4_K_M",
        size_bytes: 4_977_171_584,
        url: "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Google Gemma 4 E4B • Flagship edge reasoning, BM/EN & coding (8 GB RAM/VRAM)",
        tier_bm: "Google Gemma 4 E4B • Penaakulan edge terbaik, BM/EN & kod (8 GB RAM/VRAM)",
    },
    CatalogModel {
        id: "qwen3.5-9b",
        name: "Qwen3.5 9B (DeltaNet Hybrid)",
        filename: "Qwen3.5-9B-Q4_K_M.gguf",
        category: "latest",
        architecture: "qwen35",
        params: "9.0B",
        quant: "Q4_K_M",
        size_bytes: 5_680_522_464,
        url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Next-Gen Qwen3.5 9B • Pro reasoning, BM/EN & agentic coding (8–16 GB RAM)",
        tier_bm: "Qwen3.5 9B Terkini • Penaakulan pro, BM/EN & pengaturcaraan ejen (8–16 GB RAM)",
    },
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
        id: "gpt-oss-20b",
        name: "OpenAI gpt-oss 20B (MoE)",
        filename: "gpt-oss-20b-MXFP4.gguf",
        category: "frontier",
        architecture: "gpt-oss",
        params: "21B (3.6B active)",
        quant: "MXFP4",
        size_bytes: 12_109_566_624,
        url: "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "OpenAI Open-Weight MoE • Native MXFP4 + Attention Sinks (16 GB RAM / NVMe)",
        tier_bm: "OpenAI MoE Terbuka • MXFP4 Asli + Attention Sinks (16 GB RAM / NVMe)",
    },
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
    // --- Offline Voice & Lecture Transcription (Qwen3-ASR 2026 + Whisper STT via POST /v1/audio/transcriptions) ---
    CatalogModel {
        id: "qwen3-asr-0.6b",
        name: "Qwen3-ASR 0.6B STT (2026 Recommended)",
        filename: "Qwen3-ASR-0.6B-Q8_0.gguf",
        category: "audio",
        architecture: "qwen3vl",
        params: "0.6B + AuT 188M",
        quant: "Q8_0 + Q8_0",
        size_bytes: 804_749_536,
        url: "https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/main/Qwen3-ASR-0.6B-Q8_0.gguf",
        mmproj_filename: Some("mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"),
        mmproj_url: Some("https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/main/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"),
        mmproj_size_bytes: 214_392_544,
        tier_en: "Next-Gen 2026 Voice STT • High-accuracy Malay, English, Chinese & 30+ languages offline",
        tier_bm: "STT Suara Generasi 2026 • Sangat tepat untuk Bahasa Melayu, Inggeris, Mandarin & 30+ bahasa",
    },
    CatalogModel {
        id: "qwen3-asr-1.7b",
        name: "Qwen3-ASR 1.7B STT (2026 Pro)",
        filename: "Qwen3-ASR-1.7B-Q8_0.gguf",
        category: "audio",
        architecture: "qwen3vl",
        params: "1.7B + AuT 300M",
        quant: "Q8_0 + Q8_0",
        size_bytes: 2_165_035_232,
        url: "https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/main/Qwen3-ASR-1.7B-Q8_0.gguf",
        mmproj_filename: Some("mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"),
        mmproj_url: Some("https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/main/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"),
        mmproj_size_bytes: 355_709_376,
        tier_en: "2026 Flagship Multilingual ASR • Maximum dictation & mixed-language accuracy",
        tier_bm: "ASR Pelbagai Bahasa Terbaik 2026 • Ketepatan maksimum untuk Bahasa Melayu, Inggeris & campuran",
    },
    CatalogModel {
        id: "whisper-tiny",
        name: "Whisper Tiny STT",
        filename: "ggml-tiny-q5_1.bin",
        category: "audio",
        architecture: "whisper",
        params: "39M",
        quant: "Q5_1",
        size_bytes: 32_200_000,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Ultra-Fast Voice Mic STT • 32 MB instant offline speech-to-text",
        tier_bm: "Suara Mikrofon Pantas • 32 MB transkripsi suara ke teks tanpa internet",
    },
    CatalogModel {
        id: "whisper-base",
        name: "Whisper Base STT",
        filename: "ggml-base-q5_1.bin",
        category: "audio",
        architecture: "whisper",
        params: "74M",
        quant: "Q5_1",
        size_bytes: 59_700_000,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Balanced Voice Mic STT • 60 MB crisp dictation on any CPU",
        tier_bm: "Suara Seimbang • 60 MB imlak jelas pada mana-mana CPU",
    },
    CatalogModel {
        id: "whisper-small",
        name: "Whisper Small STT (Recommended BM & EN)",
        filename: "ggml-small-q5_1.bin",
        category: "audio",
        architecture: "whisper",
        params: "244M",
        quant: "Q5_1",
        size_bytes: 190_000_000,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Offline Lecture & Meeting STT • Accurate Malay, English & multilingual audio",
        tier_bm: "Transkripsi Kuliah Offline • Tepat untuk Bahasa Melayu, Inggeris & audio panjang",
    },
    CatalogModel {
        id: "whisper-large-v3-turbo",
        name: "Whisper Large v3 Turbo STT",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        category: "audio",
        architecture: "whisper",
        params: "809M",
        quant: "Q5_0",
        size_bytes: 574_000_000,
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        mmproj_filename: None,
        mmproj_url: None,
        mmproj_size_bytes: 0,
        tier_en: "Flagship Multilingual STT • Best accuracy for Bahasa Melayu, Arabic, English & Chinese",
        tier_bm: "STT Pelbagai Bahasa Terbaik • Paling tepat untuk BM, Arab, Inggeris & Mandarin",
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

/// Release era & knowledge-cutoff metadata inferred from GGUF headers, model family, or HF dates.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelTimelineInfo {
    pub release_year: u16,
    pub release_label: String,
    pub cutoff_en: String,
    pub cutoff_bm: String,
    pub recency_tier: &'static str, // "latest" | "recent" | "older" | "unknown"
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
    pub shard_count: usize,
    pub is_moe: bool,
    pub has_vision: bool,
    pub is_embedding_only: bool,
    pub is_audio_only: bool,
    pub is_auxiliary_draft: bool,
    pub base_model_name: Option<String>,
    pub mmproj_path: Option<String>,
    pub mmproj_size_bytes: u64,
    pub managed: bool,
    pub source: &'static str,
    pub catalog_id: Option<&'static str>,
    pub strategy: String,
    pub recommended_profile: &'static str,
    pub lang_badge: &'static str,
    pub timeline: ModelTimelineInfo,
}

/// Summary returned after offloading a managed local GGUF model (and any split shards / companion
/// `mmproj.gguf`) from disk to reclaim SSD storage.
#[derive(Debug, Clone)]
pub struct OffloadReport {
    pub primary_path: PathBuf,
    pub removed_files: Vec<String>,
    pub freed_bytes: u64,
    pub catalog_id: Option<&'static str>,
}

/// Returns `true` if `filename` looks like a vision projector (`mmproj`) companion file rather
/// than a standalone LLM checkpoint.
fn is_mmproj_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("mmproj") || lower.contains("-mmproj") || lower.contains("_mmproj")
}

fn is_auxiliary_draft_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("dflash-")
        || lower.starts_with("dflash_")
        || lower.starts_with("eagle-")
        || lower.starts_with("eagle3-")
        || lower.starts_with("medusa-")
        || lower.contains("-dflash")
        || lower.contains("_dflash")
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

    if is_qwen3_asr_filename_hint(fname) {
        return find_companion_audio_mmproj(model_path);
    }

    // 2. Scan sibling directory for vision `mmproj*.gguf` files (excluding audio projectors).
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
        let lower_name = name.to_ascii_lowercase();
        if lower_name.ends_with(".gguf")
            && is_mmproj_filename(name)
            && !lower_name.contains("qwen3-asr")
            && !lower_name.contains("qwen3_asr")
        {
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

fn is_qwen3_asr_filename_hint(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    (lower.contains("qwen3-asr") || lower.contains("qwen3_asr")) && !is_mmproj_filename(filename)
}

/// Discovers a matching companion `mmproj-Qwen3-ASR-*.gguf` audio encoder next to `model_path`.
pub fn find_companion_audio_mmproj(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let fname = model_path.file_name()?.to_str()?;
    let lower_model = fname.to_ascii_lowercase();
    let scale = if lower_model.contains("1.7b") {
        "1.7b"
    } else if lower_model.contains("0.6b") {
        "0.6b"
    } else {
        ""
    };
    let entries = fs::read_dir(dir).ok()?;
    let mut cands: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let ln = name.to_ascii_lowercase();
        if ln.ends_with(".gguf")
            && is_mmproj_filename(name)
            && (ln.contains("qwen3-asr") || ln.contains("qwen3_asr"))
            && (scale.is_empty() || ln.contains(scale))
        {
            cands.push(p);
        }
    }
    cands.sort_by_key(|p| {
        let ln = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ln.contains("q8_0") { 0 } else if ln.contains("f16") { 1 } else { 2 }
    });
    cands.into_iter().next()
}

/// Returns `true` if `name` or `arch` identifies a dedicated vector-embedding encoder model
/// (e.g., `EmbeddingGemma`, `Qwen3-Embedding`, `Nomic-Embed`, `BGE`, `E5`, `MiniLM`) that is
/// intended for `POST /v1/embeddings` rather than conversational chat generation.
pub fn is_embedding_only_model(name: &str, arch: &str) -> bool {
    let a = arch.trim().to_ascii_lowercase();
    if matches!(
        a.as_str(),
        "gemma-embedding"
            | "gemma-embedding2"
            | "bert"
            | "nomic-bert"
            | "jina-bert-v2"
            | "xlm-roberta"
    ) || a.contains("embedding")
        || a.contains("embed")
    {
        return true;
    }
    let n = name.trim().to_ascii_lowercase();
    n.contains("embedding")
        || n.contains("embed-")
        || n.contains("-embed")
        || n.contains("_embed")
        || n.starts_with("bge-")
        || n.contains("/bge-")
        || n.starts_with("e5-")
        || n.contains("-e5-")
        || n.contains("minilm")
        || n.starts_with("gte-")
        || n.contains("mxbai-embed")
}

/// Infers the model's multilingual & Bahasa Melayu capability from its family and parameter size.
pub fn infer_language_capability(name: &str, arch: &str, size_bytes: u64) -> &'static str {
    let lower = format!("{name} {arch}").to_ascii_lowercase();
    if is_embedding_only_model(name, arch) {
        "Vector Embedding Only • RAG & Search (POST /v1/embeddings)"
    } else if lower.contains("qwen3-asr") || lower.contains("qwen3_asr") {
        "2026 Offline Speech-to-Text (BM, EN & 30+ Langs)"
    } else if lower.contains("whisper") {
        "Offline Speech-to-Text (99+ Langs incl. BM & EN)"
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
    } else if lower.contains("glm")
        || lower.contains("minimax")
        || lower.contains("mimo")
        || lower.contains("step35")
    {
        "Frontier Reasoning & Agentic Code • Multilingual"
    } else {
        "Multilingual GGUF"
    }
}

fn current_year_utc() -> u16 {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(1_767_225_600);
    // Civil year from Unix epoch seconds (Howard Hinnant's civil_from_days algorithm).
    let days = (secs / 86_400) as i64 + 719_468;
    let era = if days >= 0 { days } else { days - 146_096 } / 146_097;
    let doe = (days - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }) as u16
}

fn short_month_name(month: u8) -> &'static str {
    match month {
        1 => "Jan",
        2 => "Feb",
        3 => "Mar",
        4 => "Apr",
        5 => "May",
        6 => "Jun",
        7 => "Jul",
        8 => "Aug",
        9 => "Sep",
        10 => "Oct",
        11 => "Nov",
        12 => "Dec",
        _ => "",
    }
}

fn parse_iso_year_month(iso_date: &str) -> Option<(u16, u8)> {
    let s = iso_date.trim();
    if s.len() < 4 {
        return None;
    }
    let year: u16 = s.get(0..4)?.parse().ok()?;
    if !(2020..=2040).contains(&year) {
        return None;
    }
    let month = if s.len() >= 7 && s.as_bytes().get(4) == Some(&b'-') {
        s.get(5..7)?.parse::<u8>().ok().filter(|m| (1..=12).contains(m)).unwrap_or(0)
    } else {
        0
    };
    Some((year, month))
}

fn extract_date_tag_from_text(text: &str) -> Option<(u16, u8)> {
    for raw in text.split(['-', '_', ' ', '/', '.', ':']) {
        let tok = raw.trim();
        if tok.len() != 4 || !tok.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(year) = tok.parse::<u16>()
            && (2022..=2030).contains(&year)
        {
            return Some((year, 0));
        }
        let a: u8 = tok[0..2].parse().ok()?;
        let b: u8 = tok[2..4].parse().ok()?;
        // `YYMM` format (e.g. `2407`, `2503`, `2507`, `2602`)
        if (23..=30).contains(&a) && (1..=12).contains(&b) {
            return Some((2000 + u16::from(a), b));
        }
        // `MMYY` format (e.g. `0924` in OLMoE-1B-7B-0924), ignoring `0414` (`MMDD` on GLM-4).
        if (1..=12).contains(&a) && (23..=26).contains(&b) && tok != "0414" {
            return Some((2000 + u16::from(b), a));
        }
    }
    None
}

fn classify_recency_tier(release_year: u16) -> &'static str {
    if release_year == 0 {
        return "unknown";
    }
    let cur = current_year_utc();
    if release_year >= cur {
        "latest"
    } else if release_year + 1 == cur {
        "recent"
    } else {
        "older"
    }
}

/// Infers model release year, approximate knowledge cutoff, and recency tier from family,
/// filename date tags, GGUF metadata, and live HuggingFace timestamps.
pub fn infer_model_timeline(
    name: &str,
    filename: &str,
    arch: &str,
    repo_or_url: &str,
    iso_date: &str,
    skip_cutoff: bool,
) -> ModelTimelineInfo {
    let hint = format!("{name} {filename} {repo_or_url} {arch}").to_ascii_lowercase();
    let explicit_date = extract_date_tag_from_text(&hint);

    // Ordered from most specific sub-generation to broader family.
    const FAMILY_TIMELINES: &[(&[&str], u16, &str, &str, &str)] = &[
        // --- 2026 Next-Gen ---
        (&["qwen3-asr", "qwen3_asr"], 2026, "Jan 2026", "~2026", "~2026"),
        (&["qwen4exp", "qwen4", "qwen-4"], 2026, "2026", "~2026", "~2026"),
        (&["qwen3.8", "qwen3.5", "qwen35"], 2026, "2026", "~Early 2026", "~Awal 2026"),
        (&["gemma4", "gemma-4", "gemma 4", "medgemma-2", "embeddinggemma-2"], 2026, "2026", "~2026", "~2026"),
        (&["nemotron-3.5", "nemotron 3.5", "nemotron3.5"], 2026, "2026", "~2026", "~2026"),
        (&["deepseek32", "deepseek4", "deepseek-v4", "deepseek-v3.2"], 2026, "2026", "~2026", "~2026"),
        (&["glm5", "glm-5", "glm-dsa", "mistral4", "mistral-large4", "kimi-k3", "kimi-linear", "minimax-m3", "mimo2", "step35", "inkling-2", "inkling2"], 2026, "2026", "~2026", "~2026"),
        // --- 2025 Generation ---
        (&["qwen3"], 2025, "Apr 2025", "~Early 2025", "~Awal 2025"),
        (&["gemma3", "gemma-3", "gemma 3", "embeddinggemma"], 2025, "Mar 2025", "~Aug 2024", "~Ogos 2024"),
        (&["llama-4", "llama 4", "llama4"], 2025, "Apr 2025", "~Aug 2024", "~Ogos 2024"),
        (&["gpt-oss"], 2025, "Aug 2025", "~2025", "~2025"),
        (&["deepseek-r1", "deepseek-v3"], 2025, "Jan 2025", "~Jul 2024", "~Jul 2024"),
        (&["kimi-dev"], 2025, "Jun 2025", "~2025", "~2025"),
        (&["smolvlm2", "smolvlm"], 2025, "Jan 2025", "~2024", "~2024"),
        (&["glm4", "glm-4", "minimax-m2", "ministral-3", "mistral-small-3", "lfm2", "seed-oss"], 2025, "2025", "~2025", "~2025"),
        // --- 2024 & Earlier ---
        (&["olmoe"], 2024, "Sep 2024", "~Early 2024", "~Awal 2024"),
        (&["llama-3.3", "llama 3.3", "llama3.3"], 2024, "Dec 2024", "~Dec 2023", "~Dis 2023"),
        (&["llama-3.2", "llama 3.2", "llama3.2"], 2024, "Sep 2024", "~Dec 2023", "~Dis 2023"),
        (&["llama-3.1", "llama 3.1", "llama3.1"], 2024, "Jul 2024", "~Dec 2023", "~Dis 2023"),
        (&["llama-3", "llama 3", "llama3"], 2024, "Apr 2024", "~Dec 2023", "~Dis 2023"),
        (&["llama-2", "llama 2", "llama2"], 2023, "Jul 2023", "~Sep 2022", "~Sep 2022"),
        (&["qwen2.5", "qwen 2.5"], 2024, "Sep 2024", "~Jun 2024", "~Jun 2024"),
        (&["qwen2", "qwen 2"], 2024, "Jun 2024", "~Early 2024", "~Awal 2024"),
        (&["gemma2", "gemma-2", "gemma 2"], 2024, "Jun 2024", "~2024", "~2024"),
        (&["smollm2"], 2024, "Nov 2024", "~2024", "~2024"),
        (&["phi-4", "phi4"], 2024, "Dec 2024", "~2024", "~2024"),
        (&["phi-3", "phi3"], 2024, "Apr 2024", "~Oct 2023", "~Okt 2023"),
        (&["whisper-large-v3-turbo", "large-v3-turbo"], 2024, "Oct 2024", "", ""),
        (&["whisper"], 2022, "Sep 2022", "", ""),
    ];

    let matched = FAMILY_TIMELINES
        .iter()
        .find(|(keys, _, _, _, _)| keys.iter().any(|k| hint.contains(k)));

    let (mut release_year, mut release_label, mut cutoff_en, mut cutoff_bm) =
        if let Some((_, yr, rel, cen, cbm)) = matched {
            (*yr, (*rel).to_owned(), (*cen).to_owned(), (*cbm).to_owned())
        } else if let Some((yr, mo)) = explicit_date {
            let lbl = if mo > 0 {
                format!("{} {yr}", short_month_name(mo))
            } else {
                yr.to_string()
            };
            (yr, lbl.clone(), format!("~{lbl}"), format!("~{lbl}"))
        } else if let Some((yr, mo)) = parse_iso_year_month(iso_date) {
            let lbl = if mo > 0 {
                format!("{} {yr}", short_month_name(mo))
            } else {
                yr.to_string()
            };
            (yr, lbl.clone(), format!("~{lbl}"), format!("~{lbl}"))
        } else {
            (0, String::new(), String::new(), String::new())
        };

    // Refine release month/year when the model filename carries an explicit newer date tag (e.g. Qwen3-2507).
    if let Some((eyr, emo)) = explicit_date
        && eyr >= release_year
        && release_year > 0
        && emo > 0
        && matched.is_some()
    {
        release_year = eyr;
        release_label = format!("{} {eyr}", short_month_name(emo));
    }

    if skip_cutoff {
        cutoff_en.clear();
        cutoff_bm.clear();
    }

    let recency_tier = classify_recency_tier(release_year);
    ModelTimelineInfo {
        release_year,
        release_label,
        cutoff_en,
        cutoff_bm,
        recency_tier,
    }
}

/// External read-only GGUF model discovered from Ollama (`~/.ollama/models`) or LM Studio
/// (`~/.lmstudio/models`), mounted directly with zero file copying.
#[derive(Debug, Clone)]
pub struct ExternalModelCandidate {
    pub display_name: String,
    pub path: PathBuf,
    pub mmproj_path: Option<PathBuf>,
    pub source: &'static str, // "ollama" | "lmstudio"
}

fn user_home_dir() -> PathBuf {
    env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir())
}

fn has_gguf_magic(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

/// Scans an Ollama models root (`<root>/manifests/` + `<root>/blobs/`) and resolves every GGUF
/// model manifest directly to its underlying `sha256-*` blob without copying any bytes.
pub fn scan_ollama_models_in_dir(ollama_root: &Path) -> Vec<ExternalModelCandidate> {
    let manifests_root = ollama_root.join("manifests");
    let blobs_root = ollama_root.join("blobs");
    if !manifests_root.is_dir() || !blobs_root.is_dir() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut stack: Vec<(PathBuf, Vec<String>, usize)> = vec![(manifests_root, Vec::new(), 0)];
    while let Some((dir, parts, depth)) = stack.pop() {
        if depth > 6 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let mut next_parts = parts.clone();
            next_parts.push(name.to_owned());
            if p.is_dir() {
                stack.push((p, next_parts, depth + 1));
            } else if p.is_file() && next_parts.len() >= 2 {
                let Ok(raw) = fs::read_to_string(&p) else {
                    continue;
                };
                let Ok(val) = parse_json(&raw) else {
                    continue;
                };
                let Some(layers) = val.get("layers").and_then(JsonValue::as_array) else {
                    continue;
                };
                let mut model_blob: Option<PathBuf> = None;
                let mut projector_blob: Option<PathBuf> = None;
                for layer in layers {
                    let mt = layer
                        .get("mediaType")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let Some(digest) = layer.get("digest").and_then(JsonValue::as_str) else {
                        continue;
                    };
                    let blob_name = digest.replace(':', "-");
                    if blob_name.contains('/') || blob_name.contains('\\') || blob_name.contains("..") {
                        continue;
                    }
                    let blob_path = blobs_root.join(&blob_name);
                    if !blob_path.is_file() {
                        continue;
                    }
                    if mt == "application/vnd.ollama.image.model" && has_gguf_magic(&blob_path) {
                        model_blob = Some(blob_path);
                    } else if mt == "application/vnd.ollama.image.projector"
                        && has_gguf_magic(&blob_path)
                    {
                        projector_blob = Some(blob_path);
                    }
                }
                let Some(blob) = model_blob else {
                    continue;
                };
                let tag = next_parts.last().cloned().unwrap_or_else(|| "latest".to_owned());
                let model_name = next_parts[next_parts.len() - 2].clone();
                let namespace = if next_parts.len() >= 3 {
                    next_parts[next_parts.len() - 3].as_str()
                } else {
                    "library"
                };
                let display_name = if namespace.eq_ignore_ascii_case("library") {
                    format!("{model_name}:{tag}")
                } else {
                    format!("{namespace}/{model_name}:{tag}")
                };
                out.push(ExternalModelCandidate {
                    display_name,
                    path: blob,
                    mmproj_path: projector_blob,
                    source: "ollama",
                });
            }
        }
    }
    out.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    out
}

/// Recursively scans an LM Studio models directory (`~/.lmstudio/models` or `LMSTUDIO_MODELS_DIR`)
/// for `.gguf` checkpoints without copying or modifying any files.
pub fn scan_lmstudio_models_in_dir(lms_root: &Path) -> Vec<ExternalModelCandidate> {
    if !lms_root.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = vec![(lms_root.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        if depth > 5 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push((p, depth + 1));
            } else if p.is_file() {
                let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
                    continue;
                };
                if !ext.eq_ignore_ascii_case("gguf") {
                    continue;
                }
                let filename = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model.gguf");
                if is_mmproj_filename(filename) || is_secondary_gguf_shard(&p) {
                    continue;
                }
                let display_name = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(filename)
                    .to_owned();
                let mmproj_path = find_companion_mmproj(&p);
                out.push(ExternalModelCandidate {
                    display_name,
                    path: p,
                    mmproj_path,
                    source: "lmstudio",
                });
            }
        }
    }
    out.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    out
}

/// Auto-discovers read-only GGUF libraries installed by Ollama (`OLLAMA_MODELS` / `~/.ollama/models`)
/// and LM Studio (`LMSTUDIO_MODELS_DIR` / `~/.lmstudio/models` / `~/.cache/lm-studio/models`).
pub fn discover_external_gguf_models() -> Vec<ExternalModelCandidate> {
    let mut out = Vec::new();
    let home = user_home_dir();

    let ollama_root = env::var("OLLAMA_MODELS")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".ollama").join("models"));
    out.extend(scan_ollama_models_in_dir(&ollama_root));

    let mut lms_roots = Vec::new();
    if let Ok(custom) = env::var("LMSTUDIO_MODELS_DIR")
        && !custom.trim().is_empty()
    {
        lms_roots.push(PathBuf::from(custom.trim()));
    } else {
        lms_roots.push(home.join(".lmstudio").join("models"));
        lms_roots.push(home.join(".cache").join("lm-studio").join("models"));
    }
    for root in lms_roots {
        out.extend(scan_lmstudio_models_in_dir(&root));
    }

    out
}

pub(crate) fn inspect_model_candidate(
    path: &Path,
    override_name: Option<&str>,
    override_mmproj: Option<PathBuf>,
    managed: bool,
    source: &'static str,
    hw: &HardwareProfile,
) -> Option<LocalModelInfo> {
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_owned();
    let single_file_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let path_str = path.to_string_lossy().into_owned();
    let is_audio_model = is_qwen3_asr_filename_hint(&filename);
    let mmproj = override_mmproj.or_else(|| find_companion_mmproj(path));
    let has_vision = mmproj.is_some() && !is_audio_model;
    let mmproj_size_bytes = mmproj
        .as_ref()
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);
    let mmproj_path = mmproj.map(|p| p.to_string_lossy().into_owned());
    let catalog_id = CURATED_MODELS
        .iter()
        .find(|c| c.filename.eq_ignore_ascii_case(&filename))
        .map(|c| c.id);

    if let Ok(index) = GgufIndex::from_file(path, &ParseOptions::default()) {
        let size_bytes = index.file_size.unwrap_or(single_file_bytes);
        let shard_count = index.shard_count();
        let layout = ModelLayout::from_gguf(&index);
        if layout.arch.architecture.eq_ignore_ascii_case("clip") {
            return None;
        }
        let plan = plan_execution(&layout, hw, &SchedulerConfig::default());
        let name = override_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                layout
                    .arch
                    .model_name
                    .clone()
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or_else(|| filename.clone());
        let is_moe = layout.layers.iter().any(|l| l.has_moe_experts());
        let is_auxiliary_draft = is_auxiliary_draft_arch(&layout.arch.architecture)
            || index.tensor("token_embd.weight").is_none();
        let base_model_name = index
            .get_str("general.base_model.0.name")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let is_embedding_only = !is_auxiliary_draft
            && !is_audio_model
            && (layout.arch.is_bidirectional_embedding()
                || is_embedding_only_model(&name, &layout.arch.architecture));
        let recommended_profile = recommend_profile(size_bytes, hw);
        let strategy = if is_auxiliary_draft {
            "Draft Adapter".to_owned()
        } else if is_audio_model {
            "2026 Voice STT".to_owned()
        } else {
            plan.strategy.to_string()
        };
        let lang_badge = if is_auxiliary_draft {
            "Auxiliary Speculative Draft Head • Not Standalone"
        } else {
            infer_language_capability(&name, &layout.arch.architecture, size_bytes)
        };
        let header_url = index
            .get_str("general.url")
            .or_else(|| index.get_str("general.source.url"))
            .or_else(|| index.get_str("general.repo_url"))
            .or_else(|| index.get_str("general.base_model.0.repo_url"))
            .unwrap_or("");
        let timeline = infer_model_timeline(
            &name,
            &filename,
            &layout.arch.architecture,
            header_url,
            "",
            is_embedding_only || is_auxiliary_draft || is_audio_model,
        );
        Some(LocalModelInfo {
            name,
            filename,
            path: path_str,
            size_bytes,
            architecture: layout.arch.architecture,
            layers: layout.layers.len(),
            shard_count,
            is_moe,
            has_vision,
            is_embedding_only,
            is_audio_only: is_audio_model,
            is_auxiliary_draft,
            base_model_name,
            mmproj_path,
            mmproj_size_bytes,
            managed,
            source,
            catalog_id,
            strategy,
            recommended_profile,
            lang_badge,
            timeline,
        })
    } else {
        let shards = discover_gguf_shards(path);
        let shard_count = shards.len().max(1);
        let size_bytes: u64 = shards
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum::<u64>()
            .max(single_file_bytes);
        let display_name = override_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| filename.clone());
        let is_auxiliary_draft = is_auxiliary_draft_filename(&filename);
        let is_embedding_only =
            !is_auxiliary_draft && !is_audio_model && is_embedding_only_model(&display_name, "gguf");
        let recommended_profile = recommend_profile(size_bytes, hw);
        let strategy = if is_auxiliary_draft {
            "Draft Adapter".to_owned()
        } else if is_audio_model {
            "2026 Voice STT".to_owned()
        } else {
            "Auto-3-Tier".to_owned()
        };
        let lang_badge = if is_auxiliary_draft {
            "Auxiliary Speculative Draft Head • Not Standalone"
        } else {
            infer_language_capability(&display_name, "gguf", size_bytes)
        };
        let timeline = infer_model_timeline(
            &display_name,
            &filename,
            "gguf",
            "",
            "",
            is_embedding_only || is_auxiliary_draft || is_audio_model,
        );
        Some(LocalModelInfo {
            name: display_name,
            filename,
            path: path_str,
            size_bytes,
            architecture: "gguf".to_owned(),
            layers: 0,
            shard_count,
            is_moe: false,
            has_vision,
            is_embedding_only,
            is_audio_only: is_audio_model,
            is_auxiliary_draft,
            base_model_name: None,
            mmproj_path,
            mmproj_size_bytes,
            managed,
            source,
            catalog_id,
            strategy,
            recommended_profile,
            lang_badge,
            timeline,
        })
    }
}

/// Scans `models_dir()`, the current working directory, and zero-copy external Ollama / LM Studio
/// libraries for `.gguf` files, inspecting each file's GGUF header without loading tensor weights.
pub fn scan_local_models(hw: &HardwareProfile) -> Vec<LocalModelInfo> {
    let managed_dir = models_dir();
    let canonical_managed = fs::canonicalize(&managed_dir).unwrap_or_else(|_| managed_dir.clone());
    let mut dirs = vec![managed_dir];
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
            let managed = canonical.starts_with(&canonical_managed);
            seen_paths.push(canonical);
            let source = if managed { "cipanion" } else { "local" };
            if let Some(info) = inspect_model_candidate(&path, None, None, managed, source, hw) {
                out.push(info);
            }
        }
    }

    for ext in discover_external_gguf_models() {
        let canonical = fs::canonicalize(&ext.path).unwrap_or_else(|_| ext.path.clone());
        if seen_paths.contains(&canonical) {
            continue;
        }
        seen_paths.push(canonical);
        let override_name = if ext.source == "ollama" {
            Some(ext.display_name.as_str())
        } else {
            None
        };
        if let Some(info) = inspect_model_candidate(
            &ext.path,
            override_name,
            ext.mmproj_path,
            false,
            ext.source,
            hw,
        ) {
            out.push(info);
        }
    }

    out.sort_by_key(|a| a.size_bytes);
    out
}

/// Resolves a model target (full path, filename, stem, `:latest` tag, or curated catalog ID)
/// to its canonical primary file and all managed disk files that would be removed during offload
/// (primary GGUF + any split shards + exclusive companion `mmproj.gguf` + stale `.part` files).
///
/// Strictly restricts resolution to regular `.gguf` files inside `models_dir()` so external
/// user directories can never be modified or deleted via path traversal.
pub fn resolve_managed_model_files(
    target: &str,
) -> std::result::Result<(PathBuf, Vec<PathBuf>, Option<&'static str>), String> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err("missing model `path` or `name` to offload".to_owned());
    }

    let managed_dir = models_dir();
    let canonical_root = fs::canonicalize(&managed_dir)
        .map_err(|e| format!("failed to resolve models directory: {e}"))?;

    let stripped = trimmed.strip_suffix(":latest").unwrap_or(trimmed);

    // 1. Direct path match, catalog match, filename match, or stem match inside `models_dir()`.
    let direct_path = PathBuf::from(trimmed);
    let candidate = if direct_path.is_file() {
        direct_path
    } else if let Some(cat) = CURATED_MODELS
        .iter()
        .find(|c| c.id.eq_ignore_ascii_case(stripped) || c.name.eq_ignore_ascii_case(stripped))
        && managed_dir.join(cat.filename).is_file()
    {
        managed_dir.join(cat.filename)
    } else if managed_dir.join(stripped).is_file() {
        managed_dir.join(stripped)
    } else if managed_dir.join(format!("{stripped}.gguf")).is_file() {
        managed_dir.join(format!("{stripped}.gguf"))
    } else {
        // Case-insensitive scan inside `models_dir()` by filename or stem.
        let mut found = None;
        if let Ok(entries) = fs::read_dir(&managed_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !fname.to_ascii_lowercase().ends_with(".gguf") || is_mmproj_filename(fname) {
                    continue;
                }
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or(fname);
                if fname.eq_ignore_ascii_case(stripped) || stem.eq_ignore_ascii_case(stripped) {
                    found = Some(p);
                    break;
                }
            }
        }
        found.ok_or_else(|| format!("local model not found in models directory: {trimmed}"))?
    };

    let canonical_primary = fs::canonicalize(&candidate)
        .map_err(|e| format!("failed to resolve model path: {e}"))?;
    if !canonical_primary.starts_with(&canonical_root) {
        return Err(
            "refusing to delete file outside Cipanion models directory (~/.cipanion/models)"
                .to_owned(),
        );
    }
    if !canonical_primary.is_file() {
        return Err("target path is not a regular file".to_owned());
    }
    let fname_lower = canonical_primary
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let is_gguf_or_whisper =
        fname_lower.ends_with(".gguf") || crate::audio::is_whisper_model_filename(&fname_lower);
    if !is_gguf_or_whisper {
        return Err("only .gguf and Whisper .bin model files can be offloaded".to_owned());
    }

    let primary_name = canonical_primary
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_owned();
    let catalog_id = CURATED_MODELS
        .iter()
        .find(|c| c.filename.eq_ignore_ascii_case(&primary_name))
        .map(|c| c.id);

    let mut files_to_remove: Vec<PathBuf> = Vec::new();
    let push_managed = |files: &mut Vec<PathBuf>, p: PathBuf| {
        let canon = fs::canonicalize(&p).unwrap_or(p);
        if canon.starts_with(&canonical_root) && canon.is_file() && !files.contains(&canon) {
            files.push(canon);
        }
    };

    // Include all split shards when offloading a multi-shard split GGUF.
    let shards = discover_gguf_shards(&canonical_primary);
    for shard in shards {
        push_managed(&mut files_to_remove, shard);
    }

    // Include companion vision projector (`mmproj.gguf`) ONLY if no other model in `models_dir()`
    // references the same `mmproj.gguf` file.
    if let Some(mmproj) = find_companion_mmproj(&canonical_primary)
        && let Ok(canon_mm) = fs::canonicalize(&mmproj)
        && canon_mm.starts_with(&canonical_root)
    {
        let mut shared_by_other = false;
        if let Ok(entries) = fs::read_dir(&managed_dir) {
            for entry in entries.flatten() {
                let other = entry.path();
                if !other.is_file() {
                    continue;
                }
                let Some(fname) = other.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !fname.to_ascii_lowercase().ends_with(".gguf")
                    || is_mmproj_filename(fname)
                    || is_secondary_gguf_shard(&other)
                {
                    continue;
                }
                let canon_other = fs::canonicalize(&other).unwrap_or(other);
                if files_to_remove.contains(&canon_other) {
                    continue;
                }
                if let Some(other_mm) = find_companion_mmproj(&canon_other)
                    && let Ok(canon_other_mm) = fs::canonicalize(&other_mm)
                    && canon_other_mm == canon_mm
                {
                    shared_by_other = true;
                    break;
                }
            }
        }
        if !shared_by_other {
            push_managed(&mut files_to_remove, canon_mm);
        }
    }

    // Include any stale `.part` file for the files being removed.
    let mut parts = Vec::new();
    for f in &files_to_remove {
        if let Some(fname) = f.file_name().and_then(|s| s.to_str())
            && let Some(parent) = f.parent()
        {
            let part = parent.join(format!("{fname}.part"));
            if part.is_file() {
                parts.push(part);
            }
        }
    }
    for part in parts {
        push_managed(&mut files_to_remove, part);
    }

    Ok((canonical_primary, files_to_remove, catalog_id))
}

/// Removes a managed local GGUF model (including all split shards and exclusive companion
/// `mmproj.gguf`) from `~/.cipanion/models` to reclaim SSD space. Curated catalog models remain
/// immediately re-downloadable in 1 click from the Model Hub.
pub fn offload_local_model(target: &str) -> std::result::Result<OffloadReport, String> {
    let (primary_path, files, catalog_id) = resolve_managed_model_files(target)?;
    let mut removed_files = Vec::with_capacity(files.len());
    let mut freed_bytes = 0u64;

    for file in files {
        let len = fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        let name = file
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_owned();
        fs::remove_file(&file)
            .map_err(|e| format!("failed to remove `{name}` from disk: {e}"))?;
        freed_bytes = freed_bytes.saturating_add(len);
        removed_files.push(name);
    }

    Ok(OffloadReport {
        primary_path,
        removed_files,
        freed_bytes,
        catalog_id,
    })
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

/// Thread-safe background model downloader using OS `curl` with `.part` cleanup, atomic rename,
/// and cooperative mid-transfer cancellation.
#[derive(Clone, Default)]
pub struct DownloadManager {
    state: Arc<Mutex<DownloadProgress>>,
    cancelled: Arc<AtomicBool>,
}

impl DownloadManager {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(DownloadProgress {
                status: "idle".to_owned(),
                ..DownloadProgress::default()
            })),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Requests cancellation of an in-flight download, killing `curl` and cleaning up `.part` files.
    /// Returns `true` if an active download was signaled to cancel.
    pub fn cancel_download(&self) -> bool {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !guard.active {
            if !guard.part_path.is_empty() {
                let _ = fs::remove_file(&guard.part_path);
                guard.part_path.clear();
            }
            if guard.status == "error" {
                guard.status = "idle".to_owned();
                guard.error = None;
            }
            return false;
        }
        self.cancelled.store(true, Ordering::SeqCst);
        guard.status = "cancelling".to_owned();
        true
    }

    /// Returns `true` if a background download is actively targeting `path`.
    pub fn is_downloading_path(&self, path: &Path) -> bool {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !guard.active || guard.dest_path.is_empty() {
            return false;
        }
        let dest = Path::new(&guard.dest_path);
        dest == path
            || fs::canonicalize(dest)
                .ok()
                .zip(fs::canonicalize(path).ok())
                .is_some_and(|(a, b)| a == b)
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

    /// Returns `true` if a basename is a supported model download (`.gguf` or Whisper `.bin`).
    pub(crate) fn is_supported_download_filename(filename: &str) -> bool {
        let Some(base) = Path::new(filename).file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        if base != filename {
            return false;
        }
        base.to_ascii_lowercase().ends_with(".gguf")
            || crate::audio::is_whisper_model_filename(base)
    }

    /// Starts downloading a model `.gguf` (or Whisper `.bin`) and an optional companion vision projector `mmproj.gguf`
    /// sequentially under one unified progress bar.
    pub fn start_download_pair(
        &self,
        model_id: &str,
        filename: &str,
        url: &str,
        expected_bytes: u64,
        companion: Option<(&str, &str, u64)>,
    ) -> std::result::Result<PathBuf, String> {
        self.start_download_pair_verified(
            model_id,
            filename,
            url,
            expected_bytes,
            None,
            companion.map(|(f, u, b)| (f, u, b, None)),
        )
    }

    /// Starts downloading a model `.gguf` (or Whisper `.bin`) and an optional companion `mmproj.gguf`,
    /// verifying each completed download against an optional expected SHA-256 hex digest before finalizing.
    pub fn start_download_pair_verified(
        &self,
        model_id: &str,
        filename: &str,
        url: &str,
        expected_bytes: u64,
        expected_sha256: Option<&str>,
        companion: Option<(&str, &str, u64, Option<&str>)>,
    ) -> std::result::Result<PathBuf, String> {
        let safe_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| Self::is_supported_download_filename(s))
            .ok_or_else(|| "filename must end with .gguf or be a Whisper .bin model".to_owned())?
            .to_owned();

        let normalize_sha = |opt: Option<&str>| -> std::result::Result<Option<String>, String> {
            match opt.map(str::trim).filter(|s| !s.is_empty()) {
                None => Ok(None),
                Some(s) if crate::rag::is_valid_sha256_hex(s) => Ok(Some(s.to_ascii_lowercase())),
                Some(_) => Err("expected SHA-256 digest must be 64 hexadecimal characters".to_owned()),
            }
        };
        let main_sha = normalize_sha(expected_sha256)?;

        let dir = models_dir();
        let dest = dir.join(&safe_name);
        let part = dir.join(format!("{safe_name}.part"));

        let mut queue: Vec<(String, String, PathBuf, PathBuf, Option<String>)> = Vec::new();
        if !dest.is_file() {
            queue.push((safe_name.clone(), url.to_owned(), dest.clone(), part.clone(), main_sha));
        }
        let mut total_expected = if dest.is_file() { 0 } else { expected_bytes };

        if let Some((mm_file, mm_url, mm_bytes, mm_sha_raw)) = companion {
            let safe_mm = Path::new(mm_file)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| s.ends_with(".gguf"))
                .ok_or_else(|| "mmproj filename must end with .gguf".to_owned())?
                .to_owned();
            let mm_sha = normalize_sha(mm_sha_raw)?;
            let mm_dest = dir.join(&safe_mm);
            let mm_part = dir.join(format!("{safe_mm}.part"));
            if !mm_dest.is_file() {
                queue.push((safe_mm, mm_url.to_owned(), mm_dest, mm_part, mm_sha));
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
            self.cancelled.store(false, Ordering::SeqCst);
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
        let cancel_cl = Arc::clone(&self.cancelled);
        thread::spawn(move || {
            let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
            let total_steps = queue.len();
            let mut base_bytes = 0u64;

            for (idx, (step_name, step_url, step_dest, step_part, step_sha256)) in
                queue.into_iter().enumerate()
            {
                if cancel_cl.load(Ordering::SeqCst) {
                    let _ = fs::remove_file(&step_part);
                    let mut guard = state_cl
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.active = false;
                    guard.downloaded_bytes = 0;
                    guard.part_path.clear();
                    guard.status = "cancelled".to_owned();
                    guard.error = None;
                    return;
                }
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

                const MAX_CURL_ATTEMPTS: usize = 6;
                let mut step_done = false;
                for attempt in 1..=MAX_CURL_ATTEMPTS {
                    if cancel_cl.load(Ordering::SeqCst) {
                        let _ = fs::remove_file(&step_part);
                        let mut guard = state_cl
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard.active = false;
                        guard.downloaded_bytes = 0;
                        guard.part_path.clear();
                        guard.status = "cancelled".to_owned();
                        guard.error = None;
                        return;
                    }

                    let has_partial = fs::metadata(&step_part)
                        .map(|m| m.len() > 0)
                        .unwrap_or(false);
                    let mut cmd = Command::new(curl_bin);
                    crate::configure_silent_command(&mut cmd);
                    cmd.args([
                        "-fL",
                        "--connect-timeout",
                        "20",
                        "--speed-limit",
                        "1024",
                        "--speed-time",
                        "30",
                        "--retry",
                        "2",
                        "--retry-delay",
                        "2",
                    ]);
                    if has_partial {
                        cmd.args(["-C", "-"]);
                    }
                    cmd.arg("-o").arg(&step_part).arg(&step_url);

                    let mut child = match cmd.spawn() {
                        Ok(c) => c,
                        Err(e) => {
                            let mut guard = state_cl
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            guard.active = false;
                            guard.status = "error".to_owned();
                            guard.error = Some(format!("failed to spawn curl: {e}"));
                            return;
                        }
                    };

                    let exit_status = loop {
                        if cancel_cl.load(Ordering::SeqCst) {
                            let _ = child.kill();
                            let _ = child.wait();
                            let _ = fs::remove_file(&step_part);
                            let mut guard = state_cl
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            guard.active = false;
                            guard.downloaded_bytes = 0;
                            guard.part_path.clear();
                            guard.status = "cancelled".to_owned();
                            guard.error = None;
                            return;
                        }
                        match child.try_wait() {
                            Ok(Some(st)) => break Ok(st),
                            Ok(None) => thread::sleep(Duration::from_millis(100)),
                            Err(e) => break Err(e),
                        }
                    };

                    match exit_status {
                        Ok(s) if s.success() => {
                            let final_len = fs::metadata(&step_part).map(|m| m.len()).unwrap_or(0);
                            if step_sha256.is_some() {
                                let mut guard = state_cl
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                guard.status = "verifying".to_owned();
                            }
                            if let Err(msg) = verify_downloaded_file_sha256(
                                &step_part,
                                step_sha256.as_deref(),
                                &step_name,
                            ) {
                                let mut guard = state_cl
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                guard.active = false;
                                guard.downloaded_bytes = 0;
                                guard.part_path.clear();
                                guard.status = "error".to_owned();
                                guard.error = Some(msg);
                                return;
                            }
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
                            step_done = true;
                            break;
                        }
                        Ok(s) => {
                            let code = s.code();
                            // Range errors (33) or HTTP 4xx/416 (22) cannot safely resume from the existing .part file.
                            if matches!(code, Some(22) | Some(33)) {
                                let _ = fs::remove_file(&step_part);
                            }
                            if attempt < MAX_CURL_ATTEMPTS {
                                let wait_ticks = attempt.min(4) * 10;
                                for _ in 0..wait_ticks {
                                    if cancel_cl.load(Ordering::SeqCst) {
                                        let _ = fs::remove_file(&step_part);
                                        let mut guard = state_cl
                                            .lock()
                                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                                        guard.active = false;
                                        guard.downloaded_bytes = 0;
                                        guard.part_path.clear();
                                        guard.status = "cancelled".to_owned();
                                        guard.error = None;
                                        return;
                                    }
                                    thread::sleep(Duration::from_millis(100));
                                }
                                continue;
                            }
                            let mut guard = state_cl
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            guard.active = false;
                            guard.part_path.clear();
                            guard.status = "error".to_owned();
                            guard.error = Some(format!(
                                "curl exited with status {s} on {step_name} after {MAX_CURL_ATTEMPTS} attempts"
                            ));
                            return;
                        }
                        Err(e) => {
                            if attempt < MAX_CURL_ATTEMPTS {
                                thread::sleep(Duration::from_secs(1));
                                continue;
                            }
                            let mut guard = state_cl
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            guard.active = false;
                            guard.part_path.clear();
                            guard.status = "error".to_owned();
                            guard.error = Some(format!("failed waiting on curl: {e}"));
                            return;
                        }
                    }
                }
                if !step_done {
                    return;
                }
            }

            let mut guard = state_cl
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.active = false;
            guard.part_path.clear();
            guard.completed_base_bytes = base_bytes;
            guard.downloaded_bytes = base_bytes;
            if guard.total_bytes < base_bytes {
                guard.total_bytes = base_bytes;
            }
            guard.status = "completed".to_owned();
        });

        Ok(dest)
    }

    /// Returns a cloned live snapshot of current download progress (polling `.part` file size).
    pub fn snapshot(&self) -> DownloadProgress {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.active && !guard.part_path.is_empty() {
            if let Ok(meta) = fs::metadata(&guard.part_path) {
                guard.downloaded_bytes = guard.completed_base_bytes.saturating_add(meta.len());
            }
        }
        guard.clone()
    }

    /// Returns a live snapshot of current download progress (polling `.part` file size on disk).
    pub fn snapshot_json(&self) -> String {
        let guard = self.snapshot();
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

/// Computes total disk bytes occupied by `.gguf` and `.part` files inside `models_dir()`.
pub fn managed_models_disk_bytes() -> u64 {
    let dir = models_dir();
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".gguf")
            || lower.ends_with(".gguf.part")
            || crate::audio::is_whisper_model_filename(&lower)
            || lower.ends_with(".bin.part")
        {
            total = total.saturating_add(fs::metadata(&p).map(|m| m.len()).unwrap_or(0));
        }
    }
    total
}

/// Serializes the full local models list + curated catalog with live hardware fit badges.
pub fn format_models_hub_json(hw: &HardwareProfile, downloader: &DownloadManager) -> String {
    let dir = models_dir();
    let local = scan_local_models(hw);
    let total_disk_bytes = managed_models_disk_bytes();

    let local_json = local
        .iter()
        .map(|m| {
            let (_fit_badge, fit_level, _rec_prof, mut fit_warning) =
                evaluate_hardware_fit(m.size_bytes, hw);
            if m.is_auxiliary_draft {
                fit_warning = match m.base_model_name.as_deref() {
                    Some(base) => format!(
                        "Auxiliary draft head ({}) for {base} — cannot be loaded standalone. Download the full base model to chat, or Offload to free disk space.",
                        m.architecture
                    ),
                    None => format!(
                        "Auxiliary draft head ({}) — cannot be loaded standalone. Download the full base model to chat, or Offload to free disk space.",
                        m.architecture
                    ),
                };
            }
            let base_json = m
                .base_model_name
                .as_deref()
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            let mm_json = m
                .mmproj_path
                .as_deref()
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            let cat_json = m
                .catalog_id
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            format!(
                r#"{{"name":{},"filename":{},"path":{},"size_bytes":{},"architecture":{},"layers":{},"shard_count":{},"is_moe":{},"has_vision":{},"is_embedding_only":{},"is_audio_only":{},"is_auxiliary_draft":{},"base_model_name":{base_json},"mmproj_path":{mm_json},"mmproj_size_bytes":{},"managed":{},"source":{},"catalog_id":{cat_json},"strategy":{},"recommended_profile":{},"lang_badge":{},"fit_level":{},"fit_warning":{},"release_year":{},"release_label":{},"cutoff_en":{},"cutoff_bm":{},"recency_tier":{}}}"#,
                json_string(&m.name),
                json_string(&m.filename),
                json_string(&m.path),
                m.size_bytes,
                json_string(&m.architecture),
                m.layers,
                m.shard_count,
                m.is_moe,
                m.has_vision,
                m.is_embedding_only,
                m.is_audio_only,
                m.is_auxiliary_draft,
                m.mmproj_size_bytes,
                m.managed,
                json_string(m.source),
                json_string(&m.strategy),
                json_string(m.recommended_profile),
                json_string(m.lang_badge),
                json_string(fit_level),
                json_string(&fit_warning),
                m.timeline.release_year,
                json_string(&m.timeline.release_label),
                json_string(&m.timeline.cutoff_en),
                json_string(&m.timeline.cutoff_bm),
                json_string(m.timeline.recency_tier),
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let mut catalog_entries: Vec<(i32, u64, String)> = CURATED_MODELS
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

            let fit_tier = match fit_level {
                "optimal" => 600,
                "good" => 480,
                "eco_stream" => 150,
                _ => -200,
            };
            let size_gib = (c.size_bytes as f64) / (GIB as f64);
            let power_bonus = if fit_level == "optimal" || fit_level == "good" {
                ((size_gib.max(0.1).ln() * 75.0) + 180.0).clamp(0.0, 320.0) as i32
            } else {
                ((size_gib.max(0.1).ln() * 15.0) + 25.0).clamp(0.0, 60.0) as i32
            };
            let moe_bonus = if c.architecture.contains("moe") || c.name.to_ascii_lowercase().contains("moe") {
                25
            } else {
                0
            };
            let embed_penalty = if c.category == "embedding" || c.category == "audio" {
                -300
            } else {
                0
            };
            let rank_score = fit_tier + power_bonus + moe_bonus + embed_penalty;

            let timeline = infer_model_timeline(
                c.name,
                c.filename,
                c.architecture,
                c.url,
                "",
                c.category == "embedding" || c.category == "audio",
            );

            let item_json = format!(
                r#"{{"id":{},"name":{},"filename":{},"category":{},"architecture":{},"params":{},"quant":{},"size_bytes":{},"mmproj_size_bytes":{},"has_vision":{},"url":{},"tier_en":{},"tier_bm":{},"lang_badge":{},"installed":{},"main_installed":{},"mmproj_installed":{},"local_path":{},"fit_badge":{},"fit_level":{},"fit_warning":{},"recommended_profile":{},"release_year":{},"release_label":{},"cutoff_en":{},"cutoff_bm":{},"recency_tier":{}}}"#,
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
                timeline.release_year,
                json_string(&timeline.release_label),
                json_string(&timeline.cutoff_en),
                json_string(&timeline.cutoff_bm),
                json_string(timeline.recency_tier),
            );
            (rank_score, c.size_bytes, item_json)
        })
        .collect();
    catalog_entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let catalog_json = catalog_entries
        .into_iter()
        .map(|(_, _, j)| j)
        .collect::<Vec<_>>()
        .join(",");

    format!(
        r#"{{"models_dir":{},"total_disk_bytes":{total_disk_bytes},"local_models":[{}],"catalog":[{}],"download":{}}}"#,
        json_string(&dir.to_string_lossy()),
        local_json,
        catalog_json,
        downloader.snapshot_json()
    )
}

/// Verifies a completed temporary download against an optional expected SHA-256 hex digest,
/// removing the `.part` file immediately if tampering or corruption is detected.
pub(crate) fn verify_downloaded_file_sha256(
    part_path: &Path,
    expected_sha256: Option<&str>,
    filename: &str,
) -> std::result::Result<(), String> {
    let Some(expected) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let actual = crate::rag::sha256_file_hex(part_path)
        .map_err(|e| format!("failed to verify SHA-256 for {filename}: {e}"))?;
    if !actual.eq_ignore_ascii_case(expected) {
        let _ = fs::remove_file(part_path);
        return Err(format!(
            "SHA-256 checksum mismatch for {filename} (expected {expected}, got {actual}; downloaded file rejected for safety)"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod embedding_guard_tests {
    use super::is_embedding_only_model;

    #[test]
    fn detects_embedding_models_without_false_positives_on_chat_llms() {
        assert!(is_embedding_only_model("Embeddinggemma 300m", "gemma-embedding"));
        assert!(is_embedding_only_model("embeddinggemma-2-Q8_0.gguf", "gemma-embedding2"));
        assert!(is_embedding_only_model("Qwen3-Embedding-0.6B-Q8_0.gguf", "qwen3"));
        assert!(is_embedding_only_model("nomic-embed-text-v1.5.gguf", "nomic-bert"));
        assert!(is_embedding_only_model("bge-m3-Q8_0.gguf", "bert"));

        assert!(!is_embedding_only_model("Qwen3-8B-Instruct-Q4_K_M.gguf", "qwen3"));
        assert!(!is_embedding_only_model("gemma-3-4b-it-Q4_K_M.gguf", "gemma3"));
        assert!(!is_embedding_only_model("Llama-3.2-3B-Instruct.gguf", "llama"));
    }

    #[test]
    fn allows_gguf_and_whisper_bin_download_filenames_only() {
        use super::DownloadManager;

        assert!(DownloadManager::is_supported_download_filename("Qwen3.5-4B-Q4_K_M.gguf"));
        assert!(DownloadManager::is_supported_download_filename("ggml-tiny-q5_1.bin"));
        assert!(DownloadManager::is_supported_download_filename("ggml-base-q5_1.bin"));
        assert!(DownloadManager::is_supported_download_filename("ggml-small-q5_1.bin"));
        assert!(DownloadManager::is_supported_download_filename("ggml-large-v3-turbo-q5_0.bin"));

        assert!(!DownloadManager::is_supported_download_filename("payload.exe"));
        assert!(!DownloadManager::is_supported_download_filename("random.bin"));
        assert!(!DownloadManager::is_supported_download_filename("ggml-small.bin.part"));
        assert!(!DownloadManager::is_supported_download_filename("../ggml-small-q5_1.bin"));
    }

    #[test]
    fn infers_model_release_year_cutoff_and_recency_dynamically() {
        use super::infer_model_timeline;

        let qwen35 = infer_model_timeline("Qwen3.5-9B", "Qwen3.5-9B-Q4_K_M.gguf", "qwen35", "", "", false);
        assert_eq!(qwen35.release_year, 2026);
        assert_eq!(qwen35.recency_tier, "latest");
        assert!(!qwen35.cutoff_en.is_empty());

        let llama31 = infer_model_timeline("Meta Llama 3.1 8B Instruct", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "llama", "", "", false);
        assert_eq!(llama31.release_year, 2024);
        assert_eq!(llama31.recency_tier, "older");
        assert_eq!(llama31.cutoff_en, "~Dec 2023");

        let olmoe = infer_model_timeline("OLMoE 1B 7B 0924 Instruct", "OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf", "olmoe", "", "", false);
        assert_eq!(olmoe.release_year, 2024);
        assert_eq!(olmoe.release_label, "Sep 2024");
        assert_eq!(olmoe.recency_tier, "older");

        let whisper = infer_model_timeline("Whisper Small STT", "ggml-small-q5_1.bin", "whisper", "", "", true);
        assert_eq!(whisper.release_year, 2022);
        assert!(whisper.cutoff_en.is_empty());

        let unknown_hf = infer_model_timeline("Custom-NextGen-Model", "Custom-NextGen-Q4_K_M.gguf", "custom", "", "2026-11-28T10:00:00.000Z", false);
        assert_eq!(unknown_hf.release_year, 2026);
        assert_eq!(unknown_hf.release_label, "Nov 2026");
        assert_eq!(unknown_hf.recency_tier, "latest");
    }

    #[test]
    fn verify_downloaded_file_sha256_accepts_match_and_deletes_tampered_part() {
        use super::verify_downloaded_file_sha256;
        use std::fs;
        let dir = std::env::temp_dir().join(format!(
            "cip_dl_sha_{}",
            crate::rag::generate_studio_id("dl")
        ));
        let _ = fs::create_dir_all(&dir);
        let part = dir.join("model.gguf.part");
        fs::write(&part, b"clean-gguf-payload").unwrap();
        let good_sha = crate::rag::sha256_hex(b"clean-gguf-payload");

        // None skips verification cleanly; matching digest succeeds and preserves file.
        assert!(verify_downloaded_file_sha256(&part, None, "model.gguf").is_ok());
        assert!(
            verify_downloaded_file_sha256(&part, Some(&good_sha.to_ascii_uppercase()), "model.gguf")
                .is_ok()
        );
        assert!(part.exists());

        // Mismatched digest deletes the staged .part file and rejects it.
        let wrong_sha = "0".repeat(64);
        let err = verify_downloaded_file_sha256(&part, Some(&wrong_sha), "model.gguf")
            .unwrap_err();
        assert!(err.contains("SHA-256 checksum mismatch"));
        assert!(!part.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
