//! Hardware Auto-Profiler → Smart Quant, Context & Model Advisor.
//!
//! Analyzes live host CPU/RAM/GPU/VRAM capabilities, recommends the fastest 1–2 standalone models
//! and optimal KV-cache precision (`TurboQuant` / `Fp8` / `F16`) for both entry-level laptops and
//! multi-GPU / HPC workstations, and isolates auxiliary draft heads (`DFlash` / `EAGLE` / `Medusa`)
//! so users never accidentally load a draft head as a primary chat model.

use cipanion_compute::KvCachePrecision;
use cipanion_scheduler::HardwareProfile;

use crate::json::json_string;
use crate::model_hub::{CURATED_MODELS, CatalogModel, LocalModelInfo, scan_local_models};
use crate::session::RuntimeProfile;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Host hardware tier classification used by the Smart Quant & Context Advisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTier {
    /// Entry-level GPU-less machine with <= 8 GiB system RAM.
    UltraLiteEdge,
    /// Laptop or compact desktop with <= 4 GiB VRAM or <= 16 GiB CPU-only RAM.
    LowSpecLaptop,
    /// Mainstream 6–10 GiB discrete GPU (e.g. RTX 3050 6GB / RTX 4060 8GB) or 16–24 GiB unified memory.
    MidRangeGpu,
    /// High-end 12–24 GiB GPU (e.g. RTX 3090 / 4090) or 32–64 GiB unified memory.
    EnthusiastGpu,
    /// Multi-GPU workstation or server with > 24 GiB VRAM or >= 96 GiB RAM.
    WorkstationHpc,
}

impl HardwareTier {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UltraLiteEdge => "ultra_lite_edge",
            Self::LowSpecLaptop => "low_spec_laptop",
            Self::MidRangeGpu => "mid_range_gpu",
            Self::EnthusiastGpu => "enthusiast_gpu",
            Self::WorkstationHpc => "workstation_hpc",
        }
    }

    #[inline]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::UltraLiteEdge => "Ultra-Lite Edge (CPU / <=8 GiB RAM)",
            Self::LowSpecLaptop => "Low-Spec Laptop (<=4 GiB VRAM / <=16 GiB RAM)",
            Self::MidRangeGpu => "Mid-Range GPU (6-10 GiB VRAM)",
            Self::EnthusiastGpu => "Enthusiast GPU (12-24 GiB VRAM)",
            Self::WorkstationHpc => "Workstation / HPC (>24 GiB VRAM / Multi-GPU)",
        }
    }
}

/// Detected auxiliary speculative draft adapter (not a standalone chat model).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuxiliaryDraftNote {
    pub name: String,
    pub path: String,
    pub base_model_name: Option<String>,
    pub size_bytes: u64,
}

/// One hardware-tailored standalone model recommendation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecommendedModelPick {
    pub source: &'static str, // "local" | "catalog"
    pub catalog_id: Option<&'static str>,
    pub name: String,
    pub path: Option<String>,
    pub download_url: Option<&'static str>,
    pub size_bytes: u64,
    pub recommended_quant: String,
    pub recommended_profile: &'static str,
    pub recommended_kv_precision: &'static str,
    pub recommended_context_len: usize,
    pub coding_agent_max_context: usize,
    pub prefix_disk_swap_recommended: bool,
    pub is_moe: bool,
    pub fit_label: &'static str,
    pub reason: String,
}

/// Complete Smart Hardware Advice report returned by `cipanion advise` and `GET /api/system/advisor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareAdviceReport {
    pub tier: HardwareTier,
    pub gpu_name: String,
    pub gpu_count: usize,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub unified_memory: bool,
    pub default_profile: &'static str,
    pub default_kv_precision: &'static str,
    pub recommended_context_len: usize,
    pub coding_agent_max_context: usize,
    pub prefix_disk_swap_recommended: bool,
    pub summary: String,
    pub recommendations: Vec<RecommendedModelPick>,
    pub auxiliary_drafts: Vec<AuxiliaryDraftNote>,
}

/// Classifies `hw` into its practical inference performance tier.
pub fn classify_hardware_tier(hw: &HardwareProfile) -> HardwareTier {
    let total_vram = hw.total_vram_bytes();
    let gpu_count = hw.gpus.len();
    let unified = hw.is_unified_memory();

    if (!unified && (total_vram > 24 * GIB || gpu_count >= 2 && total_vram >= 20 * GIB))
        || hw.ram_total_bytes >= 96 * GIB
    {
        return HardwareTier::WorkstationHpc;
    }
    if unified {
        if hw.ram_total_bytes >= 32 * GIB {
            return HardwareTier::EnthusiastGpu;
        }
        if hw.ram_total_bytes >= 15 * GIB {
            return HardwareTier::MidRangeGpu;
        }
        return HardwareTier::LowSpecLaptop;
    }
    if total_vram >= 10 * GIB {
        HardwareTier::EnthusiastGpu
    } else if total_vram >= 4 * GIB + 512 * MIB {
        HardwareTier::MidRangeGpu
    } else if total_vram > 0 || hw.ram_total_bytes > 8 * GIB + 512 * MIB {
        HardwareTier::LowSpecLaptop
    } else {
        HardwareTier::UltraLiteEdge
    }
}

/// Estimates an authentic safe maximum context length (tokens) for a coding agent when paired
/// with compressed KV (`TurboQuant` ~5 bits/elem vs `Fp8` 8 bits/elem vs `F16` 16 bits/elem).
fn estimate_safe_context_window(
    tier: HardwareTier,
    model_size_bytes: u64,
    hw: &HardwareProfile,
) -> (KvCachePrecision, usize, usize, bool) {
    let vram_free = hw
        .gpus
        .iter()
        .map(|g| g.vram_free_bytes)
        .sum::<u64>()
        .max(hw.total_vram_bytes());
    let ram_avail = hw.ram_available_bytes.max(hw.ram_total_bytes / 2);

    match tier {
        HardwareTier::UltraLiteEdge => (KvCachePrecision::TurboQuant, 2048, 8192, true),
        HardwareTier::LowSpecLaptop => (KvCachePrecision::TurboQuant, 4096, 16384, true),
        HardwareTier::MidRangeGpu => {
            // 6-8 GiB VRAM (e.g. RTX 3050 6GB): TurboQuant unlocks 32K-64K coding-agent context without OOM.
            let vram_headroom = vram_free.saturating_sub((model_size_bytes as f64 * 0.85) as u64);
            let coding_ctx = if ram_avail >= 12 * GIB || vram_headroom >= 2 * GIB {
                65_536
            } else {
                32_768
            };
            (KvCachePrecision::TurboQuant, 8192, coding_ctx, true)
        }
        HardwareTier::EnthusiastGpu => {
            if model_size_bytes <= 10 * GIB {
                (KvCachePrecision::Fp8, 16_384, 65_536, true)
            } else {
                (KvCachePrecision::TurboQuant, 16_384, 65_536, true)
            }
        }
        HardwareTier::WorkstationHpc => {
            let coding_ctx = if vram_free >= 48 * GIB || hw.ram_total_bytes >= 128 * GIB {
                131_072
            } else {
                65_536
            };
            let prec = if model_size_bytes <= 24 * GIB && vram_free >= 40 * GIB {
                KvCachePrecision::F16
            } else {
                KvCachePrecision::Fp8
            };
            (prec, 32_768, coding_ctx, true)
        }
    }
}

fn infer_quant_tag(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    for tag in [
        "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_M", "Q3_K_S",
        "Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "MXFP4", "BF16", "F16",
    ] {
        if upper.contains(tag) {
            return tag.to_owned();
        }
    }
    "Q4_K_M".to_owned()
}

fn catalog_pick_ids_for_tier(tier: HardwareTier) -> &'static [&'static str] {
    match tier {
        HardwareTier::UltraLiteEdge => &["qwen3-0.6b", "gemma3-1b", "smollm2-135m"],
        HardwareTier::LowSpecLaptop => &["qwen3.5-2b", "qwen3-1.7b", "gemma4-e2b"],
        HardwareTier::MidRangeGpu => &["qwen3.5-4b", "gemma4-e4b", "qwen3-4b", "qwen3.5-9b"],
        HardwareTier::EnthusiastGpu => &["qwen3.5-9b", "gpt-oss-20b", "qwen3-8b"],
        HardwareTier::WorkstationHpc => &["qwen3-30b-a3b-moe", "kimi-dev-72b", "gpt-oss-20b"],
    }
}

fn target_size_ceiling_for_tier(tier: HardwareTier, hw: &HardwareProfile) -> (u64, u64) {
    let total_vram = hw.total_vram_bytes();
    let ram = hw.ram_total_bytes;
    match tier {
        HardwareTier::UltraLiteEdge => (128 * MIB, (ram / 2).max(900 * MIB)),
        HardwareTier::LowSpecLaptop => (500 * MIB, total_vram.max(ram / 2).min(4 * GIB)),
        HardwareTier::MidRangeGpu => (1_500 * MIB, (total_vram + 2 * GIB).min(7 * GIB)),
        HardwareTier::EnthusiastGpu => (4 * GIB, total_vram.max(16 * GIB)),
        HardwareTier::WorkstationHpc => (8 * GIB, (total_vram + ram / 2).max(24 * GIB)),
    }
}

fn format_bytes_short(b: u64) -> String {
    if b >= GIB {
        format!("{:.1} GiB", b as f64 / GIB as f64)
    } else {
        format!("{} MiB", (b / MIB).max(1))
    }
}

/// Builds a complete Hardware Auto-Profiler + Smart Quant & Context recommendation report by
/// scanning local models on disk and pairing them with the curated model catalog.
pub fn build_hardware_advice(hw: &HardwareProfile) -> HardwareAdviceReport {
    let local_models = scan_local_models(hw);
    build_hardware_advice_with_local(hw, &local_models)
}

/// Deterministic variant accepting pre-inspected `local_models` (ideal for tests and remote previews).
pub fn build_hardware_advice_with_local(
    hw: &HardwareProfile,
    local_models: &[LocalModelInfo],
) -> HardwareAdviceReport {
    let tier = classify_hardware_tier(hw);
    let primary_gpu = hw.gpus.first();
    let gpu_name = primary_gpu.map_or_else(|| "CPU / No Discrete GPU".to_owned(), |g| g.name.clone());
    let vram_total_bytes = hw.total_vram_bytes();
    let vram_free_bytes = hw.gpus.iter().map(|g| g.vram_free_bytes).sum();
    let default_profile = RuntimeProfile::recommended_for_hardware(hw).as_str();
    let (default_kv_prec, default_ctx, default_coding_ctx, default_swap) =
        estimate_safe_context_window(tier, 3 * GIB, hw);

    let mut auxiliary_drafts = Vec::new();
    let mut local_candidates: Vec<&LocalModelInfo> = Vec::new();

    for m in local_models {
        if m.is_auxiliary_draft {
            auxiliary_drafts.push(AuxiliaryDraftNote {
                name: m.name.clone(),
                path: m.path.clone(),
                base_model_name: m.base_model_name.clone(),
                size_bytes: m.size_bytes,
            });
            continue;
        }
        if m.is_embedding_only || m.is_audio_only {
            continue;
        }
        local_candidates.push(m);
    }

    let (min_pref, max_pref) = target_size_ceiling_for_tier(tier, hw);
    local_candidates.sort_by(|a, b| {
        let a_fit = a.size_bytes >= min_pref && a.size_bytes <= max_pref;
        let b_fit = b.size_bytes >= min_pref && b.size_bytes <= max_pref;
        b_fit
            .cmp(&a_fit)
            .then_with(|| b.is_moe.cmp(&a.is_moe))
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });

    let mut recommendations: Vec<RecommendedModelPick> = Vec::new();

    for m in local_candidates.into_iter().take(2) {
        if m.size_bytes > max_pref.saturating_mul(3) {
            continue;
        }
        let (kv_prec, rec_ctx, coding_ctx, swap_rec) =
            estimate_safe_context_window(tier, m.size_bytes, hw);
        let quant = infer_quant_tag(&m.filename);
        let fit_label = if vram_free_bytes > 0 && m.size_bytes <= (vram_free_bytes * 85 / 100) {
            "Full-VRAM"
        } else if hw.ram_available_bytes >= m.size_bytes {
            "Hybrid-VRAM+RAM"
        } else {
            "3-Tier-NVMe"
        };
        let reason = format!(
            "Ready locally ({}, {quant}) via {fit_label}; use `{}` KV + {} context for coding agents.",
            format_bytes_short(m.size_bytes),
            kv_prec.as_str(),
            coding_ctx
        );
        recommendations.push(RecommendedModelPick {
            source: "local",
            catalog_id: m.catalog_id,
            name: m.name.clone(),
            path: Some(m.path.clone()),
            download_url: None,
            size_bytes: m.size_bytes,
            recommended_quant: quant,
            recommended_profile: m.recommended_profile,
            recommended_kv_precision: kv_prec.as_str(),
            recommended_context_len: rec_ctx,
            coding_agent_max_context: coding_ctx,
            prefix_disk_swap_recommended: swap_rec,
            is_moe: m.is_moe,
            fit_label,
            reason,
        });
    }

    // Fill up to 2 recommendations from CURATED_MODELS matched to the detected hardware tier.
    if recommendations.len() < 2 {
        for &cid in catalog_pick_ids_for_tier(tier) {
            if recommendations.len() >= 2 {
                break;
            }
            if recommendations
                .iter()
                .any(|r| r.catalog_id == Some(cid))
            {
                continue;
            }
            let Some(cat): Option<&CatalogModel> = CURATED_MODELS.iter().find(|c| c.id == cid) else {
                continue;
            };
            let (kv_prec, rec_ctx, coding_ctx, swap_rec) =
                estimate_safe_context_window(tier, cat.size_bytes, hw);
            let prof = match tier {
                HardwareTier::UltraLiteEdge => "edge",
                HardwareTier::LowSpecLaptop => {
                    if hw.total_vram_bytes() == 0 && hw.ram_total_bytes <= 8 * GIB {
                        "eco"
                    } else {
                        "balanced"
                    }
                }
                HardwareTier::MidRangeGpu | HardwareTier::EnthusiastGpu => "balanced",
                HardwareTier::WorkstationHpc => "hpc",
            };
            let fit_label = if vram_free_bytes > 0 && cat.size_bytes <= (vram_free_bytes * 85 / 100)
            {
                "Full-VRAM"
            } else if hw.ram_available_bytes >= cat.size_bytes {
                "Hybrid-VRAM+RAM"
            } else {
                "3-Tier-NVMe"
            };
            let is_moe = cat.architecture.contains("moe") || cat.name.contains("MoE");
            let reason = format!(
                "{} ({}, {}): optimal speed/quality fit with `{}` KV up to {} coding context.",
                cat.tier_en,
                cat.quant,
                format_bytes_short(cat.size_bytes),
                kv_prec.as_str(),
                coding_ctx
            );
            recommendations.push(RecommendedModelPick {
                source: "catalog",
                catalog_id: Some(cat.id),
                name: cat.name.to_owned(),
                path: None,
                download_url: Some(cat.url),
                size_bytes: cat.total_download_bytes(),
                recommended_quant: cat.quant.to_owned(),
                recommended_profile: prof,
                recommended_kv_precision: kv_prec.as_str(),
                recommended_context_len: rec_ctx,
                coding_agent_max_context: coding_ctx,
                prefix_disk_swap_recommended: swap_rec,
                is_moe,
                fit_label,
                reason,
            });
        }
    }

    let summary = format!(
        "{} detected ({gpu_name}, VRAM {}, RAM {}). Recommended KV: `{}`, coding context up to {} tokens{}.",
        tier.display_label(),
        format_bytes_short(vram_total_bytes),
        format_bytes_short(hw.ram_total_bytes),
        default_kv_prec.as_str(),
        default_coding_ctx,
        if auxiliary_drafts.is_empty() {
            String::new()
        } else {
            format!(
                "; {} auxiliary DFlash/draft head(s) excluded from primary list",
                auxiliary_drafts.len()
            )
        }
    );

    HardwareAdviceReport {
        tier,
        gpu_name,
        gpu_count: hw.gpus.len(),
        vram_total_bytes,
        vram_free_bytes,
        ram_total_bytes: hw.ram_total_bytes,
        ram_available_bytes: hw.ram_available_bytes,
        unified_memory: hw.is_unified_memory(),
        default_profile,
        default_kv_precision: default_kv_prec.as_str(),
        recommended_context_len: default_ctx,
        coding_agent_max_context: default_coding_ctx,
        prefix_disk_swap_recommended: default_swap,
        summary,
        recommendations,
        auxiliary_drafts,
    }
}

/// Serializes [`HardwareAdviceReport`] into clean JSON (zero external crates).
pub fn format_hardware_advice_json(rep: &HardwareAdviceReport) -> String {
    let recs: Vec<String> = rep
        .recommendations
        .iter()
        .map(|r| {
            format!(
                r#"{{"source":{},"catalog_id":{},"name":{},"path":{},"download_url":{},"size_bytes":{},"recommended_quant":{},"recommended_profile":{},"recommended_kv_precision":{},"recommended_context_len":{},"coding_agent_max_context":{},"prefix_disk_swap_recommended":{},"is_moe":{},"fit_label":{},"reason":{}}}"#,
                json_string(r.source),
                r.catalog_id.map_or_else(|| "null".to_owned(), json_string),
                json_string(&r.name),
                r.path.as_deref().map_or_else(|| "null".to_owned(), json_string),
                r.download_url.map_or_else(|| "null".to_owned(), json_string),
                r.size_bytes,
                json_string(&r.recommended_quant),
                json_string(r.recommended_profile),
                json_string(r.recommended_kv_precision),
                r.recommended_context_len,
                r.coding_agent_max_context,
                r.prefix_disk_swap_recommended,
                r.is_moe,
                json_string(r.fit_label),
                json_string(&r.reason),
            )
        })
        .collect();

    let drafts: Vec<String> = rep
        .auxiliary_drafts
        .iter()
        .map(|d| {
            format!(
                r#"{{"name":{},"path":{},"base_model_name":{},"size_bytes":{},"note":"Auxiliary speculative draft adapter — attach to your base model instead of loading standalone."}}"#,
                json_string(&d.name),
                json_string(&d.path),
                d.base_model_name
                    .as_deref()
                    .map_or_else(|| "null".to_owned(), json_string),
                d.size_bytes,
            )
        })
        .collect();

    format!(
        r#"{{"hardware_tier":{},"hardware_tier_label":{},"gpu_name":{},"gpu_count":{},"vram_total_bytes":{},"vram_free_bytes":{},"ram_total_bytes":{},"ram_available_bytes":{},"unified_memory":{},"default_profile":{},"default_kv_precision":{},"recommended_context_len":{},"coding_agent_max_context":{},"prefix_disk_swap_recommended":{},"summary":{},"recommendations":[{}],"auxiliary_drafts":[{}]}}"#,
        json_string(rep.tier.as_str()),
        json_string(rep.tier.display_label()),
        json_string(&rep.gpu_name),
        rep.gpu_count,
        rep.vram_total_bytes,
        rep.vram_free_bytes,
        rep.ram_total_bytes,
        rep.ram_available_bytes,
        rep.unified_memory,
        json_string(rep.default_profile),
        json_string(rep.default_kv_precision),
        rep.recommended_context_len,
        rep.coding_agent_max_context,
        rep.prefix_disk_swap_recommended,
        json_string(&rep.summary),
        recs.join(","),
        drafts.join(","),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cipanion_scheduler::{GpuInfo, GpuVendor};

    fn fake_local(
        name: &str,
        filename: &str,
        size_bytes: u64,
        is_auxiliary_draft: bool,
        is_moe: bool,
    ) -> LocalModelInfo {
        LocalModelInfo {
            name: name.to_owned(),
            filename: filename.to_owned(),
            path: format!("/tmp/{filename}"),
            size_bytes,
            architecture: if is_auxiliary_draft {
                "dflash".to_owned()
            } else {
                "qwen35".to_owned()
            },
            layers: 24,
            shard_count: 1,
            is_moe,
            has_vision: false,
            is_embedding_only: false,
            is_audio_only: false,
            is_auxiliary_draft,
            base_model_name: is_auxiliary_draft.then(|| "Qwen3.5-4B".to_owned()),
            mmproj_path: None,
            mmproj_size_bytes: 0,
            managed: true,
            source: "managed",
            catalog_id: None,
            strategy: "Auto-3-Tier".to_owned(),
            recommended_profile: "balanced",
            lang_badge: "EN/BM",
            timeline: Default::default(),
        }
    }

    #[test]
    fn advisor_excludes_dflash_and_scales_across_hardware_tiers() {
        let low_4gb = HardwareProfile::custom(4, 4 * GIB, 2500 * MIB, Vec::new());
        let rep_4gb = build_hardware_advice_with_local(&low_4gb, &[]);
        assert_eq!(rep_4gb.tier, HardwareTier::UltraLiteEdge);
        assert_eq!(rep_4gb.default_kv_precision, "turboquant");
        assert!(!rep_4gb.recommendations.is_empty());
        assert!(rep_4gb.recommendations.len() <= 2);

        let rtx3050 = HardwareProfile::custom(
            16,
            16 * GIB,
            10 * GIB,
            vec![GpuInfo {
                name: "NVIDIA GeForce RTX 3050 6GB Laptop GPU".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 6 * GIB,
                vram_free_bytes: 5500 * MIB,
                unified_memory: false,
            }],
        );
        let locals = vec![
            fake_local("dflash-qwen35-4b", "dflash-Qwen3.5-4B.gguf", 650 * MIB, true, false),
            fake_local("Qwen3.5-4B-Q4_K_M", "Qwen3.5-4B-Q4_K_M.gguf", 2600 * MIB, false, false),
        ];
        let rep_3050 = build_hardware_advice_with_local(&rtx3050, &locals);
        assert_eq!(rep_3050.tier, HardwareTier::MidRangeGpu);
        assert_eq!(rep_3050.auxiliary_drafts.len(), 1);
        assert!(
            rep_3050
                .recommendations
                .iter()
                .all(|r| !r.name.contains("dflash"))
        );
        assert!(rep_3050.coding_agent_max_context >= 32_768);
        assert_eq!(rep_3050.default_kv_precision, "turboquant");

        let rtx4090 = HardwareProfile::custom(
            24,
            64 * GIB,
            48 * GIB,
            vec![GpuInfo {
                name: "NVIDIA GeForce RTX 4090".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 24 * GIB,
                vram_free_bytes: 23 * GIB,
                unified_memory: false,
            }],
        );
        let rep_4090 = build_hardware_advice_with_local(&rtx4090, &[]);
        assert_eq!(rep_4090.tier, HardwareTier::EnthusiastGpu);
        assert!(rep_4090.coding_agent_max_context >= 65_536);

        let hpc = HardwareProfile::custom(
            64,
            256 * GIB,
            200 * GIB,
            vec![GpuInfo {
                name: "NVIDIA H100 80GB".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 80 * GIB,
                vram_free_bytes: 79 * GIB,
                unified_memory: false,
            }],
        );
        let rep_hpc = build_hardware_advice_with_local(&hpc, &[]);
        assert_eq!(rep_hpc.tier, HardwareTier::WorkstationHpc);
        assert_eq!(rep_hpc.coding_agent_max_context, 131_072);
        let json = format_hardware_advice_json(&rep_3050);
        assert!(json.contains("\"hardware_tier\":\"mid_range_gpu\""));
        assert!(json.contains("\"auxiliary_drafts\":[{\"name\":\"dflash-qwen35-4b\""));
    }
}
