//! Zero-dependency Live HuggingFace GGUF Auto-Discovery, Engine Compatibility Guard,
//! and Smart Quant Auto-Picker for Cipanion Studio.
//!
//! Uses the OS `curl` binary (preserving 0 external Cargo dependencies) to query the
//! official HuggingFace Hub API with a 15-minute in-memory TTL cache.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cipanion_core::{
    ArchSupportTier, classify_architecture_support, parse_split_gguf_filename,
};
use cipanion_scheduler::HardwareProfile;

use crate::json::{JsonValue, json_string, parse_json};
use crate::model_hub::{
    evaluate_hardware_fit, infer_language_capability, is_embedding_only_model, models_dir,
};

/// Verified HuggingFace GGUF publishers prioritized by default to guard against unverified uploads.
pub const TRUSTED_HF_PUBLISHERS: &[&str] = &[
    "unsloth",
    "ggml-org",
    "bartowski",
    "Qwen",
    "lmstudio-community",
    "google",
    "meta-llama",
    "deepseek-ai",
    "mistralai",
    "microsoft",
    "HuggingFaceTB",
    "nvidia",
];

const CACHE_TTL: Duration = Duration::from_secs(15 * 60);
const CACHE_MAX_ENTRIES: usize = 48;

/// Thread-safe 15-minute in-memory TTL cache for HuggingFace API discovery & repo inspections.
#[derive(Clone, Default)]
pub struct DiscoveryCache {
    entries: Arc<Mutex<HashMap<String, (Instant, String)>>>,
}

impl DiscoveryCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &str) -> Option<String> {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((ts, val)) = guard.get(key) {
            if ts.elapsed() < CACHE_TTL {
                return Some(val.clone());
            }
            guard.remove(key);
        }
        None
    }

    pub fn put(&self, key: String, value: String) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.len() >= CACHE_MAX_ENTRIES {
            // Evict expired entries first, then oldest entry if still full.
            guard.retain(|_, (ts, _)| ts.elapsed() < CACHE_TTL);
            if guard.len() >= CACHE_MAX_ENTRIES
                && let Some(oldest_key) = guard
                    .iter()
                    .min_by_key(|(_, (ts, _))| *ts)
                    .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(key, (Instant::now(), value));
    }
}

/// Summary card for a live GGUF repository discovered from HuggingFace Hub.
#[derive(Debug, Clone)]
pub struct HfDiscoveredModel {
    pub repo_id: String,
    pub name: String,
    pub author: String,
    pub trusted: bool,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: String,
    pub architecture: String,
    pub total_params: u64,
    pub params_label: String,
    pub context_length: u64,
    pub has_vision: bool,
    pub is_moe: bool,
    pub is_embedding: bool,
    pub support_status: &'static str,
    pub support_reason_en: &'static str,
    pub support_reason_bm: &'static str,
    pub lang_badge: &'static str,
    pub hf_url: String,
}

/// Companion vision projector (`mmproj*.gguf`) found inside a HuggingFace GGUF repo.
#[derive(Debug, Clone)]
pub struct HfMmprojFile {
    pub rfilename: String,
    pub filename: String,
    pub size_bytes: u64,
    pub download_url: String,
}

/// Single downloadable GGUF quantization variant inside a HuggingFace repo, scored against live hardware.
#[derive(Debug, Clone)]
pub struct HfQuantFile {
    pub rfilename: String,
    pub filename: String,
    pub quant: String,
    pub size_bytes: u64,
    pub download_url: String,
    pub is_split: bool,
    pub shard_count: usize,
    pub fit_badge: &'static str,
    pub fit_level: &'static str,
    pub fit_warning: String,
    pub recommended_profile: &'static str,
    pub recommended: bool,
    pub installed: bool,
}

/// Full inspection result for a specific HuggingFace GGUF repository (`owner/repo`).
#[derive(Debug, Clone)]
pub struct HfRepoInspection {
    pub repo_id: String,
    pub name: String,
    pub author: String,
    pub trusted: bool,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: String,
    pub architecture: String,
    pub total_params: u64,
    pub params_label: String,
    pub context_length: u64,
    pub has_vision: bool,
    pub is_moe: bool,
    pub is_embedding: bool,
    pub support_status: &'static str,
    pub support_reason_en: &'static str,
    pub support_reason_bm: &'static str,
    pub lang_badge: &'static str,
    pub mmproj: Option<HfMmprojFile>,
    pub quants: Vec<HfQuantFile>,
    pub hf_url: String,
}

/// Returns `true` if `author` is in `TRUSTED_HF_PUBLISHERS` (case-insensitive).
pub fn is_trusted_publisher(author: &str) -> bool {
    let trimmed = author.trim();
    TRUSTED_HF_PUBLISHERS
        .iter()
        .any(|p| p.eq_ignore_ascii_case(trimmed))
}

/// Normalizes a user-supplied HuggingFace repo identifier or URL into canonical `"owner/repo"`.
///
/// Accepts `"unsloth/Qwen3.5-4B-GGUF"`, `"hf://unsloth/Qwen3.5-4B-GGUF"`, or
/// `"https://huggingface.co/unsloth/Qwen3.5-4B-GGUF[/tree/main]"`.
pub fn normalize_hf_repo_id(input: &str) -> Option<String> {
    let mut s = input.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("hf://") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("https://huggingface.co/") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("http://huggingface.co/") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix("huggingface.co/") {
        s = rest;
    }
    s = s.trim_start_matches('/');
    let mut parts = s.split('/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    let repo = repo.split(['?', '#']).next()?.trim();

    let is_safe = |seg: &str| {
        !seg.is_empty()
            && !seg.contains("..")
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    if !is_safe(owner) || !is_safe(repo) {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

/// Validates that a custom download URL is a safe HTTPS link to HuggingFace or an official host.
pub fn is_safe_model_download_url(url: &str) -> bool {
    let u = url.trim();
    if !u.starts_with("https://") || u.contains(char::is_whitespace) || u.contains("..") {
        return false;
    }
    let rest = &u["https://".len()..];
    let host = rest.split('/').next().unwrap_or("").to_ascii_lowercase();
    matches!(
        host.as_str(),
        "huggingface.co"
            | "www.huggingface.co"
            | "hf-mirror.com"
            | "tapirusdb.com"
            | "github.com"
            | "objects.githubusercontent.com"
    )
}

/// Formats parameter count (e.g. `26_070_390_272` -> `"26.1B"`, `600_000_000` -> `"600M"`).
pub fn format_param_count(total: u64) -> String {
    if total == 0 {
        return String::new();
    }
    if total >= 1_000_000_000 {
        let b = total as f64 / 1_000_000_000.0;
        if b >= 100.0 {
            format!("{b:.0}B")
        } else {
            format!("{b:.1}B")
        }
    } else if total >= 1_000_000 {
        format!("{:.0}M", total as f64 / 1_000_000.0)
    } else {
        format!("{total}")
    }
}

/// Extracts a clean GGUF quantization label (e.g., `UD-Q4_K_M`, `Q4_K_M`, `MXFP4`, `IQ4_XS`, `Q8_0`)
/// from a `.gguf` filename.
pub fn extract_quant_label(filename: &str) -> String {
    let base = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    let stem = base
        .strip_suffix(".gguf")
        .or_else(|| base.strip_suffix(".GGUF"))
        .unwrap_or(base);

    // Strip split shard suffix (`-00001-of-00003`) if present.
    let clean_stem = if let Some((prefix, _, _, _)) = parse_split_gguf_filename(Path::new(base)) {
        prefix
    } else {
        stem.to_owned()
    };

    let upper = clean_stem.to_ascii_uppercase();
    // Known quant tokens ordered from most specific (Unsloth Dynamic UD-*) to generic.
    const KNOWN_QUANTS: &[&str] = &[
        "UD-Q8_K_XL",
        "UD-Q6_K_XL",
        "UD-Q5_K_XL",
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-Q3_K_XL",
        "UD-Q2_K_XL",
        "UD-IQ4_XS",
        "UD-IQ3_XXS",
        "UD-IQ2_XXS",
        "UD-IQ2_M",
        "UD-IQ1_M",
        "UD-IQ1_S",
        "MXFP4_MOE",
        "MXFP4",
        "Q8_K_XL",
        "Q8_0",
        "Q6_K_L",
        "Q6_K",
        "Q5_K_L",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_1",
        "Q5_0",
        "Q4_K_XL",
        "Q4_K_L",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_1",
        "Q4_0",
        "Q3_K_XL",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K_L",
        "Q2_K",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_M",
        "IQ3_S",
        "IQ3_XS",
        "IQ3_XXS",
        "IQ2_M",
        "IQ2_S",
        "IQ2_XS",
        "IQ2_XXS",
        "IQ1_M",
        "IQ1_S",
        "TQ2_0",
        "TQ1_0",
        "BF16",
        "F16",
        "F32",
    ];

    for q in KNOWN_QUANTS {
        if upper.ends_with(&format!("-{q}"))
            || upper.ends_with(&format!("_{q}"))
            || upper.ends_with(&format!(".{q}"))
            || upper == *q
        {
            return (*q).to_owned();
        }
    }
    for q in KNOWN_QUANTS {
        if upper.contains(q) {
            return (*q).to_owned();
        }
    }
    "GGUF".to_owned()
}

fn is_mmproj_or_imatrix(rfilename: &str) -> (bool, bool) {
    let lower = rfilename.to_ascii_lowercase();
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&lower);
    let is_mmproj =
        base.starts_with("mmproj") || base.contains("-mmproj") || base.contains("_mmproj");
    let is_imatrix = base.contains("imatrix");
    (is_mmproj, is_imatrix)
}

fn quant_quality_score(quant: &str) -> i32 {
    match quant {
        "UD-Q4_K_XL" => 100,
        "UD-Q4_K_M" => 98,
        "Q4_K_M" => 96,
        "MXFP4" | "MXFP4_MOE" => 95,
        "UD-Q5_K_XL" | "Q5_K_M" => 92,
        "Q6_K" | "UD-Q6_K_XL" => 90,
        "Q8_0" | "UD-Q8_K_XL" => 88,
        "UD-IQ4_XS" | "IQ4_XS" | "IQ4_NL" => 84,
        "Q4_K_S" | "Q4_0" => 82,
        "Q5_K_S" | "Q5_0" => 80,
        "UD-Q3_K_XL" | "Q3_K_M" | "Q3_K_L" => 72,
        "Q3_K_S" | "IQ3_M" | "IQ3_S" | "IQ3_XS" | "UD-IQ3_XXS" | "IQ3_XXS" => 66,
        "UD-Q2_K_XL" | "Q2_K" | "Q2_K_L" => 56,
        "BF16" | "F16" => 50,
        "UD-IQ2_XXS" | "IQ2_M" | "IQ2_XS" | "IQ2_XXS" => 44,
        "UD-IQ1_M" | "UD-IQ1_S" | "IQ1_M" | "IQ1_S" => 30,
        _ => 40,
    }
}

fn fit_level_rank(fit_level: &str) -> i32 {
    match fit_level {
        "optimal" => 400,
        "good" => 300,
        "eco_stream" => 200,
        "heavy_warning" => 100,
        _ => 0,
    }
}

/// Selects the single best-fitting quantization index for the user's hardware profile.
pub fn pick_best_quant_index(quants: &[HfQuantFile], _hw: &HardwareProfile) -> Option<usize> {
    if quants.is_empty() {
        return None;
    }
    quants
        .iter()
        .enumerate()
        .max_by_key(|(_, q)| {
            let single_file_bonus = if q.is_split { -25 } else { 25 };
            let non_zero_bonus = if q.size_bytes > 0 { 10 } else { 0 };
            fit_level_rank(q.fit_level)
                + quant_quality_score(&q.quant)
                + single_file_bonus
                + non_zero_bonus
        })
        .map(|(idx, _)| idx)
}

fn url_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn encode_hf_path(rfilename: &str) -> String {
    rfilename
        .split('/')
        .map(url_encode_component)
        .collect::<Vec<_>>()
        .join("/")
}

/// Runs OS `curl` to fetch a JSON endpoint over HTTPS (zero Cargo dependencies).
fn fetch_https_json(url: &str, timeout_secs: u64) -> std::result::Result<String, String> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "-fsSL",
        "--max-time",
        &timeout_secs.to_string(),
        "-H",
        "Accept: application/json",
        "-H",
        concat!("User-Agent: Cipanion-Studio/", env!("CARGO_PKG_VERSION")),
    ]);
    if let Ok(token) = env::var("HF_TOKEN") {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {trimmed}")]);
        }
    }
    cmd.arg(url);

    let output = cmd
        .output()
        .map_err(|e| format!("failed to run `{curl_bin}` for HuggingFace API: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let msg = stderr.trim();
        return Err(if msg.is_empty() {
            format!("HuggingFace API request failed (exit {})", output.status)
        } else {
            format!("HuggingFace API request failed: {msg}")
        });
    }
    String::from_utf8(output.stdout).map_err(|e| format!("invalid UTF-8 from HuggingFace API: {e}"))
}

fn extract_arch_and_meta(obj: &JsonValue, repo_id: &str) -> (String, u64, u64, bool, bool, bool) {
    let gguf = obj.get("gguf");
    let mut arch = gguf
        .and_then(|g| g.get("architecture"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let total_params = gguf
        .and_then(|g| g.get("total"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let context_length = gguf
        .and_then(|g| g.get("context_length"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);

    let tags: Vec<String> = obj
        .get("tags")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(|s| s.to_ascii_lowercase())
                .collect()
        })
        .unwrap_or_default();

    let pipeline = obj
        .get("pipeline_tag")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    let lower_repo = repo_id.to_ascii_lowercase();
    if arch.is_empty() {
        if lower_repo.contains("inkling") || lower_repo.contains("looped") {
            arch = "inkling2_loop".to_owned();
        } else if lower_repo.contains("qwen-image") || pipeline.contains("text-to-image") {
            arch = "image-diffusion".to_owned();
        }
    }

    let has_vision = pipeline.contains("image")
        || tags
            .iter()
            .any(|t| t == "image-text-to-text" || t == "vision" || t == "multimodal")
        || lower_repo.contains("-vl-")
        || lower_repo.contains("vlm");
    let is_moe = tags.iter().any(|t| t == "moe")
        || arch.contains("moe")
        || lower_repo.contains("moe")
        || lower_repo.contains("-a3b")
        || lower_repo.contains("-a4b");
    let is_embedding = pipeline == "feature-extraction"
        || pipeline == "sentence-similarity"
        || is_embedding_only_model(repo_id, &arch);

    (arch, total_params, context_length, has_vision, is_moe, is_embedding)
}

fn clean_display_name(repo_id: &str) -> String {
    let raw = repo_id.split('/').nth(1).unwrap_or(repo_id);
    raw.strip_suffix("-GGUF")
        .or_else(|| raw.strip_suffix("-gguf"))
        .unwrap_or(raw)
        .replace('_', " ")
}

/// Parses a HuggingFace `/api/models` JSON array into structured `HfDiscoveredModel` cards.
pub fn parse_hf_discovery_list_json(
    raw_json: &str,
    trusted_only: bool,
    only_supported: bool,
) -> std::result::Result<Vec<HfDiscoveredModel>, String> {
    let val = parse_json(raw_json).map_err(|e| format!("failed to parse HF API JSON: {e}"))?;
    let arr = val
        .as_array()
        .ok_or_else(|| "expected JSON array from HuggingFace models API".to_owned())?;

    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(repo_id) = item
            .get("id")
            .or_else(|| item.get("modelId"))
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| s.contains('/'))
        else {
            continue;
        };
        if item.get("disabled").and_then(JsonValue::as_bool) == Some(true)
            || item.get("private").and_then(JsonValue::as_bool) == Some(true)
        {
            continue;
        }
        let author = item
            .get("author")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| repo_id.split('/').next().unwrap_or(""));
        let trusted = is_trusted_publisher(author);
        if trusted_only && !trusted {
            continue;
        }

        let downloads = item
            .get("downloads")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let likes = item.get("likes").and_then(JsonValue::as_u64).unwrap_or(0);
        let last_modified = item
            .get("lastModified")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();

        let (arch, total_params, context_length, has_vision, is_moe, is_embedding) =
            extract_arch_and_meta(item, repo_id);
        let support = classify_architecture_support(&arch);
        if only_supported && support.tier != ArchSupportTier::Supported {
            continue;
        }

        let name = clean_display_name(repo_id);
        // Estimate typical Q4_K_M byte size (~0.55 bytes/param) for language badge heuristics.
        let est_bytes = if total_params > 0 {
            ((total_params as f64) * 0.55) as u64
        } else {
            2 * 1024 * 1024 * 1024
        };
        let lang_badge = infer_language_capability(&name, &arch, est_bytes);

        out.push(HfDiscoveredModel {
            repo_id: repo_id.to_owned(),
            name,
            author: author.to_owned(),
            trusted,
            downloads,
            likes,
            last_modified,
            architecture: if arch.is_empty() {
                "unknown".to_owned()
            } else {
                arch
            },
            total_params,
            params_label: format_param_count(total_params),
            context_length,
            has_vision,
            is_moe,
            is_embedding,
            support_status: support.status_str,
            support_reason_en: support.reason_en,
            support_reason_bm: support.reason_bm,
            lang_badge,
            hf_url: format!("https://huggingface.co/{repo_id}"),
        });
    }
    Ok(out)
}

/// Parses a HuggingFace `/api/models/{owner}/{repo}?blobs=true` JSON object into a complete
/// `HfRepoInspection` with per-quant hardware fit badges, companion `mmproj`, and Smart Quant Pick.
pub fn parse_hf_repo_inspection_json(
    raw_json: &str,
    hw: &HardwareProfile,
    installed_filenames: &[String],
) -> std::result::Result<HfRepoInspection, String> {
    let obj = parse_json(raw_json).map_err(|e| format!("failed to parse HF repo JSON: {e}"))?;
    let repo_id = obj
        .get("id")
        .or_else(|| obj.get("modelId"))
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| s.contains('/'))
        .ok_or_else(|| "missing repository `id` in HuggingFace response".to_owned())?
        .to_owned();
    let author = obj
        .get("author")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| repo_id.split('/').next().unwrap_or(""))
        .to_owned();
    let trusted = is_trusted_publisher(&author);
    let downloads = obj
        .get("downloads")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let likes = obj.get("likes").and_then(JsonValue::as_u64).unwrap_or(0);
    let last_modified = obj
        .get("lastModified")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();

    let (arch, total_params, context_length, mut has_vision, is_moe, is_embedding) =
        extract_arch_and_meta(&obj, &repo_id);
    let support = classify_architecture_support(&arch);
    let name = clean_display_name(&repo_id);

    let mut mmproj_candidates: Vec<HfMmprojFile> = Vec::new();
    // Group split GGUFs by normalized prefix so multi-shard variants appear once with summed size.
    let mut split_groups: BTreeMap<String, (String, String, u64, usize)> = BTreeMap::new();
    let mut single_files: Vec<(String, String, u64)> = Vec::new();

    if let Some(siblings) = obj.get("siblings").and_then(JsonValue::as_array) {
        for sib in siblings {
            let Some(rfilename) = sib.get("rfilename").and_then(JsonValue::as_str) else {
                continue;
            };
            if !rfilename.to_ascii_lowercase().ends_with(".gguf") {
                continue;
            }
            let size_bytes = sib
                .get("lfs")
                .and_then(|l| l.get("size"))
                .and_then(JsonValue::as_u64)
                .or_else(|| sib.get("size").and_then(JsonValue::as_u64))
                .unwrap_or(0);
            let filename = Path::new(rfilename)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(rfilename)
                .to_owned();

            let (is_mmproj, is_imatrix) = is_mmproj_or_imatrix(rfilename);
            if is_imatrix {
                continue;
            }
            if is_mmproj {
                has_vision = true;
                let download_url = format!(
                    "https://huggingface.co/{repo_id}/resolve/main/{}",
                    encode_hf_path(rfilename)
                );
                mmproj_candidates.push(HfMmprojFile {
                    rfilename: rfilename.to_owned(),
                    filename,
                    size_bytes,
                    download_url,
                });
                continue;
            }

            if let Some((prefix, shard_idx, total_shards, _)) =
                parse_split_gguf_filename(Path::new(&filename))
            {
                let key = format!(
                    "{}/{}",
                    Path::new(rfilename)
                        .parent()
                        .and_then(|p| p.to_str())
                        .unwrap_or(""),
                    prefix
                );
                let entry = split_groups.entry(key).or_insert_with(|| {
                    (
                        rfilename.to_owned(),
                        filename.clone(),
                        0,
                        total_shards as usize,
                    )
                });
                entry.2 = entry.2.saturating_add(size_bytes);
                if shard_idx == 1 {
                    entry.0 = rfilename.to_owned();
                    entry.1 = filename;
                }
            } else {
                single_files.push((rfilename.to_owned(), filename, size_bytes));
            }
        }
    }

    // Prefer F16 > BF16 > Q8_0 mmproj companion file when multiple vision projectors exist.
    mmproj_candidates.sort_by_key(|m| {
        let u = m.filename.to_ascii_uppercase();
        if u.contains("F16") && !u.contains("BF16") {
            0
        } else if u.contains("BF16") {
            1
        } else if u.contains("Q8_0") {
            2
        } else {
            3
        }
    });
    let mmproj = mmproj_candidates.into_iter().next();
    let mmproj_bytes = mmproj.as_ref().map(|m| m.size_bytes).unwrap_or(0);

    let mut quants: Vec<HfQuantFile> = Vec::new();
    for (rfilename, filename, size_bytes) in single_files {
        let quant = extract_quant_label(&filename);
        let (fit_badge, fit_level, recommended_profile, fit_warning) =
            evaluate_hardware_fit(size_bytes.saturating_add(mmproj_bytes), hw);
        let installed = installed_filenames
            .iter()
            .any(|f| f.eq_ignore_ascii_case(&filename));
        let download_url = format!(
            "https://huggingface.co/{repo_id}/resolve/main/{}",
            encode_hf_path(&rfilename)
        );
        quants.push(HfQuantFile {
            rfilename,
            filename,
            quant,
            size_bytes,
            download_url,
            is_split: false,
            shard_count: 1,
            fit_badge,
            fit_level,
            fit_warning,
            recommended_profile,
            recommended: false,
            installed,
        });
    }

    for (_, (rfilename, filename, total_size, shard_count)) in split_groups {
        let quant = extract_quant_label(&filename);
        let (fit_badge, fit_level, recommended_profile, fit_warning) =
            evaluate_hardware_fit(total_size.saturating_add(mmproj_bytes), hw);
        let installed = installed_filenames
            .iter()
            .any(|f| f.eq_ignore_ascii_case(&filename));
        let download_url = format!(
            "https://huggingface.co/{repo_id}/resolve/main/{}",
            encode_hf_path(&rfilename)
        );
        quants.push(HfQuantFile {
            rfilename,
            filename,
            quant,
            size_bytes: total_size,
            download_url,
            is_split: true,
            shard_count: shard_count.max(2),
            fit_badge,
            fit_level,
            fit_warning,
            recommended_profile,
            recommended: false,
            installed,
        });
    }

    // Sort smallest-to-largest for clear visual scanning, then mark the Smart Quant Pick.
    quants.sort_by_key(|q| (q.is_split, q.size_bytes));
    if let Some(best_idx) = pick_best_quant_index(&quants, hw) {
        quants[best_idx].recommended = true;
    }

    let est_bytes = quants
        .iter()
        .find(|q| q.recommended)
        .map(|q| q.size_bytes)
        .unwrap_or_else(|| ((total_params as f64) * 0.55) as u64);
    let lang_badge = infer_language_capability(&name, &arch, est_bytes);

    Ok(HfRepoInspection {
        repo_id: repo_id.clone(),
        name,
        author,
        trusted,
        downloads,
        likes,
        last_modified,
        architecture: if arch.is_empty() {
            "unknown".to_owned()
        } else {
            arch
        },
        total_params,
        params_label: format_param_count(total_params),
        context_length,
        has_vision,
        is_moe,
        is_embedding,
        support_status: support.status_str,
        support_reason_en: support.reason_en,
        support_reason_bm: support.reason_bm,
        lang_badge,
        mmproj,
        quants,
        hf_url: format!("https://huggingface.co/{repo_id}"),
    })
}

fn list_installed_gguf_filenames() -> Vec<String> {
    let dir = models_dir();
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if !p.is_file() {
                return None;
            }
            let name = p.file_name()?.to_str()?;
            if name.to_ascii_lowercase().ends_with(".gguf") {
                Some(name.to_owned())
            } else {
                None
            }
        })
        .collect()
}

fn format_discovered_model_json(m: &HfDiscoveredModel) -> String {
    format!(
        r#"{{"repo_id":{},"name":{},"author":{},"trusted":{},"downloads":{},"likes":{},"last_modified":{},"architecture":{},"total_params":{},"params_label":{},"context_length":{},"has_vision":{},"is_moe":{},"is_embedding":{},"support_status":{},"support_reason_en":{},"support_reason_bm":{},"lang_badge":{},"hf_url":{}}}"#,
        json_string(&m.repo_id),
        json_string(&m.name),
        json_string(&m.author),
        m.trusted,
        m.downloads,
        m.likes,
        json_string(&m.last_modified),
        json_string(&m.architecture),
        m.total_params,
        json_string(&m.params_label),
        m.context_length,
        m.has_vision,
        m.is_moe,
        m.is_embedding,
        json_string(m.support_status),
        json_string(m.support_reason_en),
        json_string(m.support_reason_bm),
        json_string(m.lang_badge),
        json_string(&m.hf_url),
    )
}

/// Serializes an `HfRepoInspection` to JSON for `GET /api/models/hf-repo`.
pub fn format_repo_inspection_json(rep: &HfRepoInspection) -> String {
    let mmproj_json = match &rep.mmproj {
        Some(mm) => format!(
            r#"{{"rfilename":{},"filename":{},"size_bytes":{},"download_url":{}}}"#,
            json_string(&mm.rfilename),
            json_string(&mm.filename),
            mm.size_bytes,
            json_string(&mm.download_url),
        ),
        None => "null".to_owned(),
    };
    let quants_json = rep
        .quants
        .iter()
        .map(|q| {
            format!(
                r#"{{"rfilename":{},"filename":{},"quant":{},"size_bytes":{},"download_url":{},"is_split":{},"shard_count":{},"fit_badge":{},"fit_level":{},"fit_warning":{},"recommended_profile":{},"recommended":{},"installed":{}}}"#,
                json_string(&q.rfilename),
                json_string(&q.filename),
                json_string(&q.quant),
                q.size_bytes,
                json_string(&q.download_url),
                q.is_split,
                q.shard_count,
                json_string(q.fit_badge),
                json_string(q.fit_level),
                json_string(&q.fit_warning),
                json_string(q.recommended_profile),
                q.recommended,
                q.installed,
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    format!(
        r#"{{"ok":true,"repo_id":{},"name":{},"author":{},"trusted":{},"downloads":{},"likes":{},"last_modified":{},"architecture":{},"total_params":{},"params_label":{},"context_length":{},"has_vision":{},"is_moe":{},"is_embedding":{},"support_status":{},"support_reason_en":{},"support_reason_bm":{},"lang_badge":{},"hf_url":{},"mmproj":{mmproj_json},"quants":[{quants_json}]}}"#,
        json_string(&rep.repo_id),
        json_string(&rep.name),
        json_string(&rep.author),
        rep.trusted,
        rep.downloads,
        rep.likes,
        json_string(&rep.last_modified),
        json_string(&rep.architecture),
        rep.total_params,
        json_string(&rep.params_label),
        rep.context_length,
        rep.has_vision,
        rep.is_moe,
        rep.is_embedding,
        json_string(rep.support_status),
        json_string(rep.support_reason_en),
        json_string(rep.support_reason_bm),
        json_string(rep.lang_badge),
        json_string(&rep.hf_url),
    )
}

/// Queries HuggingFace Hub for trending, newest, or searched GGUF models with Engine Compatibility
/// Guard and a 15-minute in-memory cache.
pub fn discover_live_models_json(
    cache: &DiscoveryCache,
    query: &str,
    sort: &str,
    trusted_only: bool,
    only_supported: bool,
    force_refresh: bool,
) -> std::result::Result<String, String> {
    let q_trimmed = query.trim();
    let hf_sort = match sort.trim().to_ascii_lowercase().as_str() {
        "newest" | "lastmodified" | "recent" => "lastModified",
        "downloads" | "popular" => "downloads",
        _ => "trendingScore",
    };

    let direct_repo = normalize_hf_repo_id(q_trimmed);
    let cache_key = format!(
        "discover|q={}|sort={}|trusted={}|sup={}",
        q_trimmed.to_ascii_lowercase(),
        hf_sort,
        trusted_only,
        only_supported
    );
    if !force_refresh && let Some(cached) = cache.get(&cache_key) {
        return Ok(cached);
    }

    let expand_params = "expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified&expand[]=tags&expand[]=author&expand[]=pipeline_tag";
    let mut models: Vec<HfDiscoveredModel> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut trusted_fallback = false;

    if q_trimmed.is_empty() && trusted_only {
        // Fetch trending/newest from Unsloth + global GGUF pool filtered to TRUSTED_HF_PUBLISHERS.
        let unsloth_url = format!(
            "https://huggingface.co/api/models?author=unsloth&filter=gguf&sort={hf_sort}&direction=-1&limit=16&{expand_params}"
        );
        let global_url = format!(
            "https://huggingface.co/api/models?filter=gguf&sort={hf_sort}&direction=-1&limit=50&{expand_params}"
        );
        let mut first_err: Option<String> = None;
        for url in [&unsloth_url, &global_url] {
            match fetch_https_json(url, 12) {
                Ok(raw) => {
                    if let Ok(parsed) = parse_hf_discovery_list_json(&raw, true, only_supported) {
                        for m in parsed {
                            if seen.insert(m.repo_id.to_ascii_lowercase()) {
                                models.push(m);
                            }
                        }
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if models.is_empty()
            && let Some(err) = first_err
        {
            return Err(err);
        }
        // Sort merged trusted results cleanly according to requested sort mode.
        match hf_sort {
            "lastModified" => models.sort_by(|a, b| b.last_modified.cmp(&a.last_modified)),
            "downloads" => models.sort_by_key(|a| std::cmp::Reverse(a.downloads)),
            _ => models.sort_by(|a, b| {
                // Prioritize supported models with high downloads + likes on trending view.
                let score = |m: &HfDiscoveredModel| (m.likes.saturating_mul(250)).saturating_add(m.downloads / 100);
                score(b).cmp(&score(a))
            }),
        }
    } else {
        let search_term = direct_repo.as_deref().unwrap_or(q_trimmed);
        let url = if search_term.is_empty() {
            format!(
                "https://huggingface.co/api/models?filter=gguf&sort={hf_sort}&direction=-1&limit=30&{expand_params}"
            )
        } else {
            format!(
                "https://huggingface.co/api/models?search={}&filter=gguf&sort={hf_sort}&direction=-1&limit=40&{expand_params}",
                url_encode_component(search_term)
            )
        };
        let raw = fetch_https_json(&url, 12)?;
        models = parse_hf_discovery_list_json(&raw, trusted_only, only_supported)?;
        if models.is_empty() && trusted_only && !search_term.is_empty() {
            // If user searched a specific community model not from a trusted org, retry unfiltered
            // and flag `trusted_fallback` so the UI shows a clear community-repo indicator.
            models = parse_hf_discovery_list_json(&raw, false, only_supported)?;
            trusted_fallback = !models.is_empty();
        }
        for m in &models {
            seen.insert(m.repo_id.to_ascii_lowercase());
        }
    }

    models.truncate(24);
    let models_json = models
        .iter()
        .map(format_discovered_model_json)
        .collect::<Vec<_>>()
        .join(",");
    let direct_json = direct_repo
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());

    let response = format!(
        r#"{{"ok":true,"source":"huggingface","sort":{},"trusted_only":{},"trusted_fallback":{},"only_supported":{},"direct_repo":{direct_json},"count":{},"models":[{models_json}]}}"#,
        json_string(hf_sort),
        trusted_only,
        trusted_fallback,
        only_supported,
        models.len(),
    );
    cache.put(cache_key, response.clone());
    Ok(response)
}

/// Inspects a specific HuggingFace GGUF repository (`owner/repo`, `hf://...`, or HF URL),
/// returning all downloadable quants scored against `hw`, companion `mmproj`, and Engine Compatibility.
pub fn inspect_live_repo_json(
    cache: &DiscoveryCache,
    repo_input: &str,
    force_refresh: bool,
    hw: &HardwareProfile,
) -> std::result::Result<String, String> {
    let repo_id = normalize_hf_repo_id(repo_input).ok_or_else(|| {
        "invalid HuggingFace repository format; expected `owner/repo` or `https://huggingface.co/owner/repo`"
            .to_owned()
    })?;
    let cache_key = format!("repo_raw|{}", repo_id.to_ascii_lowercase());
    let raw = if !force_refresh && let Some(cached) = cache.get(&cache_key) {
        cached
    } else {
        let url = format!("https://huggingface.co/api/models/{repo_id}?blobs=true");
        let fetched = fetch_https_json(&url, 12)?;
        cache.put(cache_key, fetched.clone());
        fetched
    };

    let installed = list_installed_gguf_filenames();
    let inspection = parse_hf_repo_inspection_json(&raw, hw, &installed)?;
    Ok(format_repo_inspection_json(&inspection))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cipanion_scheduler::{GpuInfo, GpuVendor, HardwareProfile};

    fn sample_hw(vram_gib: u64, ram_gib: u64) -> HardwareProfile {
        let gib = 1024 * 1024 * 1024;
        let gpus = if vram_gib > 0 {
            vec![GpuInfo {
                name: "Test GPU".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: vram_gib * gib,
                vram_free_bytes: vram_gib * gib,
                unified_memory: false,
            }]
        } else {
            Vec::new()
        };
        HardwareProfile::custom(8, ram_gib * gib, (ram_gib.saturating_sub(2)) * gib, gpus)
    }

    #[test]
    fn normalizes_hf_repo_identifiers_and_blocks_traversal() {
        assert_eq!(
            normalize_hf_repo_id("unsloth/Inkling-2-Mini-GGUF").as_deref(),
            Some("unsloth/Inkling-2-Mini-GGUF")
        );
        assert_eq!(
            normalize_hf_repo_id("hf://unsloth/Qwen3.5-4B-GGUF").as_deref(),
            Some("unsloth/Qwen3.5-4B-GGUF")
        );
        assert_eq!(
            normalize_hf_repo_id("https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main")
                .as_deref(),
            Some("unsloth/gemma-4-E4B-it-GGUF")
        );
        assert!(normalize_hf_repo_id("../etc/passwd").is_none());
        assert!(normalize_hf_repo_id("single-word").is_none());
    }

    #[test]
    fn extracts_unsloth_dynamic_and_standard_quant_labels() {
        assert_eq!(
            extract_quant_label("Inkling-2-Mini-UD-Q4_K_M.gguf"),
            "UD-Q4_K_M"
        );
        assert_eq!(extract_quant_label("Qwen3.5-4B-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(extract_quant_label("gpt-oss-20b-MXFP4.gguf"), "MXFP4");
        assert_eq!(
            extract_quant_label("Llama-3.3-70B-Q4_K_M-00001-of-00002.gguf"),
            "Q4_K_M"
        );
    }

    #[test]
    fn compatibility_guard_distinguishes_supported_and_looped_inkling_models() {
        let raw = r#"[
            {
                "id": "unsloth/Qwen3.8-27B-GGUF",
                "author": "unsloth",
                "downloads": 8653791,
                "likes": 6071,
                "lastModified": "2026-11-28T10:00:00.000Z",
                "tags": ["gguf", "unsloth"],
                "gguf": {"total": 27320697856, "architecture": "qwen35", "context_length": 262144}
            },
            {
                "id": "unsloth/Inkling-2-Mini-GGUF",
                "author": "unsloth",
                "downloads": 4862336,
                "likes": 1654,
                "lastModified": "2026-11-23T16:29:50.000Z",
                "pipeline_tag": "image-text-to-text",
                "tags": ["gguf", "moe", "image-text-to-text", "unsloth"],
                "gguf": {"total": 26070390272, "architecture": "inkling2_loop", "context_length": 1048576}
            },
            {
                "id": "unsloth/Qwen3.8-Flash-Next-GGUF",
                "author": "unsloth",
                "downloads": 6100000,
                "likes": 1800,
                "lastModified": "2026-11-30T10:00:00.000Z",
                "tags": ["gguf", "unsloth"],
                "gguf": {"total": 177000000000, "architecture": "qwen4exp", "context_length": 262144}
            },
            {
                "id": "randomuser/Unverified-Model-GGUF",
                "author": "randomuser",
                "downloads": 50,
                "likes": 1,
                "tags": ["gguf"],
                "gguf": {"total": 4000000000, "architecture": "llama"}
            }
        ]"#;

        let trusted = parse_hf_discovery_list_json(raw, true, false).unwrap();
        assert_eq!(trusted.len(), 3);
        assert_eq!(trusted[0].repo_id, "unsloth/Qwen3.8-27B-GGUF");
        assert_eq!(trusted[0].support_status, "supported");
        assert_eq!(trusted[0].params_label, "27.3B");

        assert_eq!(trusted[1].repo_id, "unsloth/Inkling-2-Mini-GGUF");
        assert_eq!(trusted[1].support_status, "supported");
        assert!(trusted[1].has_vision);
        assert!(trusted[1].is_moe);

        assert_eq!(trusted[2].repo_id, "unsloth/Qwen3.8-Flash-Next-GGUF");
        assert_eq!(trusted[2].support_status, "unsupported");

        let only_sup = parse_hf_discovery_list_json(raw, true, true).unwrap();
        assert_eq!(only_sup.len(), 2);
        assert_eq!(only_sup[0].repo_id, "unsloth/Qwen3.8-27B-GGUF");
        assert_eq!(only_sup[1].repo_id, "unsloth/Inkling-2-Mini-GGUF");
    }

    #[test]
    fn repo_inspection_pairs_mmproj_groups_shards_and_picks_smart_quant() {
        let raw = r#"{
            "id": "unsloth/Qwen3.5-4B-GGUF",
            "author": "unsloth",
            "downloads": 1732934,
            "likes": 910,
            "lastModified": "2026-11-25T12:00:00.000Z",
            "pipeline_tag": "image-text-to-text",
            "tags": ["gguf", "unsloth"],
            "gguf": {"total": 4205751296, "architecture": "qwen35", "context_length": 262144},
            "siblings": [
                {"rfilename": "imatrix_clean.gguf", "size": 123456},
                {"rfilename": "mmproj-F16.gguf", "size": 450000000},
                {"rfilename": "mmproj-BF16.gguf", "size": 450000000},
                {"rfilename": "Qwen3.5-4B-UD-Q4_K_M.gguf", "lfs": {"size": 2740000000}},
                {"rfilename": "Qwen3.5-4B-Q8_0.gguf", "lfs": {"size": 4400000000}},
                {"rfilename": "Qwen3.5-4B-F16-00001-of-00002.gguf", "lfs": {"size": 4200000000}},
                {"rfilename": "Qwen3.5-4B-F16-00002-of-00002.gguf", "lfs": {"size": 4200000000}}
            ]
        }"#;

        let hw_8gb = sample_hw(6, 16);
        let rep = parse_hf_repo_inspection_json(raw, &hw_8gb, &["Qwen3.5-4B-Q8_0.gguf".to_owned()])
            .unwrap();
        assert_eq!(rep.support_status, "supported");
        assert!(rep.has_vision);
        assert_eq!(
            rep.mmproj.as_ref().map(|m| m.filename.as_str()),
            Some("mmproj-F16.gguf")
        );
        // imatrix excluded; 2 single quants + 1 grouped split F16 = 3 quants.
        assert_eq!(rep.quants.len(), 3);
        let rec = rep.quants.iter().find(|q| q.recommended).unwrap();
        assert_eq!(rec.quant, "UD-Q4_K_M");
        assert_eq!(rec.fit_level, "optimal");
        let q8 = rep.quants.iter().find(|q| q.quant == "Q8_0").unwrap();
        assert!(q8.installed);
        let split = rep.quants.iter().find(|q| q.is_split).unwrap();
        assert_eq!(split.shard_count, 2);
        assert_eq!(split.size_bytes, 8_400_000_000);
    }

    #[test]
    fn validates_safe_download_urls() {
        assert!(is_safe_model_download_url(
            "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf"
        ));
        assert!(!is_safe_model_download_url("http://huggingface.co/a/b.gguf"));
        assert!(!is_safe_model_download_url("https://evil.example/model.gguf"));
        assert!(!is_safe_model_download_url(
            "https://huggingface.co/../../etc/passwd"
        ));
    }
}
