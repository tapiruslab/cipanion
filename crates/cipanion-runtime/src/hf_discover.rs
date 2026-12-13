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
    ArchSupportTier, classify_architecture_support, is_auxiliary_draft_arch,
    parse_split_gguf_filename,
};
use cipanion_scheduler::HardwareProfile;

use crate::json::{JsonValue, json_string, parse_json};
use crate::model_hub::{
    ModelTimelineInfo, evaluate_hardware_fit, infer_language_capability, infer_model_timeline,
    is_embedding_only_model, models_dir,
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
    pub est_size_bytes: u64,
    pub fit_badge: &'static str,
    pub fit_level: &'static str,
    pub fit_warning: String,
    pub recommended_profile: &'static str,
    pub pc_rank_score: i32,
    pub pc_rank: usize,
    pub family_key: String,
    pub timeline: ModelTimelineInfo,
}

/// Companion vision projector (`mmproj*.gguf`) found inside a HuggingFace GGUF repo.
#[derive(Debug, Clone)]
pub struct HfMmprojFile {
    pub rfilename: String,
    pub filename: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub download_url: String,
}

/// Single downloadable GGUF quantization variant inside a HuggingFace repo, scored against live hardware.
#[derive(Debug, Clone)]
pub struct HfQuantFile {
    pub rfilename: String,
    pub filename: String,
    pub quant: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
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
    pub timeline: ModelTimelineInfo,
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

fn is_auxiliary_draft_filename(rfilename: &str) -> bool {
    let lower = rfilename.to_ascii_lowercase();
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&lower);
    base.starts_with("dflash-")
        || base.starts_with("dflash_")
        || base.starts_with("eagle-")
        || base.starts_with("eagle3-")
        || base.starts_with("medusa-")
        || base.contains("-dflash-")
        || base.contains("-dflash.")
        || base.contains("_dflash_")
        || base.contains("_dflash.")
        || base.contains("-eagle-")
        || base.contains("-eagle3-")
        || base.contains("-medusa-")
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
    crate::configure_silent_command(&mut cmd);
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

/// Fallback parameter count inference from a HuggingFace repo ID when `gguf.total` is absent.
///
/// Parses tokens like `0.6B`, `4B`, `E4B`, `27B`, `30B`, `135M`, `500M` while explicitly skipping
/// MoE active-parameter suffixes (`A3B`, `A4B`, `A22B`), expert counts (`16E`), and quant/bit tags.
pub fn infer_params_from_repo_id(repo_id: &str) -> u64 {
    let model_part = repo_id.split('/').nth(1).unwrap_or(repo_id);
    for raw_tok in model_part.split(['-', '_', ' ', '+']) {
        let tok = raw_tok.trim();
        if tok.is_empty() || tok.len() > 16 {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        // Skip MoE active params (`a3b`), quant/precision (`q4`, `iq4`, `fp16`, `4bit`), and expert counts (`16e`).
        if lower.starts_with('a')
            || lower.starts_with('q')
            || lower.starts_with('f')
            || lower.starts_with('i')
            || lower.starts_with('u')
            || lower.contains("bit")
            || lower.ends_with('e')
        {
            continue;
        }
        let core = lower.strip_prefix('e').unwrap_or(lower.as_str());
        let (num_str, mult) = if let Some(s) = core.strip_suffix('b') {
            (s, 1_000_000_000.0_f64)
        } else if let Some(s) = core.strip_suffix('m') {
            (s, 1_000_000.0_f64)
        } else {
            continue;
        };
        if num_str.is_empty() || !num_str.chars().all(|c| c.is_ascii_digit() || c == '.') {
            continue;
        }
        if let Ok(val) = num_str.parse::<f64>()
            && val > 0.0
            && val <= 2000.0
        {
            return (val * mult).round() as u64;
        }
    }
    0
}

fn normalize_family_key(repo_id: &str) -> String {
    let clean = clean_display_name(repo_id).to_ascii_lowercase();
    let mut out = String::with_capacity(clean.len());
    let mut prev_dash = false;
    for ch in clean.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn extract_arch_and_meta(obj: &JsonValue, repo_id: &str) -> (String, u64, u64, bool, bool, bool) {
    let gguf = obj.get("gguf");
    let mut arch = gguf
        .and_then(|g| g.get("architecture"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let mut total_params = gguf
        .and_then(|g| g.get("total"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    if total_params == 0 {
        total_params = infer_params_from_repo_id(repo_id);
    }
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
        if lower_repo.contains("dflash") {
            arch = "dflash".to_owned();
        } else if lower_repo.contains("-eagle") || lower_repo.contains("eagle3") {
            arch = "eagle".to_owned();
        } else if lower_repo.contains("-medusa") {
            arch = "medusa".to_owned();
        } else if lower_repo.contains("inkling") || lower_repo.contains("looped") {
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
        let created_at = item
            .get("createdAt")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let iso_hint = if !created_at.trim().is_empty() {
            created_at
        } else {
            last_modified.as_str()
        };

        let (arch, total_params, context_length, has_vision, is_moe, is_embedding) =
            extract_arch_and_meta(item, repo_id);
        let support = classify_architecture_support(&arch);
        if only_supported && support.tier != ArchSupportTier::Supported {
            continue;
        }

        let name = clean_display_name(repo_id);
        let est_size_bytes = if total_params > 0 {
            ((total_params as f64) * 0.58) as u64
        } else {
            2 * 1024 * 1024 * 1024
        };
        let lang_badge = infer_language_capability(&name, &arch, est_size_bytes);
        let family_key = normalize_family_key(repo_id);
        let timeline = infer_model_timeline(&name, repo_id, &arch, repo_id, iso_hint, is_embedding);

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
            est_size_bytes,
            fit_badge: "Unknown",
            fit_level: "good",
            fit_warning: String::new(),
            recommended_profile: "balanced",
            pc_rank_score: 0,
            pc_rank: 0,
            family_key,
            timeline,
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
    let created_at = obj
        .get("createdAt")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let iso_hint = if !created_at.trim().is_empty() {
        created_at
    } else {
        last_modified.as_str()
    };

    let (arch, total_params, context_length, mut has_vision, is_moe, is_embedding) =
        extract_arch_and_meta(&obj, &repo_id);
    let support = classify_architecture_support(&arch);
    let name = clean_display_name(&repo_id);

    let mut mmproj_candidates: Vec<HfMmprojFile> = Vec::new();
    // Group split GGUFs by normalized prefix so multi-shard variants appear once with summed size.
    let mut split_groups: BTreeMap<String, (String, String, u64, usize, Option<String>)> =
        BTreeMap::new();
    let mut single_files: Vec<(String, String, u64, Option<String>)> = Vec::new();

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
            let file_sha256 = sib
                .get("lfs")
                .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| crate::rag::is_valid_sha256_hex(s))
                .map(|s| s.to_ascii_lowercase());
            let filename = Path::new(rfilename)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(rfilename)
                .to_owned();

            let (is_mmproj, is_imatrix) = is_mmproj_or_imatrix(rfilename);
            if is_imatrix {
                continue;
            }
            if is_auxiliary_draft_filename(rfilename) && !is_auxiliary_draft_arch(&arch) {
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
                    sha256: file_sha256,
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
                        file_sha256.clone(),
                    )
                });
                entry.2 = entry.2.saturating_add(size_bytes);
                if shard_idx == 1 {
                    entry.0 = rfilename.to_owned();
                    entry.1 = filename;
                    if file_sha256.is_some() {
                        entry.4 = file_sha256;
                    }
                }
            } else {
                single_files.push((rfilename.to_owned(), filename, size_bytes, file_sha256));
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
    for (rfilename, filename, size_bytes, sha256) in single_files {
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
            sha256,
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

    for (_, (rfilename, filename, total_size, shard_count, sha256)) in split_groups {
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
            sha256,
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

    // Sort smallest-to-largest first, mark the Smart Quant Pick, then promote Best Fit to top.
    quants.sort_by_key(|q| (q.is_split, q.size_bytes));
    if let Some(best_idx) = pick_best_quant_index(&quants, hw) {
        quants[best_idx].recommended = true;
    }
    quants.sort_by_key(|q| (!q.recommended, q.is_split, q.size_bytes));

    let est_bytes = quants
        .iter()
        .find(|q| q.recommended)
        .map(|q| q.size_bytes)
        .unwrap_or_else(|| ((total_params as f64) * 0.55) as u64);
    let lang_badge = infer_language_capability(&name, &arch, est_bytes);
    let timeline = infer_model_timeline(&name, &repo_id, &arch, &repo_id, iso_hint, is_embedding);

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
        timeline,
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
        r#"{{"repo_id":{},"name":{},"author":{},"trusted":{},"downloads":{},"likes":{},"last_modified":{},"architecture":{},"total_params":{},"params_label":{},"context_length":{},"has_vision":{},"is_moe":{},"is_embedding":{},"support_status":{},"support_reason_en":{},"support_reason_bm":{},"lang_badge":{},"hf_url":{},"est_size_bytes":{},"fit_badge":{},"fit_level":{},"fit_warning":{},"recommended_profile":{},"pc_rank_score":{},"pc_rank":{},"release_year":{},"release_label":{},"cutoff_en":{},"cutoff_bm":{},"recency_tier":{}}}"#,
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
        m.est_size_bytes,
        json_string(m.fit_badge),
        json_string(m.fit_level),
        json_string(&m.fit_warning),
        json_string(m.recommended_profile),
        m.pc_rank_score,
        m.pc_rank,
        m.timeline.release_year,
        json_string(&m.timeline.release_label),
        json_string(&m.timeline.cutoff_en),
        json_string(&m.timeline.cutoff_bm),
        json_string(m.timeline.recency_tier),
    )
}

/// Serializes an `HfRepoInspection` to JSON for `GET /api/models/hf-repo`.
pub fn format_repo_inspection_json(rep: &HfRepoInspection) -> String {
    let opt_json_str = |opt: Option<&str>| match opt {
        Some(v) => json_string(v),
        None => "null".to_owned(),
    };
    let mmproj_json = match &rep.mmproj {
        Some(mm) => format!(
            r#"{{"rfilename":{},"filename":{},"size_bytes":{},"sha256":{},"download_url":{}}}"#,
            json_string(&mm.rfilename),
            json_string(&mm.filename),
            mm.size_bytes,
            opt_json_str(mm.sha256.as_deref()),
            json_string(&mm.download_url),
        ),
        None => "null".to_owned(),
    };
    let quants_json = rep
        .quants
        .iter()
        .map(|q| {
            format!(
                r#"{{"rfilename":{},"filename":{},"quant":{},"size_bytes":{},"sha256":{},"download_url":{},"is_split":{},"shard_count":{},"fit_badge":{},"fit_level":{},"fit_warning":{},"recommended_profile":{},"recommended":{},"installed":{}}}"#,
                json_string(&q.rfilename),
                json_string(&q.filename),
                json_string(&q.quant),
                q.size_bytes,
                opt_json_str(q.sha256.as_deref()),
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
        r#"{{"ok":true,"repo_id":{},"name":{},"author":{},"trusted":{},"downloads":{},"likes":{},"last_modified":{},"architecture":{},"total_params":{},"params_label":{},"context_length":{},"has_vision":{},"is_moe":{},"is_embedding":{},"support_status":{},"support_reason_en":{},"support_reason_bm":{},"lang_badge":{},"hf_url":{},"release_year":{},"release_label":{},"cutoff_en":{},"cutoff_bm":{},"recency_tier":{},"mmproj":{mmproj_json},"quants":[{quants_json}]}}"#,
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
        rep.timeline.release_year,
        json_string(&rep.timeline.release_label),
        json_string(&rep.timeline.cutoff_en),
        json_string(&rep.timeline.cutoff_bm),
        json_string(rep.timeline.recency_tier),
    )
}

/// Evaluates live hardware fit (`Full-VRAM`, `Hybrid-VRAM+RAM`, `3-Tier-NVMe-Eco`, etc.)
/// and computes a composite "Most Powerful + Best Fit for Your PC" ranking score for each model.
pub fn score_and_rank_models_for_pc(
    models: &mut Vec<HfDiscoveredModel>,
    hw: &HardwareProfile,
    deduplicate_families: bool,
) {
    let vram_free = hw
        .gpus
        .iter()
        .map(|g| g.vram_free_bytes)
        .max()
        .unwrap_or(0);
    let usable_vram = (vram_free as f64 * 0.85) as u64;

    for m in models.iter_mut() {
        let (fit_badge, fit_level, rec_prof, fit_warning) =
            evaluate_hardware_fit(m.est_size_bytes, hw);
        m.fit_badge = fit_badge;
        m.fit_level = fit_level;
        m.fit_warning = fit_warning;
        m.recommended_profile = rec_prof;

        let compat_score = match m.support_status {
            "supported" => 1000,
            "experimental" => 400,
            _ => -2000,
        };
        let embed_penalty = if m.is_embedding { -500 } else { 0 };
        let fit_score = match fit_level {
            "optimal" => 600,
            "good" => {
                let vram_ratio = (usable_vram as f64 / m.est_size_bytes.max(1) as f64).min(1.0);
                460 + (vram_ratio * 110.0) as i32
            }
            "eco_stream" => 140 + if m.is_moe { 70 } else { 0 },
            _ => -250,
        };
        let params_b = (m.total_params as f64) / 1e9;
        let power_score = if (fit_level == "optimal" || fit_level == "good") && params_b > 0.0 {
            ((params_b.max(0.1).ln() * 65.0) + 150.0).clamp(0.0, 340.0) as i32
        } else if params_b > 0.0 {
            ((params_b.max(0.1).ln() * 15.0) + 30.0).clamp(0.0, 60.0) as i32
        } else {
            0
        };
        let trust_bonus = if m.trusted { 45 } else { 0 };
        let community_score = (((m.likes as f64 + 1.0).ln() * 12.0)
            + ((m.downloads as f64 + 1.0).ln() * 4.0))
            .min(75.0) as i32;
        let vision_bonus = if m.has_vision { 15 } else { 0 };

        m.pc_rank_score =
            compat_score + embed_penalty + fit_score + power_score + trust_bonus + community_score + vision_bonus;
    }

    if deduplicate_families {
        models.sort_by(|a, b| {
            b.pc_rank_score
                .cmp(&a.pc_rank_score)
                .then_with(|| b.downloads.cmp(&a.downloads))
                .then_with(|| b.likes.cmp(&a.likes))
        });
        let mut seen_families = HashSet::new();
        models.retain(|m| {
            if m.family_key.is_empty() {
                true
            } else {
                seen_families.insert(m.family_key.clone())
            }
        });
    }

    for (idx, m) in models.iter_mut().enumerate() {
        m.pc_rank = idx + 1;
    }
}

/// Queries HuggingFace Hub for trending, newest, best-for-PC, or searched GGUF models with
/// live hardware fit scoring, Engine Compatibility Guard, and a 15-minute in-memory cache.
pub fn discover_live_models_json(
    cache: &DiscoveryCache,
    query: &str,
    sort: &str,
    trusted_only: bool,
    only_supported: bool,
    force_refresh: bool,
    hw: &HardwareProfile,
) -> std::result::Result<String, String> {
    let q_trimmed = query.trim();
    let sort_lower = sort.trim().to_ascii_lowercase();
    let is_best_fit = matches!(
        sort_lower.as_str(),
        "best_fit" | "best" | "recommended" | "pc_fit"
    );
    let (canonical_sort, hf_sort) = match sort_lower.as_str() {
        "best_fit" | "best" | "recommended" | "pc_fit" => ("best_fit", "trendingScore"),
        "newest" | "lastmodified" | "recent" => ("lastModified", "lastModified"),
        "downloads" | "popular" => ("downloads", "downloads"),
        _ => ("trendingScore", "trendingScore"),
    };

    let vram_bucket = hw
        .gpus
        .iter()
        .map(|g| g.vram_free_bytes)
        .max()
        .unwrap_or(0)
        / (256 * 1024 * 1024);
    let ram_bucket = hw.ram_available_bytes / (512 * 1024 * 1024);

    let direct_repo = normalize_hf_repo_id(q_trimmed);
    let cache_key = format!(
        "discover|q={}|sort={}|trusted={}|sup={}|vb={}|rb={}",
        q_trimmed.to_ascii_lowercase(),
        canonical_sort,
        trusted_only,
        only_supported,
        vram_bucket,
        ram_bucket,
    );
    if !force_refresh && let Some(cached) = cache.get(&cache_key) {
        return Ok(cached);
    }

    let expand_params = "expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=lastModified&expand[]=createdAt&expand[]=tags&expand[]=author&expand[]=pipeline_tag";
    let mut models: Vec<HfDiscoveredModel> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut trusted_fallback = false;

    if q_trimmed.is_empty() && (trusted_only || is_best_fit) {
        // Fetch live trending + newest pool from HuggingFace GGUF ecosystem so new releases
        // appear automatically without any hardcoded model list.
        let mut urls: Vec<String> = Vec::with_capacity(3);
        urls.push(format!(
            "https://huggingface.co/api/models?author=unsloth&filter=gguf&sort=trendingScore&direction=-1&limit=20&{expand_params}"
        ));
        if is_best_fit {
            urls.push(format!(
                "https://huggingface.co/api/models?author=unsloth&filter=gguf&sort=lastModified&direction=-1&limit=20&{expand_params}"
            ));
        }
        urls.push(format!(
            "https://huggingface.co/api/models?filter=gguf&sort={hf_sort}&direction=-1&limit=50&{expand_params}"
        ));

        let mut first_err: Option<String> = None;
        for url in &urls {
            match fetch_https_json(url, 12) {
                Ok(raw) => {
                    if let Ok(parsed) =
                        parse_hf_discovery_list_json(&raw, trusted_only, only_supported)
                    {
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
        if is_best_fit {
            // Embedding-only models have a dedicated Hub tab and should not crowd chat top picks.
            models.retain(|m| !m.is_embedding);
        }
        score_and_rank_models_for_pc(&mut models, hw, is_best_fit);

        if !is_best_fit {
            match hf_sort {
                "lastModified" => models.sort_by(|a, b| b.last_modified.cmp(&a.last_modified)),
                "downloads" => models.sort_by_key(|a| std::cmp::Reverse(a.downloads)),
                _ => models.sort_by(|a, b| {
                    let score = |m: &HfDiscoveredModel| {
                        (m.likes.saturating_mul(250)).saturating_add(m.downloads / 100)
                    };
                    score(b).cmp(&score(a))
                }),
            }
            for (idx, m) in models.iter_mut().enumerate() {
                m.pc_rank = idx + 1;
            }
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
        score_and_rank_models_for_pc(&mut models, hw, is_best_fit);
        if is_best_fit {
            models.sort_by(|a, b| {
                b.pc_rank_score
                    .cmp(&a.pc_rank_score)
                    .then_with(|| b.downloads.cmp(&a.downloads))
            });
            for (idx, m) in models.iter_mut().enumerate() {
                m.pc_rank = idx + 1;
            }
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
        json_string(canonical_sort),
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
                "id": "unsloth/Qwen9.0-Experimental-GGUF",
                "author": "unsloth",
                "downloads": 6100000,
                "likes": 1800,
                "lastModified": "2026-11-30T10:00:00.000Z",
                "tags": ["gguf", "unsloth"],
                "gguf": {"total": 177000000000, "architecture": "qwen9exp", "context_length": 262144}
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

        assert_eq!(trusted[2].repo_id, "unsloth/Qwen9.0-Experimental-GGUF");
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
                {"rfilename": "mmproj-F16.gguf", "lfs": {"size": 450000000, "oid": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}},
                {"rfilename": "mmproj-BF16.gguf", "size": 450000000},
                {"rfilename": "Qwen3.5-4B-UD-Q4_K_M.gguf", "lfs": {"size": 2740000000, "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}},
                {"rfilename": "Qwen3.5-4B-Q8_0.gguf", "lfs": {"size": 4400000000}},
                {"rfilename": "Qwen3.5-4B-F16-00001-of-00002.gguf", "lfs": {"size": 4200000000, "oid": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}},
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
        assert_eq!(
            rep.mmproj.as_ref().and_then(|m| m.sha256.as_deref()),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        // imatrix excluded; 2 single quants + 1 grouped split F16 = 3 quants.
        assert_eq!(rep.quants.len(), 3);
        let rec = rep.quants.iter().find(|q| q.recommended).unwrap();
        assert_eq!(rec.quant, "UD-Q4_K_M");
        assert_eq!(rec.fit_level, "optimal");
        assert_eq!(
            rec.sha256.as_deref(),
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        );
        let q8 = rep.quants.iter().find(|q| q.quant == "Q8_0").unwrap();
        assert!(q8.installed);
        assert_eq!(q8.sha256, None);
        let split = rep.quants.iter().find(|q| q.is_split).unwrap();
        assert_eq!(split.shard_count, 2);
        assert_eq!(split.size_bytes, 8_400_000_000);
        assert_eq!(
            split.sha256.as_deref(),
            Some("cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc")
        );
        let json = format_repo_inspection_json(&rep);
        assert!(json.contains(
            r#""sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb""#
        ));
    }

    #[test]
    fn infers_param_counts_from_repo_names_ignoring_moe_active_and_quant_tags() {
        assert_eq!(
            infer_params_from_repo_id("unsloth/gemma-4-E4B-it-GGUF"),
            4_000_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("unsloth/gemma-4-E2B-it-GGUF"),
            2_000_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("unsloth/Qwen3-0.6B-GGUF"),
            600_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("unsloth/Qwen3-8B-GGUF"),
            8_000_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("unsloth/Qwen3-30B-A3B-GGUF"),
            30_000_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("unsloth/Qwen3.5-27B-GGUF"),
            27_000_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("bartowski/SmolLM2-135M-Instruct-GGUF"),
            135_000_000
        );
        assert_eq!(
            infer_params_from_repo_id("meta-llama/Llama-4-Scout-17B-16E-Instruct-GGUF"),
            17_000_000_000
        );
    }

    #[test]
    fn ranks_most_powerful_pc_fitting_models_first_and_demotes_heavy_or_unsupported() {
        let raw = r#"[
            {"id":"unsloth/Qwen3-0.6B-GGUF","author":"unsloth","downloads":500000,"likes":400,"tags":["gguf"],"gguf":{"total":600000000,"architecture":"qwen3"}},
            {"id":"unsloth/Qwen3.5-4B-GGUF","author":"unsloth","downloads":1200000,"likes":900,"tags":["gguf"],"gguf":{"total":4200000000,"architecture":"qwen35"}},
            {"id":"bartowski/Qwen3.5-4B-GGUF","author":"bartowski","downloads":100000,"likes":120,"tags":["gguf"],"gguf":{"total":4200000000,"architecture":"qwen35"}},
            {"id":"unsloth/Qwen3-8B-GGUF","author":"unsloth","downloads":950000,"likes":850,"tags":["gguf"],"gguf":{"total":8200000000,"architecture":"qwen3"}},
            {"id":"unsloth/Qwen3.5-27B-GGUF","author":"unsloth","downloads":1500000,"likes":1400,"tags":["gguf"],"gguf":{"total":27300000000,"architecture":"qwen35"}},
            {"id":"unsloth/Llama-3.3-70B-Instruct-GGUF","author":"unsloth","downloads":2000000,"likes":2100,"tags":["gguf"],"gguf":{"total":70500000000,"architecture":"llama"}},
            {"id":"unsloth/Qwen3-Embedding-0.6B-GGUF","author":"unsloth","downloads":300000,"likes":200,"pipeline_tag":"feature-extraction","tags":["gguf"],"gguf":{"total":600000000,"architecture":"qwen3"}},
            {"id":"unsloth/Qwen9.0-Experimental-GGUF","author":"unsloth","downloads":3000000,"likes":2500,"tags":["gguf"],"gguf":{"total":8000000000,"architecture":"qwen9exp"}}
        ]"#;

        // 1. On RTX 3050 6 GB / 16 GB RAM PC: 8B/4B optimal/good chat models must outrank tiny 0.6B,
        //    heavy 70B, embedding models, and unsupported models; duplicate 4B mirror is deduplicated.
        let laptop_hw = sample_hw(6, 16);
        let mut laptop_models = parse_hf_discovery_list_json(raw, true, false).unwrap();
        score_and_rank_models_for_pc(&mut laptop_models, &laptop_hw, true);

        let pos = |repo: &str| laptop_models.iter().position(|m| m.repo_id == repo);
        assert!(pos("bartowski/Qwen3.5-4B-GGUF").is_none(), "duplicate family should deduplicate");
        let p4b = pos("unsloth/Qwen3.5-4B-GGUF").unwrap();
        let p8b = pos("unsloth/Qwen3-8B-GGUF").unwrap();
        let p06b = pos("unsloth/Qwen3-0.6B-GGUF").unwrap();
        let p70b = pos("unsloth/Llama-3.3-70B-Instruct-GGUF").unwrap();
        let pemb = pos("unsloth/Qwen3-Embedding-0.6B-GGUF").unwrap();
        let punsup = pos("unsloth/Qwen9.0-Experimental-GGUF").unwrap();
        assert!(p4b < p06b, "4B Full-VRAM must beat tiny 0.6B");
        assert!(p8b < p06b, "8B good Hybrid must beat tiny 0.6B");
        assert!(p06b < p70b, "0.6B playable must beat heavy 70B on 16GB PC");
        assert!(p4b < pemb && pemb < punsup, "embedding and unsupported demoted cleanly");

        // 2. On 24 GB VRAM / 64 GB RAM workstation: 27B fits Full-VRAM and outranks 4B!
        let ws_hw = sample_hw(24, 64);
        let mut ws_models = parse_hf_discovery_list_json(raw, true, false).unwrap();
        score_and_rank_models_for_pc(&mut ws_models, &ws_hw, true);
        let ws27b = ws_models.iter().position(|m| m.repo_id == "unsloth/Qwen3.5-27B-GGUF").unwrap();
        let ws4b = ws_models.iter().position(|m| m.repo_id == "unsloth/Qwen3.5-4B-GGUF").unwrap();
        assert!(ws27b < ws4b, "27B Full-VRAM must outrank 4B on a 24 GB GPU");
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

    #[test]
    fn filters_auxiliary_draft_ggufs_from_base_repo_and_marks_dflash_unsupported() {
        let base_repo_json = r#"{
            "id": "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
            "author": "nvidia",
            "tags": ["gguf"],
            "gguf": {"architecture": "gemma4", "total": 4000000000, "context_length": 131072},
            "siblings": [
                {"rfilename": "NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf", "size": 2700000000},
                {"rfilename": "dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf", "size": 398892256}
            ]
        }"#;
        let hw = sample_hw(6, 16);
        let inspected = parse_hf_repo_inspection_json(base_repo_json, &hw, &[]).unwrap();
        assert_eq!(inspected.support_status, "supported");
        assert_eq!(inspected.quants.len(), 1);
        assert_eq!(
            inspected.quants[0].filename,
            "NVIDIA-Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf"
        );

        let dflash_list_json = r#"[
            {
                "id": "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-DFlash-GGUF",
                "author": "unsloth",
                "downloads": 12000,
                "likes": 80,
                "tags": ["gguf"]
            }
        ]"#;
        let parsed = parse_hf_discovery_list_json(dflash_list_json, true, false).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].architecture, "dflash");
        assert_eq!(parsed[0].support_status, "unsupported");
        assert!(!parsed[0].is_embedding);
    }
}
