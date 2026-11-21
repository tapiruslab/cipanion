//! Zero-dependency local GGUF model scanner, Smart Hardware Fit advisor, curated HuggingFace
//! Model Hub catalog, and background curl downloader for Cipanion Studio (`Phase 15`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

use cipanion_core::{GgufIndex, ModelLayout, ParseOptions};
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
    pub architecture: &'static str,
    pub params: &'static str,
    pub quant: &'static str,
    pub size_bytes: u64,
    pub url: &'static str,
    pub tier_en: &'static str,
    pub tier_bm: &'static str,
}

pub const CURATED_MODELS: &[CatalogModel] = &[
    CatalogModel {
        id: "smollm2-135m",
        name: "SmolLM2 135M Instruct",
        filename: "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        architecture: "llama",
        params: "135M",
        quant: "Q4_K_M",
        size_bytes: 105_400_000,
        url: "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf",
        tier_en: "English Only • Ultra-Lite • Instant on any 2–4 GB RAM PC",
        tier_bm: "Bahasa Inggeris Sahaja • Ultra-Ringan • Pantas pada PC 2–4 GB RAM",
    },
    CatalogModel {
        id: "qwen2.5-0.5b",
        name: "Qwen2.5 0.5B Instruct",
        filename: "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        architecture: "qwen2",
        params: "0.5B",
        quant: "Q4_K_M",
        size_bytes: 416_000_000,
        url: "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        tier_en: "Good EN / Basic BM (Mixes ID) • Ultra-Compact 4 GB+ RAM",
        tier_bm: "EN Baik / BM Asas (Bercampur ID) • Sangat Padat 4 GB+ RAM",
    },
    CatalogModel {
        id: "llama3.2-1b",
        name: "Llama 3.2 1B Instruct",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        architecture: "llama",
        params: "1.2B",
        quant: "Q4_K_M",
        size_bytes: 808_000_000,
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        tier_en: "Strong English & EU Langs • Fast reasoning on 4–8 GB RAM",
        tier_bm: "Kuat Bahasa Inggeris & Eropah • Penaakulan pantas 4–8 GB RAM",
    },
    CatalogModel {
        id: "qwen2.5-1.5b",
        name: "Qwen2.5 1.5B Instruct",
        filename: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        architecture: "qwen2",
        params: "1.5B",
        quant: "Q4_K_M",
        size_bytes: 1_120_000_000,
        url: "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        tier_en: "Fluent BM & EN (29+ Langs) + Code • Great for 8 GB RAM PCs",
        tier_bm: "Fasih BM & EN (29+ Bahasa) + Kod • Terbaik untuk PC 8 GB RAM",
    },
    CatalogModel {
        id: "qwen2.5-3b",
        name: "Qwen2.5 3B Instruct",
        filename: "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        architecture: "qwen2",
        params: "3.1B",
        quant: "Q4_K_M",
        size_bytes: 2_100_000_000,
        url: "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        tier_en: "Strong BM & EN + Reasoning • Recommended Daily Driver (8–16 GB RAM)",
        tier_bm: "Kuat BM & EN + Penaakulan • Pilihan Harian Terbaik (8–16 GB RAM)",
    },
    CatalogModel {
        id: "qwen2.5-7b",
        name: "Qwen2.5 7B Instruct",
        filename: "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        architecture: "qwen2",
        params: "7.6B",
        quant: "Q4_K_M",
        size_bytes: 4_680_000_000,
        url: "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        tier_en: "Pro BM & EN Fluency + Advanced Coding • 16 GB RAM / 3-Tier NVMe",
        tier_bm: "Kefasihan BM & EN Tahap Pro + Kod Lanjutan • 16 GB RAM / 3-Tier NVMe",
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
    pub strategy: String,
    pub recommended_profile: &'static str,
    pub lang_badge: &'static str,
}

/// Infers the model's multilingual & Bahasa Melayu capability from its family and parameter size.
pub fn infer_language_capability(name: &str, arch: &str, size_bytes: u64) -> &'static str {
    let lower = format!("{name} {arch}").to_ascii_lowercase();
    if lower.contains("smollm") || size_bytes < 220 * MIB {
        "EN Only • Ultra-Lite"
    } else if lower.contains("qwen") {
        if size_bytes < 700 * MIB {
            "EN + Basic BM/SEA (0.5B)"
        } else if size_bytes < 1700 * MIB {
            "Fluent BM & EN (29+ Langs) + Code"
        } else {
            "Strong BM & EN (29+ Langs) + Code"
        }
    } else if lower.contains("gemma") || lower.contains("sea-lion") || lower.contains("sailor") {
        "Fluent BM/SEA & EN"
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
            let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if seen_paths.contains(&canonical) {
                continue;
            }
            seen_paths.push(canonical);

            let size_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_owned();
            let path_str = path.to_string_lossy().into_owned();

            if let Ok(index) = GgufIndex::from_file(&path, &ParseOptions::default()) {
                let layout = ModelLayout::from_gguf(&index);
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
                    strategy: plan.strategy.to_string(),
                    recommended_profile,
                    lang_badge,
                });
            } else {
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

/// Evaluates how a model of `model_bytes` fits on `hw`, returning `(fit_badge, fit_level, recommended_profile)`.
pub fn evaluate_hardware_fit(
    model_bytes: u64,
    hw: &HardwareProfile,
) -> (&'static str, &'static str, &'static str) {
    let vram_free = hw
        .gpus
        .iter()
        .map(|g| g.vram_free_bytes)
        .max()
        .unwrap_or(0);
    let usable_vram = (vram_free as f64 * 0.85) as u64;
    let usable_ram = (hw.ram_available_bytes as f64 * 0.80) as u64;
    let kv_overhead = 256 * MIB;
    let prof = recommend_profile(model_bytes, hw);

    if usable_vram > 0 && model_bytes + kv_overhead <= usable_vram {
        ("Full-VRAM", "optimal", prof)
    } else if model_bytes + kv_overhead <= usable_vram + usable_ram {
        if usable_vram > 0 {
            ("Hybrid-VRAM+RAM", "good", prof)
        } else {
            ("RAM-Resident", "good", prof)
        }
    } else {
        ("3-Tier-NVMe-Eco", "eco_stream", "eco")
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
        let safe_name = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| s.ends_with(".gguf"))
            .ok_or_else(|| "filename must end with .gguf".to_owned())?
            .to_owned();

        let dir = models_dir();
        let dest = dir.join(&safe_name);
        let part = dir.join(format!("{safe_name}.part"));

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
                filename: safe_name.clone(),
                dest_path: dest.to_string_lossy().into_owned(),
                part_path: part.to_string_lossy().into_owned(),
                downloaded_bytes: fs::metadata(&part).map(|m| m.len()).unwrap_or(0),
                total_bytes: expected_bytes,
                status: "downloading".to_owned(),
                error: None,
            };
        }

        let state_cl = Arc::clone(&self.state);
        let url_owned = url.to_owned();
        let dest_cl = dest.clone();

        thread::spawn(move || {
            let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
            let status = Command::new(curl_bin)
                .args(["-fL", "--retry", "3", "-o"])
                .arg(&part)
                .arg(&url_owned)
                .status();

            let mut guard = state_cl
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.active = false;

            match status {
                Ok(s) if s.success() => {
                    let final_len = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                    if let Err(e) = fs::rename(&part, &dest_cl) {
                        guard.status = "error".to_owned();
                        guard.error = Some(format!("failed to finalize downloaded file: {e}"));
                    } else {
                        guard.downloaded_bytes = final_len;
                        if guard.total_bytes == 0 {
                            guard.total_bytes = final_len;
                        }
                        guard.status = "completed".to_owned();
                    }
                }
                Ok(s) => {
                    guard.status = "error".to_owned();
                    guard.error = Some(format!("curl exited with status {s}"));
                }
                Err(e) => {
                    guard.status = "error".to_owned();
                    guard.error = Some(format!("failed to spawn curl: {e}"));
                }
            }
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
                guard.downloaded_bytes = meta.len();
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
            format!(
                r#"{{"name":{},"filename":{},"path":{},"size_bytes":{},"architecture":{},"layers":{},"is_moe":{},"strategy":{},"recommended_profile":{},"lang_badge":{}}}"#,
                json_string(&m.name),
                json_string(&m.filename),
                json_string(&m.path),
                m.size_bytes,
                json_string(&m.architecture),
                m.layers,
                m.is_moe,
                json_string(&m.strategy),
                json_string(m.recommended_profile),
                json_string(m.lang_badge),
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let catalog_json = CURATED_MODELS
        .iter()
        .map(|c| {
            let local_file = dir.join(c.filename);
            let installed_match = local.iter().find(|l| l.filename.eq_ignore_ascii_case(c.filename));
            let installed = installed_match.is_some() || local_file.is_file();
            let path_str = installed_match
                .map(|l| l.path.clone())
                .unwrap_or_else(|| local_file.to_string_lossy().into_owned());
            let (fit_badge, fit_level, rec_prof) = evaluate_hardware_fit(c.size_bytes, hw);
            let lang_badge = infer_language_capability(c.name, c.architecture, c.size_bytes);
            format!(
                r#"{{"id":{},"name":{},"filename":{},"architecture":{},"params":{},"quant":{},"size_bytes":{},"url":{},"tier_en":{},"tier_bm":{},"lang_badge":{},"installed":{},"local_path":{},"fit_badge":{},"fit_level":{},"recommended_profile":{}}}"#,
                json_string(c.id),
                json_string(c.name),
                json_string(c.filename),
                json_string(c.architecture),
                json_string(c.params),
                json_string(c.quant),
                c.size_bytes,
                json_string(c.url),
                json_string(c.tier_en),
                json_string(c.tier_bm),
                json_string(lang_badge),
                installed,
                json_string(&path_str),
                json_string(fit_badge),
                json_string(fit_level),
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
