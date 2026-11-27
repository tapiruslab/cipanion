//! Ollama-Compatible `Modelfile` Parser & Local Model Alias Registry (`cipanion create`, `POST /api/create`).
//!
//! Allows developers and enterprises to package custom system prompts, sampling parameters,
//! context lengths, stop sequences, and GGUF LoRA adapters into reusable named model aliases
//! stored under `~/.cipanion/models/aliases/<name>.json`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::model_hub::models_dir;

/// Parsed Ollama-compatible `Modelfile` specification.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Modelfile {
    pub from: String,
    pub system: Option<String>,
    pub template: Option<String>,
    pub license: Option<String>,
    pub adapters: Vec<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repeat_penalty: Option<f32>,
    pub num_ctx: Option<usize>,
    pub num_predict: Option<usize>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

/// Stored alias record linking a friendly model name (e.g. `finance-assistant`) to a base
/// GGUF model + `Modelfile` defaults.
#[derive(Debug, Clone)]
pub struct ModelAlias {
    pub name: String,
    pub modelfile: Modelfile,
}

impl Modelfile {
    /// Parses a standard `Modelfile` text document (`FROM`, `SYSTEM`, `PARAMETER`, `ADAPTER`,
    /// `TEMPLATE`, `LICENSE`, supporting single-line and triple-quoted `"""..."""` values).
    pub fn parse(src: &str) -> Result<Self> {
        let mut mf = Self::default();
        let lines: Vec<&str> = src.lines().collect();
        let mut i = 0usize;

        while i < lines.len() {
            let line = lines[i].trim();
            i += 1;
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (directive_raw, rest_raw) = match line.split_once(char::is_whitespace) {
                Some((d, r)) => (d, r.trim()),
                None => continue,
            };
            let directive = directive_raw.to_ascii_uppercase();

            // Helper to consume triple-quoted multi-line blocks `""" ... """`.
            let value = if let Some(after_open) = rest_raw.strip_prefix("\"\"\"") {
                if let Some(inline_end) = after_open.find("\"\"\"") {
                    after_open[..inline_end].to_owned()
                } else {
                    let mut buf = after_open.to_owned();
                    while i < lines.len() {
                        let next_l = lines[i];
                        i += 1;
                        if let Some(close_pos) = next_l.find("\"\"\"") {
                            if !buf.is_empty() {
                                buf.push('\n');
                            }
                            buf.push_str(&next_l[..close_pos]);
                            break;
                        }
                        if !buf.is_empty() {
                            buf.push('\n');
                        }
                        buf.push_str(next_l);
                    }
                    buf
                }
            } else {
                unquote(rest_raw).to_owned()
            };

            match directive.as_str() {
                "FROM" => mf.from = value.trim().to_owned(),
                "SYSTEM" => mf.system = Some(value),
                "TEMPLATE" => mf.template = Some(value),
                "LICENSE" => mf.license = Some(value),
                "ADAPTER" => {
                    let trimmed = value.trim();
                    if !trimmed.is_empty() {
                        mf.adapters.push(trimmed.to_owned());
                    }
                }
                "PARAMETER" => {
                    if let Some((pk, pv_raw)) = rest_raw.split_once(char::is_whitespace) {
                        let key = pk.trim().to_ascii_lowercase();
                        let pv = unquote(pv_raw.trim());
                        match key.as_str() {
                            "temperature" => mf.temperature = pv.parse::<f32>().ok(),
                            "top_p" => mf.top_p = pv.parse::<f32>().ok(),
                            "top_k" => mf.top_k = pv.parse::<usize>().ok(),
                            "repeat_penalty" => mf.repeat_penalty = pv.parse::<f32>().ok(),
                            "num_ctx" => mf.num_ctx = pv.parse::<usize>().ok(),
                            "num_predict" => mf.num_predict = pv.parse::<usize>().ok(),
                            "seed" => mf.seed = pv.parse::<u64>().ok(),
                            "stop" if !pv.is_empty() => {
                                mf.stop.push(pv.to_owned());
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        if mf.from.is_empty() {
            return Err(RuntimeError::Http(
                "Modelfile missing required `FROM <model>` directive".to_owned(),
            ));
        }
        Ok(mf)
    }

    pub fn to_json_string(&self) -> String {
        let sys = self
            .system
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        let tmpl = self
            .template
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        let lic = self
            .license
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        let adapters_j: Vec<String> = self.adapters.iter().map(|s| json_string(s)).collect();
        let stops_j: Vec<String> = self.stop.iter().map(|s| json_string(s)).collect();
        let opt_f32 = |v: Option<f32>| v.map(|x| format!("{x}")).unwrap_or_else(|| "null".to_owned());
        let opt_usize = |v: Option<usize>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".to_owned());
        let opt_u64 = |v: Option<u64>| v.map(|x| x.to_string()).unwrap_or_else(|| "null".to_owned());
        format!(
            r#"{{"from":{},"system":{sys},"template":{tmpl},"license":{lic},"adapters":[{}],"temperature":{},"top_p":{},"top_k":{},"repeat_penalty":{},"num_ctx":{},"num_predict":{},"seed":{},"stop":[{}]}}"#,
            json_string(&self.from),
            adapters_j.join(","),
            opt_f32(self.temperature),
            opt_f32(self.top_p),
            opt_usize(self.top_k),
            opt_f32(self.repeat_penalty),
            opt_usize(self.num_ctx),
            opt_usize(self.num_predict),
            opt_u64(self.seed),
            stops_j.join(","),
        )
    }

    pub fn from_json_value(v: &JsonValue) -> Result<Self> {
        let from = v
            .get("from")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if from.is_empty() {
            return Err(RuntimeError::Http("alias JSON missing `from`".to_owned()));
        }
        Ok(Self {
            from,
            system: v.get("system").and_then(JsonValue::as_str).map(str::to_owned),
            template: v.get("template").and_then(JsonValue::as_str).map(str::to_owned),
            license: v.get("license").and_then(JsonValue::as_str).map(str::to_owned),
            adapters: v
                .get("adapters")
                .and_then(JsonValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default(),
            temperature: v.get("temperature").and_then(JsonValue::as_f64).map(|x| x as f32),
            top_p: v.get("top_p").and_then(JsonValue::as_f64).map(|x| x as f32),
            top_k: v.get("top_k").and_then(JsonValue::as_u64).map(|x| x as usize),
            repeat_penalty: v
                .get("repeat_penalty")
                .and_then(JsonValue::as_f64)
                .map(|x| x as f32),
            num_ctx: v.get("num_ctx").and_then(JsonValue::as_u64).map(|x| x as usize),
            num_predict: v
                .get("num_predict")
                .and_then(JsonValue::as_u64)
                .map(|x| x as usize),
            seed: v.get("seed").and_then(JsonValue::as_u64),
            stop: v
                .get("stop")
                .and_then(JsonValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default(),
        })
    }
}

fn unquote(s: &str) -> &str {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

fn sanitize_alias_filename(name: &str) -> String {
    let clean = name
        .trim()
        .strip_suffix(":latest")
        .unwrap_or(name.trim())
        .to_ascii_lowercase();
    clean
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn aliases_dir() -> PathBuf {
    models_dir().join("aliases")
}

pub fn save_model_alias(name: &str, mf: &Modelfile) -> Result<PathBuf> {
    let safe = sanitize_alias_filename(name);
    if safe.is_empty() {
        return Err(RuntimeError::Http("model alias name cannot be empty".to_owned()));
    }
    let dir = aliases_dir();
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{safe}.json"));
    let doc = format!(
        r#"{{"name":{},"modelfile":{}}}"#,
        json_string(name.trim()),
        mf.to_json_string()
    );
    fs::write(&path, doc)?;
    Ok(path)
}

pub fn load_model_alias(name: &str) -> Option<ModelAlias> {
    let safe = sanitize_alias_filename(name);
    if safe.is_empty() {
        return None;
    }
    let path = aliases_dir().join(format!("{safe}.json"));
    let raw = fs::read_to_string(path).ok()?;
    let val = parse_json(&raw).ok()?;
    let alias_name = val
        .get("name")
        .and_then(JsonValue::as_str)
        .unwrap_or(name)
        .to_owned();
    let mf = Modelfile::from_json_value(val.get("modelfile")?).ok()?;
    Some(ModelAlias {
        name: alias_name,
        modelfile: mf,
    })
}

pub fn list_model_aliases() -> Vec<ModelAlias> {
    let dir = aliases_dir();
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&p)
            && let Ok(val) = parse_json(&raw)
            && let Some(mf_v) = val.get("modelfile")
            && let Ok(mf) = Modelfile::from_json_value(mf_v)
        {
            let name = val
                .get("name")
                .and_then(JsonValue::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    p.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("alias")
                        .to_owned()
                });
            out.push(ModelAlias {
                name,
                modelfile: mf,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn delete_model_alias(name: &str) -> bool {
    let safe = sanitize_alias_filename(name);
    if safe.is_empty() {
        return false;
    }
    let path = aliases_dir().join(format!("{safe}.json"));
    fs::remove_file(path).is_ok()
}

pub fn copy_model_alias(source: &str, destination: &str) -> Result<PathBuf> {
    if let Some(existing) = load_model_alias(source) {
        return save_model_alias(destination, &existing.modelfile);
    }
    let mf = Modelfile {
        from: source.trim().to_owned(),
        ..Modelfile::default()
    };
    save_model_alias(destination, &mf)
}

/// Resolves a user model argument (explicit path, saved alias name, or local filename/stem/catalog ID)
/// to `(gguf_path, optional_modelfile_overrides)`.
pub fn resolve_local_model_spec(spec: &str) -> Option<(PathBuf, Option<Modelfile>)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    if direct.exists() && direct.is_file() {
        return Some((direct.to_path_buf(), None));
    }

    let (lookup, alias_mf) = if let Some(alias) = load_model_alias(trimmed) {
        (alias.modelfile.from.clone(), Some(alias.modelfile))
    } else {
        (trimmed.to_owned(), None)
    };

    let direct_from = Path::new(&lookup);
    if direct_from.exists() && direct_from.is_file() {
        return Some((direct_from.to_path_buf(), alias_mf));
    }

    let needle = lookup
        .strip_suffix(":latest")
        .unwrap_or(&lookup)
        .to_ascii_lowercase();
    let catalog_filename = crate::model_hub::CURATED_MODELS
        .iter()
        .find(|c| c.id.eq_ignore_ascii_case(&needle) || c.name.eq_ignore_ascii_case(&needle))
        .map(|c| c.filename.to_ascii_lowercase());

    let dir = models_dir();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension()
                .and_then(|e| e.to_str())
                .is_none_or(|e| !e.eq_ignore_ascii_case("gguf"))
            {
                continue;
            }
            let fname = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname == needle
                || stem == needle
                || catalog_filename.as_deref() == Some(fname.as_str())
                || stem.contains(&needle)
            {
                return Some((p, alias_mf));
            }
        }
    }

    // Fall back to zero-copy auto-discovered Ollama blobs and LM Studio GGUF libraries.
    let lookup_low = lookup.trim().to_ascii_lowercase();
    let externals = crate::model_hub::discover_external_gguf_models();
    for ext in &externals {
        let ext_name = ext.display_name.to_ascii_lowercase();
        let ext_base = ext_name.strip_suffix(":latest").unwrap_or(&ext_name);
        let ext_fname = ext
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ext_stem = ext
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext_name == lookup_low
            || ext_base == needle
            || ext_fname == needle
            || ext_stem == needle
        {
            return Some((ext.path.clone(), alias_mf));
        }
    }
    for ext in &externals {
        let ext_name = ext.display_name.to_ascii_lowercase();
        let ext_stem = ext
            .path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext_name.contains(&needle) || ext_stem.contains(&needle) {
            return Some((ext.path.clone(), alias_mf));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modelfile_parses_multiline_system_parameters_and_lora_adapter() {
        let raw = r#"
# Enterprise Finance Assistant
FROM qwen3.5-4b
SYSTEM """
You are a strict Malaysian financial compliance assistant.
Always cite RM figures accurately.
"""
PARAMETER temperature 0.2
PARAMETER top_p 0.85
PARAMETER top_k 40
PARAMETER num_ctx 16384
PARAMETER stop "<|im_end|>"
ADAPTER ./finance_sop_lora.gguf
"#;
        let mf = Modelfile::parse(raw).expect("Modelfile parses cleanly");
        assert_eq!(mf.from, "qwen3.5-4b");
        assert!(mf.system.as_deref().unwrap().contains("Malaysian financial"));
        assert_eq!(mf.temperature, Some(0.2));
        assert_eq!(mf.top_p, Some(0.85));
        assert_eq!(mf.top_k, Some(40));
        assert_eq!(mf.num_ctx, Some(16384));
        assert_eq!(mf.stop, vec!["<|im_end|>".to_owned()]);
        assert_eq!(mf.adapters, vec!["./finance_sop_lora.gguf".to_owned()]);

        // Roundtrip JSON serialization
        let json_str = mf.to_json_string();
        let parsed = parse_json(&json_str).unwrap();
        let mf2 = Modelfile::from_json_value(&parsed).unwrap();
        assert_eq!(mf, mf2);
    }
}
