//! **Cipanion Local Memory Bank** — Stateful, Scoped, Asynchronous Agentic Memory Engine.
//!
//! Inspired by modern stateful memory architectures (such as Vertex AI Agent Engine Memory Bank),
//! implemented 100% locally in pure Rust with zero external dependencies and full compatibility
//! with both the built-in JSON persistence store (`cipanion ui` / `cipanion serve`) and embedded
//! **TapirusDB v1.3.0** (`cipanion-desktop`):
//!
//! - **Asynchronous Background Consolidation**: Non-blocking worker queue extracts structured
//!   atomic facts after conversation turns with zero added chat latency.
//! - **Automatic Deduplication & Conflict Resolution**: Evaluates incoming facts against active
//!   scoped memories and applies `ADD`, `UPDATE` (superseding outdated conflicting facts with full
//!   revision history), `MERGE`, or `NOOP`.
//! - **Structured Knowledge-Graph-Like Records**: Scoped (`global`, `project:<id>`, `agent:<id>`),
//!   typed (`profile`, `preference`, `hardware`, `project_decision`, `constraint`, `fact`), and
//!   keyed by optional `(entity, attribute)` pairs for deterministic conflict detection.
//! - **Hybrid Semantic + Lexical + Recency + Importance Recall**: Combines 256-dim deterministic
//!   morphology-aware cosine similarity (`emeans::hash_embed_text`), BM25-style lexical overlap,
//!   exponential temporal decay, and intrinsic importance weighting.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::emeans::{DEFAULT_EMEANS_DIMS, hash_embed_text};
use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::rag::{sha256_hex, unix_timestamp_secs};

/// Default global memory scope shared across chats and projects.
pub const DEFAULT_MEMORY_SCOPE: &str = "global";

/// Single persisted structured memory entry managed by a [`StudioMemoryBackend`].
#[derive(Debug, Clone)]
pub struct StudioMemoryItem {
    pub id: u64,
    pub content: String,
    pub importance: f32,
    pub score: Option<f32>,
    pub tags: Vec<String>,
    pub created_at: u64,
    /// Isolation scope (`"global"`, `"project:<id>"`, `"user:<id>"`, `"agent:<id>"`).
    pub scope: String,
    /// Semantic topic (`"profile"`, `"preference"`, `"hardware"`, `"project_decision"`, `"constraint"`, `"fact"`, `"pattern"`).
    pub topic: String,
    /// Optional knowledge-graph subject entity (e.g. `"user"`, `"project"`, `"runtime"`).
    pub entity: Option<String>,
    /// Optional entity attribute key (e.g. `"name"`, `"gpu"`, `"language"`, `"framework"`).
    pub attribute: Option<String>,
    /// Monotonic revision counter (`1` on creation, incremented on `UPDATE` or `MERGE`).
    pub revision: u64,
    /// Last modification timestamp in Unix epoch seconds.
    pub updated_at: u64,
    /// `true` for active memories; `false` when superseded by a newer conflicting fact.
    pub active: bool,
    /// Memory ID that superseded this entry during conflict resolution, if any.
    pub superseded_by: Option<u64>,
    /// Previous content snapshot preserved when this entry updated or merged an earlier fact.
    pub previous_content: Option<String>,
}

impl StudioMemoryItem {
    /// Creates a minimal active memory item with sensible defaults for legacy callers.
    pub fn simple(
        id: u64,
        content: String,
        importance: f32,
        score: Option<f32>,
        tags: Vec<String>,
        created_at: u64,
    ) -> Self {
        let mut scope = DEFAULT_MEMORY_SCOPE.to_owned();
        let mut topic = "fact".to_owned();
        let mut entity = None;
        let mut attribute = None;
        for t in &tags {
            if let Some(v) = t.strip_prefix("scope:") {
                scope = normalize_scope(v);
            } else if let Some(v) = t.strip_prefix("topic:") {
                topic = normalize_token(v, "fact");
            } else if let Some(v) = t.strip_prefix("entity:") {
                entity = Some(normalize_token(v, "user"));
            } else if let Some(v) = t.strip_prefix("attr:") {
                attribute = Some(normalize_token(v, "value"));
            }
        }
        Self {
            id,
            content,
            importance,
            score,
            tags,
            created_at,
            scope,
            topic,
            entity,
            attribute,
            revision: 1,
            updated_at: created_at,
            active: true,
            superseded_by: None,
            previous_content: None,
        }
    }

    /// Canonical `(entity, attribute)` conflict key when both fields are populated.
    pub fn structured_key(&self) -> Option<String> {
        let e = self.entity.as_deref()?.trim();
        let a = self.attribute.as_deref()?.trim();
        if e.is_empty() || a.is_empty() {
            return None;
        }
        Some(format!(
            "{}::{}",
            e.to_ascii_lowercase(),
            a.to_ascii_lowercase()
        ))
    }
}

/// Candidate atomic fact extracted from a conversation turn or submitted directly via API.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateFact {
    pub content: String,
    pub scope: String,
    pub topic: String,
    pub entity: Option<String>,
    pub attribute: Option<String>,
    pub importance: f32,
    pub tags: Vec<String>,
}

impl CandidateFact {
    pub fn structured_key(&self) -> Option<String> {
        let e = self.entity.as_deref()?.trim();
        let a = self.attribute.as_deref()?.trim();
        if e.is_empty() || a.is_empty() {
            return None;
        }
        Some(format!(
            "{}::{}",
            e.to_ascii_lowercase(),
            a.to_ascii_lowercase()
        ))
    }
}

/// Consolidation action taken by the Memory Bank conflict resolver for a single candidate fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryConsolidationOp {
    Add,
    Update,
    Merge,
    Noop,
}

impl MemoryConsolidationOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Update => "UPDATE",
            Self::Merge => "MERGE",
            Self::Noop => "NOOP",
        }
    }
}

/// Single action record produced during a consolidation run.
#[derive(Debug, Clone)]
pub struct ConsolidationActionRecord {
    pub op: MemoryConsolidationOp,
    pub memory_id: Option<u64>,
    pub superseded_id: Option<u64>,
    pub scope: String,
    pub topic: String,
    pub content: String,
    pub reason: String,
}

/// Aggregate report returned after consolidating one conversation turn or fact batch.
#[derive(Debug, Clone, Default)]
pub struct ConsolidationReport {
    pub scope: String,
    pub extracted: usize,
    pub added: usize,
    pub updated: usize,
    pub merged: usize,
    pub noop: usize,
    pub actions: Vec<ConsolidationActionRecord>,
}

/// Summary metrics for the Memory Bank store & background worker.
#[derive(Debug, Clone, Default)]
pub struct MemoryBankStats {
    pub active_count: usize,
    pub superseded_count: usize,
    pub scopes: Vec<String>,
    pub conflicts_resolved: usize,
}

/// Persistent long-term memory backend trait implemented by [`LocalJsonMemoryBank`] (CLI/Server)
/// and `TapirusStudioMemory` (`TapirusDB v1.3.0` in Cipanion Studio Desktop).
pub trait StudioMemoryBackend: Send + Sync {
    fn backend_name(&self) -> &str;
    fn storage_path(&self) -> &str;
    fn list(&self) -> Result<Vec<StudioMemoryItem>>;
    fn remember(&self, content: &str, importance: f32, tags: &[String]) -> Result<u64>;
    fn recall(&self, query: &str, limit: usize) -> Result<Vec<StudioMemoryItem>>;
    fn forget(&self, id: u64) -> Result<bool>;

    /// Lists memories filtered by optional `scope` and whether to include superseded revisions.
    fn list_scoped(
        &self,
        scope: Option<&str>,
        include_superseded: bool,
    ) -> Result<Vec<StudioMemoryItem>> {
        let target_scope = scope.map(normalize_scope);
        let mut items: Vec<StudioMemoryItem> = self
            .list()?
            .into_iter()
            .filter(|m| include_superseded || m.active)
            .filter(|m| {
                target_scope
                    .as_deref()
                    .is_none_or(|s| m.scope.eq_ignore_ascii_case(s))
            })
            .collect();
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| b.id.cmp(&a.id)));
        Ok(items)
    }

    /// Stores a structured memory entry with scope, topic, entity/attribute, revision, and lineage.
    fn remember_structured(&self, item: &StudioMemoryItem) -> Result<u64> {
        let mut tags = item.tags.clone();
        push_unique_tag(&mut tags, format!("scope:{}", normalize_scope(&item.scope)));
        push_unique_tag(&mut tags, format!("topic:{}", normalize_token(&item.topic, "fact")));
        if let Some(ref e) = item.entity {
            push_unique_tag(&mut tags, format!("entity:{}", normalize_token(e, "user")));
        }
        if let Some(ref a) = item.attribute {
            push_unique_tag(&mut tags, format!("attr:{}", normalize_token(a, "value")));
        }
        self.remember(&item.content, item.importance, &tags)
    }

    /// Marks `old_id` as superseded by `new_id` (or removes it on backends without revision storage).
    fn mark_superseded(&self, old_id: u64, _new_id: u64) -> Result<bool> {
        self.forget(old_id)
    }

    /// Scoped hybrid recall returning active memories matching `scope` (and optionally `global`).
    fn recall_scoped(
        &self,
        query: &str,
        scope: Option<&str>,
        include_global: bool,
        limit: usize,
    ) -> Result<Vec<StudioMemoryItem>> {
        let k = limit.clamp(1, 20);
        let norm_scope = scope.map(normalize_scope);
        let all = self.list_scoped(None, false)?;
        let candidates: Vec<StudioMemoryItem> = all
            .into_iter()
            .filter(|m| match norm_scope.as_deref() {
                None => true,
                Some(s) if s == DEFAULT_MEMORY_SCOPE => m.scope == DEFAULT_MEMORY_SCOPE,
                Some(s) => {
                    m.scope.eq_ignore_ascii_case(s)
                        || (include_global && m.scope == DEFAULT_MEMORY_SCOPE)
                }
            })
            .collect();
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let now = unix_timestamp_secs();
        Ok(rank_memory_candidates(
            query,
            &candidates,
            norm_scope.as_deref(),
            now,
            k,
        ))
    }

    /// Returns aggregate Memory Bank statistics (active count, superseded conflicts, scopes).
    fn stats(&self) -> Result<MemoryBankStats> {
        let all = self.list_scoped(None, true)?;
        let mut active_count = 0usize;
        let mut superseded_count = 0usize;
        let mut scope_set: HashSet<String> = HashSet::new();
        for m in &all {
            if m.active {
                active_count += 1;
                scope_set.insert(m.scope.clone());
            } else {
                superseded_count += 1;
            }
        }
        let mut scopes: Vec<String> = scope_set.into_iter().collect();
        scopes.sort();
        Ok(MemoryBankStats {
            active_count,
            superseded_count,
            scopes,
            conflicts_resolved: superseded_count,
        })
    }
}

/// Normalizes a memory scope string (`"global"`, `"project:<id>"`, etc.).
pub fn normalize_scope(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return DEFAULT_MEMORY_SCOPE.to_owned();
    }
    let clean: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '-' | '_' | '.'))
        .take(96)
        .collect();
    if clean.is_empty() {
        DEFAULT_MEMORY_SCOPE.to_owned()
    } else {
        clean.to_ascii_lowercase()
    }
}

fn normalize_token(raw: &str, fallback: &str) -> String {
    let clean: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn push_unique_tag(tags: &mut Vec<String>, tag: String) {
    if !tags.iter().any(|t| t.eq_ignore_ascii_case(&tag)) {
        tags.push(tag);
    }
}

// ============================================================================
// 1. Bilingual Deterministic Structured Fact Extractor (English + Bahasa Melayu)
// ============================================================================

/// Extracts structured atomic facts (`CandidateFact`) from a user turn (and optional assistant turn)
/// deterministically in sub-millisecond time across both English and Bahasa Melayu.
///
/// Recognizes:
/// - Explicit remember commands (`"Remember that ..."`, `"Ingat bahawa ..."`, `"Simpan memori ..."`)
/// - User identity / name (`"My name is ..."`, `"Nama saya ..."`)
/// - Hardware specs (`"I use RTX 4090"`, `"Saya guna GPU ..."`, `"Laptop saya 16GB RAM"`)
/// - Language / style preferences (`"Prefer Bahasa Melayu"`, `"Jawab ringkas"`, `"Always reply in ..."`)
/// - Work / role / tech stack (`"I work as ..."`, `"Saya bina ..."`, `"Project ini guna ..."`)
/// - Project decisions & constraints (`"We decided to use ..."`, `"Kita guna ..."`, `"Never ..."`, `"Jangan ..."`)
pub fn extract_candidate_facts(
    user_text: &str,
    _assistant_text: Option<&str>,
    default_scope: &str,
) -> Vec<CandidateFact> {
    let text = user_text.trim();
    if text.len() < 4 {
        return Vec::new();
    }
    let scope = normalize_scope(default_scope);
    let mut facts: Vec<CandidateFact> = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();

    let mut push_fact = |content: String,
                         f_scope: String,
                         topic: &str,
                         entity: Option<&str>,
                         attr: Option<&str>,
                         importance: f32,
                         tag: &str| {
        let cleaned = content.trim().trim_end_matches(['.', ';', ',']).trim();
        if cleaned.len() < 3 {
            return;
        }
        let dedup = format!(
            "{}|{}|{}",
            f_scope,
            attr.unwrap_or(""),
            cleaned.to_ascii_lowercase()
        );
        if !seen_keys.insert(dedup) {
            return;
        }
        let mut tags = vec![tag.to_owned(), format!("topic:{topic}")];
        if f_scope != DEFAULT_MEMORY_SCOPE {
            tags.push(format!("scope:{f_scope}"));
        }
        facts.push(CandidateFact {
            content: cleaned.to_owned(),
            scope: f_scope,
            topic: topic.to_owned(),
            entity: entity.map(str::to_owned),
            attribute: attr.map(str::to_owned),
            importance: importance.clamp(0.1, 1.0),
            tags,
        });
    };

    // 1. Explicit user remember directive (always high priority).
    if let Some(explicit) = extract_explicit_remember(text) {
        let (topic, entity, attr) = classify_fact_structure(&explicit, &scope);
        let eff_scope = if topic == "profile" || topic == "hardware" || topic == "preference" {
            DEFAULT_MEMORY_SCOPE.to_owned()
        } else {
            scope.clone()
        };
        push_fact(
            explicit,
            eff_scope,
            topic,
            entity.as_deref(),
            attr.as_deref(),
            0.92,
            "explicit",
        );
        return facts;
    }

    // Ignore pure questions without declarative statements unless they contain explicit specs.
    let lower = text.to_ascii_lowercase();

    // Split multi-sentence input cleanly so each atomic fact is extracted independently.
    for raw_clause in text.split(['\n', ';']).flat_map(|s| s.split(". ")) {
        let clause = raw_clause.trim();
        if clause.len() < 5 || clause.ends_with('?') {
            continue;
        }
        let cl = clause.to_ascii_lowercase();

        // A. Name / Identity
        if let Some(name) = extract_after_prefixes(
            clause,
            &[
                "my name is ",
                "call me ",
                "nama saya ",
                "nama sy ",
                "panggil saya ",
                "panggil sy ",
            ],
        ) {
            let clean_name: String = name
                .split([',', '.', '\n'])
                .next()
                .unwrap_or("")
                .trim()
                .chars()
                .take(64)
                .collect();
            if !clean_name.is_empty() && clean_name.split_whitespace().count() <= 5 {
                push_fact(
                    format!("User's name is {clean_name}"),
                    DEFAULT_MEMORY_SCOPE.to_owned(),
                    "profile",
                    Some("user"),
                    Some("name"),
                    0.95,
                    "memory-bank",
                );
                continue;
            }
        }

        // B. Hardware / GPU / RAM / OS upgrades (high conflict-resolution value!)
        let mut extracted_hw = false;
        if let Some(gpu) = extract_gpu_statement(clause, &cl) {
            push_fact(
                format!("User's GPU is {gpu}"),
                DEFAULT_MEMORY_SCOPE.to_owned(),
                "hardware",
                Some("user"),
                Some("gpu"),
                0.88,
                "memory-bank",
            );
            extracted_hw = true;
        }
        if let Some(ram) = extract_ram_statement(clause, &cl) {
            push_fact(
                format!("User's system RAM is {ram}"),
                DEFAULT_MEMORY_SCOPE.to_owned(),
                "hardware",
                Some("user"),
                Some("ram"),
                0.85,
                "memory-bank",
            );
            extracted_hw = true;
        }
        if extracted_hw {
            continue;
        }

        // C. Language & response style preferences
        if cl.contains("prefer ")
            || cl.contains("always reply")
            || cl.contains("always respond")
            || cl.contains("jawab dalam ")
            || cl.contains("balas dalam ")
            || cl.contains("saya suka jawapan")
            || cl.contains("sy suka jawapan")
            || cl.contains("sila jawab ringkas")
            || cl.contains("keep answers ")
        {
            let attr = if cl.contains("melayu")
                || cl.contains("malay")
                || cl.contains("english")
                || cl.contains("bahasa")
            {
                "language_preference"
            } else {
                "response_style"
            };
            push_fact(
                clause.to_owned(),
                DEFAULT_MEMORY_SCOPE.to_owned(),
                "preference",
                Some("user"),
                Some(attr),
                0.88,
                "memory-bank",
            );
            continue;
        }

        // D. Role / Occupation / Location
        if extract_after_prefixes(
            clause,
            &[
                "i work as ",
                "i am a ",
                "i'm a ",
                "saya bekerja sebagai ",
                "saya kerja sebagai ",
                "sy kerja sebagai ",
                "saya seorang ",
                "sy seorang ",
            ],
        )
        .is_some()
        {
            push_fact(
                clause.to_owned(),
                DEFAULT_MEMORY_SCOPE.to_owned(),
                "profile",
                Some("user"),
                Some("role"),
                0.85,
                "memory-bank",
            );
            continue;
        }

        if extract_after_prefixes(
            clause,
            &[
                "i live in ",
                "i am based in ",
                "i'm based in ",
                "saya tinggal di ",
                "sy tinggal di ",
                "saya berada di ",
            ],
        )
        .is_some()
        {
            push_fact(
                clause.to_owned(),
                DEFAULT_MEMORY_SCOPE.to_owned(),
                "profile",
                Some("user"),
                Some("location"),
                0.82,
                "memory-bank",
            );
            continue;
        }

        // E. Project Decisions & Technical Choices (scoped to active project when inside a project!)
        if cl.contains("we decided to ")
            || cl.contains("let's use ")
            || cl.contains("we are using ")
            || cl.contains("our stack is ")
            || cl.contains("kita putuskan ")
            || cl.contains("kita guna ")
            || cl.contains("projek ini guna ")
            || cl.contains("project ini guna ")
            || cl.contains("sekarang saya guna ")
            || cl.contains("sekarang sy guna ")
            || cl.contains("now i use ")
            || cl.contains("i switched to ")
            || cl.contains("saya tukar ke ")
            || cl.contains("sy tukar ke ")
            || cl.contains("saya sudah naik taraf ke ")
            || cl.contains("i upgraded to ")
        {
            let (topic, entity, attr) = classify_fact_structure(clause, &scope);
            let target_scope = if topic == "hardware" || topic == "preference" {
                DEFAULT_MEMORY_SCOPE.to_owned()
            } else {
                scope.clone()
            };
            push_fact(
                clause.to_owned(),
                target_scope,
                topic,
                entity.as_deref(),
                attr.as_deref(),
                0.86,
                "memory-bank",
            );
            continue;
        }

        // F. Explicit Constraints ("Never ...", "Jangan ...")
        if (cl.starts_with("never ")
            || cl.starts_with("do not ")
            || cl.starts_with("don't ")
            || cl.starts_with("jangan ")
            || cl.starts_with("jgn "))
            && clause.split_whitespace().count() >= 4
        {
            push_fact(
                clause.to_owned(),
                scope.clone(),
                "constraint",
                Some("assistant"),
                Some("rule"),
                0.85,
                "memory-bank",
            );
        }
    }

    // Avoid empty duplicate noise when text had explicit hardware already extracted.
    let _ = lower;
    facts
}

/// Parses structured JSON facts returned by an LLM or external client (`{"facts":[...]}` or `[...]`).
pub fn parse_candidate_facts_json(raw: &str, default_scope: &str) -> Vec<CandidateFact> {
    let trimmed = raw.trim();
    let json_slice = if let Some(s) = trimmed.find('{') {
        if let Some(e) = trimmed.rfind('}') {
            &trimmed[s..=e]
        } else {
            trimmed
        }
    } else if let Some(s) = trimmed.find('[') {
        if let Some(e) = trimmed.rfind(']') {
            &trimmed[s..=e]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let Ok(val) = parse_json(json_slice) else {
        return Vec::new();
    };
    let arr = match val {
        JsonValue::Array(a) => a,
        JsonValue::Object(_) => val
            .get("facts")
            .or_else(|| val.get("memories"))
            .and_then(JsonValue::as_array)
            .map(|s| s.to_vec())
            .unwrap_or_default(),
        _ => Vec::new(),
    };

    let mut out = Vec::new();
    for item in arr {
        match item {
            JsonValue::String(s) if !s.trim().is_empty() => {
                let (topic, entity, attr) = classify_fact_structure(&s, default_scope);
                out.push(CandidateFact {
                    content: s.trim().to_owned(),
                    scope: normalize_scope(default_scope),
                    topic: topic.to_owned(),
                    entity,
                    attribute: attr,
                    importance: 0.85,
                    tags: vec!["memory-bank".to_owned(), format!("topic:{topic}")],
                });
            }
            JsonValue::Object(_) => {
                let Some(content) = item
                    .get("content")
                    .or_else(|| item.get("fact"))
                    .and_then(JsonValue::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let scope = item
                    .get("scope")
                    .and_then(JsonValue::as_str)
                    .map(normalize_scope)
                    .unwrap_or_else(|| normalize_scope(default_scope));
                let (inferred_topic, inferred_ent, inferred_attr) =
                    classify_fact_structure(content, &scope);
                let topic = item
                    .get("topic")
                    .and_then(JsonValue::as_str)
                    .map(|t| normalize_token(t, inferred_topic))
                    .unwrap_or_else(|| inferred_topic.to_owned());
                let entity = item
                    .get("entity")
                    .and_then(JsonValue::as_str)
                    .map(|s| normalize_token(s, "user"))
                    .or(inferred_ent);
                let attribute = item
                    .get("attribute")
                    .or_else(|| item.get("key"))
                    .and_then(JsonValue::as_str)
                    .map(|s| normalize_token(s, "value"))
                    .or(inferred_attr);
                let importance = item
                    .get("importance")
                    .and_then(JsonValue::as_f64)
                    .map(|v| (v as f32).clamp(0.1, 1.0))
                    .unwrap_or(0.85);
                let mut tags: Vec<String> = item
                    .get("tags")
                    .and_then(JsonValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(JsonValue::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                push_unique_tag(&mut tags, "memory-bank".to_owned());
                push_unique_tag(&mut tags, format!("topic:{topic}"));
                out.push(CandidateFact {
                    content: content.to_owned(),
                    scope,
                    topic,
                    entity,
                    attribute,
                    importance,
                    tags,
                });
            }
            _ => {}
        }
    }
    out
}

fn extract_explicit_remember(text: &str) -> Option<String> {
    extract_after_prefixes(
        text,
        &[
            "remember that ",
            "remember: ",
            "please remember that ",
            "please remember ",
            "save to memory: ",
            "ingat bahawa ",
            "ingat: ",
            "tolong ingat bahawa ",
            "tolong ingat ",
            "simpan memori: ",
            "simpan dalam memori: ",
        ],
    )
    .map(|s| s.trim().to_owned())
    .filter(|s| s.len() >= 3)
}

fn extract_after_prefixes<'a>(text: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    let lower = text.to_ascii_lowercase();
    for p in prefixes {
        if let Some(pos) = lower.find(p) {
            let start = pos + p.len();
            if start < text.len() && text.is_char_boundary(start) {
                let tail = text[start..].trim();
                if !tail.is_empty() {
                    return Some(tail);
                }
            }
        }
    }
    None
}

fn extract_gpu_statement(clause: &str, lower: &str) -> Option<String> {
    // Only extract GPU hardware if the clause expresses ownership/usage ("use", "guna", "pakai", "have", "ada", "upgrade", "tukar", "gpu").
    let has_verb = lower.contains("guna")
        || lower.contains("pakai")
        || lower.contains("use")
        || lower.contains("using")
        || lower.contains("have")
        || lower.contains("ada")
        || lower.contains("upgrade")
        || lower.contains("naik taraf")
        || lower.contains("tukar")
        || lower.contains("switched")
        || lower.contains("gpu");
    if !has_verb {
        return None;
    }
    for marker in [
        "rtx ", "gtx ", "rx ", "radeon ", "apple m1", "apple m2", "apple m3", "apple m4",
        "m1 ", "m2 ", "m3 ", "m4 ", "a100", "h100", "l40s", "arc ",
    ] {
        if let Some(idx) = lower.find(marker) {
            let slice = &clause[idx..];
            let tokens: Vec<&str> = slice
                .split([',', ';', '.', '\n', ')', '('])
                .next()
                .unwrap_or("")
                .split_whitespace()
                .take(4)
                .collect();
            if !tokens.is_empty() {
                return Some(tokens.join(" "));
            }
        }
    }
    None
}

fn extract_ram_statement(clause: &str, lower: &str) -> Option<String> {
    if !lower.contains("ram") {
        return None;
    }
    let words: Vec<&str> = clause.split_whitespace().collect();
    for (i, w) in words.iter().enumerate() {
        let wl = w.to_ascii_lowercase();
        if wl.ends_with("gb") || wl.ends_with("gib") {
            let digits = wl.trim_end_matches("gib").trim_end_matches("gb");
            if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                return Some(w.to_ascii_uppercase());
            }
        } else if (wl == "gb" || wl == "gib")
            && i > 0
            && words[i - 1].chars().all(|c| c.is_ascii_digit())
        {
            return Some(format!("{} GB", words[i - 1]));
        }
    }
    None
}

/// Classifies a free-text fact into `(topic, Option<entity>, Option<attribute>)` so conflict
/// resolution can match overlapping facts deterministically.
pub fn classify_fact_structure(
    content: &str,
    scope: &str,
) -> (&'static str, Option<String>, Option<String>) {
    let lower = content.to_ascii_lowercase();
    if lower.contains("rtx ")
        || lower.contains("gtx ")
        || lower.contains("radeon ")
        || lower.contains("gpu")
        || lower.contains("vram")
    {
        return ("hardware", Some("user".to_owned()), Some("gpu".to_owned()));
    }
    if lower.contains(" ram") || lower.contains("ram ") {
        return ("hardware", Some("user".to_owned()), Some("ram".to_owned()));
    }
    if lower.contains("name is ") || lower.contains("nama saya ") {
        return ("profile", Some("user".to_owned()), Some("name".to_owned()));
    }
    if lower.contains("bahasa melayu")
        || lower.contains("english")
        || lower.contains("language")
        || lower.contains("jawab dalam")
    {
        return (
            "preference",
            Some("user".to_owned()),
            Some("language_preference".to_owned()),
        );
    }
    if lower.contains("prefer ")
        || lower.contains("ringkas")
        || lower.contains("concise")
        || lower.contains("detailed")
    {
        return (
            "preference",
            Some("user".to_owned()),
            Some("response_style".to_owned()),
        );
    }
    if lower.contains("never ") || lower.contains("jangan ") || lower.contains("don't ") {
        return (
            "constraint",
            Some("assistant".to_owned()),
            Some("rule".to_owned()),
        );
    }
    if lower.contains("database") || lower.contains("tapirus") || lower.contains("postgres") || lower.contains("sqlite") {
        let ent = if scope.starts_with("project:") {
            "project"
        } else {
            "user"
        };
        return (
            "project_decision",
            Some(ent.to_owned()),
            Some("database".to_owned()),
        );
    }
    if lower.contains("quant") || lower.contains("q4_k") || lower.contains("q8_0") || lower.contains("mxfp4") {
        let ent = if scope.starts_with("project:") {
            "project"
        } else {
            "user"
        };
        return (
            "project_decision",
            Some(ent.to_owned()),
            Some("quantization".to_owned()),
        );
    }
    if lower.contains("model") || lower.contains("qwen") || lower.contains("gemma") || lower.contains("llama") {
        let ent = if scope.starts_with("project:") {
            "project"
        } else {
            "user"
        };
        return (
            "project_decision",
            Some(ent.to_owned()),
            Some("default_model".to_owned()),
        );
    }
    if scope.starts_with("project:") {
        ("project_decision", Some("project".to_owned()), None)
    } else {
        ("fact", Some("user".to_owned()), None)
    }
}

// ============================================================================
// 2. Consolidation, Deduplication & Conflict Resolution Engine
// ============================================================================

/// Consolidates a batch of [`CandidateFact`]s into `backend` with deduplication (`NOOP`),
/// conflict resolution (`UPDATE` with `superseded_by` audit trail & revision increment),
/// semantic enrichment (`MERGE`), and novel insertion (`ADD`).
pub fn consolidate_facts(
    backend: &dyn StudioMemoryBackend,
    facts: &[CandidateFact],
    default_scope: &str,
) -> Result<ConsolidationReport> {
    let mut report = ConsolidationReport {
        scope: normalize_scope(default_scope),
        extracted: facts.len(),
        ..ConsolidationReport::default()
    };
    if facts.is_empty() {
        return Ok(report);
    }

    let now = unix_timestamp_secs();

    for fact in facts {
        let scope = normalize_scope(&fact.scope);
        let active_in_scope = backend.list_scoped(Some(&scope), false)?;
        let fact_norm = normalize_compare_text(&fact.content);
        let fact_vec = hash_embed_text(&fact.content, DEFAULT_EMEANS_DIMS);
        let fact_tokens = tokenize_keywords(&fact.content);
        let fact_key = fact.structured_key();

        // Step A: Exact or near-exact deduplication (`NOOP`).
        if let Some(dup) = active_in_scope.iter().find(|m| {
            let m_norm = normalize_compare_text(&m.content);
            if m_norm == fact_norm || m_norm.contains(&fact_norm) {
                return true;
            }
            let jac = jaccard_similarity(&fact_tokens, &tokenize_keywords(&m.content));
            let cos = cosine_sim(&fact_vec, &hash_embed_text(&m.content, DEFAULT_EMEANS_DIMS));
            jac >= 0.85 || (jac >= 0.72 && cos >= 0.90)
        }) {
            report.noop += 1;
            report.actions.push(ConsolidationActionRecord {
                op: MemoryConsolidationOp::Noop,
                memory_id: Some(dup.id),
                superseded_id: None,
                scope,
                topic: fact.topic.clone(),
                content: fact.content.clone(),
                reason: format!("Already covered by active memory #{}", dup.id),
            });
            continue;
        }

        // Step B: Deterministic structured `(entity, attribute)` conflict resolution (`UPDATE`).
        if let Some(ref key) = fact_key
            && let Some(conflict) = active_in_scope
                .iter()
                .find(|m| m.structured_key().as_deref() == Some(key.as_str()))
        {
            let new_item = StudioMemoryItem {
                id: 0,
                content: fact.content.clone(),
                importance: fact.importance.max(conflict.importance),
                score: None,
                tags: fact.tags.clone(),
                created_at: now,
                scope: scope.clone(),
                topic: fact.topic.clone(),
                entity: fact.entity.clone(),
                attribute: fact.attribute.clone(),
                revision: conflict.revision.saturating_add(1),
                updated_at: now,
                active: true,
                superseded_by: None,
                previous_content: Some(conflict.content.clone()),
            };
            let new_id = backend.remember_structured(&new_item)?;
            let _ = backend.mark_superseded(conflict.id, new_id)?;
            report.updated += 1;
            report.actions.push(ConsolidationActionRecord {
                op: MemoryConsolidationOp::Update,
                memory_id: Some(new_id),
                superseded_id: Some(conflict.id),
                scope,
                topic: fact.topic.clone(),
                content: fact.content.clone(),
                reason: format!(
                    "Resolved conflict on `{key}` (superseded #{}, rev {})",
                    conflict.id, new_item.revision
                ),
            });
            continue;
        }

        // Step C: Semantic overlap check within the same `(scope, topic)` (`UPDATE` vs `MERGE`).
        let mut best_overlap: Option<(&StudioMemoryItem, f32, f32)> = None;
        for m in &active_in_scope {
            if !m.topic.eq_ignore_ascii_case(&fact.topic) {
                continue;
            }
            let cos = cosine_sim(&fact_vec, &hash_embed_text(&m.content, DEFAULT_EMEANS_DIMS));
            let jac = jaccard_similarity(&fact_tokens, &tokenize_keywords(&m.content));
            let combined = 0.65 * cos + 0.35 * jac;
            if combined >= 0.72
                && best_overlap.is_none_or(|(_, best_c, _)| combined > best_c)
            {
                best_overlap = Some((m, combined, cos));
            }
        }

        if let Some((existing, score, _)) = best_overlap {
            let is_replacement = looks_like_replacement(&fact.content, &existing.content);
            let (op, final_content, reason) = if is_replacement {
                (
                    MemoryConsolidationOp::Update,
                    fact.content.clone(),
                    format!(
                        "Superseded outdated memory #{} (overlap {:.2})",
                        existing.id, score
                    ),
                )
            } else {
                let merged = if fact_norm.contains(&normalize_compare_text(&existing.content)) {
                    fact.content.clone()
                } else {
                    format!("{}; {}", existing.content.trim_end_matches('.'), fact.content)
                };
                (
                    MemoryConsolidationOp::Merge,
                    merged,
                    format!(
                        "Merged complementary detail with memory #{} (overlap {:.2})",
                        existing.id, score
                    ),
                )
            };

            let mut merged_tags = existing.tags.clone();
            for t in &fact.tags {
                push_unique_tag(&mut merged_tags, t.clone());
            }
            let new_item = StudioMemoryItem {
                id: 0,
                content: final_content.clone(),
                importance: fact.importance.max(existing.importance),
                score: None,
                tags: merged_tags,
                created_at: now,
                scope: scope.clone(),
                topic: fact.topic.clone(),
                entity: fact.entity.clone().or_else(|| existing.entity.clone()),
                attribute: fact.attribute.clone().or_else(|| existing.attribute.clone()),
                revision: existing.revision.saturating_add(1),
                updated_at: now,
                active: true,
                superseded_by: None,
                previous_content: Some(existing.content.clone()),
            };
            let new_id = backend.remember_structured(&new_item)?;
            let _ = backend.mark_superseded(existing.id, new_id)?;
            if op == MemoryConsolidationOp::Update {
                report.updated += 1;
            } else {
                report.merged += 1;
            }
            report.actions.push(ConsolidationActionRecord {
                op,
                memory_id: Some(new_id),
                superseded_id: Some(existing.id),
                scope,
                topic: fact.topic.clone(),
                content: final_content,
                reason,
            });
            continue;
        }

        // Step D: Novel atomic fact (`ADD`).
        let new_item = StudioMemoryItem {
            id: 0,
            content: fact.content.clone(),
            importance: fact.importance,
            score: None,
            tags: fact.tags.clone(),
            created_at: now,
            scope: scope.clone(),
            topic: fact.topic.clone(),
            entity: fact.entity.clone(),
            attribute: fact.attribute.clone(),
            revision: 1,
            updated_at: now,
            active: true,
            superseded_by: None,
            previous_content: None,
        };
        let new_id = backend.remember_structured(&new_item)?;
        report.added += 1;
        report.actions.push(ConsolidationActionRecord {
            op: MemoryConsolidationOp::Add,
            memory_id: Some(new_id),
            superseded_id: None,
            scope,
            topic: fact.topic.clone(),
            content: fact.content.clone(),
            reason: "Added novel structured fact".to_owned(),
        });
    }

    Ok(report)
}

fn looks_like_replacement(new_text: &str, old_text: &str) -> bool {
    let nl = new_text.to_ascii_lowercase();
    if nl.contains("now ")
        || nl.contains("sekarang ")
        || nl.contains("switched")
        || nl.contains("upgraded")
        || nl.contains("tukar")
        || nl.contains("naik taraf")
        || nl.contains("instead")
        || nl.contains("no longer")
        || nl.contains("tak lagi")
        || nl.contains("bukan lagi")
    {
        return true;
    }
    // Check if numeric tokens changed (e.g. "3050" -> "4090", "8GB" -> "32GB").
    let new_nums: HashSet<&str> = new_text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .collect();
    let old_nums: HashSet<&str> = old_text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()))
        .collect();
    !new_nums.is_empty() && !old_nums.is_empty() && new_nums != old_nums
}

// ============================================================================
// 3. Hybrid Semantic + Lexical + Recency + Importance Recall Ranking
// ============================================================================

/// Ranks active memory candidates using hybrid Vector Cosine (0.45) + Lexical Overlap (0.35) +
/// Exponential Temporal Recency Decay (0.10) + Importance (0.10) + Scope Boost (+0.08).
pub fn rank_memory_candidates(
    query: &str,
    candidates: &[StudioMemoryItem],
    preferred_scope: Option<&str>,
    now_ts: u64,
    limit: usize,
) -> Vec<StudioMemoryItem> {
    let k = limit.clamp(1, 20);
    let q_trim = query.trim();
    if q_trim.is_empty() {
        let mut sorted = candidates.to_vec();
        sorted.sort_by(|a, b| {
            b.importance
                .total_cmp(&a.importance)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
        });
        sorted.truncate(k);
        return sorted;
    }

    let q_vec = hash_embed_text(q_trim, DEFAULT_EMEANS_DIMS);
    let q_tokens = tokenize_keywords(q_trim);
    const HALF_LIFE_SECS: f32 = 30.0 * 86400.0;

    let mut scored: Vec<(f32, StudioMemoryItem)> = candidates
        .iter()
        .map(|m| {
            let m_vec = hash_embed_text(&m.content, DEFAULT_EMEANS_DIMS);
            let sem = cosine_sim(&q_vec, &m_vec).clamp(0.0, 1.0);
            let m_tokens = tokenize_keywords(&m.content);
            let lex = if q_tokens.is_empty() {
                0.0
            } else {
                let hits = q_tokens
                    .iter()
                    .filter(|qt| {
                        m_tokens.contains(*qt)
                            || m.topic.eq_ignore_ascii_case(qt)
                            || m.entity
                                .as_deref()
                                .is_some_and(|e| e.eq_ignore_ascii_case(qt))
                            || m.attribute
                                .as_deref()
                                .is_some_and(|a| a.eq_ignore_ascii_case(qt))
                    })
                    .count();
                (hits as f32) / (q_tokens.len() as f32)
            };
            let age_secs = now_ts.saturating_sub(m.updated_at) as f32;
            let recency = (-std::f32::consts::LN_2 * age_secs / HALF_LIFE_SECS).exp();
            let imp = m.importance.clamp(0.0, 1.0);
            let scope_bonus = match preferred_scope {
                Some(s) if s != DEFAULT_MEMORY_SCOPE && m.scope.eq_ignore_ascii_case(s) => 0.08,
                _ => 0.0,
            };
            let total = (0.45 * sem + 0.35 * lex + 0.10 * recency + 0.10 * imp + scope_bonus)
                .clamp(0.0, 1.0);
            let mut item = m.clone();
            item.score = Some(total);
            (total, item)
        })
        .collect();

    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
    scored.truncate(k);
    scored.into_iter().map(|(_, item)| item).collect()
}

fn normalize_compare_text(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn tokenize_keywords(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .collect()
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = a.union(b).count() as f32;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-9 { 0.0 } else { dot / denom }
}

// ============================================================================
// 4. Asynchronous Background Consolidation Worker (Zero Chat Latency)
// ============================================================================

/// Status snapshot of an asynchronous Memory Bank consolidation job.
#[derive(Debug, Clone)]
pub struct ConsolidationJobSnapshot {
    pub job_id: String,
    pub scope: String,
    pub status: String, // "queued" | "running" | "done" | "error"
    pub created_at: u64,
    pub finished_at: Option<u64>,
    pub report: Option<ConsolidationReport>,
    pub error: Option<String>,
}

struct PendingJob {
    job_id: String,
    scope: String,
    facts: Vec<CandidateFact>,
    backend: Arc<dyn StudioMemoryBackend>,
}

/// Non-blocking background worker executing Memory Bank fact consolidation off the request path.
pub struct AsyncMemoryBankWorker {
    tx: Sender<PendingJob>,
    jobs: Arc<Mutex<HashMap<String, ConsolidationJobSnapshot>>>,
    seq: AtomicU64,
}

impl AsyncMemoryBankWorker {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<PendingJob>();
        let jobs: Arc<Mutex<HashMap<String, ConsolidationJobSnapshot>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let jobs_bg = Arc::clone(&jobs);

        let _ = thread::Builder::new()
            .name("cipanion-memory-bank".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if let Ok(mut map) = jobs_bg.lock()
                        && let Some(entry) = map.get_mut(&job.job_id)
                    {
                        entry.status = "running".to_owned();
                    }

                    let res = consolidate_facts(job.backend.as_ref(), &job.facts, &job.scope);
                    let done_ts = unix_timestamp_secs();

                    if let Ok(mut map) = jobs_bg.lock() {
                        if let Some(entry) = map.get_mut(&job.job_id) {
                            entry.finished_at = Some(done_ts);
                            match res {
                                Ok(rep) => {
                                    entry.status = "done".to_owned();
                                    entry.report = Some(rep);
                                }
                                Err(e) => {
                                    entry.status = "error".to_owned();
                                    entry.error = Some(e.to_string());
                                }
                            }
                        }
                        // Keep at most 64 recent job records in memory.
                        if map.len() > 64 {
                            let mut oldest: Vec<(String, u64)> = map
                                .iter()
                                .map(|(k, v)| (k.clone(), v.created_at))
                                .collect();
                            oldest.sort_by_key(|(_, ts)| *ts);
                            for (k, _) in oldest.into_iter().take(map.len() - 64) {
                                map.remove(&k);
                            }
                        }
                    }
                }
            });

        Self {
            tx,
            jobs,
            seq: AtomicU64::new(1),
        }
    }

    /// Enqueues `facts` for background consolidation and immediately returns a `job_id`.
    pub fn enqueue(
        &self,
        backend: Arc<dyn StudioMemoryBackend>,
        scope: &str,
        facts: Vec<CandidateFact>,
    ) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let now = unix_timestamp_secs();
        let job_id = format!("mb_{now}_{n}");
        let norm_scope = normalize_scope(scope);

        if let Ok(mut map) = self.jobs.lock() {
            map.insert(
                job_id.clone(),
                ConsolidationJobSnapshot {
                    job_id: job_id.clone(),
                    scope: norm_scope.clone(),
                    status: "queued".to_owned(),
                    created_at: now,
                    finished_at: None,
                    report: None,
                    error: None,
                },
            );
        }

        let _ = self.tx.send(PendingJob {
            job_id: job_id.clone(),
            scope: norm_scope,
            facts,
            backend,
        });
        job_id
    }

    pub fn job_status(&self, job_id: &str) -> Option<ConsolidationJobSnapshot> {
        self.jobs.lock().ok()?.get(job_id).cloned()
    }

    pub fn recent_jobs(&self, limit: usize) -> Vec<ConsolidationJobSnapshot> {
        let Ok(map) = self.jobs.lock() else {
            return Vec::new();
        };
        let mut list: Vec<ConsolidationJobSnapshot> = map.values().cloned().collect();
        list.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| b.job_id.cmp(&a.job_id)));
        list.truncate(limit);
        list
    }
}

// ============================================================================
// 5. Zero-Dependency Persistent Local JSON Memory Bank (`cipanion ui` / CLI)
// ============================================================================

#[derive(Default)]
struct JsonBankInner {
    next_id: u64,
    items: Vec<StudioMemoryItem>,
}

/// Zero-dependency local persistent [`StudioMemoryBackend`] backed by `~/.cipanion/memory_bank.json`.
///
/// Gives `cipanion ui` and `cipanion serve` full Vertex-style Memory Bank support (scopes,
/// revisions, conflict resolution, and hybrid recall) with zero external crates.
pub struct LocalJsonMemoryBank {
    path: PathBuf,
    path_str: String,
    inner: Mutex<JsonBankInner>,
}

impl LocalJsonMemoryBank {
    /// Opens or creates `~/.cipanion/memory_bank.json`.
    pub fn open_default() -> Result<Self> {
        let dir = default_memory_bank_dir();
        let _ = fs::create_dir_all(&dir);
        Self::open(dir.join("memory_bank.json"))
    }

    /// Opens or creates a persistent Local Memory Bank file at `path`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut inner = JsonBankInner {
            next_id: 1,
            items: Vec::new(),
        };
        if path.is_file()
            && let Ok(raw) = fs::read_to_string(&path)
            && let Ok(parsed) = parse_json(&raw)
        {
            if let Some(n) = parsed.get("next_id").and_then(JsonValue::as_u64) {
                inner.next_id = n.max(1);
            }
            if let Some(arr) = parsed.get("memories").and_then(JsonValue::as_array) {
                for v in arr {
                    if let Some(item) = decode_memory_item_json(v) {
                        inner.next_id = inner.next_id.max(item.id.saturating_add(1));
                        inner.items.push(item);
                    }
                }
            }
        }
        let path_str = path.to_string_lossy().into_owned();
        Ok(Self {
            path,
            path_str,
            inner: Mutex::new(inner),
        })
    }

    fn persist_locked(&self, inner: &JsonBankInner) -> Result<()> {
        let items_json: Vec<String> = inner.items.iter().map(encode_memory_item_json).collect();
        let body = format!(
            "{{\"version\":1,\"next_id\":{},\"memories\":[{}]}}",
            inner.next_id,
            items_json.join(",")
        );
        let tmp = self.path.with_extension("json.tmp");
        fs::write(&tmp, body.as_bytes())?;
        if fs::rename(&tmp, &self.path).is_err() {
            fs::write(&self.path, body.as_bytes())?;
            let _ = fs::remove_file(&tmp);
        }
        Ok(())
    }
}

impl StudioMemoryBackend for LocalJsonMemoryBank {
    fn backend_name(&self) -> &str {
        "Cipanion Local Memory Bank (Hybrid Vector + BM25)"
    }

    fn storage_path(&self) -> &str {
        &self.path_str
    }

    fn list(&self) -> Result<Vec<StudioMemoryItem>> {
        self.list_scoped(None, false)
    }

    fn list_scoped(
        &self,
        scope: Option<&str>,
        include_superseded: bool,
    ) -> Result<Vec<StudioMemoryItem>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::Http("memory bank lock poisoned".to_owned()))?;
        let target_scope = scope.map(normalize_scope);
        let mut out: Vec<StudioMemoryItem> = guard
            .items
            .iter()
            .filter(|m| include_superseded || m.active)
            .filter(|m| {
                target_scope
                    .as_deref()
                    .is_none_or(|s| m.scope.eq_ignore_ascii_case(s))
            })
            .cloned()
            .collect();
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| b.id.cmp(&a.id)));
        Ok(out)
    }

    fn remember(&self, content: &str, importance: f32, tags: &[String]) -> Result<u64> {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return Err(RuntimeError::Http(
                "memory content cannot be empty".to_owned(),
            ));
        }
        let now = unix_timestamp_secs();
        let item = StudioMemoryItem::simple(
            0,
            trimmed.to_owned(),
            importance.clamp(0.1, 1.0),
            None,
            tags.to_vec(),
            now,
        );
        self.remember_structured(&item)
    }

    fn remember_structured(&self, item: &StudioMemoryItem) -> Result<u64> {
        let trimmed = item.content.trim();
        if trimmed.is_empty() {
            return Err(RuntimeError::Http(
                "memory content cannot be empty".to_owned(),
            ));
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::Http("memory bank lock poisoned".to_owned()))?;
        let id = guard.next_id;
        guard.next_id = guard.next_id.saturating_add(1);
        let now = unix_timestamp_secs();
        let mut stored = item.clone();
        stored.id = id;
        stored.content = trimmed.to_owned();
        stored.scope = normalize_scope(&item.scope);
        stored.topic = normalize_token(&item.topic, "fact");
        stored.importance = item.importance.clamp(0.1, 1.0);
        if stored.created_at == 0 {
            stored.created_at = now;
        }
        stored.updated_at = now;
        if stored.revision == 0 {
            stored.revision = 1;
        }
        let _hash = sha256_hex(trimmed.as_bytes());
        guard.items.push(stored);
        self.persist_locked(&guard)?;
        Ok(id)
    }

    fn mark_superseded(&self, old_id: u64, new_id: u64) -> Result<bool> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::Http("memory bank lock poisoned".to_owned()))?;
        let now = unix_timestamp_secs();
        let mut found = false;
        for m in &mut guard.items {
            if m.id == old_id {
                m.active = false;
                m.superseded_by = Some(new_id);
                m.updated_at = now;
                found = true;
                break;
            }
        }
        if found {
            self.persist_locked(&guard)?;
        }
        Ok(found)
    }

    fn recall(&self, query: &str, limit: usize) -> Result<Vec<StudioMemoryItem>> {
        self.recall_scoped(query, None, true, limit)
    }

    fn forget(&self, id: u64) -> Result<bool> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| RuntimeError::Http("memory bank lock poisoned".to_owned()))?;
        let before = guard.items.len();
        guard.items.retain(|m| m.id != id);
        let removed = guard.items.len() != before;
        if removed {
            self.persist_locked(&guard)?;
        }
        Ok(removed)
    }
}

fn default_memory_bank_dir() -> PathBuf {
    if let Ok(custom) = env::var("CIPANION_MEMORY_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    home.join(".cipanion")
}

fn encode_memory_item_json(m: &StudioMemoryItem) -> String {
    let tags_json = m
        .tags
        .iter()
        .map(|t| json_string(t))
        .collect::<Vec<_>>()
        .join(",");
    let entity_json = m
        .entity
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let attr_json = m
        .attribute
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let sup_json = m
        .superseded_by
        .map(|id| id.to_string())
        .unwrap_or_else(|| "null".to_owned());
    let prev_json = m
        .previous_content
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    format!(
        r#"{{"id":{},"content":{},"importance":{:.3},"tags":[{tags_json}],"created_at":{},"updated_at":{},"scope":{},"topic":{},"entity":{entity_json},"attribute":{attr_json},"revision":{},"active":{},"superseded_by":{sup_json},"previous_content":{prev_json}}}"#,
        m.id,
        json_string(&m.content),
        m.importance,
        m.created_at,
        m.updated_at,
        json_string(&m.scope),
        json_string(&m.topic),
        m.revision,
        m.active,
    )
}

fn decode_memory_item_json(v: &JsonValue) -> Option<StudioMemoryItem> {
    let id = v.get("id").and_then(JsonValue::as_u64)?;
    let content = v.get("content").and_then(JsonValue::as_str)?.to_owned();
    let importance = v
        .get("importance")
        .and_then(JsonValue::as_f64)
        .map(|x| x as f32)
        .unwrap_or(0.75);
    let tags = v
        .get("tags")
        .and_then(JsonValue::as_array)
        .map(|a| {
            a.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let created_at = v.get("created_at").and_then(JsonValue::as_u64).unwrap_or(0);
    let updated_at = v
        .get("updated_at")
        .and_then(JsonValue::as_u64)
        .unwrap_or(created_at);
    let scope = v
        .get("scope")
        .and_then(JsonValue::as_str)
        .map(normalize_scope)
        .unwrap_or_else(|| DEFAULT_MEMORY_SCOPE.to_owned());
    let topic = v
        .get("topic")
        .and_then(JsonValue::as_str)
        .map(|s| normalize_token(s, "fact"))
        .unwrap_or_else(|| "fact".to_owned());
    let entity = v
        .get("entity")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    let attribute = v
        .get("attribute")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    let revision = v.get("revision").and_then(JsonValue::as_u64).unwrap_or(1);
    let active = v.get("active").and_then(JsonValue::as_bool).unwrap_or(true);
    let superseded_by = v.get("superseded_by").and_then(JsonValue::as_u64);
    let previous_content = v
        .get("previous_content")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);

    Some(StudioMemoryItem {
        id,
        content,
        importance,
        score: None,
        tags,
        created_at,
        scope,
        topic,
        entity,
        attribute,
        revision,
        updated_at,
        active,
        superseded_by,
        previous_content,
    })
}

/// Formats a [`ConsolidationReport`] as compact JSON.
pub fn format_consolidation_report_json(rep: &ConsolidationReport) -> String {
    let actions_json = rep
        .actions
        .iter()
        .map(|a| {
            let id_j = a
                .memory_id
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".to_owned());
            let sup_j = a
                .superseded_id
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".to_owned());
            format!(
                r#"{{"op":{},"memory_id":{id_j},"superseded_id":{sup_j},"scope":{},"topic":{},"content":{},"reason":{}}}"#,
                json_string(a.op.as_str()),
                json_string(&a.scope),
                json_string(&a.topic),
                json_string(&a.content),
                json_string(&a.reason),
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"scope":{},"extracted":{},"added":{},"updated":{},"merged":{},"noop":{},"actions":[{actions_json}]}}"#,
        json_string(&rep.scope),
        rep.extracted,
        rep.added,
        rep.updated,
        rep.merged,
        rep.noop,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn temp_bank_path(tag: &str) -> PathBuf {
        let ts = unix_timestamp_secs();
        std::env::temp_dir().join(format!(
            "cipanion_memory_bank_{}_{}_{}.json",
            std::process::id(),
            ts,
            tag
        ))
    }

    #[test]
    fn extracts_bilingual_facts_and_resolves_hardware_conflict_with_revision_audit() {
        let path = temp_bank_path("conflict");
        let bank = LocalJsonMemoryBank::open(&path).unwrap();

        // Turn 1: BM hardware + name declaration
        let facts1 = extract_candidate_facts(
            "Nama saya Ahmad Faiz. Saya guna RTX 3050 6GB dan 16GB RAM.",
            None,
            "global",
        );
        assert!(facts1.iter().any(|f| f.attribute.as_deref() == Some("name")));
        assert!(facts1.iter().any(|f| f.attribute.as_deref() == Some("gpu")));
        assert!(facts1.iter().any(|f| f.attribute.as_deref() == Some("ram")));

        let rep1 = consolidate_facts(&bank, &facts1, "global").unwrap();
        assert_eq!(rep1.added, 3);
        assert_eq!(rep1.updated, 0);

        // Turn 2: Exact duplicate should NOOP
        let rep_dup = consolidate_facts(&bank, &facts1, "global").unwrap();
        assert_eq!(rep_dup.noop, 3);
        assert_eq!(rep_dup.added, 0);

        // Turn 3: GPU upgrade -> MUST resolve conflict (UPDATE, revision 2, old superseded!)
        let facts2 = extract_candidate_facts(
            "Sekarang saya sudah naik taraf ke RTX 4090 24GB.",
            None,
            "global",
        );
        let rep2 = consolidate_facts(&bank, &facts2, "global").unwrap();
        assert_eq!(rep2.updated, 1);

        let active = bank.list_scoped(Some("global"), false).unwrap();
        let gpu = active
            .iter()
            .find(|m| m.attribute.as_deref() == Some("gpu"))
            .unwrap();
        assert!(gpu.content.contains("RTX 4090"));
        assert_eq!(gpu.revision, 2);
        assert!(gpu
            .previous_content
            .as_deref()
            .is_some_and(|p| p.contains("RTX 3050")));

        // Audit history retains superseded memory with `superseded_by == Some(gpu.id)`
        let all_hist = bank.list_scoped(Some("global"), true).unwrap();
        let old_gpu = all_hist
            .iter()
            .find(|m| !m.active && m.content.contains("RTX 3050"))
            .unwrap();
        assert_eq!(old_gpu.superseded_by, Some(gpu.id));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn enforces_project_scope_isolation_and_async_worker_consolidation() {
        let path = temp_bank_path("scoped_async");
        let bank = Arc::new(LocalJsonMemoryBank::open(&path).unwrap());
        let worker = AsyncMemoryBankWorker::spawn();

        let f_global = vec![CandidateFact {
            content: "User prefers concise Malaysian Bahasa Melayu answers".to_owned(),
            scope: "global".to_owned(),
            topic: "preference".to_owned(),
            entity: Some("user".to_owned()),
            attribute: Some("language_preference".to_owned()),
            importance: 0.9,
            tags: vec!["memory-bank".to_owned()],
        }];
        let f_proj_a = vec![CandidateFact {
            content: "Project Alpha uses Q4_K_M quantization on TapirusDB".to_owned(),
            scope: "project:alpha".to_owned(),
            topic: "project_decision".to_owned(),
            entity: Some("project".to_owned()),
            attribute: Some("quantization".to_owned()),
            importance: 0.88,
            tags: vec!["memory-bank".to_owned()],
        }];
        let f_proj_b = vec![CandidateFact {
            content: "Project Beta uses MXFP4 quantization on PostgreSQL".to_owned(),
            scope: "project:beta".to_owned(),
            topic: "project_decision".to_owned(),
            entity: Some("project".to_owned()),
            attribute: Some("quantization".to_owned()),
            importance: 0.88,
            tags: vec!["memory-bank".to_owned()],
        }];

        let j1 = worker.enqueue(bank.clone(), "global", f_global);
        let j2 = worker.enqueue(bank.clone(), "project:alpha", f_proj_a);
        let j3 = worker.enqueue(bank.clone(), "project:beta", f_proj_b);

        for jid in [&j1, &j2, &j3] {
            for _ in 0..50 {
                if worker
                    .job_status(jid)
                    .is_some_and(|s| s.status == "done" || s.status == "error")
                {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(worker.job_status(jid).unwrap().status, "done");
        }

        // Recalling inside `project:alpha` must include Alpha + global, and NEVER leak Beta!
        let hits_alpha = bank
            .recall_scoped("quantization database", Some("project:alpha"), true, 5)
            .unwrap();
        assert!(hits_alpha.iter().any(|m| m.content.contains("Project Alpha")));
        assert!(!hits_alpha.iter().any(|m| m.content.contains("Project Beta")));

        // Persistence round-trip check
        let reopened = LocalJsonMemoryBank::open(&path).unwrap();
        assert_eq!(reopened.list().unwrap().len(), 3);

        let _ = fs::remove_file(&path);
    }
}
