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
use std::fs::{self, File};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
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
/// Exponential Temporal Recency Decay (0.10) + Importance (0.10) + Scope Boost (+0.08),
/// followed by **Maximal Marginal Relevance (MMR, `lambda = 0.78`)** diversity reranking so
/// injected context memories are both highly relevant and non-redundant.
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

    let mut pool: Vec<(f32, StudioMemoryItem, Vec<f32>)> = candidates
        .iter()
        .map(|m| {
            let m_vec = hash_embed_text(&m.content, DEFAULT_EMEANS_DIMS);
            let sem = cosine_sim(&q_vec, &m_vec).clamp(0.0, 1.0);
            let m_tokens = tokenize_keywords(&m.content);
            let lex = lexical_overlap_score(&q_tokens, &m_tokens, m);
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
            (total, item, m_vec)
        })
        .collect();

    mmr_select_top_k(&mut pool, k, 0.78)
}

/// Applies **Maximal Marginal Relevance (MMR, `lambda = 0.78`)** diversity reranking over
/// pre-scored `StudioMemoryItem` candidates (for backends such as TapirusDB v1.3.0 Hybrid RRF).
pub fn rerank_with_mmr(items: Vec<StudioMemoryItem>, limit: usize) -> Vec<StudioMemoryItem> {
    let k = limit.clamp(1, 20);
    if items.len() <= 1 || k == 0 {
        return items.into_iter().take(k).collect();
    }
    let mut pool: Vec<(f32, StudioMemoryItem, Vec<f32>)> = items
        .into_iter()
        .map(|item| {
            let rel = item.score.unwrap_or(item.importance).clamp(0.0, 1.0);
            let vec = hash_embed_text(&item.content, DEFAULT_EMEANS_DIMS);
            (rel, item, vec)
        })
        .collect();
    mmr_select_top_k(&mut pool, k, 0.78)
}

fn lexical_overlap_score(
    q_tokens: &HashSet<String>,
    m_tokens: &HashSet<String>,
    m: &StudioMemoryItem,
) -> f32 {
    if q_tokens.is_empty() {
        return 0.0;
    }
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
}

/// Maximal Marginal Relevance (MMR) greedy selection over `(relevance, item, unit_vec)` tuples.
///
/// Caps the MMR shortlist to `max(4 * k, 32)` top-relevance candidates so reranking stays $O(K^2)$
/// sub-millisecond even when thousands of memories are indexed.
fn mmr_select_top_k(
    pool: &mut Vec<(f32, StudioMemoryItem, Vec<f32>)>,
    k: usize,
    lambda: f32,
) -> Vec<StudioMemoryItem> {
    if pool.is_empty() || k == 0 {
        return Vec::new();
    }
    pool.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
    let shortlist_len = (k.saturating_mul(4)).max(32).min(pool.len());
    pool.truncate(shortlist_len);

    if k == 1 || pool.len() <= 1 {
        let take_n = k.min(pool.len());
        return pool.drain(..take_n).map(|(_, item, _)| item).collect();
    }

    let mut chosen_indices: Vec<usize> = Vec::with_capacity(k);
    let mut used = vec![false; pool.len()];
    // Always pick the single highest-relevance memory first.
    chosen_indices.push(0);
    used[0] = true;

    while chosen_indices.len() < k && chosen_indices.len() < pool.len() {
        let mut best_idx = None;
        let mut best_mmr = f32::NEG_INFINITY;
        for (i, (rel, _, vec_i)) in pool.iter().enumerate() {
            if used[i] {
                continue;
            }
            let max_sim = chosen_indices
                .iter()
                .map(|&ci| cosine_sim(vec_i, &pool[ci].2))
                .fold(0.0f32, f32::max);
            let mmr = lambda * *rel - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(i);
            }
        }
        let Some(pick) = best_idx else {
            break;
        };
        used[pick] = true;
        chosen_indices.push(pick);
    }

    chosen_indices
        .into_iter()
        .map(|i| pool[i].1.clone())
        .collect()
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

/// Bounded non-blocking background worker executing Memory Bank fact consolidation off the request path.
///
/// Uses a bounded `sync_channel(128)` for OOM-safe backpressure and `catch_unwind` isolation so
/// an unexpected error in one job can never terminate the background worker thread.
pub struct AsyncMemoryBankWorker {
    tx: SyncSender<PendingJob>,
    jobs: Arc<Mutex<HashMap<String, ConsolidationJobSnapshot>>>,
    seq: AtomicU64,
}

impl AsyncMemoryBankWorker {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::sync_channel::<PendingJob>(128);
        let jobs: Arc<Mutex<HashMap<String, ConsolidationJobSnapshot>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let jobs_bg = Arc::clone(&jobs);

        let _ = thread::Builder::new()
            .name("cipanion-memory-bank".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    {
                        let mut map = jobs_bg.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) = map.get_mut(&job.job_id) {
                            entry.status = "running".to_owned();
                        }
                    }

                    let res = catch_unwind(AssertUnwindSafe(|| {
                        consolidate_facts(job.backend.as_ref(), &job.facts, &job.scope)
                    }));
                    let done_ts = unix_timestamp_secs();

                    let mut map = jobs_bg.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(entry) = map.get_mut(&job.job_id) {
                        entry.finished_at = Some(done_ts);
                        match res {
                            Ok(Ok(rep)) => {
                                entry.status = "done".to_owned();
                                entry.report = Some(rep);
                            }
                            Ok(Err(e)) => {
                                entry.status = "error".to_owned();
                                entry.error = Some(e.to_string());
                            }
                            Err(_) => {
                                entry.status = "error".to_owned();
                                entry.error =
                                    Some("background worker recovered from panic".to_owned());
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
            });

        Self {
            tx,
            jobs,
            seq: AtomicU64::new(1),
        }
    }

    /// Enqueues `facts` for background consolidation and immediately returns a `job_id`.
    /// Never blocks the caller even under burst load (drops gracefully with `"dropped_backpressure"` status if queue is full).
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

        {
            let mut map = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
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

        match self.tx.try_send(PendingJob {
            job_id: job_id.clone(),
            scope: norm_scope,
            facts,
            backend,
        }) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                let mut map = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = map.get_mut(&job_id) {
                    entry.status = "dropped_backpressure".to_owned();
                    entry.finished_at = Some(now);
                    entry.error = Some("consolidation queue saturated (128 pending)".to_owned());
                }
            }
            Err(TrySendError::Disconnected(_)) => {
                let mut map = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = map.get_mut(&job_id) {
                    entry.status = "error".to_owned();
                    entry.finished_at = Some(now);
                    entry.error = Some("consolidation worker disconnected".to_owned());
                }
            }
        }
        job_id
    }

    pub fn job_status(&self, job_id: &str) -> Option<ConsolidationJobSnapshot> {
        let map = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        map.get(job_id).cloned()
    }

    pub fn recent_jobs(&self, limit: usize) -> Vec<ConsolidationJobSnapshot> {
        let map = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let mut list: Vec<ConsolidationJobSnapshot> = map.values().cloned().collect();
        list.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| b.job_id.cmp(&a.job_id)));
        list.truncate(limit);
        list
    }
}

// ============================================================================
// 5. Zero-Dependency Persistent Local JSON Memory Bank (`cipanion ui` / CLI)
// ============================================================================

/// Precomputed in-memory vector & lexical index entry for sub-millisecond recall at 5,000+ memories.
struct IndexedMemoryEntry {
    item: StudioMemoryItem,
    vector: Vec<f32>,
    tokens: HashSet<String>,
}

impl IndexedMemoryEntry {
    fn from_item(item: StudioMemoryItem) -> Self {
        let vector = hash_embed_text(&item.content, DEFAULT_EMEANS_DIMS);
        let tokens = tokenize_keywords(&item.content);
        Self {
            item,
            vector,
            tokens,
        }
    }
}

#[derive(Default)]
struct JsonBankInner {
    next_id: u64,
    entries: Vec<IndexedMemoryEntry>,
}

/// Zero-dependency local persistent [`StudioMemoryBackend`] backed by `~/.cipanion/memory_bank.json`.
///
/// Features:
/// - **Precomputed RAM Vector + Lexical Index**: zero re-embedding during `recall_scoped` (< 1 ms for thousands of items).
/// - **Crash-Safe Atomic Persistence**: `write -> fsync -> .bak snapshot -> atomic rename`, with automatic
///   fallback recovery from `.json.bak` if the primary file is truncated or corrupted on power loss.
/// - **Lock-Poison Safe**: automatically recovers poisoned locks without crashing the runtime.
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

    /// Opens or creates a persistent Local Memory Bank file at `path`, automatically recovering
    /// from `path.with_extension("json.bak")` if the primary file is corrupted.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let bak_path = path.with_extension("json.bak");
        let inner = load_json_bank_file(&path)
            .or_else(|| load_json_bank_file(&bak_path))
            .unwrap_or_else(|| JsonBankInner {
                next_id: 1,
                entries: Vec::new(),
            });

        let path_str = path.to_string_lossy().into_owned();
        Ok(Self {
            path,
            path_str,
            inner: Mutex::new(inner),
        })
    }

    fn persist_locked(&self, inner: &JsonBankInner) -> Result<()> {
        let items_json: Vec<String> = inner
            .entries
            .iter()
            .map(|e| encode_memory_item_json(&e.item))
            .collect();
        let body = format!(
            "{{\"version\":1,\"next_id\":{},\"memories\":[{}]}}",
            inner.next_id,
            items_json.join(",")
        );
        let tmp = self.path.with_extension("json.tmp");
        let bak = self.path.with_extension("json.bak");

        {
            let mut f = File::create(&tmp)?;
            f.write_all(body.as_bytes())?;
            let _ = f.sync_all();
        }
        if self.path.is_file() {
            let _ = fs::copy(&self.path, &bak);
        }
        if fs::rename(&tmp, &self.path).is_err() {
            let mut f = File::create(&self.path)?;
            f.write_all(body.as_bytes())?;
            let _ = f.sync_all();
            let _ = fs::remove_file(&tmp);
        }
        Ok(())
    }
}

fn load_json_bank_file(path: &Path) -> Option<JsonBankInner> {
    if !path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    let parsed = parse_json(&raw).ok()?;
    let arr = parsed.get("memories").and_then(JsonValue::as_array)?;
    let mut inner = JsonBankInner {
        next_id: parsed
            .get("next_id")
            .and_then(JsonValue::as_u64)
            .unwrap_or(1)
            .max(1),
        entries: Vec::with_capacity(arr.len()),
    };
    for v in arr {
        if let Some(item) = decode_memory_item_json(v) {
            inner.next_id = inner.next_id.max(item.id.saturating_add(1));
            inner.entries.push(IndexedMemoryEntry::from_item(item));
        }
    }
    Some(inner)
}

impl StudioMemoryBackend for LocalJsonMemoryBank {
    fn backend_name(&self) -> &str {
        "Cipanion Local Memory Bank (Indexed Vector + BM25 + MMR)"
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
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let target_scope = scope.map(normalize_scope);
        let mut out: Vec<StudioMemoryItem> = guard
            .entries
            .iter()
            .map(|e| &e.item)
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
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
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
        if stored.updated_at == 0 {
            stored.updated_at = now;
        }
        if stored.revision == 0 {
            stored.revision = 1;
        }
        let _hash = sha256_hex(trimmed.as_bytes());
        guard.entries.push(IndexedMemoryEntry::from_item(stored));
        self.persist_locked(&guard)?;
        Ok(id)
    }

    fn mark_superseded(&self, old_id: u64, new_id: u64) -> Result<bool> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = unix_timestamp_secs();
        let mut found = false;
        for e in &mut guard.entries {
            if e.item.id == old_id {
                e.item.active = false;
                e.item.superseded_by = Some(new_id);
                e.item.updated_at = now;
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

    /// Zero-re-embedding scoped recall using precomputed RAM vectors, lexical index, recency decay,
    /// and Maximal Marginal Relevance (MMR) diversity reranking.
    fn recall_scoped(
        &self,
        query: &str,
        scope: Option<&str>,
        include_global: bool,
        limit: usize,
    ) -> Result<Vec<StudioMemoryItem>> {
        let k = limit.clamp(1, 20);
        let norm_scope = scope.map(normalize_scope);
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let q_trim = query.trim();

        let matches_scope = |m: &StudioMemoryItem| -> bool {
            if !m.active {
                return false;
            }
            match norm_scope.as_deref() {
                None => true,
                Some(s) if s == DEFAULT_MEMORY_SCOPE => m.scope == DEFAULT_MEMORY_SCOPE,
                Some(s) => {
                    m.scope.eq_ignore_ascii_case(s)
                        || (include_global && m.scope == DEFAULT_MEMORY_SCOPE)
                }
            }
        };

        if q_trim.is_empty() {
            let mut out: Vec<StudioMemoryItem> = guard
                .entries
                .iter()
                .filter(|e| matches_scope(&e.item))
                .map(|e| e.item.clone())
                .collect();
            out.sort_by(|a, b| {
                b.importance
                    .total_cmp(&a.importance)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
            });
            out.truncate(k);
            return Ok(out);
        }

        let q_vec = hash_embed_text(q_trim, DEFAULT_EMEANS_DIMS);
        let q_tokens = tokenize_keywords(q_trim);
        let now_ts = unix_timestamp_secs();
        const HALF_LIFE_SECS: f32 = 30.0 * 86400.0;

        let mut pool: Vec<(f32, StudioMemoryItem, Vec<f32>)> = guard
            .entries
            .iter()
            .filter(|e| matches_scope(&e.item))
            .map(|e| {
                let m = &e.item;
                let sem = cosine_sim(&q_vec, &e.vector).clamp(0.0, 1.0);
                let lex = lexical_overlap_score(&q_tokens, &e.tokens, m);
                let age_secs = now_ts.saturating_sub(m.updated_at) as f32;
                let recency = (-std::f32::consts::LN_2 * age_secs / HALF_LIFE_SECS).exp();
                let imp = m.importance.clamp(0.0, 1.0);
                let scope_bonus = match norm_scope.as_deref() {
                    Some(s) if s != DEFAULT_MEMORY_SCOPE && m.scope.eq_ignore_ascii_case(s) => 0.08,
                    _ => 0.0,
                };
                let total = (0.45 * sem + 0.35 * lex + 0.10 * recency + 0.10 * imp + scope_bonus)
                    .clamp(0.0, 1.0);
                let mut item = m.clone();
                item.score = Some(total);
                (total, item, e.vector.clone())
            })
            .collect();

        Ok(mmr_select_top_k(&mut pool, k, 0.78))
    }

    fn forget(&self, id: u64) -> Result<bool> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let before = guard.entries.len();
        guard.entries.retain(|e| e.item.id != id);
        let removed = guard.entries.len() != before;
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

// ============================================================================
// 6. Sleep-Time Episodic -> Semantic Memory Consolidation & Decay Pruning
// ============================================================================

/// Configuration for Letta/MemGPT-style **Sleep-Time Memory Consolidation** & temporal decay pruning.
#[derive(Debug, Clone)]
pub struct SleepConsolidationConfig {
    /// Optional scope filter (`None` consolidates every scope independently).
    pub scope: Option<String>,
    /// Exponential half-life (in days) for temporal decay scoring (default: `45.0` days).
    pub half_life_days: f32,
    /// Minimum decayed retention score (`importance * decay`) below which stale low-importance
    /// episodic items are archived/pruned (default: `0.12`). Items with `importance >= 0.85` or
    /// `topic == "constraint" | "profile" | "hardware" | "preference"` are strictly protected.
    pub min_retention_score: f32,
    /// Minimum hybrid vector+lexical cohesion to cluster fragmented episodic memories (default: `0.48`).
    pub cluster_similarity_threshold: f32,
    /// Minimum episodes required in a cluster before distilling into a compact semantic summary (default: `2`).
    pub min_cluster_size: usize,
}

impl Default for SleepConsolidationConfig {
    fn default() -> Self {
        Self {
            scope: None,
            half_life_days: 45.0,
            min_retention_score: 0.12,
            cluster_similarity_threshold: 0.48,
            min_cluster_size: 2,
        }
    }
}

/// Summary report emitted by [`run_sleep_time_consolidation`].
#[derive(Debug, Clone, Default)]
pub struct SleepConsolidationReport {
    pub scanned: usize,
    pub clusters_distilled: usize,
    pub episodes_merged: usize,
    pub decayed_pruned: usize,
    pub created_ids: Vec<u64>,
    pub pruned_ids: Vec<u64>,
    pub used_llm: bool,
}

/// Builds a concise prompt for optional idle-time local LLM synthesis of an episodic memory cluster.
pub fn build_sleep_consolidation_prompt(cluster: &[StudioMemoryItem]) -> String {
    let mut prompt = String::from(
        "Distill the following related episodic memory notes into ONE concise, factual semantic memory sentence (max 28 words, preserving exact technical names/numbers, no preamble):\n",
    );
    for m in cluster {
        prompt.push_str("- ");
        prompt.push_str(m.content.trim());
        prompt.push('\n');
    }
    prompt.push_str("Semantic summary:");
    prompt
}

/// Optional local-LLM distillation callback used during idle sleep-time consolidation.
pub type SleepLlmSummarizer<'a> = &'a mut dyn FnMut(&str) -> Option<String>;

/// Executes **Sleep-Time Episodic → Semantic Memory Consolidation & Decay Pruning** on `backend`:
///
/// 1. **Decay Pruning**: Archives stale, low-importance episodic fragments whose decayed retention
///    score drops below `cfg.min_retention_score` (while strictly protecting high-importance rules,
///    hardware specs, constraints, and user profile facts).
/// 2. **Episodic → Semantic Distillation**: Clusters active memories within the same `(scope, topic)`
///    that share an entity or exceed `cfg.cluster_similarity_threshold`, distilling each cluster into
///    a single compact semantic record (via optional local-LLM summarizer or deterministic clause
///    fusion) and superseding the fragmented episodes while preserving full audit lineage.
pub fn run_sleep_time_consolidation(
    backend: &dyn StudioMemoryBackend,
    cfg: &SleepConsolidationConfig,
    now_ts: u64,
    mut llm_summarizer: Option<SleepLlmSummarizer<'_>>,
) -> Result<SleepConsolidationReport> {
    let active = backend.list_scoped(cfg.scope.as_deref(), false)?;
    let mut report = SleepConsolidationReport {
        scanned: active.len(),
        ..SleepConsolidationReport::default()
    };
    if active.is_empty() {
        return Ok(report);
    }

    let half_life_secs = (cfg.half_life_days.max(1.0)) * 86400.0;
    let mut survivors: Vec<StudioMemoryItem> = Vec::with_capacity(active.len());

    // Pass 1: Temporal Decay Pruning (strictly protecting core profile/hardware/constraint facts).
    for item in active {
        let protected = item.importance >= 0.85
            || matches!(
                item.topic.as_str(),
                "constraint" | "profile" | "hardware" | "preference"
            );
        let age_secs = now_ts.saturating_sub(item.updated_at) as f32;
        let decay = (-std::f32::consts::LN_2 * age_secs / half_life_secs).exp();
        let retention = item.importance.clamp(0.0, 1.0) * decay;
        if !protected && retention < cfg.min_retention_score {
            if backend.forget(item.id)? {
                report.decayed_pruned += 1;
                report.pruned_ids.push(item.id);
            }
        } else {
            survivors.push(item);
        }
    }

    // Pass 2: Group survivors by `(scope, topic)` and cluster cohesive episodic fragments.
    let mut groups: HashMap<(String, String), Vec<StudioMemoryItem>> = HashMap::new();
    for item in survivors {
        if item.structured_key().is_some() {
            continue;
        }
        groups
            .entry((item.scope.clone(), item.topic.clone()))
            .or_default()
            .push(item);
    }

    let min_cluster = cfg.min_cluster_size.max(2);
    for ((scope, topic), items) in groups {
        if items.len() < min_cluster {
            continue;
        }
        let vecs: Vec<Vec<f32>> = items
            .iter()
            .map(|m| hash_embed_text(&m.content, DEFAULT_EMEANS_DIMS))
            .collect();
        let toks: Vec<HashSet<String>> = items
            .iter()
            .map(|m| tokenize_keywords(&m.content))
            .collect();

        let mut visited = vec![false; items.len()];
        for i in 0..items.len() {
            if visited[i] {
                continue;
            }
            visited[i] = true;
            let mut cluster_idx = vec![i];
            for j in (i + 1)..items.len() {
                if visited[j] {
                    continue;
                }
                let same_entity = items[i].entity.is_some()
                    && items[i]
                        .entity
                        .as_deref()
                        .zip(items[j].entity.as_deref())
                        .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b));
                let cos = cosine_sim(&vecs[i], &vecs[j]);
                let jac = jaccard_similarity(&toks[i], &toks[j]);
                let cohesion = 0.65 * cos + 0.35 * jac;
                if same_entity || cohesion >= cfg.cluster_similarity_threshold {
                    visited[j] = true;
                    cluster_idx.push(j);
                }
            }

            if cluster_idx.len() < min_cluster {
                continue;
            }

            let cluster: Vec<StudioMemoryItem> =
                cluster_idx.iter().map(|&idx| items[idx].clone()).collect();
            let llm_distilled = if let Some(ref mut summarizer) = llm_summarizer {
                let prompt = build_sleep_consolidation_prompt(&cluster);
                summarizer(&prompt)
                    .map(|s| s.trim().trim_matches('"').to_owned())
                    .filter(|s| s.len() >= 12 && s.len() <= 320)
            } else {
                None
            };
            let distilled_text = if let Some(s) = llm_distilled {
                report.used_llm = true;
                s
            } else {
                deterministic_distill_cluster(&cluster)
            };

            let max_imp = cluster
                .iter()
                .map(|m| m.importance)
                .fold(0.75f32, f32::max);
            let max_rev = cluster.iter().map(|m| m.revision).max().unwrap_or(1);
            let mut tags: Vec<String> = Vec::new();
            for m in &cluster {
                for t in &m.tags {
                    push_unique_tag(&mut tags, t.clone());
                }
            }
            push_unique_tag(&mut tags, "sleep-consolidated".to_owned());

            let prev_summary = cluster
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join(" | ");
            let semantic_item = StudioMemoryItem {
                id: 0,
                content: distilled_text,
                importance: (max_imp + 0.05).min(0.95),
                score: None,
                tags,
                created_at: now_ts,
                scope: scope.clone(),
                topic: topic.clone(),
                entity: cluster[0].entity.clone(),
                attribute: None,
                revision: max_rev.saturating_add(1),
                updated_at: now_ts,
                active: true,
                superseded_by: None,
                previous_content: Some(prev_summary),
            };
            let new_id = backend.remember_structured(&semantic_item)?;
            for old in &cluster {
                let _ = backend.mark_superseded(old.id, new_id)?;
            }
            report.clusters_distilled += 1;
            report.episodes_merged += cluster.len();
            report.created_ids.push(new_id);
        }
    }

    Ok(report)
}

/// Deterministic zero-LLM episodic-to-semantic clause fusion: extracts the shared stem once
/// and appends unique non-redundant clauses separated by `; `, capped cleanly to 320 chars.
fn deterministic_distill_cluster(cluster: &[StudioMemoryItem]) -> String {
    if cluster.is_empty() {
        return String::new();
    }
    let first = cluster[0].content.trim().trim_end_matches('.');
    let first_words: Vec<&str> = first.split_whitespace().collect();
    let mut parts: Vec<String> = vec![first.to_owned()];

    for m in cluster.iter().skip(1) {
        let txt = m.content.trim().trim_end_matches('.');
        let words: Vec<&str> = txt.split_whitespace().collect();
        let common = first_words
            .iter()
            .zip(words.iter())
            .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
            .count();
        let suffix = if common >= 3 && common < words.len() {
            words[common..].join(" ")
        } else {
            txt.to_owned()
        };
        let norm_suf = normalize_compare_text(&suffix);
        if !norm_suf.is_empty()
            && !parts
                .iter()
                .any(|p| normalize_compare_text(p).contains(&norm_suf))
        {
            parts.push(suffix);
        }
    }
    let mut joined = parts.join("; ");
    if joined.len() > 320 {
        joined.truncate(317);
        joined.push_str("...");
    }
    joined
}

/// Formats a [`SleepConsolidationReport`] as JSON for `/v1/memory/sleep`.
pub fn format_sleep_report_json(report: &SleepConsolidationReport) -> String {
    let created = report
        .created_ids
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let pruned = report
        .pruned_ids
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"scanned":{},"clusters_distilled":{},"episodes_merged":{},"decayed_pruned":{},"used_llm":{},"created_ids":[{created}],"pruned_ids":[{pruned}]}}"#,
        report.scanned,
        report.clusters_distilled,
        report.episodes_merged,
        report.decayed_pruned,
        report.used_llm,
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
            for _ in 0..500 {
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
        let _ = fs::remove_file(path.with_extension("json.bak"));
    }

    #[test]
    fn recovers_automatically_from_bak_when_primary_file_is_corrupted() {
        let path = temp_bank_path("crash_recovery");
        let bak = path.with_extension("json.bak");
        let bank = LocalJsonMemoryBank::open(&path).unwrap();
        bank.remember("User GPU is RTX 4090 24GB", 0.9, &["hardware".to_owned()])
            .unwrap();
        bank.remember("Primary database is TapirusDB v1.3.0", 0.85, &["db".to_owned()])
            .unwrap();
        assert!(bak.exists(), "expected .bak snapshot after second write");

        // Simulate abrupt power loss truncating the primary JSON file mid-write.
        fs::write(&path, "{\"version\":2,\"items\":[{\"id\":1,\"content\":\"TRUNCATED")
            .unwrap();

        let recovered = LocalJsonMemoryBank::open(&path).unwrap();
        let items = recovered.list().unwrap();
        assert!(
            !items.is_empty(),
            "expected automatic fallback recovery from .bak"
        );
        assert!(items.iter().any(|m| m.content.contains("RTX 4090")));

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&bak);
    }

    #[test]
    fn mmr_reranking_promotes_diversity_over_near_duplicates() {
        let now = unix_timestamp_secs();
        let candidates = vec![
            StudioMemoryItem::simple(
                1,
                "User workstation runs Rust compiler on RTX 4090 GPU".to_owned(),
                0.9,
                None,
                vec!["hw".to_owned()],
                now,
            ),
            StudioMemoryItem::simple(
                2,
                "User workstation runs Rust compiler on RTX 4090 GPU locally".to_owned(),
                0.89,
                None,
                vec!["hw".to_owned()],
                now,
            ),
            StudioMemoryItem::simple(
                3,
                "User workstation runs Rust compiler on RTX 4090 GPU every day".to_owned(),
                0.88,
                None,
                vec!["hw".to_owned()],
                now,
            ),
            StudioMemoryItem::simple(
                4,
                "User deploys Rust microservices with TapirusDB storage on NVMe SSD".to_owned(),
                0.86,
                None,
                vec!["db".to_owned()],
                now,
            ),
        ];

        let top2 = rank_memory_candidates("Rust workstation GPU TapirusDB", &candidates, None, now, 2);
        assert_eq!(top2.len(), 2);
        // Should pick 1 from the RTX 4090 cluster + the distinct TapirusDB memory instead of 2 near-duplicates!
        assert!(
            top2.iter().any(|m| m.content.contains("RTX 4090"))
                && top2.iter().any(|m| m.content.contains("TapirusDB")),
            "expected MMR diversity across distinct clusters, got: {:?}",
            top2.iter().map(|m| &m.content).collect::<Vec<_>>()
        );
    }

    #[test]
    fn precomputed_ram_index_handles_high_volume_recall_fast() {
        let path = temp_bank_path("scale_500");
        let bank = LocalJsonMemoryBank::open(&path).unwrap();
        {
            // Bulk populate directly via remember_structured for 200 entries + needle.
            for i in 0..200u64 {
                let item = StudioMemoryItem::simple(
                    0,
                    format!("Routine telemetry checkpoint number {i} completed normally"),
                    0.5,
                    None,
                    vec!["log".to_owned()],
                    unix_timestamp_secs(),
                );
                let _ = bank.remember_structured(&item).unwrap();
            }
            let needle = StudioMemoryItem::simple(
                0,
                "Critical deployment rule: always enable fsync and TapirusDB WAL checksums"
                    .to_owned(),
                0.95,
                None,
                vec!["rule".to_owned()],
                unix_timestamp_secs(),
            );
            bank.remember_structured(&needle).unwrap();
        }

        let t0 = std::time::Instant::now();
        let hits = bank
            .recall_scoped("TapirusDB WAL checksums fsync", Some("global"), true, 3)
            .unwrap();
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(!hits.is_empty());
        assert!(
            hits[0].content.contains("TapirusDB WAL checksums"),
            "expected needle at rank 0, got {:?}",
            hits[0].content
        );
        assert!(
            elapsed_ms < 250,
            "expected fast precomputed RAM recall, took {elapsed_ms}ms"
        );

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(path.with_extension("json.bak"));
    }

    #[test]
    fn sleep_time_consolidation_distills_episodic_clusters_and_prunes_decayed_entries() {
        let path = temp_bank_path("sleep_consolidation");
        let bank = LocalJsonMemoryBank::open(&path).unwrap();
        let now = unix_timestamp_secs();

        // 1. Add 3 fragmented episodic memories on the same topic/project -> should distill into 1 semantic summary!
        for content in [
            "Project Tapirus uses Rust storage engine with 4KB aligned pages",
            "Project Tapirus uses Rust storage engine with Clock-Pro buffer pool",
            "Project Tapirus uses Rust storage engine with IVF-EMEANS vector index",
        ] {
            let item = StudioMemoryItem {
                id: 0,
                content: content.to_owned(),
                importance: 0.72,
                score: None,
                tags: vec!["episodic".to_owned()],
                created_at: now.saturating_sub(3600),
                scope: "project:tapirus".to_owned(),
                topic: "project_decision".to_owned(),
                entity: Some("tapirus".to_owned()),
                attribute: None,
                revision: 1,
                updated_at: now.saturating_sub(3600),
                active: true,
                superseded_by: None,
                previous_content: None,
            };
            bank.remember_structured(&item).unwrap();
        }

        // 2. Add 1 very old low-importance memory (180 days old) -> should be decay-pruned!
        let stale = StudioMemoryItem {
            id: 0,
            content: "Temporary scratch note from half a year ago".to_owned(),
            importance: 0.25,
            score: None,
            tags: vec!["temp".to_owned()],
            created_at: now.saturating_sub(180 * 86400),
            scope: "project:tapirus".to_owned(),
            topic: "fact".to_owned(),
            entity: None,
            attribute: None,
            revision: 1,
            updated_at: now.saturating_sub(180 * 86400),
            active: true,
            superseded_by: None,
            previous_content: None,
        };
        let stale_id = bank.remember_structured(&stale).unwrap();

        // 3. Add 1 old high-importance core rule -> MUST BE PROTECTED from decay pruning!
        let core_rule = StudioMemoryItem {
            id: 0,
            content: "Never drop production database tables without explicit confirmation".to_owned(),
            importance: 0.92,
            score: None,
            tags: vec!["rule".to_owned()],
            created_at: now.saturating_sub(200 * 86400),
            scope: "project:tapirus".to_owned(),
            topic: "constraint".to_owned(),
            entity: Some("assistant".to_owned()),
            attribute: Some("rule".to_owned()),
            revision: 1,
            updated_at: now.saturating_sub(200 * 86400),
            active: true,
            superseded_by: None,
            previous_content: None,
        };
        let core_id = bank.remember_structured(&core_rule).unwrap();

        let cfg = SleepConsolidationConfig {
            scope: Some("project:tapirus".to_owned()),
            ..SleepConsolidationConfig::default()
        };
        let report = run_sleep_time_consolidation(&bank, &cfg, now, None).unwrap();
        assert_eq!(report.clusters_distilled, 1, "report={report:?}");
        assert_eq!(report.episodes_merged, 3, "report={report:?}");
        assert_eq!(report.decayed_pruned, 1, "report={report:?}");
        assert!(report.pruned_ids.contains(&stale_id));
        assert!(!report.pruned_ids.contains(&core_id));

        let active = bank.list_scoped(Some("project:tapirus"), false).unwrap();
        assert_eq!(active.len(), 2, "expected 1 distilled semantic memory + 1 protected core rule");
        assert!(
            active
                .iter()
                .any(|m| m.tags.iter().any(|t| t == "sleep-consolidated")
                    && m.content.contains("Clock-Pro")
                    && m.content.contains("IVF-EMEANS"))
        );

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(path.with_extension("json.bak"));
    }
}
