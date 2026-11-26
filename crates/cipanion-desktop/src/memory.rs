//! Embedded **TapirusDB v1.3.0 AI Brain** Local Memory Bank backend for Cipanion Studio Desktop.
//!
//! Combines TapirusDB v1.3.0's ACID SQL engine (storing structured scope, topic, entity/attribute,
//! revision lineage, and superseded conflict audit history) with TapirusDB's Hybrid BM25 + 256-dim
//! Vector RRF memory index inside a single local `.tapir` database (`~/.cipanion/studio_memory.tapir`).

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use cipanion_runtime::{
    DEFAULT_MEMORY_SCOPE, JsonValue, Result, RuntimeError, StudioMemoryBackend, StudioMemoryItem,
    json_string, normalize_scope, parse_json, rank_memory_candidates, unix_timestamp_secs,
};
use tapirus::{
    Connection, DeterministicHashEmbedder, EmbeddingEngine, MemoryDocument, MemoryFusion,
    MemorySearch, Value,
};

const EMBED_DIMS: usize = 256;
const EMBED_MODEL_ID: &str = "tapirus-memory-bank-256";

/// Studio persistent Local Memory Bank powered by embedded **TapirusDB v1.3.0** (`edition-ai-brain`).
pub struct TapirusStudioMemory {
    db: Connection,
    embedder: DeterministicHashEmbedder,
    backend_label: String,
    storage_path: String,
}

impl TapirusStudioMemory {
    /// Opens or creates `~/.cipanion/studio_memory.tapir`.
    pub fn open_default() -> Result<Self> {
        let dir = studio_data_dir();
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("studio_memory.tapir");
        Self::open(path)
    }

    /// Opens or creates a TapirusDB v1.3.0 `.tapir` database at `path` and initializes the
    /// structured Memory Bank SQL table alongside the Hybrid BM25+Vector memory index.
    pub fn open(path: PathBuf) -> Result<Self> {
        let db = Connection::open(&path)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB open failed: {e}")))?;

        db.execute(
            "CREATE TABLE IF NOT EXISTS memory_bank_meta (
                id INTEGER PRIMARY KEY,
                content TEXT NOT NULL,
                importance REAL NOT NULL,
                tags_json TEXT NOT NULL,
                scope TEXT NOT NULL,
                topic TEXT NOT NULL,
                entity TEXT NOT NULL,
                attribute TEXT NOT NULL,
                revision INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL,
                active INTEGER NOT NULL,
                superseded_by INTEGER NOT NULL,
                previous_content TEXT NOT NULL
            )",
        )
        .map_err(|e| RuntimeError::Http(format!("TapirusDB init memory_bank_meta failed: {e}")))?;

        let store = Self {
            db,
            embedder: DeterministicHashEmbedder::new(EMBED_DIMS),
            backend_label: format!("TapirusDB v{} Memory Bank (SQL + Hybrid RRF)", tapirus::VERSION),
            storage_path: path.to_string_lossy().into_owned(),
        };
        store.migrate_legacy_entries()?;
        Ok(store)
    }

    /// Migrates any pre-existing legacy entries from TapirusDB `MemoryEngine` into `memory_bank_meta`.
    fn migrate_legacy_entries(&self) -> Result<()> {
        let existing_ids: std::collections::HashSet<u64> = self
            .load_all_meta_rows()?
            .into_iter()
            .map(|m| m.id)
            .collect();

        let legacy: Vec<StudioMemoryItem> = {
            let mem = self.db.memory_engine().read();
            mem.all_entries()
                .values()
                .filter(|e| !existing_ids.contains(&e.id))
                .map(|e| {
                    StudioMemoryItem::simple(
                        e.id,
                        e.content.clone(),
                        e.importance,
                        None,
                        e.tags.clone(),
                        e.updated_at.max(e.timestamp),
                    )
                })
                .collect()
        };

        for item in legacy {
            self.insert_meta_row(&item)?;
        }
        Ok(())
    }

    fn insert_meta_row(&self, item: &StudioMemoryItem) -> Result<()> {
        let tags_json = format!(
            "[{}]",
            item.tags
                .iter()
                .map(|t| json_string(t))
                .collect::<Vec<_>>()
                .join(",")
        );
        self.db
            .execute_with_params(
                "INSERT INTO memory_bank_meta (id, content, importance, tags_json, scope, topic, entity, attribute, revision, created_at, updated_at, active, superseded_by, previous_content)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                &[
                    Value::Integer(item.id as i64),
                    Value::Text(item.content.clone()),
                    Value::Real(item.importance as f64),
                    Value::Text(tags_json),
                    Value::Text(normalize_scope(&item.scope)),
                    Value::Text(item.topic.clone()),
                    Value::Text(item.entity.clone().unwrap_or_default()),
                    Value::Text(item.attribute.clone().unwrap_or_default()),
                    Value::Integer(item.revision.max(1) as i64),
                    Value::Integer(item.created_at as i64),
                    Value::Integer(item.updated_at as i64),
                    Value::Integer(if item.active { 1 } else { 0 }),
                    Value::Integer(item.superseded_by.unwrap_or(0) as i64),
                    Value::Text(item.previous_content.clone().unwrap_or_default()),
                ],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB insert memory_bank_meta failed: {e}")))?;
        Ok(())
    }

    fn load_all_meta_rows(&self) -> Result<Vec<StudioMemoryItem>> {
        let rows = self
            .db
            .query(
                "SELECT id, content, importance, tags_json, scope, topic, entity, attribute, revision, created_at, updated_at, active, superseded_by, previous_content FROM memory_bank_meta",
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB query memory_bank_meta failed: {e}")))?;

        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let id = row.get::<i64>("id").unwrap_or(0).max(0) as u64;
            let content = row.get::<String>("content").unwrap_or_default();
            let importance = row.get::<f64>("importance").unwrap_or(0.75) as f32;
            let tags_raw = row.get::<String>("tags_json").unwrap_or_default();
            let tags: Vec<String> = parse_json(&tags_raw)
                .ok()
                .and_then(|v| {
                    v.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(JsonValue::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                })
                .unwrap_or_default();
            let scope = normalize_scope(&row.get::<String>("scope").unwrap_or_default());
            let topic = {
                let t = row.get::<String>("topic").unwrap_or_default();
                if t.is_empty() { "fact".to_owned() } else { t }
            };
            let entity = non_empty_opt(row.get::<String>("entity").unwrap_or_default());
            let attribute = non_empty_opt(row.get::<String>("attribute").unwrap_or_default());
            let revision = (row.get::<i64>("revision").unwrap_or(1).max(1)) as u64;
            let created_at = row.get::<i64>("created_at").unwrap_or(0).max(0) as u64;
            let updated_at = (row.get::<i64>("updated_at").unwrap_or(0).max(0) as u64).max(created_at);
            let active = row.get::<i64>("active").unwrap_or(1) != 0;
            let sup_raw = row.get::<i64>("superseded_by").unwrap_or(0).max(0) as u64;
            let superseded_by = if sup_raw > 0 { Some(sup_raw) } else { None };
            let previous_content =
                non_empty_opt(row.get::<String>("previous_content").unwrap_or_default());

            out.push(StudioMemoryItem {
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
            });
        }
        Ok(out)
    }
}

impl StudioMemoryBackend for TapirusStudioMemory {
    fn backend_name(&self) -> &str {
        &self.backend_label
    }

    fn storage_path(&self) -> &str {
        &self.storage_path
    }

    fn list(&self) -> Result<Vec<StudioMemoryItem>> {
        self.list_scoped(None, false)
    }

    fn list_scoped(
        &self,
        scope: Option<&str>,
        include_superseded: bool,
    ) -> Result<Vec<StudioMemoryItem>> {
        let target_scope = scope.map(normalize_scope);
        let mut items: Vec<StudioMemoryItem> = self
            .load_all_meta_rows()?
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

    fn remember(&self, content: &str, importance: f32, tags: &[String]) -> Result<u64> {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return Err(RuntimeError::Http("memory content cannot be empty".to_owned()));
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
            return Err(RuntimeError::Http("memory content cannot be empty".to_owned()));
        }
        let scope = normalize_scope(&item.scope);
        let vec = self.embedder.embed_text(trimmed);
        let doc = MemoryDocument {
            content: trimmed.to_owned(),
            embedding: Some(vec),
            importance: item.importance.clamp(0.1, 1.0),
            tags: item.tags.clone(),
            namespace: Some(scope.clone()),
            embedding_model: Some(EMBED_MODEL_ID.to_owned()),
            ..MemoryDocument::default()
        };
        let id = self
            .db
            .store_memory(&doc)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB store_memory failed: {e}")))?;

        let now = unix_timestamp_secs();
        let mut stored = item.clone();
        stored.id = id;
        stored.content = trimmed.to_owned();
        stored.scope = scope;
        if stored.created_at == 0 {
            stored.created_at = now;
        }
        stored.updated_at = now;
        if stored.revision == 0 {
            stored.revision = 1;
        }
        self.insert_meta_row(&stored)?;
        Ok(id)
    }

    fn mark_superseded(&self, old_id: u64, new_id: u64) -> Result<bool> {
        let now = unix_timestamp_secs();
        // Remove superseded vector entry from active TapirusDB search index while keeping full
        // historical audit row inside `memory_bank_meta`!
        let _ = self.db.memory_forget_checked(old_id);
        let updated = self
            .db
            .execute_with_params(
                "UPDATE memory_bank_meta SET active = 0, superseded_by = ?, updated_at = ? WHERE id = ?",
                &[
                    Value::Integer(new_id as i64),
                    Value::Integer(now as i64),
                    Value::Integer(old_id as i64),
                ],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB mark_superseded failed: {e}")))?;
        Ok(updated > 0)
    }

    fn recall(&self, query: &str, limit: usize) -> Result<Vec<StudioMemoryItem>> {
        self.recall_scoped(query, None, true, limit)
    }

    fn recall_scoped(
        &self,
        query: &str,
        scope: Option<&str>,
        include_global: bool,
        limit: usize,
    ) -> Result<Vec<StudioMemoryItem>> {
        let k = limit.clamp(1, 20);
        let norm_scope = scope.map(normalize_scope);
        let meta_by_id: HashMap<u64, StudioMemoryItem> = self
            .load_all_meta_rows()?
            .into_iter()
            .filter(|m| m.active)
            .map(|m| (m.id, m))
            .collect();

        if meta_by_id.is_empty() {
            return Ok(Vec::new());
        }

        // Run TapirusDB v1.3.0 Hybrid BM25 + Vector RRF search across target scope + optional global scope.
        let mut scopes_to_search: Vec<String> = Vec::new();
        match norm_scope.as_deref() {
            None => {
                // Unscoped recall across all active entries via TapirusDB ranker
                let candidates: Vec<StudioMemoryItem> = meta_by_id.values().cloned().collect();
                return Ok(rank_memory_candidates(
                    query,
                    &candidates,
                    None,
                    unix_timestamp_secs(),
                    k,
                ));
            }
            Some(s) if s == DEFAULT_MEMORY_SCOPE => {
                scopes_to_search.push(DEFAULT_MEMORY_SCOPE.to_owned());
            }
            Some(s) => {
                scopes_to_search.push(s.to_owned());
                if include_global {
                    scopes_to_search.push(DEFAULT_MEMORY_SCOPE.to_owned());
                }
            }
        }

        let q_vec = self.embedder.embed_text(query);
        let mut merged: HashMap<u64, StudioMemoryItem> = HashMap::new();
        for ns in &scopes_to_search {
            let search = MemorySearch {
                query: Some(query.to_owned()),
                embedding: Some(q_vec.clone()),
                embedding_model: Some(EMBED_MODEL_ID.to_owned()),
                namespace: Some(ns.clone()),
                limit: k * 2,
                fusion: MemoryFusion::Rrf,
                ..MemorySearch::default()
            };
            if let Ok(results) = self.db.search_memories(&search) {
                for r in results {
                    if let Some(meta) = meta_by_id.get(&r.entry.id) {
                        let mut item = meta.clone();
                        let boost = if norm_scope.as_deref() == Some(ns.as_str())
                            && ns != DEFAULT_MEMORY_SCOPE
                        {
                            1.10
                        } else {
                            1.0
                        };
                        item.score = Some((r.combined_score * boost).min(1.0));
                        merged.insert(item.id, item);
                    }
                }
            }
        }

        if merged.is_empty() {
            let candidates: Vec<StudioMemoryItem> = meta_by_id
                .values()
                .filter(|m| scopes_to_search.iter().any(|s| m.scope.eq_ignore_ascii_case(s)))
                .cloned()
                .collect();
            return Ok(rank_memory_candidates(
                query,
                &candidates,
                norm_scope.as_deref(),
                unix_timestamp_secs(),
                k,
            ));
        }

        let mut results: Vec<StudioMemoryItem> = merged.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .unwrap_or(0.0)
                .total_cmp(&a.score.unwrap_or(0.0))
                .then_with(|| b.importance.total_cmp(&a.importance))
        });
        results.truncate(k);
        Ok(results)
    }

    fn forget(&self, id: u64) -> Result<bool> {
        let removed_idx = self
            .db
            .memory_forget_checked(id)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB forget failed: {e}")))?;
        let removed_sql = self
            .db
            .execute_with_params(
                "DELETE FROM memory_bank_meta WHERE id = ?",
                &[Value::Integer(id as i64)],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB delete meta failed: {e}")))?;
        Ok(removed_idx || removed_sql > 0)
    }
}

fn non_empty_opt(s: String) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn studio_data_dir() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    home.join(".cipanion")
}
