//! Embedded **TapirusDB AI Brain** persistent memory backend for Cipanion Studio Desktop.
//!
//! Stores long-term user memories inside a single local `.tapir` database file
//! (`~/.cipanion/studio_memory.tapir`) with Hybrid BM25 + HNSW Vector Reciprocal Rank Fusion
//! recall. Only accessed by Cipanion Studio's UI endpoints (`/api/studio/memory/*`); the core
//! OpenAI `/v1/*` endpoints remain 100% stateless.

use std::env;
use std::fs;
use std::path::PathBuf;

use cipanion_runtime::{Result, RuntimeError, StudioMemoryBackend, StudioMemoryItem};
use tapirus::Connection;

/// Studio-only persistent memory store powered by embedded **TapirusDB** (`edition-ai-brain`).
pub struct TapirusStudioMemory {
    db: Connection,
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

    /// Opens or creates a TapirusDB `.tapir` database at `path`.
    pub fn open(path: PathBuf) -> Result<Self> {
        let db = Connection::open(&path)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB open failed: {e}")))?;
        Ok(Self {
            db,
            backend_label: format!("TapirusDB v{} (AI Brain)", tapirus::VERSION),
            storage_path: path.to_string_lossy().into_owned(),
        })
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
        let mem = self.db.memory_engine().read();
        let mut items: Vec<StudioMemoryItem> = mem
            .all_entries()
            .values()
            .map(|e| StudioMemoryItem {
                id: e.id,
                content: e.content.clone(),
                importance: e.importance,
                score: None,
                tags: e.tags.clone(),
                created_at: e.updated_at,
            })
            .collect();
        // Newest memories first.
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| b.id.cmp(&a.id)));
        Ok(items)
    }

    fn remember(&self, content: &str, importance: f32, tags: &[String]) -> Result<u64> {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return Err(RuntimeError::Http("memory content cannot be empty".to_owned()));
        }
        let imp = importance.clamp(0.1, 1.0);
        let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
        let id = self
            .db
            .memory_remember_text(trimmed, imp, &tag_refs)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB remember failed: {e}")))?;
        Ok(id)
    }

    fn recall(&self, query: &str, limit: usize) -> Result<Vec<StudioMemoryItem>> {
        let k = limit.clamp(1, 20);
        let hits = self.db.recall(query, k);
        Ok(hits
            .into_iter()
            .map(|r| StudioMemoryItem {
                id: r.entry.id,
                content: r.entry.content,
                importance: r.entry.importance,
                score: Some(r.combined_score),
                tags: r.entry.tags,
                created_at: r.entry.updated_at,
            })
            .collect())
    }

    fn forget(&self, id: u64) -> Result<bool> {
        self.db
            .memory_forget_checked(id)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB forget failed: {e}")))
    }
}

fn studio_data_dir() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    home.join(".cipanion")
}
