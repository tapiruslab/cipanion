//! Embedded **TapirusDB** Project Folder Manager & Local RAG Knowledge Base backend for
//! **Cipanion Studio Desktop**.
//!
//! Persists all Studio projects, custom project instructions, grounding file metadata, and
//! chunked RAG passages inside a single local `.tapir` database file
//! (`~/.cipanion/studio_projects.tapir`):
//! - **TapirusDB SQL Engine**: ACID tables `studio_projects` and `studio_project_docs`.
//! - **TapirusDB AI Brain Hybrid Retrieval**: per-project `namespace` isolation combining
//!   BM25 lexical scoring + 256-dim deterministic morphology-aware vector cosine similarity via
//!   Reciprocal Rank Fusion (RRF), plus atomic batch upserts and scoped deletion.
//!
//! Only accessed by Cipanion Studio's UI routes (`/api/studio/projects*`, `/api/studio/rag/*`);
//! the core OpenAI `/v1/*`, Anthropic `/v1/messages`, and Ollama `/api/*` endpoints stay stateless.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use cipanion_runtime::{
    DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS, EMEANS_IVF_THRESHOLD, EMeansConfig,
    EMeansIndex, FolderSyncReport, IngestReport, RagChunkRecord, RagClusterSummary, RagHit,
    RagProgressReporter, RagTopicCluster, Result, RuntimeError, StudioDocument, StudioProject,
    StudioProjectRagBackend, chunk_document, chunked_content_hash, clean_excerpt,
    compute_phrase_proximity_boost, extract_cluster_keywords, extract_pdf_info_metadata,
    extract_pdf_text, extract_pdf_text_with_progress, generate_studio_id,
    is_attribution_metadata_chunk, is_cross_script_hash_mismatch,
    is_global_corpus_overview_query, is_overview_or_author_query, is_readable_grounding_text,
    normalize_unicode_term, rerank_rag_hits_mmr, scan_folder_grounding_files_with_pdf_extractor,
    sha256_hex, tokenize_bm25_terms, unix_timestamp_secs,
};
use tapirus::vector::{DiskBackedIvfEmeansIndex, DistanceMetric, IvfConfig};
use tapirus::{
    Connection, DeterministicHashEmbedder, EmbeddingEngine, MemoryDeleteScope, MemoryDocument,
    MemoryFusion, MemorySearch, Value,
};

const EMBED_DIMS: usize = 256;
const EMBED_MODEL_ID: &str = "tapirus-hash-256";

#[derive(Debug, Clone)]
struct TapirusChunkSnapshot {
    doc_id: String,
    filename: String,
    rel_path: String,
    section_title: String,
    chunk_index: usize,
    content: String,
    vector: Vec<f32>,
}

#[derive(Debug, Clone)]
struct CachedTapirusEMeans {
    chunk_count: usize,
    snapshots: Vec<TapirusChunkSnapshot>,
    index: EMeansIndex,
}

/// Studio-only Project Folder Manager & Local RAG store powered by embedded **TapirusDB v1.3.0**
/// with on-disk **IVF-EMEANS (`TPIVFE01`)** paged vector indexing and **E-Means** topic clustering.
pub struct TapirusProjectRagStore {
    db: Connection,
    embedder: DeterministicHashEmbedder,
    backend_label: String,
    storage_path: String,
    ivf_dir: PathBuf,
    disk_ivf: Mutex<HashMap<String, DiskBackedIvfEmeansIndex>>,
    emeans_cache: Mutex<HashMap<String, CachedTapirusEMeans>>,
}

impl TapirusProjectRagStore {
    /// Opens or creates `~/.cipanion/studio_projects.tapir`.
    pub fn open_default() -> Result<Self> {
        let dir = studio_data_dir();
        let _ = fs::create_dir_all(&dir);
        Self::open(dir.join("studio_projects.tapir"))
    }

    /// Opens or creates a TapirusDB `.tapir` database at `path` and initializes SQL schema.
    pub fn open(path: PathBuf) -> Result<Self> {
        let db = Connection::open(&path)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB projects open failed: {e}")))?;

        db.execute(
            "CREATE TABLE IF NOT EXISTS studio_projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                folder_path TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )",
        )
        .map_err(|e| RuntimeError::Http(format!("TapirusDB init studio_projects failed: {e}")))?;

        db.execute(
            "CREATE TABLE IF NOT EXISTS studio_project_docs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                source_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            )",
        )
        .map_err(|e| {
            RuntimeError::Http(format!("TapirusDB init studio_project_docs failed: {e}"))
        })?;

        let ivf_dir = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("studio_projects_ivf");
        let _ = fs::create_dir_all(&ivf_dir);

        Ok(Self {
            db,
            embedder: DeterministicHashEmbedder::new(EMBED_DIMS),
            backend_label: format!(
                "TapirusDB v{} (SQL + Hybrid RRF + Disk IVF-EMEANS)",
                tapirus::VERSION
            ),
            storage_path: path.to_string_lossy().into_owned(),
            ivf_dir,
            disk_ivf: Mutex::new(HashMap::new()),
            emeans_cache: Mutex::new(HashMap::new()),
        })
    }

    fn project_ivf_path(&self, project_id: &str) -> PathBuf {
        let safe: String = project_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let stem = if safe.is_empty() { "default" } else { &safe };
        self.ivf_dir.join(format!("{stem}.tpivf"))
    }

    fn invalidate_emeans(&self, project_id: &str) {
        if let Ok(mut cache) = self.emeans_cache.lock() {
            cache.remove(project_id);
        }
    }

    /// Rebuilds and flushes the per-project on-disk **TapirusDB v1.3.0 `DiskBackedIvfEmeansIndex`**
    /// (`TPIVFE01` CRC32-verified cluster pages) so full `f32` vectors stay on disk while only
    /// compact E-Means centroids and cluster offsets remain in RAM.
    fn rebuild_and_flush_disk_ivf(&self, project_id: &str) {
        let mut entries: Vec<(u64, Vec<f32>)> = Vec::new();
        {
            let mem = self.db.memory_engine().read();
            for (&entry_id, e) in mem.all_entries() {
                if !e
                    .namespace
                    .as_deref()
                    .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
                {
                    continue;
                }
                if !is_readable_grounding_text(&e.content) {
                    continue;
                }
                let vec = e
                    .vector
                    .clone()
                    .filter(|v| v.len() == EMBED_DIMS)
                    .unwrap_or_else(|| self.embedder.embed_text(&e.content));
                entries.push((entry_id, vec));
            }
        }

        let ivf_path = self.project_ivf_path(project_id);
        if entries.is_empty() {
            if let Ok(mut guard) = self.disk_ivf.lock() {
                guard.remove(project_id);
            }
            let _ = fs::remove_file(&ivf_path);
            return;
        }

        let _ = fs::create_dir_all(&self.ivf_dir);
        let num_clusters = ((entries.len() as f32).sqrt().round() as usize).clamp(1, 64);
        let default_n_probe = (num_clusters / 3).clamp(1, 8);
        let config = IvfConfig {
            dimensions: EMBED_DIMS,
            num_clusters,
            default_n_probe,
            metric: DistanceMetric::Cosine,
        };
        let mut idx = DiskBackedIvfEmeansIndex::new(config, ivf_path, None);
        for (entry_id, vec) in entries {
            idx.insert(entry_id, vec);
        }
        if idx.flush_to_disk().is_ok()
            && let Ok(mut guard) = self.disk_ivf.lock()
        {
            guard.insert(project_id.to_owned(), idx);
        }
    }

    fn remove_disk_ivf(&self, project_id: &str) {
        if let Ok(mut guard) = self.disk_ivf.lock() {
            guard.remove(project_id);
        }
        let _ = fs::remove_file(self.project_ivf_path(project_id));
    }

    fn search_disk_ivf(&self, project_id: &str, q_vec: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        if let Ok(guard) = self.disk_ivf.lock()
            && let Some(idx) = guard.get(project_id)
        {
            let n_probe = idx.config.default_n_probe.max(2);
            return idx.search(q_vec, top_k, n_probe).unwrap_or_default();
        }

        let ivf_path = self.project_ivf_path(project_id);
        if ivf_path.exists()
            && let Ok(loaded) = DiskBackedIvfEmeansIndex::load_from_disk(&ivf_path, 4, None)
        {
            let n_probe = loaded.config.default_n_probe.max(2);
            let res = loaded.search(q_vec, top_k, n_probe).unwrap_or_default();
            if let Ok(mut guard) = self.disk_ivf.lock() {
                guard.insert(project_id.to_owned(), loaded);
            }
            return res;
        }

        self.rebuild_and_flush_disk_ivf(project_id);
        if let Ok(guard) = self.disk_ivf.lock()
            && let Some(idx) = guard.get(project_id)
        {
            let n_probe = idx.config.default_n_probe.max(2);
            return idx.search(q_vec, top_k, n_probe).unwrap_or_default();
        }
        Vec::new()
    }

    fn get_or_build_emeans(
        &self,
        project_id: &str,
        override_k: Option<usize>,
    ) -> CachedTapirusEMeans {
        let mem = self.db.memory_engine().read();
        let all = mem.all_entries();
        let live_count = all
            .values()
            .filter(|e| {
                e.namespace
                    .as_deref()
                    .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
            })
            .count();

        if override_k.is_none()
            && let Ok(cache) = self.emeans_cache.lock()
            && let Some(hit) = cache.get(project_id)
            && hit.chunk_count == live_count
        {
            return hit.clone();
        }

        let mut snapshots: Vec<TapirusChunkSnapshot> = Vec::with_capacity(live_count);
        for e in all.values() {
            if !e
                .namespace
                .as_deref()
                .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
            {
                continue;
            }
            if !is_readable_grounding_text(&e.content) {
                continue;
            }
            let mut doc_id = e.session_id.clone().unwrap_or_default();
            let mut filename = String::new();
            let mut rel_path = String::new();
            let mut section_title = String::new();
            let mut chunk_index = 0usize;
            for tag in &e.tags {
                if let Some(v) = tag.strip_prefix("doc:") {
                    doc_id = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("file:") {
                    filename = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("rel:") {
                    rel_path = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("sec:") {
                    section_title = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("idx:") {
                    chunk_index = v.parse::<usize>().unwrap_or(0);
                }
            }
            if rel_path.is_empty() {
                rel_path = filename.clone();
            }
            let vector = e
                .vector
                .clone()
                .filter(|v| v.len() == EMBED_DIMS)
                .unwrap_or_else(|| self.embedder.embed_text(&e.content));
            snapshots.push(TapirusChunkSnapshot {
                doc_id,
                filename,
                rel_path,
                section_title,
                chunk_index,
                content: e.content.clone(),
                vector,
            });
        }
        drop(mem);

        snapshots.sort_by(|a, b| a.rel_path.cmp(&b.rel_path).then_with(|| a.chunk_index.cmp(&b.chunk_index)));
        let vectors: Vec<Vec<f32>> = snapshots.iter().map(|s| s.vector.clone()).collect();
        let cfg = EMeansConfig {
            k: override_k,
            ..EMeansConfig::default()
        };
        let index = EMeansIndex::fit(&vectors, cfg);
        let built = CachedTapirusEMeans {
            chunk_count: live_count,
            snapshots,
            index,
        };
        if override_k.is_none()
            && let Ok(mut cache) = self.emeans_cache.lock()
        {
            cache.insert(project_id.to_owned(), built.clone());
        }
        built
    }

    fn load_project_row(&self, id: &str) -> Result<Option<StudioProject>> {
        let rows = self
            .db
            .query_with_params(
                "SELECT id, name, description, system_prompt, folder_path, created_at, updated_at FROM studio_projects WHERE id = ?",
                &[Value::Text(id.to_owned())],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB query project failed: {e}")))?;
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        let docs = self.list_documents(id)?;
        let doc_count = docs.len();
        let chunk_count = docs.iter().map(|d| d.chunk_count).sum();
        let total_bytes = docs
            .iter()
            .fold(0u64, |acc, d| acc.saturating_add(d.size_bytes));
        Ok(Some(row_to_project(row, doc_count, chunk_count, total_bytes)))
    }
}

impl StudioProjectRagBackend for TapirusProjectRagStore {
    fn backend_name(&self) -> &str {
        &self.backend_label
    }

    fn storage_path(&self) -> &str {
        &self.storage_path
    }

    fn list_projects(&self) -> Result<Vec<StudioProject>> {
        let proj_rows = self
            .db
            .query(
                "SELECT id, name, description, system_prompt, folder_path, created_at, updated_at FROM studio_projects",
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB list projects failed: {e}")))?;

        let doc_rows = self
            .db
            .query("SELECT project_id, size_bytes, chunk_count FROM studio_project_docs")
            .map_err(|e| RuntimeError::Http(format!("TapirusDB list doc stats failed: {e}")))?;

        let mut stats: HashMap<String, (usize, usize, u64)> = HashMap::new();
        for r in &doc_rows {
            let pid = col_text(r, "project_id");
            let sz = col_u64(r, "size_bytes");
            let cc = col_u64(r, "chunk_count") as usize;
            let entry = stats.entry(pid).or_insert((0, 0, 0));
            entry.0 += 1;
            entry.1 += cc;
            entry.2 = entry.2.saturating_add(sz);
        }

        let mut projects: Vec<StudioProject> = proj_rows
            .iter()
            .map(|r| {
                let id = col_text(r, "id");
                let (dc, cc, tb) = stats.get(&id).copied().unwrap_or((0, 0, 0));
                row_to_project(r, dc, cc, tb)
            })
            .collect();
        projects.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.name.cmp(&b.name)));
        Ok(projects)
    }

    fn create_project(
        &self,
        name: &str,
        description: &str,
        system_prompt: &str,
        folder_path: Option<&str>,
    ) -> Result<StudioProject> {
        let clean_name = name.trim();
        if clean_name.is_empty() {
            return Err(RuntimeError::Http("project name cannot be empty".to_owned()));
        }
        let id = generate_studio_id("proj");
        let now = unix_timestamp_secs();
        let desc = description.trim();
        let sys = system_prompt.trim();
        let fp = folder_path.map(str::trim).unwrap_or("");

        self.db
            .execute_with_params(
                "INSERT INTO studio_projects (id, name, description, system_prompt, folder_path, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                &[
                    Value::Text(id.clone()),
                    Value::Text(clean_name.to_owned()),
                    Value::Text(desc.to_owned()),
                    Value::Text(sys.to_owned()),
                    Value::Text(fp.to_owned()),
                    Value::Integer(now as i64),
                    Value::Integer(now as i64),
                ],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB create project failed: {e}")))?;

        Ok(StudioProject {
            id,
            name: clean_name.to_owned(),
            description: desc.to_owned(),
            system_prompt: sys.to_owned(),
            folder_path: (!fp.is_empty()).then(|| fp.to_owned()),
            doc_count: 0,
            chunk_count: 0,
            total_bytes: 0,
            created_at: now,
            updated_at: now,
        })
    }

    fn update_project(
        &self,
        id: &str,
        name: &str,
        description: &str,
        system_prompt: &str,
        folder_path: Option<&str>,
    ) -> Result<StudioProject> {
        let clean_name = name.trim();
        if clean_name.is_empty() {
            return Err(RuntimeError::Http("project name cannot be empty".to_owned()));
        }
        if self.load_project_row(id)?.is_none() {
            return Err(RuntimeError::Http(format!("project not found: {id}")));
        }
        let now = unix_timestamp_secs();
        let desc = description.trim();
        let sys = system_prompt.trim();
        let fp = folder_path.map(str::trim).unwrap_or("");

        self.db
            .execute_with_params(
                "UPDATE studio_projects SET name = ?, description = ?, system_prompt = ?, folder_path = ?, updated_at = ? WHERE id = ?",
                &[
                    Value::Text(clean_name.to_owned()),
                    Value::Text(desc.to_owned()),
                    Value::Text(sys.to_owned()),
                    Value::Text(fp.to_owned()),
                    Value::Integer(now as i64),
                    Value::Text(id.to_owned()),
                ],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB update project failed: {e}")))?;

        self.load_project_row(id)?
            .ok_or_else(|| RuntimeError::Http(format!("project not found after update: {id}")))
    }

    fn delete_project(&self, id: &str) -> Result<bool> {
        if self.load_project_row(id)?.is_none() {
            return Ok(false);
        }
        let _ = self.db.delete_memories(&MemoryDeleteScope {
            namespace: Some(id.to_owned()),
            ..Default::default()
        });
        let _ = self.db.execute_with_params(
            "DELETE FROM studio_project_docs WHERE project_id = ?",
            &[Value::Text(id.to_owned())],
        );
        self.db
            .execute_with_params(
                "DELETE FROM studio_projects WHERE id = ?",
                &[Value::Text(id.to_owned())],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB delete project failed: {e}")))?;
        self.invalidate_emeans(id);
        self.remove_disk_ivf(id);
        Ok(true)
    }

    fn list_documents(&self, project_id: &str) -> Result<Vec<StudioDocument>> {
        let rows = self
            .db
            .query_with_params(
                "SELECT id, project_id, filename, rel_path, source_path, size_bytes, content_hash, chunk_count, char_count, created_at, updated_at FROM studio_project_docs WHERE project_id = ?",
                &[Value::Text(project_id.to_owned())],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB list docs failed: {e}")))?;
        let mut docs: Vec<StudioDocument> = rows.iter().map(row_to_doc).collect();
        docs.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        Ok(docs)
    }

    fn ingest_document(
        &self,
        project_id: &str,
        filename: &str,
        rel_path: &str,
        source_path: Option<&str>,
        content: &str,
    ) -> Result<IngestReport> {
        self.ingest_document_with_progress(
            project_id,
            filename,
            rel_path,
            source_path,
            content,
            &|_, _, _, _, _| {},
        )
    }

    fn ingest_document_with_progress(
        &self,
        project_id: &str,
        filename: &str,
        rel_path: &str,
        source_path: Option<&str>,
        content: &str,
        on_progress: RagProgressReporter<'_>,
    ) -> Result<IngestReport> {
        if self.load_project_row(project_id)?.is_none() {
            return Err(RuntimeError::Http(format!("project not found: {project_id}")));
        }
        let clean_name = filename.trim();
        if clean_name.is_empty() {
            return Err(RuntimeError::Http("filename cannot be empty".to_owned()));
        }
        let clean_rel = if rel_path.trim().is_empty() {
            clean_name
        } else {
            rel_path.trim()
        };
        let hash = chunked_content_hash(content);
        if !is_readable_grounding_text(content) {
            return Err(RuntimeError::Http(
                "document appears to contain unreadable binary or corrupted text; please check the source file".to_owned(),
            ));
        }
        on_progress(
            "chunking",
            &format!("Semantic chunking {clean_name}..."),
            0,
            1,
            70,
        );
        let chunks = chunk_document(content, DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS);
        if chunks.is_empty() {
            return Err(RuntimeError::Http(
                "document contains no indexable text content".to_owned(),
            ));
        }
        let total_chunks = chunks.len();

        // Exact SHA-256 deduplication for the same relative path inside this project.
        let existing_docs = self.list_documents(project_id)?;
        if let Some(existing) = existing_docs
            .iter()
            .find(|d| d.rel_path == clean_rel && d.content_hash == hash)
            .cloned()
        {
            on_progress(
                "done",
                &format!("Unchanged (already indexed, {} chunks)", existing.chunk_count),
                existing.chunk_count,
                existing.chunk_count.max(1),
                100,
            );
            return Ok(IngestReport {
                document: existing,
                deduplicated: true,
            });
        }

        // Replace any outdated revision of this same relative path cleanly.
        for old in existing_docs.iter().filter(|d| d.rel_path == clean_rel) {
            let _ = self.delete_document(project_id, &old.id);
        }

        let now = unix_timestamp_secs();
        let doc_id = generate_studio_id("doc");
        let sp = source_path.unwrap_or("");

        // Build TapirusDB hybrid MemoryDocuments (BM25 + 256-dim deterministic vector) in batches.
        let mut mem_docs: Vec<MemoryDocument> = Vec::with_capacity(total_chunks);
        for (idx, ch) in chunks.iter().enumerate() {
            if idx % 32 == 0 || idx + 1 == total_chunks {
                let pct = 72 + (((idx + 1) * 12) / total_chunks.max(1)).min(12) as u8;
                on_progress(
                    "embedding",
                    &format!("Embedding chunk {} / {}...", idx + 1, total_chunks),
                    idx + 1,
                    total_chunks,
                    pct,
                );
            }
            let embed_input = if ch.section_title.is_empty() {
                format!("{clean_rel}\n{}", ch.text)
            } else {
                format!("{clean_rel} — {}\n{}", ch.section_title, ch.text)
            };
            let vec = self.embedder.embed_text(&embed_input);
            mem_docs.push(MemoryDocument {
                content: ch.text.clone(),
                embedding: Some(vec),
                importance: 0.8,
                tags: vec![
                    format!("doc:{doc_id}"),
                    format!("file:{clean_name}"),
                    format!("rel:{clean_rel}"),
                    format!("sec:{}", ch.section_title),
                    format!("idx:{}", ch.index),
                ],
                namespace: Some(project_id.to_owned()),
                session_id: Some(doc_id.clone()),
                external_id: Some(format!("{doc_id}:{}", ch.index)),
                source_version: Some(hash.clone()),
                embedding_model: Some(EMBED_MODEL_ID.to_owned()),
                ..Default::default()
            });
        }

        // Respect TapirusDB batch admission limits by writing in safe batches of 64 chunks.
        let mut written = 0usize;
        for batch in mem_docs.chunks(64) {
            self.db
                .upsert_memory_batch(batch)
                .map_err(|e| RuntimeError::Http(format!("TapirusDB index chunks failed: {e}")))?;
            written += batch.len();
            let pct = 85 + ((written * 13) / total_chunks.max(1)).min(13) as u8;
            on_progress(
                "indexing",
                &format!("Writing TapirusDB index ({written} / {total_chunks} chunks)..."),
                written,
                total_chunks,
                pct,
            );
        }

        self.db
            .execute_with_params(
                "INSERT INTO studio_project_docs (id, project_id, filename, rel_path, source_path, size_bytes, content_hash, chunk_count, char_count, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                &[
                    Value::Text(doc_id.clone()),
                    Value::Text(project_id.to_owned()),
                    Value::Text(clean_name.to_owned()),
                    Value::Text(clean_rel.to_owned()),
                    Value::Text(sp.to_owned()),
                    Value::Integer(content.len() as i64),
                    Value::Text(hash.clone()),
                    Value::Integer(chunks.len() as i64),
                    Value::Integer(content.chars().count() as i64),
                    Value::Integer(now as i64),
                    Value::Integer(now as i64),
                ],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB insert doc row failed: {e}")))?;

        let _ = self.db.execute_with_params(
            "UPDATE studio_projects SET updated_at = ? WHERE id = ?",
            &[Value::Integer(now as i64), Value::Text(project_id.to_owned())],
        );

        self.invalidate_emeans(project_id);
        self.rebuild_and_flush_disk_ivf(project_id);
        on_progress(
            "done",
            &format!("Indexed {total_chunks} chunks into TapirusDB Disk IVF-EMEANS"),
            total_chunks,
            total_chunks,
            100,
        );

        Ok(IngestReport {
            document: StudioDocument {
                id: doc_id,
                project_id: project_id.to_owned(),
                filename: clean_name.to_owned(),
                rel_path: clean_rel.to_owned(),
                source_path: (!sp.is_empty()).then(|| sp.to_owned()),
                size_bytes: content.len() as u64,
                content_hash: hash,
                chunk_count: chunks.len(),
                char_count: content.chars().count(),
                created_at: now,
                updated_at: now,
            },
            deduplicated: false,
        })
    }

    fn delete_document(&self, project_id: &str, doc_id: &str) -> Result<bool> {
        let _ = self.db.delete_memories(&MemoryDeleteScope {
            namespace: Some(project_id.to_owned()),
            tags: vec![format!("doc:{doc_id}")],
            ..Default::default()
        });
        let affected = self
            .db
            .execute_with_params(
                "DELETE FROM studio_project_docs WHERE id = ? AND project_id = ?",
                &[Value::Text(doc_id.to_owned()), Value::Text(project_id.to_owned())],
            )
            .map_err(|e| RuntimeError::Http(format!("TapirusDB delete doc failed: {e}")))?;
        if affected > 0 {
            self.invalidate_emeans(project_id);
            self.rebuild_and_flush_disk_ivf(project_id);
        }
        Ok(affected > 0)
    }

    fn sync_project_folder(&self, project_id: &str) -> Result<FolderSyncReport> {
        self.sync_project_folder_with_progress(project_id, &|_, _, _, _, _| {})
    }

    fn sync_project_folder_with_progress(
        &self,
        project_id: &str,
        on_progress: RagProgressReporter<'_>,
    ) -> Result<FolderSyncReport> {
        let project = self
            .load_project_row(project_id)?
            .ok_or_else(|| RuntimeError::Http(format!("project not found: {project_id}")))?;
        let folder_path = project.folder_path.ok_or_else(|| {
            RuntimeError::Http("project has no linked local folder_path".to_owned())
        })?;

        on_progress("scanning", "Scanning linked folder & extracting PDFs...", 0, 1, 10);
        let scan = scan_folder_grounding_files_with_pdf_extractor(
            Path::new(&folder_path),
            extract_pdf_path_lopdf,
        )?;
        let scanned_files = scan.files.len();
        let mut ingested_files = 0usize;
        let mut skipped_unchanged = 0usize;
        let mut errors = scan.errors;
        let mut seen_rel: HashSet<String> = HashSet::new();

        for (idx, file) in scan.files.into_iter().enumerate() {
            let pct = 15 + (((idx + 1) * 80) / scanned_files.max(1)).min(80) as u8;
            on_progress(
                "syncing",
                &format!("Indexing ({}/{}) {}", idx + 1, scanned_files, file.rel_path),
                idx + 1,
                scanned_files,
                pct,
            );
            seen_rel.insert(file.rel_path.clone());
            let abs_str = file.abs_path.to_string_lossy().into_owned();
            match self.ingest_document(
                project_id,
                &file.filename,
                &file.rel_path,
                Some(&abs_str),
                &file.content,
            ) {
                Ok(rep) => {
                    if rep.deduplicated {
                        skipped_unchanged += 1;
                    } else {
                        ingested_files += 1;
                    }
                }
                Err(e) => errors.push(format!("{}: {e}", file.rel_path)),
            }
        }

        // Prune folder-sourced documents whose source file no longer exists on disk (never prune http(s) URLs!).
        let existing_docs = self.list_documents(project_id)?;
        let mut removed_missing = 0usize;
        for doc in existing_docs {
            let is_local_folder_doc = doc.source_path.as_deref().is_some_and(|sp| {
                let low = sp.trim().to_ascii_lowercase();
                !low.starts_with("http://") && !low.starts_with("https://")
            });
            if is_local_folder_doc
                && !seen_rel.contains(&doc.rel_path)
                && self.delete_document(project_id, &doc.id)?
            {
                removed_missing += 1;
            }
        }

        on_progress(
            "done",
            &format!("Synced {scanned_files} files ({ingested_files} indexed)"),
            scanned_files,
            scanned_files.max(1),
            100,
        );

        Ok(FolderSyncReport {
            project_id: project_id.to_owned(),
            folder_path,
            scanned_files,
            ingested_files,
            skipped_unchanged,
            removed_missing,
            skipped_unsupported: scan.skipped_unsupported,
            errors,
        })
    }

    fn query_project(
        &self,
        project_id: &str,
        query: &str,
        limit: usize,
        doc_ids: Option<&[String]>,
    ) -> Result<Vec<RagHit>> {
        let q = query.trim();
        if q.is_empty() {
            return Ok(Vec::new());
        }
        let k = limit.clamp(1, 20);

        // Cross-document research overview synthesis via E-Means topic medoids: when asked for
        // main themes / summary across all files, retrieve one centroid-nearest medoid passage
        // from each distinct E-Means topic cluster for balanced corpus-wide coverage.
        if is_global_corpus_overview_query(q) && doc_ids.is_none() {
            let cached = self.get_or_build_emeans(project_id, None);
            if cached.snapshots.len() >= 4 {
                let medoids = cached.index.medoids_by_cluster_size();
                if medoids.len() >= 2 {
                    let mut overview_hits: Vec<RagHit> = Vec::with_capacity(k);
                    for (cid, size, snap_idx) in medoids.into_iter().take(k) {
                        if let Some(s) = cached.snapshots.get(snap_idx) {
                            let sec_label = if s.section_title.is_empty() {
                                format!("Topic Cluster #{} ({size} chunks)", cid + 1)
                            } else {
                                format!("{} • Cluster #{} ({size} chunks)", s.section_title, cid + 1)
                            };
                            overview_hits.push(RagHit {
                                doc_id: s.doc_id.clone(),
                                project_id: project_id.to_owned(),
                                filename: s.filename.clone(),
                                rel_path: s.rel_path.clone(),
                                section_title: sec_label,
                                chunk_index: s.chunk_index,
                                content: s.content.clone(),
                                score: 0.96,
                                lexical_score: 0.0,
                                semantic_score: 0.96,
                            });
                        }
                    }
                    if !overview_hits.is_empty() {
                        return Ok(overview_hits);
                    }
                }
            }
        }

        let q_vec = self.embedder.embed_text(q);
        let ivf_candidates = self.search_disk_ivf(project_id, &q_vec, (k * 4).clamp(12, 64));
        let ivf_rank_map: HashMap<u64, (usize, f32)> = ivf_candidates
            .iter()
            .enumerate()
            .map(|(rank, &(entry_id, dist))| {
                let sim = (1.0 - dist).clamp(0.0, 1.0);
                (entry_id, (rank, sim))
            })
            .collect();

        let tags: Vec<String> = doc_ids
            .map(|ids| ids.iter().map(|id| format!("doc:{id}")).collect())
            .unwrap_or_default();

        let search_limit = (k * 3).clamp(10, 36);
        let search = MemorySearch {
            query: Some(q.to_owned()),
            embedding: Some(q_vec),
            limit: search_limit,
            namespace: Some(project_id.to_owned()),
            session_id: None,
            tags,
            embedding_model: Some(EMBED_MODEL_ID.to_owned()),
            candidate_limit: (k * 8).clamp(32, 256),
            fusion: MemoryFusion::Rrf,
            rrf_k: 20.0,
            vector_weight: 0.45,
            lexical_weight: 0.55,
            recency_weight: 0.0,
            importance_weight: 0.0,
            half_life_seconds: 0,
            min_score: 0.0,
            exact: false,
        };

        let results = self
            .db
            .search_memories(&search)
            .map_err(|e| RuntimeError::Http(format!("TapirusDB RAG search failed: {e}")))?;

        let mut seen_entry_ids: HashSet<u64> = HashSet::with_capacity(results.len() + ivf_candidates.len());
        let mut hits = Vec::with_capacity(results.len() + ivf_candidates.len());
        for r in results {
            seen_entry_ids.insert(r.entry.id);
            // Filter out corrupted legacy non-Unicode PDF glyph-soup chunks even if already stored
            // in an older TapirusDB index before re-syncing.
            if !is_readable_grounding_text(&r.entry.content) {
                continue;
            }
            // Reject cross-script false positives (e.g. a pure Latin-script query accidentally
            // matching an Arabic PDF chunk only via a shared digit like "9" or "2", or via
            // 256-dim feature-hash collision).
            if is_cross_script_hash_mismatch(q, &r.entry.content) {
                let q_lower = q.to_ascii_lowercase();
                let c_lower = r.entry.content.to_ascii_lowercase();
                let has_real_latin_word_match = q_lower
                    .split(|c: char| !c.is_alphabetic())
                    .filter(|w| w.chars().count() >= 3)
                    .any(|w| c_lower.contains(w));
                if !has_real_latin_word_match {
                    continue;
                }
            }
            // Boost semantic score with on-disk TapirusDB v1.3.0 DiskBackedIvfEmeansIndex RRF signal.
            let (ivf_rrf_boost, ivf_sim) = ivf_rank_map
                .get(&r.entry.id)
                .map(|&(rank, sim)| (0.20 / (20.0 + rank as f32 + 1.0), sim))
                .unwrap_or((0.0, 0.0));
            let semantic_score = r.semantic_score.max(ivf_sim);
            // Drop pure-noise RRF hits with zero BM25 lexical overlap and weak hash cosine.
            if r.lexical_score <= 0.0 && semantic_score < 0.55 {
                continue;
            }
            let prox = compute_phrase_proximity_boost(q, &r.entry.content);
            let mut doc_id = r.entry.session_id.clone().unwrap_or_default();
            let mut filename = String::new();
            let mut rel_path = String::new();
            let mut section_title = String::new();
            let mut chunk_index = 0usize;

            for tag in &r.entry.tags {
                if let Some(v) = tag.strip_prefix("doc:") {
                    doc_id = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("file:") {
                    filename = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("rel:") {
                    rel_path = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("sec:") {
                    section_title = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("idx:") {
                    chunk_index = v.parse::<usize>().unwrap_or(0);
                }
            }
            if rel_path.is_empty() {
                rel_path = filename.clone();
            }
            hits.push(RagHit {
                doc_id,
                project_id: project_id.to_owned(),
                filename,
                rel_path,
                section_title,
                chunk_index,
                content: r.entry.content,
                score: r.combined_score + ivf_rrf_boost + (prox * 0.04),
                lexical_score: r.lexical_score,
                semantic_score,
            });
        }

        // Fuse high-similarity Disk IVF-EMEANS candidates not already surfaced by top-k BM25/RRF.
        if !ivf_candidates.is_empty() {
            let allowed_docs: Option<HashSet<&str>> = doc_ids
                .map(|ids| ids.iter().map(String::as_str).collect());
            let mem = self.db.memory_engine().read();
            let all = mem.all_entries();
            for (rank, (entry_id, dist)) in ivf_candidates.into_iter().enumerate() {
                if seen_entry_ids.contains(&entry_id) {
                    continue;
                }
                let sim = (1.0 - dist).clamp(0.0, 1.0);
                if sim < 0.58 {
                    continue;
                }
                let Some(entry) = all.get(&entry_id) else {
                    continue;
                };
                if !is_readable_grounding_text(&entry.content)
                    || is_cross_script_hash_mismatch(q, &entry.content)
                {
                    continue;
                }
                let mut doc_id = entry.session_id.clone().unwrap_or_default();
                let mut filename = String::new();
                let mut rel_path = String::new();
                let mut section_title = String::new();
                let mut chunk_index = 0usize;
                for tag in &entry.tags {
                    if let Some(v) = tag.strip_prefix("doc:") {
                        doc_id = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("file:") {
                        filename = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("rel:") {
                        rel_path = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("sec:") {
                        section_title = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("idx:") {
                        chunk_index = v.parse::<usize>().unwrap_or(0);
                    }
                }
                if let Some(ref allow) = allowed_docs
                    && !allow.contains(doc_id.as_str())
                {
                    continue;
                }
                if rel_path.is_empty() {
                    rel_path = filename.clone();
                }
                hits.push(RagHit {
                    doc_id,
                    project_id: project_id.to_owned(),
                    filename,
                    rel_path,
                    section_title,
                    chunk_index,
                    content: entry.content.clone(),
                    score: 0.45 / (20.0 + rank as f32 + 1.0) + sim * 0.25,
                    lexical_score: 0.0,
                    semantic_score: sim,
                });
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate((k * 3).clamp(k, 36));
        let mut hits = rerank_rag_hits_mmr(hits, k, 0.72);

        // Auto-Merge Neighbor Expansion (Small-to-Big): for the top 2 hits, if the immediately
        // following chunk (`chunk_index + 1`) in TapirusDB belongs to the same document and same
        // section (or the hit is short) and the combined passage stays <= 1,550 chars, stitch them
        // cleanly so multi-chunk conclusions are never severed.
        self.expand_top_hits_with_neighbors(project_id, &mut hits);

        // For cover/author/title/summary/license questions, surface attribution metadata and
        // cover chunks alongside hybrid BM25/Vector hits.
        if is_overview_or_author_query(q) {
            let q_terms = tokenize_bm25_terms(q);
            let mut merged = Vec::new();
            for h in self.collect_attribution_chunks(project_id, doc_ids, &q_terms, 2) {
                if !hits
                    .iter()
                    .any(|x| x.doc_id == h.doc_id && x.chunk_index == h.chunk_index)
                {
                    merged.push(h);
                }
            }
            if !hits.iter().any(|h| h.chunk_index == 0) && merged.len() < 2 {
                let need = 2 - merged.len();
                for h in self.collect_cover_chunks(project_id, doc_ids, need) {
                    if !hits
                        .iter()
                        .any(|x| x.doc_id == h.doc_id && x.chunk_index == 0)
                        && !merged
                            .iter()
                            .any(|x| x.doc_id == h.doc_id && x.chunk_index == 0)
                    {
                        merged.push(h);
                    }
                }
            }
            if !merged.is_empty() {
                for h in hits {
                    if !merged
                        .iter()
                        .any(|m| m.doc_id == h.doc_id && m.chunk_index == h.chunk_index)
                    {
                        merged.push(h);
                    }
                }
                merged.truncate(k);
                return Ok(merged);
            }
        }

        Ok(hits)
    }

    fn list_project_chunks(&self, project_id: &str) -> Result<Vec<RagChunkRecord>> {
        let mem = self.db.memory_engine().read();
        let mut out = Vec::new();
        for e in mem.all_entries().values() {
            if !e
                .namespace
                .as_deref()
                .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
            {
                continue;
            }
            let mut doc_id = e.session_id.clone().unwrap_or_default();
            let mut filename = String::new();
            let mut rel_path = String::new();
            let mut section_title = String::new();
            let mut chunk_index = 0usize;
            for tag in &e.tags {
                if let Some(v) = tag.strip_prefix("doc:") {
                    doc_id = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("file:") {
                    filename = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("rel:") {
                    rel_path = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("sec:") {
                    section_title = v.to_owned();
                } else if let Some(v) = tag.strip_prefix("idx:") {
                    chunk_index = v.parse::<usize>().unwrap_or(0);
                }
            }
            if rel_path.is_empty() {
                rel_path = filename.clone();
            }
            out.push(RagChunkRecord {
                doc_id,
                filename,
                rel_path,
                section_title,
                chunk_index,
                content_hash: sha256_hex(e.content.as_bytes()),
                content: e.content.clone(),
            });
        }
        Ok(out)
    }

    fn cluster_project(
        &self,
        project_id: &str,
        max_clusters: Option<usize>,
    ) -> Result<RagClusterSummary> {
        let cached = self.get_or_build_emeans(project_id, max_clusters);
        let total_chunks = cached.snapshots.len();
        let disk_ivf_exists = self.project_ivf_path(project_id).exists();
        if total_chunks == 0 {
            return Ok(RagClusterSummary {
                project_id: project_id.to_owned(),
                algorithm: "TapirusDB v1.3 Disk IVF-EMEANS (TPIVFE01)".to_owned(),
                total_chunks: 0,
                cluster_count: 0,
                epochs: 0.0,
                fit_ms: 0,
                revived_clusters: 0,
                ivf_active: false,
                clusters: Vec::new(),
            });
        }

        let mut clusters = Vec::new();
        for (cid, size, medoid_idx) in cached.index.medoids_by_cluster_size() {
            let member_texts: Vec<&str> = cached.index.inverted_lists[cid]
                .iter()
                .take(48)
                .filter_map(|&si| cached.snapshots.get(si))
                .map(|s| s.content.as_str())
                .collect();
            let keywords = extract_cluster_keywords(&member_texts, 5);
            let (rep_doc, rep_sec, rep_excerpt) = match cached.snapshots.get(medoid_idx) {
                Some(s) => (
                    s.rel_path.clone(),
                    s.section_title.clone(),
                    clean_excerpt(&s.content, 180),
                ),
                None => (String::new(), String::new(), String::new()),
            };
            clusters.push(RagTopicCluster {
                cluster_id: cid,
                size,
                keywords,
                representative_doc: rep_doc,
                representative_section: rep_sec,
                representative_excerpt: rep_excerpt,
            });
        }

        Ok(RagClusterSummary {
            project_id: project_id.to_owned(),
            algorithm: "TapirusDB v1.3 Disk IVF-EMEANS (TPIVFE01)".to_owned(),
            total_chunks,
            cluster_count: clusters.len(),
            epochs: cached.index.epochs_run,
            fit_ms: cached.index.fit_ms,
            revived_clusters: cached.index.revived_clusters,
            ivf_active: disk_ivf_exists || total_chunks >= EMEANS_IVF_THRESHOLD,
            clusters,
        })
    }

    fn extract_pdf_bytes(&self, bytes: &[u8]) -> Result<String> {
        self.extract_pdf_bytes_with_progress(bytes, &|_, _| {})
    }

    fn extract_pdf_bytes_with_progress(
        &self,
        bytes: &[u8],
        on_progress: &dyn Fn(usize, usize),
    ) -> Result<String> {
        if let Some(text) = extract_pdf_bytes_lopdf_with_progress(bytes, on_progress) {
            return Ok(text);
        }
        // Fallback to pure-Rust FlateDecode/ToUnicode extractor (handles broken XRefs & emits
        // clear diagnostics for encrypted vs scanned image PDFs).
        extract_pdf_text_with_progress(bytes, on_progress)
    }
}

impl TapirusProjectRagStore {
    fn expand_top_hits_with_neighbors(&self, project_id: &str, hits: &mut Vec<RagHit>) {
        if hits.is_empty() {
            return;
        }
        let mem = self.db.memory_engine().read();
        let all = mem.all_entries();
        let mut consumed: HashSet<(String, usize)> = HashSet::new();

        for hit in hits.iter_mut().take(2) {
            if hit.content.chars().count() >= 1300 || hit.doc_id.is_empty() {
                continue;
            }
            if let Some(prev_idx) = hit.chunk_index.checked_sub(1) {
                let expected_prev = format!("{}:{prev_idx}", hit.doc_id);
                if let Some(pe) = all.values().find(|e| {
                    e.namespace
                        .as_deref()
                        .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
                        && e.external_id.as_deref() == Some(expected_prev.as_str())
                }) {
                    let prev_sec = pe
                        .tags
                        .iter()
                        .find_map(|t| t.strip_prefix("sec:"))
                        .unwrap_or("");
                    if !hit.section_title.is_empty() && hit.section_title == prev_sec {
                        let merged =
                            cipanion_runtime::rag::merge_adjacent_chunk_text(&pe.content, &hit.content);
                        if merged.chars().count() <= 1650 {
                            hit.content = merged;
                            consumed.insert((hit.doc_id.clone(), prev_idx));
                        }
                    }
                }
            }
            let next_idx = hit.chunk_index + 1;
            let expected_ext = format!("{}:{next_idx}", hit.doc_id);
            let next_entry = all.values().find(|e| {
                e.namespace
                    .as_deref()
                    .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
                    && e.external_id.as_deref() == Some(expected_ext.as_str())
            });
            if let Some(ne) = next_entry {
                let next_sec = ne
                    .tags
                    .iter()
                    .find_map(|t| t.strip_prefix("sec:"))
                    .unwrap_or("");
                let same_sec = !hit.section_title.is_empty() && hit.section_title == next_sec;
                let short_tail = hit.content.chars().count() < 650;
                if same_sec || short_tail {
                    let merged =
                        cipanion_runtime::rag::merge_adjacent_chunk_text(&hit.content, &ne.content);
                    if merged.chars().count() <= 1650 {
                        hit.content = merged;
                        consumed.insert((hit.doc_id.clone(), next_idx));
                    }
                }
            }
        }
        drop(mem);

        if !consumed.is_empty() {
            hits.retain(|h| !consumed.contains(&(h.doc_id.clone(), h.chunk_index)));
        }
    }

    fn collect_cover_chunks(
        &self,
        project_id: &str,
        doc_ids: Option<&[String]>,
        max_covers: usize,
    ) -> Vec<RagHit> {
        let allowed: Option<HashSet<&str>> =
            doc_ids.map(|ids| ids.iter().map(String::as_str).collect());
        let mem = self.db.memory_engine().read();
        let mut covers: Vec<RagHit> = mem
            .all_entries()
            .values()
            .filter(|e| {
                e.namespace
                    .as_deref()
                    .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
                    && e.tags.iter().any(|t| t == "idx:0")
            })
            .filter_map(|e| {
                let mut doc_id = e.session_id.clone().unwrap_or_default();
                let mut filename = String::new();
                let mut rel_path = String::new();
                let mut section_title = String::new();
                for tag in &e.tags {
                    if let Some(v) = tag.strip_prefix("doc:") {
                        doc_id = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("file:") {
                        filename = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("rel:") {
                        rel_path = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("sec:") {
                        section_title = v.to_owned();
                    }
                }
                if allowed
                    .as_ref()
                    .is_some_and(|set| !set.contains(doc_id.as_str()))
                {
                    return None;
                }
                if rel_path.is_empty() {
                    rel_path = filename.clone();
                }
                Some(RagHit {
                    doc_id,
                    project_id: project_id.to_owned(),
                    filename,
                    rel_path,
                    section_title: if section_title.is_empty() {
                        "Page 1 / Cover".to_owned()
                    } else {
                        section_title
                    },
                    chunk_index: 0,
                    content: e.content.clone(),
                    score: 0.95,
                    lexical_score: 0.0,
                    semantic_score: 0.95,
                })
            })
            .collect();
        covers.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        covers.truncate(max_covers);
        covers
    }

    fn collect_attribution_chunks(
        &self,
        project_id: &str,
        doc_ids: Option<&[String]>,
        q_terms: &[String],
        max_items: usize,
    ) -> Vec<RagHit> {
        let allowed: Option<HashSet<&str>> =
            doc_ids.map(|ids| ids.iter().map(String::as_str).collect());
        let mem = self.db.memory_engine().read();
        let mut attrs: Vec<(usize, RagHit)> = mem
            .all_entries()
            .values()
            .filter(|e| {
                e.namespace
                    .as_deref()
                    .is_some_and(|ns| ns.eq_ignore_ascii_case(project_id))
            })
            .filter_map(|e| {
                let mut doc_id = e.session_id.clone().unwrap_or_default();
                let mut filename = String::new();
                let mut rel_path = String::new();
                let mut section_title = String::new();
                let mut chunk_index = 0usize;
                for tag in &e.tags {
                    if let Some(v) = tag.strip_prefix("doc:") {
                        doc_id = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("file:") {
                        filename = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("rel:") {
                        rel_path = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("sec:") {
                        section_title = v.to_owned();
                    } else if let Some(v) = tag.strip_prefix("idx:") {
                        chunk_index = v.parse::<usize>().unwrap_or(0);
                    }
                }
                if allowed
                    .as_ref()
                    .is_some_and(|set| !set.contains(doc_id.as_str()))
                    || !is_attribution_metadata_chunk(&filename, &section_title, &e.content)
                {
                    return None;
                }
                if rel_path.is_empty() {
                    rel_path = filename.clone();
                }
                let hay = normalize_unicode_term(&format!(
                    "{filename} {section_title} {}",
                    e.content
                ));
                let ov = q_terms.iter().filter(|t| hay.contains(t.as_str())).count();
                Some((
                    ov,
                    RagHit {
                        doc_id,
                        project_id: project_id.to_owned(),
                        filename,
                        rel_path,
                        section_title: if section_title.is_empty() {
                            "Metadata & Attribution".to_owned()
                        } else {
                            section_title
                        },
                        chunk_index,
                        content: e.content.clone(),
                        score: 0.98,
                        lexical_score: 0.0,
                        semantic_score: 0.98,
                    },
                ))
            })
            .collect();
        attrs.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.rel_path.cmp(&b.1.rel_path))
                .then_with(|| a.1.chunk_index.cmp(&b.1.chunk_index))
        });
        attrs.into_iter().map(|(_, h)| h).take(max_items).collect()
    }
}

/// Extracts clean page-by-page UTF-8 text from any PDF (`/FlateDecode`, `/ObjStm`, `/ToUnicode`
/// CMap, Word/LibreOffice/Google Docs exports) using `lopdf`, tagging pages as `## Page N` so
/// RAG citations show exact page numbers.
fn extract_pdf_doc_lopdf_with_progress(
    doc: &lopdf::Document,
    on_progress: &dyn Fn(usize, usize),
) -> Option<String> {
    let pages = doc.get_pages();
    if pages.is_empty() {
        return None;
    }
    let total_pages = pages.len();
    let mut out = String::new();
    for (idx, &page_num) in pages.keys().enumerate() {
        on_progress(idx + 1, total_pages);
        let raw = doc.extract_text(&[page_num]).unwrap_or_default();
        let cleaned = normalize_pdf_page_text(&raw);
        if cleaned.is_empty() || !is_readable_grounding_text(&cleaned) {
            continue;
        }
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("## Page {page_num}\n\n"));
        out.push_str(&cleaned);
    }
    if out.trim().is_empty() {
        None
    } else {
        Some(out)
    }
}

fn prepend_pdf_info_meta(bytes: &[u8], txt: String) -> String {
    if txt.starts_with("## Document Metadata") {
        return txt;
    }
    let meta = extract_pdf_info_metadata(bytes);
    if meta.is_empty() {
        txt
    } else {
        format!("{meta}\n\n{txt}")
    }
}

fn extract_pdf_path_lopdf(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok();
    if let Ok(doc) = lopdf::Document::load(path)
        && let Some(txt) = extract_pdf_doc_lopdf_with_progress(&doc, &|_, _| {})
    {
        return Some(match bytes.as_deref() {
            Some(b) => prepend_pdf_info_meta(b, txt),
            None => txt,
        });
    }
    extract_pdf_text(bytes.as_deref()?).ok()
}

fn extract_pdf_bytes_lopdf_with_progress(
    bytes: &[u8],
    on_progress: &dyn Fn(usize, usize),
) -> Option<String> {
    let doc = lopdf::Document::load_mem(bytes).ok()?;
    extract_pdf_doc_lopdf_with_progress(&doc, on_progress)
        .map(|txt| prepend_pdf_info_meta(bytes, txt))
}

fn normalize_pdf_page_text(raw: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let collapsed: String = line
            .chars()
            .map(|c| if c.is_control() && c != '\t' { ' ' } else { c })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
    }
    lines.join("\n")
}

fn col_text(row: &tapirus::Row, name: &str) -> String {
    row.get::<String>(name).unwrap_or_default()
}

fn col_u64(row: &tapirus::Row, name: &str) -> u64 {
    row.get::<i64>(name)
        .ok()
        .and_then(|v| u64::try_from(v).ok())
        .unwrap_or(0)
}

fn row_to_project(
    row: &tapirus::Row,
    doc_count: usize,
    chunk_count: usize,
    total_bytes: u64,
) -> StudioProject {
    let fp = col_text(row, "folder_path");
    StudioProject {
        id: col_text(row, "id"),
        name: col_text(row, "name"),
        description: col_text(row, "description"),
        system_prompt: col_text(row, "system_prompt"),
        folder_path: (!fp.is_empty()).then_some(fp),
        doc_count,
        chunk_count,
        total_bytes,
        created_at: col_u64(row, "created_at"),
        updated_at: col_u64(row, "updated_at"),
    }
}

fn row_to_doc(row: &tapirus::Row) -> StudioDocument {
    let sp = col_text(row, "source_path");
    StudioDocument {
        id: col_text(row, "id"),
        project_id: col_text(row, "project_id"),
        filename: col_text(row, "filename"),
        rel_path: col_text(row, "rel_path"),
        source_path: (!sp.is_empty()).then_some(sp),
        size_bytes: col_u64(row, "size_bytes"),
        content_hash: col_text(row, "content_hash"),
        chunk_count: col_u64(row, "chunk_count") as usize,
        char_count: col_u64(row, "char_count") as usize,
        created_at: col_u64(row, "created_at"),
        updated_at: col_u64(row, "updated_at"),
    }
}

fn studio_data_dir() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir());
    home.join(".cipanion")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    #[test]
    fn tapirus_project_rag_store_persists_syncs_and_queries_hybrid_rrf() {
        let base = env::temp_dir().join(format!(
            "cipanion_tapirus_rag_test_{}_{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let folder = base.join("grounding_folder");
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("negeri_malaysia.md"),
            "# Negeri Kelantan\n\nKelantan terletak di bahagian timur laut Semenanjung Malaysia. Ibu negeri Kelantan ialah Kota Bharu dan bersempadan dengan Thailand di utara.\n\n# Negeri Pahang\n\nPahang ialah negeri terbesar di Semenanjung Malaysia dengan ibu negeri Kuantan.",
        )
        .unwrap();

        let db_path = base.join("studio_projects.tapir");
        let store = TapirusProjectRagStore::open(db_path.clone()).unwrap();
        assert!(
            store.backend_name().contains("Disk IVF-EMEANS"),
            "expected Disk IVF-EMEANS label, got {}",
            store.backend_name()
        );

        let proj = store
            .create_project(
                "Fakta Malaysia",
                "Dokumen rasmi geografi",
                "Jawab tepat berdasarkan sumber projek.",
                Some(&folder.to_string_lossy()),
            )
            .unwrap();
        assert_eq!(proj.name, "Fakta Malaysia");

        // Sync linked folder into TapirusDB SQL + AI Brain hybrid index + Disk IVF-EMEANS.
        let sync1 = store.sync_project_folder(&proj.id).unwrap();
        assert_eq!(sync1.ingested_files, 1);
        assert_eq!(sync1.skipped_unchanged, 0);

        // Verify TapirusDB v1.3.0 TPIVFE01 Disk IVF-EMEANS cluster page file exists on disk.
        let ivf_file = store.project_ivf_path(&proj.id);
        assert!(
            ivf_file.exists(),
            "expected TPIVFE01 Disk IVF-EMEANS index file at {}",
            ivf_file.display()
        );
        let ivf_bytes = fs::read(&ivf_file).unwrap();
        assert!(
            ivf_bytes.starts_with(tapirus::vector::TAPIR_IVF_EMEANS_MAGIC),
            "expected TPIVFE01 magic header in {}",
            ivf_file.display()
        );

        let cluster_summary = store.cluster_project(&proj.id, None).unwrap();
        assert!(cluster_summary.ivf_active);
        assert!(cluster_summary.algorithm.contains("Disk IVF-EMEANS"));

        // Re-syncing unchanged folder skips via SHA-256 deduplication.
        let sync2 = store.sync_project_folder(&proj.id).unwrap();
        assert_eq!(sync2.ingested_files, 0);
        assert_eq!(sync2.skipped_unchanged, 1);

        // Hybrid BM25 + 256-dim Vector RRF + Disk IVF-EMEANS query finds Kelantan / Kota Bharu.
        let hits = store
            .query_project(&proj.id, "Kelantan kat mana dan apa ibu negeri?", 3, None)
            .unwrap();
        assert!(!hits.is_empty(), "expected hybrid RAG hits from TapirusDB");
        assert!(
            hits.iter().any(|h| h.content.contains("Kota Bharu")),
            "expected Kota Bharu in hits: {hits:?}"
        );

        // Reopen database from disk to verify persistence across restarts (reloads .tpivf from disk).
        drop(store);
        let reopened = TapirusProjectRagStore::open(db_path).unwrap();
        let projects = reopened.list_projects().unwrap();
        assert_eq!(projects.len(), 1);
        assert_eq!(projects[0].doc_count, 1);
        assert!(projects[0].chunk_count >= 1);

        let hits_after_reopen = reopened
            .query_project(&proj.id, "ibu negeri Pahang", 3, None)
            .unwrap();
        assert!(
            hits_after_reopen
                .iter()
                .any(|h| h.content.contains("Kuantan")),
            "expected Kuantan after reopen: {hits_after_reopen:?}"
        );

        // Casual greetings with zero BM25 overlap and weak vector similarity must NOT inject noise chunks.
        let greeting_hits = reopened.query_project(&proj.id, "hai", 3, None).unwrap();
        assert!(
            greeting_hits.is_empty(),
            "expected zero noise RAG hits for casual greeting, got: {greeting_hits:?}"
        );

        // Unrelated cross-script Arabic chunk must NEVER be returned for a Latin query with zero lexical overlap.
        reopened
            .ingest_document(
                &proj.id,
                "arabic_doc.md",
                "arabic_doc.md",
                None,
                "## Page 147\n\nالمواريث في الشريعة الإسلامية وأحكام التركات والوصايا والفرائض للورثة.",
            )
            .unwrap();
        let cross_hits = reopened.query_project(&proj.id, "n9 cmne", 3, None).unwrap();
        assert!(
            !cross_hits.iter().any(|h| h.filename == "arabic_doc.md"),
            "expected cross-script Arabic noise chunk to be rejected for Latin query, got: {cross_hits:?}"
        );

        assert!(reopened.delete_project(&proj.id).unwrap());
        assert!(reopened.list_projects().unwrap().is_empty());
        assert!(
            !ivf_file.exists(),
            "expected TPIVFE01 Disk IVF-EMEANS file to be cleaned up on delete_project"
        );
        drop(reopened);
        let _ = fs::remove_dir_all(&base);
    }
}
