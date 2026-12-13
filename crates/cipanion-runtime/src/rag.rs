//! Pure-Rust, zero-dependency **Project Folder Manager & Local RAG Knowledge Base** subsystem.
//!
//! Provides:
//! - Domain types (`StudioProject`, `StudioDocument`, `RagChunkInput`, `RagHit`, `IngestReport`,
//!   `FolderSyncReport`) and the [`StudioProjectRagBackend`] trait.
//! - Standard SHA-256 content hashing (`sha256_hex`) for exact deduplication and incremental
//!   folder sync.
//! - Heading- & paragraph-aware semantic text chunking (`chunk_document`) with UTF-8-safe overlap.
//! - Safe recursive project folder scanner (`scan_folder_grounding_files`) skipping build/VCS
//!   directories (`.git`, `node_modules`, `target`, etc.) and binary files.
//! - [`LocalJsonProjectRagStore`]: pure-Rust BM25 + bigram hybrid fallback store persisted in
//!   `~/.cipanion/studio_projects.json` for zero-dep CLI `cipanion ui` and unit tests (while
//!   `cipanion-desktop` supplies the embedded TapirusDB `.tapir` SQL + Vector RRF backend).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::emeans::{
    DEFAULT_EMEANS_DIMS, EMEANS_IVF_THRESHOLD, EMeansConfig, EMeansIndex,
    extract_cluster_keywords, hash_embed_text,
};
use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};

/// Default chunk size in characters (~220 tokens — crisp RAG precision + fast local prefill).
pub const DEFAULT_CHUNK_MAX_CHARS: usize = 900;
/// Default overlap between adjacent chunks in characters (~40 tokens).
pub const DEFAULT_CHUNK_OVERLAP_CHARS: usize = 150;
/// Schema version for intelligent sentence-clean chunking. Bumping this ensures re-syncing a
/// folder or re-adding a URL automatically upgrades legacy chunks stored under an older chunker.
pub const CHUNKER_SCHEMA_VERSION: &str = "chunker-v3";
/// Maximum file size scanned during folder sync (48 MiB — supports illustrated textbooks & PDFs).
pub const MAX_FOLDER_FILE_BYTES: u64 = 48 * 1024 * 1024;
/// Maximum number of grounding files scanned in a single project folder sync.
pub const MAX_FOLDER_SCAN_FILES: usize = 500;
/// Maximum directory recursion depth when syncing a project folder.
pub const MAX_FOLDER_SCAN_DEPTH: usize = 10;

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// A Studio Project workspace folder grouping custom instructions and grounding files.
#[derive(Debug, Clone)]
pub struct StudioProject {
    pub id: String,
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    pub folder_path: Option<String>,
    pub doc_count: usize,
    pub chunk_count: usize,
    pub total_bytes: u64,
    pub created_at: u64,
    pub updated_at: u64,
}

/// Metadata for a single grounding file or note indexed inside a [`StudioProject`].
#[derive(Debug, Clone)]
pub struct StudioDocument {
    pub id: String,
    pub project_id: String,
    pub filename: String,
    pub rel_path: String,
    pub source_path: Option<String>,
    pub size_bytes: u64,
    pub content_hash: String,
    pub chunk_count: usize,
    pub char_count: usize,
    pub created_at: u64,
    pub updated_at: u64,
}

/// A semantic chunk produced from a grounding document.
#[derive(Debug, Clone)]
pub struct RagChunkInput {
    pub index: usize,
    pub section_title: String,
    pub text: String,
}

/// A retrieved grounding passage with citation metadata and hybrid relevance scores.
#[derive(Debug, Clone)]
pub struct RagHit {
    pub doc_id: String,
    pub project_id: String,
    pub filename: String,
    pub rel_path: String,
    pub section_title: String,
    pub chunk_index: usize,
    pub content: String,
    pub score: f32,
    pub lexical_score: f32,
    pub semantic_score: f32,
}

/// Outcome of ingesting a grounding file or note into a project.
#[derive(Debug, Clone)]
pub struct IngestReport {
    pub document: StudioDocument,
    pub deduplicated: bool,
}

/// Input descriptor for batch document ingestion (crawled sites or synced folders).
#[derive(Debug, Clone)]
pub struct BatchDocumentInput {
    pub filename: String,
    pub rel_path: String,
    pub source_path: Option<String>,
    pub content: String,
}

/// Lightweight snapshot of a stored project chunk for neural vector indexing and reranking.
#[derive(Debug, Clone)]
pub struct RagChunkRecord {
    pub doc_id: String,
    pub filename: String,
    pub rel_path: String,
    pub section_title: String,
    pub chunk_index: usize,
    pub content: String,
    pub content_hash: String,
}

/// Outcome of synchronizing a project's linked local folder on disk.
#[derive(Debug, Clone)]
pub struct FolderSyncReport {
    pub project_id: String,
    pub folder_path: String,
    pub scanned_files: usize,
    pub ingested_files: usize,
    pub skipped_unchanged: usize,
    pub removed_missing: usize,
    pub skipped_unsupported: usize,
    pub errors: Vec<String>,
}

/// A discovered research topic cluster produced by **E-Means** clustering over project chunks.
#[derive(Debug, Clone)]
pub struct RagTopicCluster {
    pub cluster_id: usize,
    pub size: usize,
    pub keywords: Vec<String>,
    pub representative_doc: String,
    pub representative_section: String,
    pub representative_excerpt: String,
}

/// Summary report of **E-Means** clustering & IVF partitioning for a Studio project.
#[derive(Debug, Clone)]
pub struct RagClusterSummary {
    pub project_id: String,
    pub algorithm: String,
    pub total_chunks: usize,
    pub cluster_count: usize,
    pub epochs: f32,
    pub fit_ms: u64,
    pub revived_clusters: usize,
    pub ivf_active: bool,
    pub clusters: Vec<RagTopicCluster>,
}

/// Live progress snapshot reported by `GET /api/studio/rag/progress?job_id=...`.
#[derive(Debug, Clone)]
pub struct RagProgressSnapshot {
    pub job_id: String,
    pub phase: String,
    pub detail: String,
    pub current: usize,
    pub total: usize,
    pub percent: u8,
    pub done: bool,
    pub error: Option<String>,
    pub started_ms: u64,
    pub updated_ms: u64,
}

/// Callback reporting `(phase, detail, current, total, percent_0_to_100)` during indexing/sync.
pub type RagProgressReporter<'a> = &'a dyn Fn(&str, &str, usize, usize, u8);

/// Optional Studio-only Project Folder Manager & Local RAG backend.
///
/// Only accessed by Studio UI routes (`/api/studio/projects*`, `/api/studio/rag/*`);
/// the core OpenAI `/v1/*`, Anthropic `/v1/messages`, and Ollama `/api/*` APIs remain 100% stateless.
pub trait StudioProjectRagBackend: Send + Sync {
    fn backend_name(&self) -> &str;
    fn storage_path(&self) -> &str;
    fn list_projects(&self) -> Result<Vec<StudioProject>>;
    fn create_project(
        &self,
        name: &str,
        description: &str,
        system_prompt: &str,
        folder_path: Option<&str>,
    ) -> Result<StudioProject>;
    fn update_project(
        &self,
        id: &str,
        name: &str,
        description: &str,
        system_prompt: &str,
        folder_path: Option<&str>,
    ) -> Result<StudioProject>;
    fn delete_project(&self, id: &str) -> Result<bool>;
    fn list_documents(&self, project_id: &str) -> Result<Vec<StudioDocument>>;
    fn ingest_document(
        &self,
        project_id: &str,
        filename: &str,
        rel_path: &str,
        source_path: Option<&str>,
        content: &str,
    ) -> Result<IngestReport>;
    fn delete_document(&self, project_id: &str, doc_id: &str) -> Result<bool>;
    fn sync_project_folder(&self, project_id: &str) -> Result<FolderSyncReport>;
    fn query_project(
        &self,
        project_id: &str,
        query: &str,
        limit: usize,
        doc_ids: Option<&[String]>,
    ) -> Result<Vec<RagHit>>;

    /// Clusters project chunks into semantic research topics via **E-Means** (EMA mini-batch
    /// clustering) for topic discovery, cross-document synthesis, and large-scale IVF search.
    fn cluster_project(
        &self,
        project_id: &str,
        _max_clusters: Option<usize>,
    ) -> Result<RagClusterSummary> {
        Ok(RagClusterSummary {
            project_id: project_id.to_owned(),
            algorithm: "e-means (EMA mini-batch)".to_owned(),
            total_chunks: 0,
            cluster_count: 0,
            epochs: 0.0,
            fit_ms: 0,
            revived_clusters: 0,
            ivf_active: false,
            clusters: Vec::new(),
        })
    }

    /// Extracts UTF-8 text from raw PDF bytes using pure-Rust RFC 1950/1951 `/FlateDecode` +
    /// `/ToUnicode` CMap extraction (overridden by Desktop `lopdf` extractor for full `/ObjStm`
    /// support with pure-Rust fallback).
    fn extract_pdf_bytes(&self, bytes: &[u8]) -> Result<String> {
        crate::pdf::extract_pdf_text(bytes)
    }

    /// Extracts UTF-8 text from raw PDF bytes while emitting live `(current, total)` progress.
    fn extract_pdf_bytes_with_progress(
        &self,
        bytes: &[u8],
        on_progress: &dyn Fn(usize, usize),
    ) -> Result<String> {
        crate::pdf::extract_pdf_text_with_progress(bytes, on_progress)
    }

    /// Extracts UTF-8 text from raw Office Open XML bytes (`.docx`, `.pptx`, `.xlsx`).
    fn extract_office_bytes(&self, filename: &str, bytes: &[u8]) -> Result<String> {
        crate::office::extract_office_text(filename, bytes)
    }

    /// Extracts UTF-8 text from raw Office Open XML bytes while emitting `(current, total)` progress.
    fn extract_office_bytes_with_progress(
        &self,
        filename: &str,
        bytes: &[u8],
        on_progress: &dyn Fn(usize, usize),
    ) -> Result<String> {
        crate::office::extract_office_text_with_progress(filename, bytes, on_progress)
    }

    /// Ingests a document while emitting live progress callbacks `(phase, detail, cur, tot, pct)`.
    fn ingest_document_with_progress(
        &self,
        project_id: &str,
        filename: &str,
        rel_path: &str,
        source_path: Option<&str>,
        content: &str,
        on_progress: RagProgressReporter<'_>,
    ) -> Result<IngestReport> {
        on_progress("indexing", &format!("Chunking & indexing {filename}..."), 0, 1, 75);
        let rep = self.ingest_document(project_id, filename, rel_path, source_path, content)?;
        on_progress(
            "done",
            &format!("Indexed {} chunks", rep.document.chunk_count),
            rep.document.chunk_count,
            rep.document.chunk_count.max(1),
            100,
        );
        Ok(rep)
    }

    /// Ingests multiple grounding documents in a batch (avoiding per-document disk rewrites).
    fn ingest_documents_batch(
        &self,
        project_id: &str,
        docs: &[BatchDocumentInput],
        on_progress: RagProgressReporter<'_>,
    ) -> Result<Vec<IngestReport>> {
        let mut reports = Vec::with_capacity(docs.len());
        let total = docs.len().max(1);
        for (idx, doc) in docs.iter().enumerate() {
            let pct = 20 + (((idx + 1) * 75) / total).min(75) as u8;
            on_progress(
                "indexing",
                &format!("Indexing ({}/{total}) {}", idx + 1, doc.filename),
                idx + 1,
                total,
                pct,
            );
            reports.push(self.ingest_document(
                project_id,
                &doc.filename,
                &doc.rel_path,
                doc.source_path.as_deref(),
                &doc.content,
            )?);
        }
        Ok(reports)
    }

    /// Lists all indexed chunks for `project_id` (used by local neural dense vector indexing).
    fn list_project_chunks(&self, _project_id: &str) -> Result<Vec<RagChunkRecord>> {
        Ok(Vec::new())
    }

    /// Syncs a project's linked local folder while emitting live file-by-file progress callbacks.
    fn sync_project_folder_with_progress(
        &self,
        project_id: &str,
        on_progress: RagProgressReporter<'_>,
    ) -> Result<FolderSyncReport> {
        on_progress("syncing", "Scanning & indexing linked folder...", 0, 1, 15);
        let rep = self.sync_project_folder(project_id)?;
        on_progress(
            "done",
            &format!("Synced {} files", rep.scanned_files),
            rep.scanned_files,
            rep.scanned_files.max(1),
            100,
        );
        Ok(rep)
    }
}

/// Returns current Unix timestamp in seconds.
pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Generates a compact, collision-resistant Studio identifier (`<prefix>_<ts>_<seq>`).
pub fn generate_studio_id(prefix: &str) -> String {
    let ts = unix_timestamp_secs();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{ts:x}_{seq:x}")
}

/// Streaming FIPS 180-4 SHA-256 hasher (zero external dependencies).
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// Initializes a fresh SHA-256 state.
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block[..64].chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *state;
        for (&wi, &ki) in w.iter().zip(Self::K.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(hh);
    }

    /// Feeds arbitrary-length bytes into the streaming digest.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            Self::compress_block(&mut self.state, &data[..64]);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Pads, finalizes, and returns the lowercase 64-character SHA-256 hex digest.
    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress_block(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.buf);

        let mut hex = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }
}

/// Returns `true` when `s` is an exact 64-character ASCII hexadecimal SHA-256 string.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Computes lowercase SHA-256 hex digest of a file in constant `1 MiB` RAM chunks.
pub fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Standard FIPS 180-4 SHA-256 hex digest (zero external dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Computes a deterministic SHA-256 fingerprint combining [`CHUNKER_SCHEMA_VERSION`] and raw
/// document text so unchanged documents deduplicate while upgraded chunkers cleanly re-index.
pub fn chunked_content_hash(content: &str) -> String {
    let mut salted = String::with_capacity(CHUNKER_SCHEMA_VERSION.len() + 1 + content.len());
    salted.push_str(CHUNKER_SCHEMA_VERSION);
    salted.push('\n');
    salted.push_str(content);
    sha256_hex(salted.as_bytes())
}

/// Truncates a preview excerpt cleanly at a sentence or word boundary (never mid-word).
pub fn clean_excerpt(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let ci: Vec<(usize, char)> = trimmed.char_indices().collect();
    if ci.len() <= max_chars || max_chars < 16 {
        return trimmed.to_owned();
    }
    let min_sent = (max_chars * 45) / 100;
    let mut best_sent = None;
    let mut best_space = None;
    for i in (min_sent..max_chars).rev() {
        if best_sent.is_none() && is_sentence_terminator(&ci, i) {
            best_sent = Some(advance_closing_punct(&ci, i + 1, max_chars));
            break;
        }
        if best_space.is_none() && ci[i].1.is_whitespace() {
            best_space = Some(i);
        }
    }
    if let Some(end_ci) = best_sent {
        let byte_end = if end_ci < ci.len() { ci[end_ci].0 } else { trimmed.len() };
        return trimmed[..byte_end].trim_end().to_owned();
    }
    let cut_ci = best_space.unwrap_or(max_chars);
    let byte_end = if cut_ci < ci.len() { ci[cut_ci].0 } else { trimmed.len() };
    format!("{}…", trimmed[..byte_end].trim_end())
}

/// Splits a UTF-8 document into intelligent, structure- and semantic-topic-aware chunks.
///
/// Combines three adaptive strategies (zero external dependencies):
/// 1. **Heading & Anti-Orphan Section Splitting**: Recognizes Markdown headings (`#`..`####`)
///    and natural BM/EN section headers (e.g. `Kesimpulannya:`, `Jawapan:`, `Conclusion:`),
///    always starting a fresh chunk on new sections so headings are never stranded from their body.
/// 2. **Semantic Topic-Shift & Elastic Sizing**: Computes lexical + character-trigram cohesion
///    between adjacent paragraphs in the same section — splitting early on sharp topic shifts
///    (>= 45% of `max_chars`) and stretching elastically (up to 145% of `max_chars`) to keep
///    tightly cohesive arguments or short concluding paragraphs intact.
/// 3. **Word-Boundary Overlap**: Carries clean word-boundary overlap only across continuation
///    chunks within the same section (never polluting a brand-new section heading).
pub fn chunk_document(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<RagChunkInput> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let max_c = max_chars.max(200);
    let soft_min = (max_c * 45) / 100;
    let hard_max = (max_c * 145) / 100;
    let overlap_c = overlap_chars.min(max_c / 2);

    // First split into (section_title, paragraph_text, starts_new_section) units.
    let mut blocks: Vec<(String, String, bool)> = Vec::new();
    let mut current_section = String::new();
    let mut para = String::new();
    let mut para_starts_section = false;

    let flush_para = |para: &mut String,
                      section: &str,
                      starts_sec: &mut bool,
                      out: &mut Vec<(String, String, bool)>| {
        let p = para.trim();
        if !p.is_empty() {
            out.push((section.to_owned(), p.to_owned(), *starts_sec));
        }
        para.clear();
        *starts_sec = false;
    };

    for line in trimmed.lines() {
        let ltrim = line.trim();
        if let Some(heading) = parse_section_heading(ltrim) {
            flush_para(&mut para, &current_section, &mut para_starts_section, &mut blocks);
            current_section = heading;
            para_starts_section = true;
            para.push_str(ltrim);
            para.push('\n');
            continue;
        }
        if ltrim.is_empty() {
            flush_para(&mut para, &current_section, &mut para_starts_section, &mut blocks);
        } else {
            if !para.is_empty() {
                para.push('\n');
            }
            para.push_str(line.trim_end());
        }
    }
    flush_para(&mut para, &current_section, &mut para_starts_section, &mut blocks);

    // Split any oversized single paragraph on sentence/word boundaries first.
    // Pass `overlap_chars = 0` here so the semantic merger below applies `tail_overlap` once,
    // preventing duplicated back-to-back overlap text inside adjacent chunks.
    let mut units: Vec<(String, String, bool)> = Vec::new();
    for (sec, blk, starts_sec) in blocks {
        if blk.chars().count() <= max_c {
            units.push((sec, blk, starts_sec));
        } else {
            for (pi, piece) in split_long_block(&blk, max_c, 0).into_iter().enumerate() {
                units.push((sec.clone(), piece, starts_sec && pi == 0));
            }
        }
    }

    // Intelligently merge adjacent units using section boundaries + semantic cohesion.
    let mut chunks: Vec<RagChunkInput> = Vec::new();
    let mut buf = String::new();
    let mut buf_section = String::new();
    let mut last_unit = String::new();

    for (sec, unit, starts_sec) in units {
        let unit_chars = unit.chars().count();
        let buf_chars = buf.chars().count();
        let sep_chars = if buf.is_empty() { 0 } else { 2 };
        let combined_chars = buf_chars + sep_chars + unit_chars;
        let same_section = !starts_sec && (sec == buf_section || sec.is_empty());

        let should_flush = if buf.is_empty() {
            false
        } else if starts_sec && buf_chars >= 120 {
            // Anti-orphan heading rule: start a clean chunk for a new section heading.
            true
        } else if combined_chars > hard_max {
            // Hard elastic ceiling reached.
            true
        } else if combined_chars > max_c {
            // Above target budget: only stretch elastically up to `hard_max` if same section
            // and semantically cohesive (or a short concluding paragraph finishing the thought).
            if same_section {
                let cohesion = paragraph_cohesion(&last_unit, &unit);
                !(cohesion >= 0.24 || unit_chars <= 340)
            } else {
                true
            }
        } else if same_section && buf_chars >= soft_min && !is_heading_only_block(&buf) {
            // Semantic topic-shift boundary: flush early when consecutive paragraphs diverge sharply.
            let cohesion = paragraph_cohesion(&last_unit, &unit);
            cohesion < 0.12 && unit_chars >= 140
        } else {
            false
        };

        if should_flush {
            let emitted = buf.trim().to_owned();
            if !emitted.is_empty() {
                chunks.push(RagChunkInput {
                    index: chunks.len(),
                    section_title: buf_section.clone(),
                    text: emitted.clone(),
                });
            }
            buf.clear();
            // Only carry trailing overlap when continuing within the same section.
            if !starts_sec {
                let tail = tail_overlap(&emitted, overlap_c);
                if !tail.is_empty() && tail.chars().count() + 2 + unit_chars <= hard_max {
                    buf.push_str(&tail);
                }
            }
            buf_section = sec.clone();
        } else if buf.is_empty() || starts_sec || (buf_section.is_empty() && !sec.is_empty()) {
            buf_section = sec.clone();
        }

        if !buf.is_empty() {
            buf.push_str("\n\n");
        }
        buf.push_str(&unit);
        last_unit = unit;
    }

    let final_text = buf.trim().to_owned();
    if !final_text.is_empty() {
        chunks.push(RagChunkInput {
            index: chunks.len(),
            section_title: buf_section,
            text: final_text,
        });
    }

    chunks
}

fn parse_section_heading(line: &str) -> Option<String> {
    if let Some(md) = parse_markdown_heading(line) {
        return Some(md);
    }
    parse_natural_heading(line)
}

fn parse_markdown_heading(line: &str) -> Option<String> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if !(1..=4).contains(&hashes) {
        return None;
    }
    let rest = line.get(hashes..)?.trim();
    if rest.is_empty() || !line.as_bytes().get(hashes).is_some_and(|&b| b == b' ') {
        return None;
    }
    Some(rest.trim_end_matches('#').trim().chars().take(120).collect())
}

/// Detects natural standalone section headings in BM/EN web articles & PDFs that lack Markdown `#`
/// prefixes (e.g. `Kesimpulannya:`, `Jawapan:`, `Soalan:`, `Conclusion:`, or short ALL-CAPS titles).
fn parse_natural_heading(line: &str) -> Option<String> {
    let t = line.trim();
    let char_len = t.chars().count();
    if !(3..=72).contains(&char_len) {
        return None;
    }
    // Reject normal sentences or bullet items.
    if t.ends_with('.') || t.ends_with(',') || t.ends_with(';') || t.starts_with('-') || t.starts_with('*') {
        return None;
    }
    let word_count = t.split_whitespace().count();
    if word_count == 0 || word_count > 9 {
        return None;
    }

    // 1. Standalone heading ending with ':' (e.g. "Kesimpulannya:", "Soalan:", "Jawapan:").
    if let Some(without_colon) = t.strip_suffix(':') {
        let clean = without_colon.trim();
        let lower = clean.to_ascii_lowercase();
        if !clean.is_empty() && !lower.starts_with("http") && !lower.starts_with("source url") {
            return Some(clean.chars().take(120).collect());
        }
    }

    // 2. Known standalone section keywords (BM & EN).
    let lower = t.to_ascii_lowercase();
    const SECTION_KEYWORDS: &[&str] = &[
        "kesimpulan",
        "kesimpulannya",
        "penutup",
        "pendahuluan",
        "pengenalan",
        "soalan",
        "jawapan",
        "rumusan",
        "ringkasan",
        "perbahasan",
        "hukum",
        "dalil",
        "rujukan",
        "conclusion",
        "summary",
        "introduction",
        "abstract",
        "overview",
        "verdict",
        "recommendation",
        "recommendations",
        "references",
    ];
    if SECTION_KEYWORDS.iter().any(|&kw| lower == kw) {
        return Some(t.to_owned());
    }

    // 3. Short ALL-CAPS standalone heading (e.g. "KESIMPULAN", "LATAR BELAKANG").
    let alpha_count = t.chars().filter(|c| c.is_alphabetic()).count();
    if alpha_count >= 4 && t.chars().filter(|c| c.is_alphabetic()).all(char::is_uppercase) {
        return Some(t.to_owned());
    }

    None
}

fn is_heading_only_block(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.contains('\n') && parse_section_heading(trimmed).is_some()
}

/// Computes fast, zero-dependency semantic cohesion (`0.0..=1.0`) between two adjacent paragraphs
/// using content-word overlap + character-trigram cosine similarity (morphology-tolerant for BM/EN).
fn paragraph_cohesion(a: &str, b: &str) -> f32 {
    let terms_a: HashSet<String> = tokenize_terms(a)
        .into_iter()
        .filter(|w| w.chars().count() >= 3)
        .collect();
    let terms_b: HashSet<String> = tokenize_terms(b)
        .into_iter()
        .filter(|w| w.chars().count() >= 3)
        .collect();
    let word_sim = if terms_a.is_empty() || terms_b.is_empty() {
        0.0
    } else {
        let inter = terms_a.intersection(&terms_b).count() as f32;
        inter / ((terms_a.len() as f32).sqrt() * (terms_b.len() as f32).sqrt())
    };

    let tri_a = char_trigrams(a);
    let tri_b = char_trigrams(b);
    let tri_sim = if tri_a.is_empty() || tri_b.is_empty() {
        0.0
    } else {
        let inter = tri_a.intersection(&tri_b).count() as f32;
        inter / ((tri_a.len() as f32).sqrt() * (tri_b.len() as f32).sqrt())
    };

    0.55 * word_sim + 0.45 * tri_sim
}

/// Cleanly merges two adjacent chunks from the same document/section while removing any duplicated
/// overlap prefix at the start of `next`.
pub fn merge_adjacent_chunk_text(primary: &str, next: &str) -> String {
    let p = primary.trim();
    let n = next.trim();
    if p.is_empty() {
        return n.to_owned();
    }
    if n.is_empty() {
        return p.to_owned();
    }
    // Find the longest overlap where the tail of `p` matches the head of `n` (up to 260 chars).
    let p_chars: Vec<(usize, char)> = p.char_indices().collect();
    let n_chars: Vec<(usize, char)> = n.char_indices().collect();
    let max_probe = p_chars.len().min(n_chars.len()).min(260);
    let mut best_overlap_chars = 0usize;
    for k in (24..=max_probe).rev() {
        let p_start_byte = p_chars[p_chars.len() - k].0;
        let n_end_byte = if k < n_chars.len() {
            n_chars[k].0
        } else {
            n.len()
        };
        if p[p_start_byte..] == n[..n_end_byte] {
            best_overlap_chars = k;
            break;
        }
    }
    if best_overlap_chars > 0 {
        let rem_byte = if best_overlap_chars < n_chars.len() {
            n_chars[best_overlap_chars].0
        } else {
            n.len()
        };
        let rest = n[rem_byte..].trim_start();
        if rest.is_empty() {
            return p.to_owned();
        }
        return format!("{p}\n\n{rest}");
    }
    format!("{p}\n\n{n}")
}

fn is_sentence_terminator(ci: &[(usize, char)], idx: usize) -> bool {
    let ch = ci[idx].1;
    if !matches!(ch, '.' | '!' | '?' | '。' | '؟' | '…') {
        return false;
    }
    // Check what follows (allow optional closing quote/bracket before whitespace or end-of-text).
    let mut next_i = idx + 1;
    while next_i < ci.len() && matches!(ci[next_i].1, '"' | '\'' | '”' | '’' | ')' | ']') {
        next_i += 1;
    }
    if next_i < ci.len() && !ci[next_i].1.is_whitespace() {
        // e.g. decimal "3.14", domain "zulkiflialbakri.com", or ellipsis mid-word.
        return false;
    }
    if ch != '.' {
        return true;
    }
    // Extract the token immediately preceding '.' to skip honorifics, initials & numbered lists.
    let mut tok_start = idx;
    while tok_start > 0 && ci[tok_start - 1].1.is_alphanumeric() {
        tok_start -= 1;
    }
    if tok_start == idx {
        return false;
    }
    let word: String = ci[tok_start..idx]
        .iter()
        .map(|&(_, c)| c.to_ascii_lowercase())
        .collect();
    if word.chars().all(|c| c.is_ascii_digit()) && word.len() <= 3 {
        // Numbered list item like "1. " or "2. ".
        return false;
    }
    if word.chars().count() == 1 {
        // Single-letter initial like "A. " or "S.A.W.".
        return false;
    }
    const ABBREVS: &[&str] = &[
        "dr", "prof", "ust", "hj", "hjh", "en", "pn", "tn", "cik", "no", "sdn", "bhd", "mr",
        "mrs", "ms", "st", "vs", "eg", "ie", "etc", "al", "fig", "vol", "pp", "ms", "hlm",
    ];
    !ABBREVS.contains(&word.as_str())
}

fn advance_closing_punct(ci: &[(usize, char)], mut end_ci: usize, limit: usize) -> usize {
    while end_ci < limit && end_ci < ci.len() && matches!(ci[end_ci].1, '"' | '\'' | '”' | '’' | ')' | ']') {
        end_ci += 1;
    }
    end_ci
}

fn split_long_block(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let char_indices: Vec<(usize, char)> = text.char_indices().collect();
    let total = char_indices.len();
    if total <= max_chars {
        return vec![text.to_owned()];
    }

    let mut out = Vec::new();
    let mut start_ci = 0usize;
    let step_floor = (max_chars / 3).max(1);

    while start_ci < total {
        let mut end_ci = (start_ci + max_chars).min(total);
        if end_ci < total {
            // Walk back up to 45% of the window with strict priority:
            // 1. Newline  2. Complete sentence boundary  3. Clause punctuation  4. Word space.
            let min_break = start_ci + (max_chars * 55) / 100;
            let mut best_newline = None;
            let mut best_sentence = None;
            let mut best_clause = None;
            let mut best_space = None;
            for i in (min_break..end_ci).rev() {
                let ch = char_indices[i].1;
                if ch == '\n' {
                    best_newline = Some(i + 1);
                    break;
                }
                if best_sentence.is_none() && is_sentence_terminator(&char_indices, i) {
                    best_sentence = Some(advance_closing_punct(&char_indices, i + 1, end_ci));
                }
                if best_clause.is_none()
                    && matches!(ch, ';' | ':' | ',')
                    && i + 1 < total
                    && char_indices[i + 1].1.is_whitespace()
                {
                    best_clause = Some(i + 1);
                }
                if best_space.is_none() && ch.is_whitespace() {
                    best_space = Some(i + 1);
                }
            }
            if let Some(b) = best_newline
                .or(best_sentence)
                .or(best_clause)
                .or(best_space)
            {
                end_ci = b;
            }
        }
        let byte_start = char_indices[start_ci].0;
        let byte_end = if end_ci < total {
            char_indices[end_ci].0
        } else {
            text.len()
        };
        let piece = text[byte_start..byte_end].trim();
        if !piece.is_empty() {
            out.push(piece.to_owned());
        }
        if end_ci >= total {
            break;
        }
        let mut next_start = end_ci.saturating_sub(overlap_chars).max(start_ci + step_floor);
        // Skip leading whitespace for clean piece starts.
        if overlap_chars == 0 {
            while next_start < total && char_indices[next_start].1.is_whitespace() {
                next_start += 1;
            }
            start_ci = next_start;
            continue;
        }
        // If overlapping back into previous text, advance to the next word boundary so a split
        // piece never starts mid-word (e.g. "annya kerana...").
        if next_start > 0
            && next_start < end_ci
            && !char_indices[next_start - 1].1.is_whitespace()
        {
            while next_start < end_ci && !char_indices[next_start].1.is_whitespace() {
                next_start += 1;
            }
            while next_start < end_ci && char_indices[next_start].1.is_whitespace() {
                next_start += 1;
            }
        }
        start_ci = next_start.min(end_ci);
    }
    out
}

fn tail_overlap(text: &str, overlap_chars: usize) -> String {
    if overlap_chars == 0 {
        return String::new();
    }
    let trimmed = text.trim();
    let indices: Vec<(usize, char)> = trimmed.char_indices().collect();
    let len = indices.len();
    if len <= overlap_chars {
        return trimmed.to_owned();
    }
    // Prefer starting overlap on a complete sentence boundary near `len - overlap_chars`
    // so continuation chunks never begin awkwardly mid-sentence.
    let target = len.saturating_sub(overlap_chars);
    let min_ci = len.saturating_sub((overlap_chars * 2).min(280));
    let max_ci = len.saturating_sub(28);
    let mut best_start: Option<usize> = None;
    let mut best_dist = usize::MAX;

    for i in min_ci..max_ci {
        let is_break = indices[i].1 == '\n' || is_sentence_terminator(&indices, i);
        if !is_break {
            continue;
        }
        let mut s = if indices[i].1 == '\n' {
            i + 1
        } else {
            advance_closing_punct(&indices, i + 1, len)
        };
        while s < len && indices[s].1.is_whitespace() {
            s += 1;
        }
        if s >= max_ci || s >= len {
            continue;
        }
        let dist = s.abs_diff(target);
        if dist < best_dist {
            best_dist = dist;
            best_start = Some(s);
        }
    }

    if let Some(s) = best_start {
        return trimmed[indices[s].0..].trim().to_owned();
    }
    // If no clean sentence boundary exists within the trailing overlap window, omit overlap
    // rather than prepending a broken mid-sentence fragment to the next chunk.
    String::new()
}

/// A grounding file discovered when scanning a linked project folder on disk.
#[derive(Debug, Clone)]
pub struct ScannedGroundingFile {
    pub filename: String,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub content: String,
}

/// Result of recursively scanning a project folder for supported grounding files.
#[derive(Debug, Clone, Default)]
pub struct FolderScanOutcome {
    pub files: Vec<ScannedGroundingFile>,
    pub skipped_unsupported: usize,
    pub errors: Vec<String>,
}

const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".vs",
    ".cipanion",
    ".next",
    ".nuxt",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    "vendor",
    "coverage",
];

const SUPPORTED_TEXT_EXTS: &[&str] = &[
    "md", "markdown", "txt", "rst", "adoc", "org", "csv", "tsv", "json", "jsonl", "yaml", "yml",
    "toml", "xml", "ini", "cfg", "conf", "env", "rs", "py", "js", "mjs", "cjs", "ts", "tsx", "jsx",
    "html", "htm", "css", "scss", "less", "sql", "go", "java", "kt", "kts", "c", "cpp", "cc",
    "cxx", "h", "hpp", "cs", "php", "rb", "swift", "scala", "lua", "r", "sh", "bash", "zsh",
    "ps1", "bat", "cmd", "dockerfile", "makefile", "gradle", "log", "tex",
];

/// Returns `true` if `path` has a supported text/code/markdown/PDF/Office grounding extension.
pub fn is_supported_grounding_path(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if lower == "pdf"
            || crate::office::is_office_extension(&lower)
            || SUPPORTED_TEXT_EXTS.contains(&lower.as_str())
        {
            return true;
        }
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_ascii_lowercase();
        return matches!(
            lower.as_str(),
            "readme"
                | "license"
                | "authors"
                | "notice"
                | "maintainers"
                | "contributors"
                | "copying"
                | "dockerfile"
                | "makefile"
        );
    }
    false
}

/// Recursively scans `root` for supported grounding files (up to [`MAX_FOLDER_SCAN_FILES`] and
/// [`MAX_FOLDER_FILE_BYTES`] per file), skipping hidden VCS/build folders and binary files.
pub fn scan_folder_grounding_files(root: &Path) -> Result<FolderScanOutcome> {
    scan_folder_grounding_files_with_pdf_extractor(root, |path| {
        let bytes = fs::read(path).ok()?;
        crate::pdf::extract_pdf_text(&bytes).ok()
    })
}

/// Recursively scans `root` for supported grounding files using a custom PDF text extractor
/// (e.g., `lopdf` in Cipanion Studio Desktop for `/FlateDecode` + `/ObjStm` + `/ToUnicode` PDFs).
pub fn scan_folder_grounding_files_with_pdf_extractor<F>(
    root: &Path,
    mut pdf_extractor: F,
) -> Result<FolderScanOutcome>
where
    F: FnMut(&Path) -> Option<String>,
{
    if !root.exists() {
        return Err(RuntimeError::Http(format!(
            "project folder does not exist: {}",
            root.display()
        )));
    }
    if !root.is_dir() {
        return Err(RuntimeError::Http(format!(
            "project folder path is not a directory: {}",
            root.display()
        )));
    }
    let canon_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let mut outcome = FolderScanOutcome::default();
    walk_grounding_dir(&canon_root, &canon_root, 0, &mut pdf_extractor, &mut outcome);
    outcome.files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(outcome)
}

fn walk_grounding_dir<F>(
    root: &Path,
    dir: &Path,
    depth: usize,
    pdf_extractor: &mut F,
    out: &mut FolderScanOutcome,
) where
    F: FnMut(&Path) -> Option<String>,
{
    if depth > MAX_FOLDER_SCAN_DEPTH || out.files.len() >= MAX_FOLDER_SCAN_FILES {
        return;
    }
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => {
            out.errors.push(format!("{}: {e}", dir.display()));
            return;
        }
    };
    for entry in entries.flatten() {
        if out.files.len() >= MAX_FOLDER_SCAN_FILES {
            break;
        }
        let path = entry.path();
        let file_name = entry.file_name();
        let name_str = file_name.to_string_lossy();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            let lower = name_str.to_ascii_lowercase();
            if IGNORED_DIRS.contains(&lower.as_str()) {
                continue;
            }
            walk_grounding_dir(root, &path, depth + 1, pdf_extractor, out);
            continue;
        }
        if !ft.is_file() {
            continue;
        }
        if !is_supported_grounding_path(&path) {
            out.skipped_unsupported += 1;
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() == 0 || meta.len() > MAX_FOLDER_FILE_BYTES {
            out.skipped_unsupported += 1;
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");

        let ext_lower = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let is_pdf = ext_lower == "pdf";
        let is_office = crate::office::is_office_extension(&ext_lower);
        let is_html = matches!(ext_lower.as_str(), "html" | "htm");

        let extracted = if is_pdf {
            match pdf_extractor(&path) {
                Some(txt) if is_readable_grounding_text(&txt) => txt,
                _ => {
                    out.skipped_unsupported += 1;
                    continue;
                }
            }
        } else if is_office {
            match fs::read(&path) {
                Ok(bytes) => match crate::office::extract_office_text(&ext_lower, &bytes) {
                    Ok(txt) if is_readable_grounding_text(&txt) => txt,
                    _ => {
                        out.skipped_unsupported += 1;
                        continue;
                    }
                },
                Err(e) => {
                    out.errors.push(format!("{rel}: {e}"));
                    continue;
                }
            }
        } else {
            match fs::read(&path) {
                Ok(bytes) => {
                    // Reject binary files containing NUL bytes.
                    if bytes.iter().take(4096).any(|&b| b == 0) {
                        out.skipped_unsupported += 1;
                        continue;
                    }
                    let raw = String::from_utf8_lossy(&bytes).into_owned();
                    if is_html {
                        let (title, md) = crate::web_crawler::html_to_clean_markdown(&raw);
                        if !title.is_empty() && !md.trim_start().starts_with('#') {
                            format!("# {title}\n\n{md}")
                        } else {
                            md
                        }
                    } else {
                        raw
                    }
                }
                Err(e) => {
                    out.errors.push(format!("{rel}: {e}"));
                    continue;
                }
            }
        };

        if extracted.trim().is_empty() || !is_readable_grounding_text(&extracted) {
            out.skipped_unsupported += 1;
            continue;
        }
        out.files.push(ScannedGroundingFile {
            filename: name_str.into_owned(),
            rel_path: rel,
            abs_path: path,
            content: extracted,
        });
    }
}

/// Guards the RAG index against corrupted binary streams, Latin-1 PDF mojibake (`Ã‚Â—...`),
/// or legacy non-Unicode PDF font-encoding glyph soup (`b3%!&B3V%K4F %%-O/$%%`).
pub fn is_readable_grounding_text(text: &str) -> bool {
    let mut total = 0usize;
    let mut readable = 0usize;
    let mut mojibake = 0usize;
    let mut noise_sym = 0usize;
    let mut lat1_sym_noise = 0usize;
    let mut lat1_ext = 0usize;
    for ch in text.chars().take(8000) {
        if ch.is_whitespace() {
            continue;
        }
        total += 1;
        let code = ch as u32;
        if matches!(
            ch,
            '%' | '$' | '#' | '@' | '\\' | '^' | '|' | '~' | '[' | ']' | '<' | '>' | '&' | '*' | '+' | '='
        ) {
            noise_sym += 1;
        }
        if matches!(
            ch,
            '†' | '‡' | 'ˆ' | '‰' | '‹' | '›' | '™' | '˜' | '‚' | '„' | 'Š' | 'š' | 'Ž' | 'ž'
                | 'Œ' | 'œ' | 'Ÿ' | 'ƒ'
        ) || (0x00A1..=0x00BF).contains(&code)
        {
            lat1_sym_noise += 1;
        }
        if (0x0080..=0x024F).contains(&code)
            || matches!(
                ch,
                '†' | '‡' | 'ˆ' | '‰' | '‹' | '›' | '™' | '˜' | '‚' | '„' | '€'
            )
        {
            lat1_ext += 1;
        }
        if matches!(ch, 'Ã' | 'Â' | 'ƒ' | '\u{FFFD}')
            || (0x80..=0x9f).contains(&code)
        {
            mojibake += 1;
        } else if ch.is_alphanumeric()
            || ch.is_ascii_punctuation()
            || matches!(
                ch,
                '–' | '—' | '‘' | '’' | '“' | '”' | '•' | '·' | '…' | '€' | '£' | '¥' | '°' | '§'
                    | '×' | '÷' | '±' | '≤' | '≥' | '≠' | '→' | '←' | '✓' | '✗'
            )
        {
            readable += 1;
        }
    }
    if total == 0 {
        return false;
    }
    let readable_ratio = readable as f32 / total as f32;
    let mojibake_ratio = mojibake as f32 / total as f32;
    if readable_ratio < 0.72 || mojibake_ratio > 0.08 {
        return false;
    }
    // Reject compressed/binary stream bytes decoded as WinAnsi/Latin-1 (dense Latin-1 symbols
    // such as `¡..¿` or Windows-1252 high punctuation `† ‡ ‰ Š š œ`).
    if total >= 30 && lat1_sym_noise * 100 >= total * 8 {
        return false;
    }

    // Reject legacy non-Unicode PDF font-encoding glyph soup (e.g. `b3%!&B3V%K4F %%-O/$%%`) and
    // binary-as-Latin1 accented gibberish: fail real-language word-structure checks.
    let sym_ratio = noise_sym as f32 / total as f32;
    let high_lat1 = total >= 40 && lat1_ext * 100 >= total * 18;
    if (total >= 40 && sym_ratio > 0.14) || high_lat1 {
        let tokens: Vec<&str> = text.split_whitespace().take(400).collect();
        if tokens.len() >= 10 {
            let real_words = tokens
                .iter()
                .filter(|tok| {
                    let clean = tok.trim_matches(|c: char| !c.is_alphanumeric());
                    clean.chars().count() >= 3
                        && clean.chars().all(|c| {
                            c.is_ascii_alphabetic()
                                || (c.is_alphabetic() && (c as u32) >= 0x00C0 && !matches!(c, 'Ã' | 'Â'))
                        })
                })
                .count();
            let word_ratio = real_words as f32 / tokens.len() as f32;
            if word_ratio < 0.30 {
                return false;
            }
        } else if high_lat1 {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptFamily {
    Latin,
    Arabic,
    Cjk,
    Cyrillic,
    Hangul,
    Devanagari,
    Thai,
    Greek,
}

fn classify_char_script(c: char) -> Option<ScriptFamily> {
    let code = c as u32;
    if c.is_ascii_alphabetic() || (0x00C0..=0x024F).contains(&code) || (0x1E00..=0x1EFF).contains(&code) {
        Some(ScriptFamily::Latin)
    } else if matches!(
        code,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF
    ) {
        Some(ScriptFamily::Arabic)
    } else if matches!(
        code,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x3040..=0x309F | 0x30A0..=0x30FF | 0xF900..=0xFAFF
    ) {
        Some(ScriptFamily::Cjk)
    } else if (0x0400..=0x052F).contains(&code) {
        Some(ScriptFamily::Cyrillic)
    } else if matches!(code, 0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F) {
        Some(ScriptFamily::Hangul)
    } else if (0x0900..=0x097F).contains(&code) {
        Some(ScriptFamily::Devanagari)
    } else if (0x0E00..=0x0E7F).contains(&code) {
        Some(ScriptFamily::Thai)
    } else if (0x0370..=0x03FF).contains(&code) {
        Some(ScriptFamily::Greek)
    } else {
        None
    }
}

fn dominant_script_family(text: &str) -> Option<ScriptFamily> {
    let mut total = 0usize;
    let mut counts = [0usize; 8];
    for c in text.chars().take(4000) {
        if c.is_alphabetic() {
            total += 1;
            if let Some(fam) = classify_char_script(c) {
                counts[fam as usize] += 1;
            }
        }
    }
    if total == 0 {
        return None;
    }
    let families = [
        ScriptFamily::Latin,
        ScriptFamily::Arabic,
        ScriptFamily::Cjk,
        ScriptFamily::Cyrillic,
        ScriptFamily::Hangul,
        ScriptFamily::Devanagari,
        ScriptFamily::Thai,
        ScriptFamily::Greek,
    ];
    let (best_idx, &best_cnt) = counts.iter().enumerate().max_by_key(|&(_, cnt)| cnt)?;
    if best_cnt * 100 >= total * 45 {
        Some(families[best_idx])
    } else {
        None
    }
}

/// Returns `true` when `query` and `chunk` use disjoint writing scripts (e.g. a pure Latin query
/// vs a pure Arabic/Cyrillic/CJK chunk), preventing false feature-hash collisions when BM25 is 0.
pub fn is_cross_script_hash_mismatch(query: &str, chunk: &str) -> bool {
    match (dominant_script_family(query), dominant_script_family(chunk)) {
        (Some(qs), Some(cs)) => qs != cs,
        _ => false,
    }
}

/// Detects document-level cover/author/title/summary/license questions (across global languages)
/// where cover (`chunk_index == 0`) and attribution/metadata chunks should be surfaced alongside
/// hybrid BM25/Vector hits.
pub fn is_overview_or_author_query(query: &str) -> bool {
    let q = query.to_lowercase();
    const PATTERNS: &[&str] = &[
        // English
        "author",
        "who wrote",
        "written by",
        "prepared by",
        "developer",
        "founder",
        "creator",
        "maintainer",
        "owner",
        "who built",
        "who created",
        "who developed",
        "who made",
        "who founded",
        "built by",
        "created by",
        "developed by",
        "founded by",
        "copyright",
        "licensor",
        "license",
        "title",
        "summary",
        "summarize",
        "overview",
        "what is this",
        "what is the document",
        "page 1",
        // Malay / Indonesian
        "siapa tulis",
        "siapa penulis",
        "siapa buat",
        "siapa sedia",
        "siapa bina",
        "siapa cipta",
        "siapa bangun",
        "penulis",
        "pembangun",
        "pengasas",
        "pencipta",
        "pemilik",
        "disediakan oleh",
        "dibangunkan oleh",
        "pengarang",
        "tajuk",
        "ringkasan",
        "rumusan",
        "tentang apa",
        "pasal apa",
        "mengenai apa",
        "kertas kerja",
        "muka surat 1",
        "hak cipta",
        "lesen",
        // European languages
        "autor",
        "auteur",
        "creador",
        "créateur",
        "desarrollador",
        "développeur",
        "entwickler",
        "fundador",
        "fondateur",
        "gründer",
        "resumen",
        "resume",
        "zusammenfassung",
        // CJK / Korean / Arabic
        "作者",
        "开发者",
        "開發者",
        "创始人",
        "創始人",
        "開発者",
        "作成者",
        "개발자",
        "제작자",
        "창립자",
        "مطور",
        "مؤسس",
        "مؤلف",
    ];
    PATTERNS.iter().any(|p| q.contains(p))
}

/// Returns `true` when a chunk holds structured authorship, copyright, license, or document
/// metadata (from HTML pages, GitHub repositories, PDF `/Info` headers, manifests, or LICENSE files).
pub fn is_attribution_metadata_chunk(filename: &str, section_title: &str, content: &str) -> bool {
    let sec_low = section_title.to_ascii_lowercase();
    if sec_low.contains("metadata")
        || sec_low.contains("attribution")
        || sec_low.contains("author")
        || sec_low.contains("copyright")
        || sec_low.contains("licensor")
    {
        return true;
    }

    let file_base = filename
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(filename)
        .to_ascii_lowercase();
    if matches!(
        file_base.as_str(),
        "license"
            | "license.md"
            | "license.txt"
            | "license-apache"
            | "license-mit"
            | "authors"
            | "authors.md"
            | "authors.txt"
            | "notice"
            | "notice.md"
            | "notice.txt"
            | "maintainers"
            | "maintainers.md"
            | "contributors"
            | "contributors.md"
            | "copying"
            | "cargo.toml"
            | "package.json"
            | "pyproject.toml"
            | "composer.json"
    ) {
        return true;
    }

    let body_low = content.to_ascii_lowercase();
    body_low.contains("## page metadata & attribution")
        || body_low.contains("## repository metadata & attribution")
        || body_low.contains("## document metadata")
}

/// Detects cross-document / whole-corpus research synthesis queries where pulling one
/// centroid-nearest medoid passage from each distinct **E-Means** topic cluster gives balanced
/// coverage across all documents in a large research folder.
pub fn is_global_corpus_overview_query(query: &str) -> bool {
    let q = query.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "tema utama",
        "topik utama",
        "ringkaskan semua",
        "rumusan keseluruhan",
        "keseluruhan fail",
        "semua fail",
        "semua dokumen",
        "semua artikel",
        "senarai topik",
        "kluster",
        "main themes",
        "key themes",
        "key topics",
        "summarize all",
        "summarise all",
        "all documents",
        "all files",
        "across all",
        "corpus overview",
        "research themes",
        "overall summary",
        "big picture",
    ];
    PATTERNS.iter().any(|p| q.contains(p))
}

// ---------------------------------------------------------------------------
// Global Multilingual Retrieval Primitives (i18n Normalization, CJK Bigrams,
// BM25F, Phrase Proximity, MMR)
// ---------------------------------------------------------------------------

/// Global function-word / stopword filter covering major worldwide languages (EN, ES, FR, DE, PT,
/// ID/MS); BM25F IDF automatically downweights stopwords in all remaining scripts/languages.
pub fn is_rag_stopword(term: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        // English
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "can", "will", "into", "about", "more", "also", "than", "then",
        "they", "their", "them", "there", "these", "those", "which", "when", "where", "what",
        "who", "whom", "whose", "how", "why", "its", "our", "your", "you", "all", "any", "one",
        "two", "been", "being", "each", "other", "some", "such", "may", "only", "could", "would",
        "should", "shall", "does", "did", "doing", "done", "over", "under", "between", "through",
        // Spanish / Portuguese / French / German high-frequency glue
        "los", "las", "una", "uno", "unos", "unas", "para", "por", "con", "sin", "como", "pero",
        "más", "mas", "qué", "que", "donde", "cuando", "quien", "este", "esta", "estos", "estas",
        "les", "des", "une", "dans", "pour", "avec", "sur", "sous", "par", "pas", "plus", "qui",
        "comment", "pourquoi", "cette", "ces", "sont", "était", "der", "die", "das", "ein", "eine",
        "einen", "einem", "einer", "und", "oder", "aber", "mit", "für", "fur", "von", "zu", "zum",
        "zur", "ist", "sind", "war", "wie", "was", "wer", "wo", "wann", "warum", "com", "dos",
        "das", "pelos", "pelas", "sobre", "isso", "isto",
        // Malay / Indonesian
        "yang", "dan", "untuk", "dengan", "pada", "dalam", "dari", "daripada", "kepada", "oleh",
        "atau", "adalah", "ialah", "juga", "tidak", "akan", "telah", "boleh", "dapat", "bagi",
        "sebagai", "kerana", "bahawa", "ini", "itu", "tersebut", "serta", "jika", "apabila",
        "antara", "seperti", "hingga", "masih", "sudah", "belum", "sahaja", "hanya", "semua",
        "setiap", "ada", "tiada", "merupakan", "terhadap", "melalui", "secara", "iaitu", "namun",
        "tetapi", "manakala", "justeru", "maka", "kami", "kita", "anda", "mereka", "beliau",
        "pula", "lagi", "apa", "apakah", "siapa", "siapakah", "bagaimana", "bagaimanakah",
        "mengapa", "kenapa", "berapa", "bilakah", "dimana", "sila", "tolong", "hendak", "mahu",
        "macam", "tentang", "pasal", "mengenai", "kah", "lah", "pun", "nya",
    ];
    STOPWORDS.contains(&term)
}

/// Normalizes Unicode terms worldwide: lowercases text, folds Latin diacritics (European &
/// Vietnamese accents), strips Arabic diacritics/tatweel, and normalizes Arabic Alef/Ta-Marbuta/Alif-Maqsura.
pub fn normalize_unicode_term(term: &str) -> String {
    let mut out = String::with_capacity(term.len());
    for ch in term.chars().flat_map(|c| c.to_lowercase()) {
        let code = ch as u32;
        // Strip Unicode combining diacritical marks + Arabic Tashkeel/Tatweel.
        if (0x0300..=0x036F).contains(&code)
            || (0x064B..=0x065F).contains(&code)
            || code == 0x0670
            || code == 0x0640
        {
            continue;
        }
        match ch {
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ă' | 'ą' | 'ạ' | 'ả' | 'ấ' | 'ầ' | 'ẩ'
            | 'ẫ' | 'ậ' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' => out.push('a'),
            'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ẹ' | 'ẻ' | 'ẽ' | 'ế' | 'ề' | 'ể'
            | 'ễ' | 'ệ' => out.push('e'),
            'í' | 'ì' | 'î' | 'ï' | 'ī' | 'į' | 'ı' | 'ị' | 'ỉ' | 'ĩ' => out.push('i'),
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ő' | 'ơ' | 'ọ' | 'ỏ' | 'ố' | 'ồ' | 'ổ'
            | 'ỗ' | 'ộ' | 'ớ' | 'ờ' | 'ở' | 'ỡ' | 'ợ' => out.push('o'),
            'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' | 'ư' | 'ụ' | 'ủ' | 'ũ' | 'ứ' | 'ừ'
            | 'ử' | 'ữ' | 'ự' => out.push('u'),
            'ý' | 'ÿ' | 'ỳ' | 'ỵ' | 'ỷ' | 'ỹ' => out.push('y'),
            'ñ' | 'ń' => out.push('n'),
            'ç' | 'ć' | 'č' => out.push('c'),
            'ş' | 'ś' | 'š' => out.push('s'),
            'ğ' => out.push('g'),
            'ž' | 'ź' | 'ż' => out.push('z'),
            'đ' | 'ď' => out.push('d'),
            'ł' => out.push('l'),
            'ř' => out.push('r'),
            'ť' => out.push('t'),
            'ß' => out.push_str("ss"),
            'أ' | 'إ' | 'آ' | 'ٱ' => out.push('ا'),
            'ة' => out.push('ه'),
            'ى' => out.push('ي'),
            'ؤ' => out.push('و'),
            'ئ' => out.push('ي'),
            _ => out.push(ch),
        }
    }
    out
}

/// Fast, zero-dependency global multilingual stemmer.
///
/// Normalizes Unicode first (`normalize_unicode_term`), then applies conservative root-guarded
/// inflectional/morphological stemming for Arabic (`ال-`), English, major European suffixes
/// (`-cion/-ciones`, `-ung/-ungen`, `-mente`), and Austronesian (`ID`/`MS`) affixes.
pub fn stem_term_multilingual(term: &str) -> String {
    let mut s = normalize_unicode_term(term);
    if s.chars().count() < 4 || s.chars().all(|c| c.is_ascii_digit()) {
        return s;
    }

    // Arabic definite prefix `ال` (`al-`).
    if let Some(stem) = s.strip_prefix("ال")
        && stem.chars().count() >= 3
    {
        return stem.to_owned();
    }

    // Only apply Latin-script suffix/prefix rules when predominantly ASCII alphabetic.
    if !s.is_ascii() || !s.chars().all(|c| c.is_ascii_alphanumeric()) {
        return s;
    }

    // Austronesian enclitic particles (`-kannya`, `-inya`, `-nya`, `-lah`, `-kah`, `-tah`).
    for particle in ["kannya", "inya", "lah", "kah", "tah", "nya"] {
        if let Some(stem) = s.strip_suffix(particle)
            && stem.chars().count() >= 4
        {
            s = stem.to_owned();
            break;
        }
    }

    // Common English & European derivational/inflectional suffixes (root-length guarded).
    if let Some(stem) = s.strip_suffix("ations")
        && stem.len() >= 3
    {
        s = format!("{stem}e");
    } else if let Some(stem) = s.strip_suffix("ation")
        && stem.len() >= 3
    {
        s = format!("{stem}e");
    } else if let Some(stem) = s.strip_suffix("ciones")
        && stem.len() >= 4
    {
        s = format!("{stem}c");
    } else if let Some(stem) = s.strip_suffix("ungen")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ments")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ment")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("mente")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ities")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ity")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ness")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ings")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ing")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("ies")
        && stem.len() >= 3
    {
        s = format!("{stem}y");
    } else if let Some(stem) = s.strip_suffix("ed")
        && stem.len() >= 4
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix("es")
        && stem.len() >= 4
        && (stem.ends_with("sh")
            || stem.ends_with("ch")
            || stem.ends_with("ss")
            || stem.ends_with('x')
            || stem.ends_with('z'))
    {
        s = stem.to_owned();
    } else if let Some(stem) = s.strip_suffix('s')
        && stem.len() >= 3
        && !s.ends_with("ss")
        && !s.ends_with("us")
        && !s.ends_with("is")
    {
        s = stem.to_owned();
    }

    // Austronesian (ID/MS) prefixes with strict root guard and nasal-assimilation recovery.
    for pref in [
        "menge", "meng", "meny", "mem", "men", "pem", "pen", "peng", "peny", "ber", "ter", "per",
        "di", "ke", "se", "me",
    ] {
        let min_root = if pref.len() <= 2 { 5 } else { 4 };
        if let Some(stem) = s.strip_prefix(pref)
            && stem.len() >= min_root
        {
            let starts_vowel = stem
                .as_bytes()
                .first()
                .is_some_and(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
            s = if starts_vowel && matches!(pref, "meny" | "peny") {
                format!("s{stem}")
            } else if starts_vowel && matches!(pref, "mem" | "pem") {
                format!("p{stem}")
            } else {
                stem.to_owned()
            };
            break;
        }
    }

    for suf in ["kan", "an"] {
        if let Some(stem) = s.strip_suffix(suf)
            && stem.len() >= 4
        {
            s = stem.to_owned();
            break;
        }
    }

    s
}

#[inline]
fn is_unspaced_script_char(ch: char) -> bool {
    let code = ch as u32;
    matches!(
        code,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0xF900..=0xFAFF
            | 0x0E00..=0x0E7F
    )
}

#[inline]
fn is_combining_mark_char(ch: char) -> bool {
    let code = ch as u32;
    (0x0300..=0x036F).contains(&code)
        || (0x064B..=0x065F).contains(&code)
        || code == 0x0670
        || code == 0x0640
}

fn split_script_aware_tokens(text: &str) -> Vec<String> {
    let mut raw = Vec::new();
    let mut cur = String::new();
    let mut unspaced_run: Vec<char> = Vec::new();

    let flush_word = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                out.push(std::mem::take(cur));
            } else {
                cur.clear();
            }
        }
    };
    let flush_unspaced = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        if run.len() == 1 {
            out.push(run[0].to_string());
        } else {
            for w in run.windows(2) {
                let mut bi = String::with_capacity(8);
                bi.push(w[0]);
                bi.push(w[1]);
                out.push(bi);
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if is_combining_mark_char(ch) {
            continue;
        }
        if is_unspaced_script_char(ch) {
            flush_word(&mut cur, &mut raw);
            for lc in ch.to_lowercase() {
                unspaced_run.push(lc);
            }
        } else if ch.is_alphanumeric() {
            flush_unspaced(&mut unspaced_run, &mut raw);
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else {
            flush_word(&mut cur, &mut raw);
            flush_unspaced(&mut unspaced_run, &mut raw);
        }
    }
    flush_word(&mut cur, &mut raw);
    flush_unspaced(&mut unspaced_run, &mut raw);
    raw
}

/// Script-aware universal tokenizer for BM25F scoring across ALL world languages.
///
/// - Emits overlapping 2-char bigrams for no-space scripts (Chinese, Japanese, Thai).
/// - Emits accent-folded / Arabic-normalized tokens + [`stem_term_multilingual`] roots (`>= 3`
///   chars) for space-delimited scripts (Latin, Cyrillic, Arabic, Hangul, Indic, etc.).
pub fn tokenize_bm25_terms(text: &str) -> Vec<String> {
    let raw = split_script_aware_tokens(text);
    if raw.is_empty() {
        return raw;
    }
    let normalized_raw: Vec<String> = raw.into_iter().map(|t| normalize_unicode_term(&t)).collect();
    let filtered: Vec<String> = normalized_raw
        .iter()
        .filter(|t| !t.is_empty() && !is_rag_stopword(t))
        .cloned()
        .collect();
    let base = if filtered.is_empty() {
        normalized_raw
    } else {
        filtered
    };
    let mut out = Vec::with_capacity(base.len() * 2);
    for tok in base {
        if tok.is_empty() {
            continue;
        }
        let stem = stem_term_multilingual(&tok);
        out.push(tok);
        if stem.chars().count() >= 3 && out.last().is_some_and(|prev| prev != &stem) {
            out.push(stem);
        }
    }
    out
}

/// Computes a bounded exact-phrase and tight-proximity boost (`0.0..=0.57`) across all scripts
/// when query terms appear consecutively or inside a compact window inside `text`.
pub fn compute_phrase_proximity_boost(query: &str, text: &str) -> f32 {
    let q_words: Vec<String> = split_script_aware_tokens(query)
        .into_iter()
        .map(|t| normalize_unicode_term(&t))
        .filter(|t| !t.is_empty() && !is_rag_stopword(t) && t.chars().count() >= 2)
        .collect();
    if q_words.len() < 2 {
        return 0.0;
    }

    let q_stems: Vec<String> = q_words.iter().map(|w| stem_term_multilingual(w)).collect();
    let doc_tokens: Vec<String> = split_script_aware_tokens(text)
        .into_iter()
        .map(|t| normalize_unicode_term(&t))
        .filter(|t| !t.is_empty())
        .collect();
    if doc_tokens.is_empty() {
        return 0.0;
    }

    let q_phrase = q_words.join(" ");
    let hay_norm = normalize_unicode_term(text);
    let exact_bonus = if q_phrase.chars().count() >= 5 && hay_norm.contains(&q_phrase) {
        0.35f32
    } else {
        // Also check tight unspaced CJK/Thai substring when query contains no-space characters.
        let q_compact: String = normalize_unicode_term(query).split_whitespace().collect();
        if q_compact.chars().any(is_unspaced_script_char)
            && q_compact.chars().count() >= 3
            && hay_norm.contains(&q_compact)
        {
            0.35f32
        } else {
            0.0f32
        }
    };

    let doc_stems: Vec<String> = doc_tokens.iter().map(|t| stem_term_multilingual(t)).collect();
    let mut last_pos: Vec<Option<usize>> = vec![None; q_stems.len()];
    let mut best_span = usize::MAX;
    let mut matched_distinct = vec![false; q_stems.len()];

    for (pos, (dt, ds)) in doc_tokens.iter().zip(doc_stems.iter()).enumerate() {
        let mut updated = false;
        for (qi, (qw, qs)) in q_words.iter().zip(q_stems.iter()).enumerate() {
            if dt == qw || ds == qs {
                last_pos[qi] = Some(pos);
                matched_distinct[qi] = true;
                updated = true;
            }
        }
        if updated && last_pos.iter().all(Option::is_some) {
            let min_p = last_pos.iter().flatten().copied().min().unwrap_or(pos);
            let max_p = last_pos.iter().flatten().copied().max().unwrap_or(pos);
            best_span = best_span.min(max_p - min_p + 1);
        }
    }

    let prox_bonus = if best_span <= q_words.len() + 3 {
        0.22
    } else if best_span <= q_words.len() + 8 {
        0.10
    } else {
        let distinct = matched_distinct.iter().filter(|&&b| b).count();
        if distinct * 2 >= q_words.len() && distinct >= 2 {
            0.04
        } else {
            0.0
        }
    };

    (exact_bonus + prox_bonus).min(0.57)
}

/// Maximal Marginal Relevance (MMR) reranker balancing relevance and cross-chunk/cross-doc diversity.
pub fn rerank_rag_hits_mmr(hits: Vec<RagHit>, limit: usize, lambda: f32) -> Vec<RagHit> {
    if hits.len() <= 1 || limit <= 1 {
        return hits.into_iter().take(limit).collect();
    }
    let k = limit.min(hits.len());
    let lam = lambda.clamp(0.25, 0.98);
    let max_score = hits
        .iter()
        .map(|h| h.score)
        .fold(0.0f32, f32::max)
        .max(1e-6);

    let token_sets: Vec<HashSet<String>> = hits
        .iter()
        .map(|h| tokenize_bm25_terms(&h.content).into_iter().collect())
        .collect();
    let multi_doc = hits
        .iter()
        .map(|h| h.doc_id.as_str())
        .collect::<HashSet<_>>()
        .len()
        > 1;

    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    let mut used = vec![false; hits.len()];

    while chosen.len() < k {
        let mut best_idx = None;
        let mut best_mmr = f32::NEG_INFINITY;

        for (i, h) in hits.iter().enumerate() {
            if used[i] {
                continue;
            }
            let rel = (h.score / max_score).clamp(0.0, 1.0);
            let max_sim = if chosen.is_empty() {
                0.0
            } else {
                chosen
                    .iter()
                    .map(|&ci| {
                        let a = &token_sets[i];
                        let b = &token_sets[ci];
                        let jaccard = if a.is_empty() || b.is_empty() {
                            0.0
                        } else {
                            let inter = a.intersection(b).count() as f32;
                            let union = (a.len() + b.len()) as f32 - inter;
                            if union > 0.0 { inter / union } else { 0.0 }
                        };
                        let same_doc_penalty = if multi_doc && hits[ci].doc_id == h.doc_id {
                            0.12
                        } else {
                            0.0
                        };
                        (jaccard + same_doc_penalty).min(1.0)
                    })
                    .fold(0.0f32, f32::max)
            };
            let mmr = lam * rel - (1.0 - lam) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = Some(i);
            }
        }

        match best_idx {
            Some(idx) => {
                used[idx] = true;
                chosen.push(idx);
            }
            None => break,
        }
    }

    let mut indexed_opts: Vec<Option<RagHit>> = hits.into_iter().map(Some).collect();
    chosen
        .into_iter()
        .filter_map(|idx| indexed_opts.get_mut(idx).and_then(Option::take))
        .collect()
}

/// Splits a cross-lingual rewritten query containing optional ` || ` separator into 1–2 unique
/// search queries for multi-query RRF retrieval.
pub fn split_expanded_rag_queries(rewritten: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(2);
    for part in rewritten.split("||") {
        let clean = part
            .trim()
            .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '*'))
            .trim();
        if clean.chars().count() < 2 {
            continue;
        }
        if !out.iter().any(|existing: &String| existing.eq_ignore_ascii_case(clean)) {
            out.push(clean.to_owned());
        }
        if out.len() >= 2 {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Persistent Local Neural Dense Vector Store (`CIPNVEC1`, zero-dep binary)
// ---------------------------------------------------------------------------

const NEURAL_VEC_MAGIC: &[u8; 8] = b"CIPNVEC1";

/// One chunk's dense neural embedding vector for [`NeuralRagVectorStore`].
#[derive(Debug, Clone)]
pub struct NeuralChunkVector {
    pub doc_id: String,
    pub chunk_index: usize,
    pub content_hash: String,
    pub vector: Vec<f32>,
}

/// Readiness summary of local dense neural embeddings for a Studio project.
#[derive(Debug, Clone, Default)]
pub struct NeuralRagStatus {
    pub project_id: String,
    pub model_id: Option<String>,
    pub dims: usize,
    pub embedded_chunks: usize,
    pub total_chunks: usize,
    pub ready: bool,
}

#[derive(Debug, Clone, Default)]
struct NeuralProjectVectors {
    model_id: String,
    dims: usize,
    entries: Vec<NeuralChunkVector>,
}

/// Pure-Rust binary-persisted dense neural vector overlay stored in `~/.cipanion/rag_neural/*.nvec`.
///
/// Augments **all 3 RAG backends** (`LocalJsonProjectRagStore`, embedded `TapirusDB`, and remote
/// `TapisaurusDB`) whenever an embedding GGUF model is loaded without changing their on-disk schemas.
pub struct NeuralRagVectorStore {
    dir: PathBuf,
    cache: Mutex<HashMap<String, NeuralProjectVectors>>,
}

impl NeuralRagVectorStore {
    /// Opens or creates `~/.cipanion/rag_neural`.
    pub fn open_default() -> Self {
        let home = env::var("USERPROFILE")
            .or_else(|_| env::var("HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| env::temp_dir());
        let dir = home.join(".cipanion").join("rag_neural");
        Self::open(dir)
    }

    /// Opens or creates a neural vector directory at `dir`.
    pub fn open(dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&dir);
        Self {
            dir,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn project_file(&self, project_id: &str) -> PathBuf {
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
        self.dir.join(format!("{stem}.nvec"))
    }

    fn load_project_unlocked(
        &self,
        cache: &mut HashMap<String, NeuralProjectVectors>,
        project_id: &str,
    ) -> NeuralProjectVectors {
        if let Some(existing) = cache.get(project_id) {
            return existing.clone();
        }
        let path = self.project_file(project_id);
        let loaded = if path.is_file() {
            fs::read(&path)
                .ok()
                .and_then(|bytes| decode_neural_vec_file(&bytes))
                .unwrap_or_default()
        } else {
            NeuralProjectVectors::default()
        };
        cache.insert(project_id.to_owned(), loaded.clone());
        loaded
    }

    fn flush_project(&self, project_id: &str, state: &NeuralProjectVectors) -> Result<()> {
        let _ = fs::create_dir_all(&self.dir);
        let path = self.project_file(project_id);
        let bytes = encode_neural_vec_file(state);
        let mut f = fs::File::create(&path).map_err(RuntimeError::Io)?;
        f.write_all(&bytes).map_err(RuntimeError::Io)
    }

    /// Returns neural embedding coverage stats for `project_id`.
    pub fn project_status(&self, project_id: &str, total_chunks: usize) -> NeuralRagStatus {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let st = self.load_project_unlocked(&mut cache, project_id);
        let embedded = st.entries.len();
        let model_id = if st.model_id.is_empty() {
            None
        } else {
            Some(st.model_id.clone())
        };
        NeuralRagStatus {
            project_id: project_id.to_owned(),
            model_id,
            dims: st.dims,
            embedded_chunks: embedded,
            total_chunks,
            ready: embedded > 0 && (total_chunks == 0 || embedded >= total_chunks),
        }
    }

    /// Returns a lookup map `(doc_id, chunk_index) -> content_hash` for `model_id` so unchanged
    /// chunks can be skipped during incremental neural embedding.
    pub fn existing_hashes(
        &self,
        project_id: &str,
        model_id: &str,
    ) -> HashMap<(String, usize), String> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let st = self.load_project_unlocked(&mut cache, project_id);
        if st.model_id != model_id {
            return HashMap::new();
        }
        st.entries
            .into_iter()
            .map(|e| ((e.doc_id, e.chunk_index), e.content_hash))
            .collect()
    }

    /// Inserts or replaces dense unit-normalized vectors for `(project_id, model_id)`.
    pub fn upsert_vectors(
        &self,
        project_id: &str,
        model_id: &str,
        dims: usize,
        items: Vec<NeuralChunkVector>,
    ) -> Result<usize> {
        if model_id.trim().is_empty() || dims == 0 {
            return Ok(0);
        }
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = self.load_project_unlocked(&mut cache, project_id);
        if st.model_id != model_id || st.dims != dims {
            st = NeuralProjectVectors {
                model_id: model_id.to_owned(),
                dims,
                entries: Vec::new(),
            };
        }
        let mut by_key: HashMap<(String, usize), usize> = st
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| ((e.doc_id.clone(), e.chunk_index), i))
            .collect();

        let mut added = 0usize;
        for mut item in items {
            if item.vector.len() != dims {
                continue;
            }
            l2_normalize_vec(&mut item.vector);
            let key = (item.doc_id.clone(), item.chunk_index);
            if let Some(&slot) = by_key.get(&key) {
                st.entries[slot] = item;
            } else {
                by_key.insert(key, st.entries.len());
                st.entries.push(item);
            }
            added += 1;
        }

        self.flush_project(project_id, &st)?;
        cache.insert(project_id.to_owned(), st);
        Ok(added)
    }

    /// Removes any stale vector entries not present in `valid_keys`.
    pub fn prune_project_chunks(
        &self,
        project_id: &str,
        valid_keys: &HashSet<(String, usize, String)>,
    ) {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = self.load_project_unlocked(&mut cache, project_id);
        let before = st.entries.len();
        st.entries.retain(|e| {
            valid_keys.contains(&(e.doc_id.clone(), e.chunk_index, e.content_hash.clone()))
        });
        if st.entries.len() != before {
            let _ = self.flush_project(project_id, &st);
            cache.insert(project_id.to_owned(), st);
        }
    }

    /// Removes all vectors associated with `doc_id` from `project_id`.
    pub fn delete_document(&self, project_id: &str, doc_id: &str) {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = self.load_project_unlocked(&mut cache, project_id);
        let before = st.entries.len();
        st.entries.retain(|e| e.doc_id != doc_id);
        if st.entries.len() != before {
            let _ = self.flush_project(project_id, &st);
            cache.insert(project_id.to_owned(), st);
        }
    }

    /// Deletes persisted neural vectors for an entire project.
    pub fn delete_project(&self, project_id: &str) {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.remove(project_id);
        let _ = fs::remove_file(self.project_file(project_id));
    }

    /// Cosine similarity search over dense unit-normalized vectors matching `model_id`.
    pub fn search(
        &self,
        project_id: &str,
        model_id: Option<&str>,
        query_vec: &[f32],
        top_k: usize,
        allowed_docs: Option<&HashSet<&str>>,
    ) -> Vec<(String, usize, f32)> {
        if query_vec.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut q_norm = query_vec.to_vec();
        l2_normalize_vec(&mut q_norm);

        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let st = self.load_project_unlocked(&mut cache, project_id);
        if st.entries.is_empty() || st.dims != q_norm.len() {
            return Vec::new();
        }
        if let Some(expected_model) = model_id
            && !st.model_id.is_empty()
            && st.model_id != expected_model
        {
            return Vec::new();
        }

        let mut scored: Vec<(String, usize, f32)> = Vec::new();
        for e in &st.entries {
            if let Some(allow) = allowed_docs
                && !allow.contains(e.doc_id.as_str())
            {
                continue;
            }
            if e.vector.len() != q_norm.len() {
                continue;
            }
            let sim: f32 = e
                .vector
                .iter()
                .zip(q_norm.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            if sim.is_finite() && sim > 0.15 {
                scored.push((e.doc_id.clone(), e.chunk_index, sim));
            }
        }
        scored.sort_by(|a, b| b.2.total_cmp(&a.2));
        scored.truncate(top_k);
        scored
    }
}

fn l2_normalize_vec(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn encode_neural_vec_file(st: &NeuralProjectVectors) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64 + st.entries.len() * (32 + st.dims * 4));
    buf.extend_from_slice(NEURAL_VEC_MAGIC);
    let mb = st.model_id.as_bytes();
    buf.extend_from_slice(&(mb.len() as u32).to_le_bytes());
    buf.extend_from_slice(mb);
    buf.extend_from_slice(&(st.dims as u32).to_le_bytes());
    buf.extend_from_slice(&(st.entries.len() as u32).to_le_bytes());
    for e in &st.entries {
        let db = e.doc_id.as_bytes();
        buf.extend_from_slice(&(db.len() as u32).to_le_bytes());
        buf.extend_from_slice(db);
        buf.extend_from_slice(&(e.chunk_index as u64).to_le_bytes());
        let hb = e.content_hash.as_bytes();
        buf.extend_from_slice(&(hb.len() as u32).to_le_bytes());
        buf.extend_from_slice(hb);
        for &val in &e.vector {
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }
    buf
}

fn decode_neural_vec_file(bytes: &[u8]) -> Option<NeuralProjectVectors> {
    if bytes.len() < 20 || &bytes[..8] != NEURAL_VEC_MAGIC {
        return None;
    }
    let mut pos = 8usize;
    let read_u32 = |pos: &mut usize| -> Option<u32> {
        let slice = bytes.get(*pos..*pos + 4)?;
        *pos += 4;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let read_u64 = |pos: &mut usize| -> Option<u64> {
        let slice = bytes.get(*pos..*pos + 8)?;
        *pos += 8;
        Some(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    };
    let read_str = |pos: &mut usize| -> Option<String> {
        let len = read_u32(pos)? as usize;
        let slice = bytes.get(*pos..*pos + len)?;
        *pos += len;
        String::from_utf8(slice.to_vec()).ok()
    };

    let model_id = read_str(&mut pos)?;
    let dims = read_u32(&mut pos)? as usize;
    let count = read_u32(&mut pos)? as usize;
    if dims == 0 || dims > 16384 || count > 500_000 {
        return None;
    }
    let mut entries = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let doc_id = read_str(&mut pos)?;
        let chunk_index = read_u64(&mut pos)? as usize;
        let content_hash = read_str(&mut pos)?;
        let vec_bytes = dims.checked_mul(4)?;
        let raw_vec = bytes.get(pos..pos + vec_bytes)?;
        pos += vec_bytes;
        let mut vector = Vec::with_capacity(dims);
        for ch in raw_vec.chunks_exact(4) {
            vector.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        entries.push(NeuralChunkVector {
            doc_id,
            chunk_index,
            content_hash,
            vector,
        });
    }
    Some(NeuralProjectVectors {
        model_id,
        dims,
        entries,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Zero-Dep Fallback Store (`LocalJsonProjectRagStore`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct StoredChunk {
    doc_id: String,
    project_id: String,
    filename: String,
    rel_path: String,
    section_title: String,
    index: usize,
    text: String,
}

#[derive(Debug, Default)]
struct JsonRagState {
    projects: Vec<StudioProject>,
    documents: Vec<StudioDocument>,
    chunks: Vec<StoredChunk>,
}

#[derive(Debug, Clone)]
struct CachedJsonEMeans {
    chunk_count: usize,
    chunk_indices: Vec<usize>,
    vectors: Vec<Vec<f32>>,
    index: EMeansIndex,
}

#[derive(Debug, Clone)]
struct CachedJsonBm25Index {
    chunk_count: usize,
    chunk_indices: Vec<usize>,
    doc_lens: Vec<f32>,
    avg_dl: f32,
    postings: HashMap<String, Vec<(usize, f32)>>,
}

/// Zero-dependency pure-Rust Project Folder & Local RAG store persisted as JSON with cached
/// **BM25F** inverted index, bilingual stemmer, phrase proximity, MMR diversity reranking,
/// bidirectional neighbor expansion, and **E-Means** IVF/topic clustering.
pub struct LocalJsonProjectRagStore {
    path: PathBuf,
    path_str: String,
    state: Mutex<JsonRagState>,
    emeans_cache: Mutex<HashMap<String, CachedJsonEMeans>>,
    bm25_cache: Mutex<HashMap<String, CachedJsonBm25Index>>,
}

impl LocalJsonProjectRagStore {
    /// Opens or creates `~/.cipanion/studio_projects.json`.
    pub fn open_default() -> Result<Self> {
        let home = env::var("USERPROFILE")
            .or_else(|_| env::var("HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| env::temp_dir());
        let dir = home.join(".cipanion");
        let _ = fs::create_dir_all(&dir);
        Self::open(dir.join("studio_projects.json"))
    }

    /// Opens or creates a JSON RAG store at `path`.
    pub fn open(path: PathBuf) -> Result<Self> {
        let state = if path.is_file() {
            match fs::read_to_string(&path) {
                Ok(raw) => deserialize_json_state(&raw).unwrap_or_default(),
                Err(_) => JsonRagState::default(),
            }
        } else {
            JsonRagState::default()
        };
        let path_str = path.to_string_lossy().into_owned();
        Ok(Self {
            path,
            path_str,
            state: Mutex::new(state),
            emeans_cache: Mutex::new(HashMap::new()),
            bm25_cache: Mutex::new(HashMap::new()),
        })
    }

    fn invalidate_emeans(&self, project_id: &str) {
        if let Ok(mut cache) = self.emeans_cache.lock() {
            cache.remove(project_id);
        }
        if let Ok(mut bcache) = self.bm25_cache.lock() {
            bcache.remove(project_id);
        }
    }

    fn get_or_build_bm25(&self, st: &JsonRagState, project_id: &str) -> CachedJsonBm25Index {
        let matching: Vec<usize> = st
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.project_id == project_id)
            .map(|(i, _)| i)
            .collect();
        if let Ok(cache) = self.bm25_cache.lock()
            && let Some(hit) = cache.get(project_id)
            && hit.chunk_count == matching.len()
        {
            return hit.clone();
        }

        let mut postings: HashMap<String, Vec<(usize, f32)>> = HashMap::new();
        let mut doc_lens: Vec<f32> = Vec::with_capacity(matching.len());
        let mut total_len = 0.0f32;

        for (local_idx, &global_idx) in matching.iter().enumerate() {
            let c = &st.chunks[global_idx];
            let mut weighted_tf: HashMap<String, f32> = HashMap::new();
            let mut field_len = 0.0f32;

            // BM25F field weighting: filename (3.0x), section heading (2.2x), body text (1.0x).
            for t in tokenize_bm25_terms(&c.filename) {
                *weighted_tf.entry(t).or_insert(0.0) += 3.0;
                field_len += 1.5;
            }
            if !c.section_title.is_empty() {
                for t in tokenize_bm25_terms(&c.section_title) {
                    *weighted_tf.entry(t).or_insert(0.0) += 2.2;
                    field_len += 1.2;
                }
            }
            for t in tokenize_bm25_terms(&c.text) {
                *weighted_tf.entry(t).or_insert(0.0) += 1.0;
                field_len += 1.0;
            }

            let dl = field_len.max(1.0);
            doc_lens.push(dl);
            total_len += dl;
            for (term, tf) in weighted_tf {
                postings.entry(term).or_default().push((local_idx, tf));
            }
        }

        let avg_dl = (total_len / matching.len().max(1) as f32).max(1.0);
        let built = CachedJsonBm25Index {
            chunk_count: matching.len(),
            chunk_indices: matching,
            doc_lens,
            avg_dl,
            postings,
        };
        if let Ok(mut cache) = self.bm25_cache.lock() {
            cache.insert(project_id.to_owned(), built.clone());
        }
        built
    }

    fn get_or_build_emeans(
        &self,
        st: &JsonRagState,
        project_id: &str,
        override_k: Option<usize>,
    ) -> CachedJsonEMeans {
        let matching: Vec<usize> = st
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.project_id == project_id)
            .map(|(i, _)| i)
            .collect();
        if override_k.is_none()
            && let Ok(cache) = self.emeans_cache.lock()
            && let Some(hit) = cache.get(project_id)
            && hit.chunk_count == matching.len()
        {
            return hit.clone();
        }
        let vectors: Vec<Vec<f32>> = matching
            .iter()
            .map(|&i| {
                let c = &st.chunks[i];
                let input = if c.section_title.is_empty() {
                    format!("{}\n{}", c.rel_path, c.text)
                } else {
                    format!("{} — {}\n{}", c.rel_path, c.section_title, c.text)
                };
                hash_embed_text(&input, DEFAULT_EMEANS_DIMS)
            })
            .collect();
        let cfg = EMeansConfig {
            k: override_k,
            ..EMeansConfig::default()
        };
        let index = EMeansIndex::fit(&vectors, cfg);
        let built = CachedJsonEMeans {
            chunk_count: matching.len(),
            chunk_indices: matching,
            vectors,
            index,
        };
        if override_k.is_none()
            && let Ok(mut cache) = self.emeans_cache.lock()
        {
            cache.insert(project_id.to_owned(), built.clone());
        }
        built
    }

    fn persist_locked(&self, st: &JsonRagState) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let payload = serialize_json_state(st);
        fs::write(&self.path, payload).map_err(RuntimeError::Io)
    }

    fn recompute_project_stats(st: &mut JsonRagState, project_id: &str) {
        let mut doc_count = 0usize;
        let mut chunk_count = 0usize;
        let mut total_bytes = 0u64;
        for d in &st.documents {
            if d.project_id == project_id {
                doc_count += 1;
                chunk_count += d.chunk_count;
                total_bytes = total_bytes.saturating_add(d.size_bytes);
            }
        }
        if let Some(p) = st.projects.iter_mut().find(|p| p.id == project_id) {
            p.doc_count = doc_count;
            p.chunk_count = chunk_count;
            p.total_bytes = total_bytes;
        }
    }
}

impl StudioProjectRagBackend for LocalJsonProjectRagStore {
    fn backend_name(&self) -> &str {
        "Cipanion Local BM25 + E-Means IVF RAG (Zero-Dep)"
    }

    fn storage_path(&self) -> &str {
        &self.path_str
    }

    fn list_projects(&self) -> Result<Vec<StudioProject>> {
        let st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let mut out = st.projects.clone();
        out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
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
        let now = unix_timestamp_secs();
        let proj = StudioProject {
            id: generate_studio_id("proj"),
            name: clean_name.to_owned(),
            description: description.trim().to_owned(),
            system_prompt: system_prompt.trim().to_owned(),
            folder_path: folder_path
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            doc_count: 0,
            chunk_count: 0,
            total_bytes: 0,
            created_at: now,
            updated_at: now,
        };
        let mut st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        st.projects.push(proj.clone());
        self.persist_locked(&st)?;
        Ok(proj)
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
        let mut st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let Some(p) = st.projects.iter_mut().find(|p| p.id == id) else {
            return Err(RuntimeError::Http(format!("project not found: {id}")));
        };
        p.name = clean_name.to_owned();
        p.description = description.trim().to_owned();
        p.system_prompt = system_prompt.trim().to_owned();
        p.folder_path = folder_path
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        p.updated_at = unix_timestamp_secs();
        let updated = p.clone();
        self.persist_locked(&st)?;
        Ok(updated)
    }

    fn delete_project(&self, id: &str) -> Result<bool> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let before = st.projects.len();
        st.projects.retain(|p| p.id != id);
        if st.projects.len() == before {
            return Ok(false);
        }
        st.documents.retain(|d| d.project_id != id);
        st.chunks.retain(|c| c.project_id != id);
        self.persist_locked(&st)?;
        self.invalidate_emeans(id);
        Ok(true)
    }

    fn list_documents(&self, project_id: &str) -> Result<Vec<StudioDocument>> {
        let st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let mut docs: Vec<StudioDocument> = st
            .documents
            .iter()
            .filter(|d| d.project_id == project_id)
            .cloned()
            .collect();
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
                "document appears to contain unreadable binary or corrupted text".to_owned(),
            ));
        }
        on_progress(
            "chunking",
            &format!("Semantic chunking {clean_name}..."),
            0,
            1,
            72,
        );
        let chunks = chunk_document(content, DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS);
        if chunks.is_empty() {
            return Err(RuntimeError::Http(
                "document contains no indexable text content".to_owned(),
            ));
        }
        let total_chunks = chunks.len();
        on_progress(
            "indexing",
            &format!("Indexing {total_chunks} semantic chunks..."),
            0,
            total_chunks,
            84,
        );

        let mut st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        if !st.projects.iter().any(|p| p.id == project_id) {
            return Err(RuntimeError::Http(format!("project not found: {project_id}")));
        }

        // Exact deduplication if the same relative path and SHA-256 already exist in this project.
        if let Some(existing) = st
            .documents
            .iter()
            .find(|d| d.project_id == project_id && d.rel_path == clean_rel && d.content_hash == hash)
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

        // Replace any prior version of this relative path in the same project.
        let replaced_ids: HashSet<String> = st
            .documents
            .iter()
            .filter(|d| d.project_id == project_id && d.rel_path == clean_rel)
            .map(|d| d.id.clone())
            .collect();
        if !replaced_ids.is_empty() {
            st.documents.retain(|d| !replaced_ids.contains(&d.id));
            st.chunks.retain(|c| !replaced_ids.contains(&c.doc_id));
        }

        let now = unix_timestamp_secs();
        let doc_id = generate_studio_id("doc");
        let doc = StudioDocument {
            id: doc_id.clone(),
            project_id: project_id.to_owned(),
            filename: clean_name.to_owned(),
            rel_path: clean_rel.to_owned(),
            source_path: source_path.map(str::to_owned),
            size_bytes: content.len() as u64,
            content_hash: hash,
            chunk_count: chunks.len(),
            char_count: content.chars().count(),
            created_at: now,
            updated_at: now,
        };
        for ch in chunks {
            st.chunks.push(StoredChunk {
                doc_id: doc_id.clone(),
                project_id: project_id.to_owned(),
                filename: doc.filename.clone(),
                rel_path: doc.rel_path.clone(),
                section_title: ch.section_title,
                index: ch.index,
                text: ch.text,
            });
        }
        st.documents.push(doc.clone());
        Self::recompute_project_stats(&mut st, project_id);
        if let Some(p) = st.projects.iter_mut().find(|p| p.id == project_id) {
            p.updated_at = now;
        }
        on_progress(
            "indexing",
            &format!("Saving {total_chunks} chunks to local index..."),
            total_chunks,
            total_chunks,
            95,
        );
        self.persist_locked(&st)?;
        self.invalidate_emeans(project_id);
        on_progress(
            "done",
            &format!("Indexed {total_chunks} chunks"),
            total_chunks,
            total_chunks,
            100,
        );
        Ok(IngestReport {
            document: doc,
            deduplicated: false,
        })
    }

    fn ingest_documents_batch(
        &self,
        project_id: &str,
        docs: &[BatchDocumentInput],
        on_progress: RagProgressReporter<'_>,
    ) -> Result<Vec<IngestReport>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        struct PreparedDoc {
            filename: String,
            rel_path: String,
            source_path: Option<String>,
            hash: String,
            size_bytes: u64,
            char_count: usize,
            chunks: Vec<RagChunkInput>,
        }

        let total = docs.len();
        let mut prepared = Vec::with_capacity(total);
        for (idx, item) in docs.iter().enumerate() {
            let clean_name = item.filename.trim();
            if clean_name.is_empty() {
                return Err(RuntimeError::Http("filename cannot be empty".to_owned()));
            }
            let clean_rel = if item.rel_path.trim().is_empty() {
                clean_name
            } else {
                item.rel_path.trim()
            };
            if !is_readable_grounding_text(&item.content) {
                return Err(RuntimeError::Http(format!(
                    "{clean_rel}: document appears to contain unreadable binary or corrupted text"
                )));
            }
            let pct = 20 + (((idx + 1) * 55) / total.max(1)).min(55) as u8;
            on_progress(
                "chunking",
                &format!("Chunking ({}/{total}) {clean_name}...", idx + 1),
                idx + 1,
                total,
                pct,
            );
            let hash = chunked_content_hash(&item.content);
            let chunks =
                chunk_document(&item.content, DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS);
            if chunks.is_empty() {
                continue;
            }
            prepared.push(PreparedDoc {
                filename: clean_name.to_owned(),
                rel_path: clean_rel.to_owned(),
                source_path: item.source_path.clone(),
                hash,
                size_bytes: item.content.len() as u64,
                char_count: item.content.chars().count(),
                chunks,
            });
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        if !st.projects.iter().any(|p| p.id == project_id) {
            return Err(RuntimeError::Http(format!("project not found: {project_id}")));
        }

        let mut reports = Vec::with_capacity(prepared.len());
        let mut any_changed = false;
        let now = unix_timestamp_secs();

        for p in prepared {
            if let Some(existing) = st
                .documents
                .iter()
                .find(|d| {
                    d.project_id == project_id && d.rel_path == p.rel_path && d.content_hash == p.hash
                })
                .cloned()
            {
                reports.push(IngestReport {
                    document: existing,
                    deduplicated: true,
                });
                continue;
            }

            let replaced_ids: HashSet<String> = st
                .documents
                .iter()
                .filter(|d| d.project_id == project_id && d.rel_path == p.rel_path)
                .map(|d| d.id.clone())
                .collect();
            if !replaced_ids.is_empty() {
                st.documents.retain(|d| !replaced_ids.contains(&d.id));
                st.chunks.retain(|c| !replaced_ids.contains(&c.doc_id));
            }

            let doc_id = generate_studio_id("doc");
            let doc = StudioDocument {
                id: doc_id.clone(),
                project_id: project_id.to_owned(),
                filename: p.filename.clone(),
                rel_path: p.rel_path.clone(),
                source_path: p.source_path,
                size_bytes: p.size_bytes,
                content_hash: p.hash,
                chunk_count: p.chunks.len(),
                char_count: p.char_count,
                created_at: now,
                updated_at: now,
            };
            for ch in p.chunks {
                st.chunks.push(StoredChunk {
                    doc_id: doc_id.clone(),
                    project_id: project_id.to_owned(),
                    filename: doc.filename.clone(),
                    rel_path: doc.rel_path.clone(),
                    section_title: ch.section_title,
                    index: ch.index,
                    text: ch.text,
                });
            }
            st.documents.push(doc.clone());
            any_changed = true;
            reports.push(IngestReport {
                document: doc,
                deduplicated: false,
            });
        }

        if any_changed {
            Self::recompute_project_stats(&mut st, project_id);
            if let Some(p) = st.projects.iter_mut().find(|p| p.id == project_id) {
                p.updated_at = now;
            }
            on_progress("indexing", "Persisting batch index...", total, total, 94);
            self.persist_locked(&st)?;
            self.invalidate_emeans(project_id);
        }

        on_progress(
            "done",
            &format!("Indexed {} documents", reports.len()),
            reports.len(),
            reports.len().max(1),
            100,
        );
        Ok(reports)
    }

    fn list_project_chunks(&self, project_id: &str) -> Result<Vec<RagChunkRecord>> {
        let st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let mut out = Vec::new();
        for c in st.chunks.iter().filter(|c| c.project_id == project_id) {
            out.push(RagChunkRecord {
                doc_id: c.doc_id.clone(),
                filename: c.filename.clone(),
                rel_path: c.rel_path.clone(),
                section_title: c.section_title.clone(),
                chunk_index: c.index,
                content: c.text.clone(),
                content_hash: sha256_hex(c.text.as_bytes()),
            });
        }
        Ok(out)
    }

    fn delete_document(&self, project_id: &str, doc_id: &str) -> Result<bool> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let before = st.documents.len();
        st.documents
            .retain(|d| !(d.project_id == project_id && d.id == doc_id));
        if st.documents.len() == before {
            return Ok(false);
        }
        st.chunks
            .retain(|c| !(c.project_id == project_id && c.doc_id == doc_id));
        Self::recompute_project_stats(&mut st, project_id);
        self.persist_locked(&st)?;
        self.invalidate_emeans(project_id);
        Ok(true)
    }

    fn sync_project_folder(&self, project_id: &str) -> Result<FolderSyncReport> {
        self.sync_project_folder_with_progress(project_id, &|_, _, _, _, _| {})
    }

    fn sync_project_folder_with_progress(
        &self,
        project_id: &str,
        on_progress: RagProgressReporter<'_>,
    ) -> Result<FolderSyncReport> {
        let folder_path = {
            let st = self
                .state
                .lock()
                .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
            st.projects
                .iter()
                .find(|p| p.id == project_id)
                .and_then(|p| p.folder_path.clone())
                .ok_or_else(|| {
                    RuntimeError::Http("project has no linked local folder_path".to_owned())
                })?
        };

        on_progress("scanning", "Scanning linked folder & reading files...", 0, 1, 10);
        let scan = scan_folder_grounding_files(Path::new(&folder_path))?;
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

        // Remove folder-sourced docs whose local files were deleted from disk (never prune http(s) URLs!).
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
        let st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let allowed_docs: Option<HashSet<&str>> =
            doc_ids.map(|ids| ids.iter().map(String::as_str).collect());
        let pool: Vec<&StoredChunk> = st
            .chunks
            .iter()
            .filter(|c| {
                c.project_id == project_id
                    && allowed_docs
                        .as_ref()
                        .is_none_or(|set| set.contains(c.doc_id.as_str()))
            })
            .collect();
        if pool.is_empty() {
            return Ok(Vec::new());
        }

        // Global research overview synthesis: pull centroid-nearest medoid passage from distinct
        // E-Means topic clusters so the LLM sees balanced coverage across the entire corpus.
        if is_global_corpus_overview_query(q) && pool.len() >= 4 && allowed_docs.is_none() {
            let cached = self.get_or_build_emeans(&st, project_id, None);
            let medoids = cached.index.medoids_by_cluster_size();
            if medoids.len() >= 2 {
                let mut overview_hits: Vec<RagHit> = Vec::with_capacity(k);
                for (cid, size, local_idx) in medoids.into_iter().take(k) {
                    if let Some(&global_idx) = cached.chunk_indices.get(local_idx)
                        && let Some(c) = st.chunks.get(global_idx)
                    {
                        let sec_label = if c.section_title.is_empty() {
                            format!("Topic Cluster #{} ({size} chunks)", cid + 1)
                        } else {
                            format!("{} • Cluster #{} ({size} chunks)", c.section_title, cid + 1)
                        };
                        overview_hits.push(RagHit {
                            doc_id: c.doc_id.clone(),
                            project_id: c.project_id.clone(),
                            filename: c.filename.clone(),
                            rel_path: c.rel_path.clone(),
                            section_title: sec_label,
                            chunk_index: c.index,
                            content: c.text.clone(),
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

        // Parallel Hybrid Retrieval: run cached BM25F Inverted Index across the entire project
        // alongside E-Means IVF / vector search (so IVF never drops exact keyword matches), fuse via
        // RRF + phrase proximity boost, then diversify with MMR and bidirectional neighbor merge.
        let cached_bm25 = self.get_or_build_bm25(&st, project_id);
        let q_bm25_terms = tokenize_bm25_terms(q);
        let n_docs = cached_bm25.chunk_count.max(1) as f32;
        let k1 = 1.5f32;
        let b = 0.75f32;

        let mut lex_scores: HashMap<usize, f32> = HashMap::new();
        let mut unique_q_terms: Vec<String> = Vec::with_capacity(q_bm25_terms.len());
        for qt in q_bm25_terms {
            if !unique_q_terms.contains(&qt) {
                unique_q_terms.push(qt);
            }
        }

        for qt in &unique_q_terms {
            if let Some(plist) = cached_bm25.postings.get(qt) {
                let df = plist.len() as f32;
                let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
                for &(local_idx, tf) in plist {
                    let Some(&global_idx) = cached_bm25.chunk_indices.get(local_idx) else {
                        continue;
                    };
                    let ch = &st.chunks[global_idx];
                    if let Some(ref allow) = allowed_docs
                        && !allow.contains(ch.doc_id.as_str())
                    {
                        continue;
                    }
                    let dl = cached_bm25.doc_lens.get(local_idx).copied().unwrap_or(1.0);
                    let score_part =
                        idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / cached_bm25.avg_dl)));
                    *lex_scores.entry(local_idx).or_insert(0.0) += score_part;
                }
            }
        }

        let mut lex_list: Vec<(usize, f32)> = lex_scores.into_iter().collect();
        lex_list.sort_by(|a, b| b.1.total_cmp(&a.1));
        lex_list.truncate((k * 8).clamp(48, 256));
        let lex_rank_map: HashMap<usize, (usize, f32)> = lex_list
            .iter()
            .enumerate()
            .map(|(rank, &(li, sc))| (li, (rank, sc)))
            .collect();

        // Semantic signal in parallel (E-Means IVF for large corpora, direct cosine for small corpora).
        let cached_emeans = self.get_or_build_emeans(&st, project_id, None);
        let q_vec = hash_embed_text(q, DEFAULT_EMEANS_DIMS);
        let vec_cand_cap = (k * 6).clamp(32, 192);
        let mut vec_list: Vec<(usize, f32)> = if cached_emeans.chunk_count >= EMEANS_IVF_THRESHOLD
            && allowed_docs.is_none()
        {
            let nprobe = ((cached_emeans.index.k as f32).sqrt().ceil() as usize)
                .clamp(3, 12)
                .min(cached_emeans.index.k.max(1));
            cached_emeans
                .index
                .search_ivf(&q_vec, &cached_emeans.vectors, nprobe, vec_cand_cap)
        } else {
            let mut sims: Vec<(usize, f32)> = cached_emeans
                .vectors
                .iter()
                .enumerate()
                .filter_map(|(li, v)| {
                    let gi = *cached_emeans.chunk_indices.get(li)?;
                    let ch = &st.chunks[gi];
                    if let Some(ref allow) = allowed_docs
                        && !allow.contains(ch.doc_id.as_str())
                    {
                        return None;
                    }
                    let dot_sim: f32 = q_vec.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
                    if dot_sim > 0.20 {
                        Some((li, dot_sim))
                    } else {
                        None
                    }
                })
                .collect();
            sims.sort_by(|a, b| b.1.total_cmp(&a.1));
            sims.truncate(vec_cand_cap);
            sims
        };
        if allowed_docs.is_some() {
            vec_list.retain(|&(li, _)| {
                cached_emeans
                    .chunk_indices
                    .get(li)
                    .and_then(|&gi| st.chunks.get(gi))
                    .is_some_and(|ch| {
                        allowed_docs
                            .as_ref()
                            .is_none_or(|allow| allow.contains(ch.doc_id.as_str()))
                    })
            });
        }
        let vec_rank_map: HashMap<usize, (usize, f32)> = vec_list
            .iter()
            .enumerate()
            .map(|(rank, &(li, sim))| (li, (rank, sim)))
            .collect();

        // Candidate union across BM25F and Vector results (RRF + phrase/proximity boost).
        let mut cand_indices: HashSet<usize> = HashSet::new();
        for &(li, _) in &lex_list {
            cand_indices.insert(li);
        }
        for &(li, _) in &vec_list {
            cand_indices.insert(li);
        }

        let mut candidates: Vec<RagHit> = Vec::with_capacity(cand_indices.len());
        for li in cand_indices {
            let Some(&gi) = cached_bm25.chunk_indices.get(li) else {
                continue;
            };
            let ch = &st.chunks[gi];
            if !is_readable_grounding_text(&ch.text) {
                continue;
            }
            let lex_entry = lex_rank_map.get(&li).copied();
            let vec_entry = vec_rank_map.get(&li).copied();
            let lex_score = lex_entry.map(|(_, s)| s).unwrap_or(0.0);
            let sem_score = vec_entry.map(|(_, s)| s).unwrap_or(0.0);

            if is_cross_script_hash_mismatch(q, &ch.text) && lex_score <= 0.0 {
                continue;
            }
            if lex_score <= 0.0 && sem_score < 0.48 {
                continue;
            }

            let lex_rrf = lex_entry
                .map(|(r, _)| 0.58 / (20.0 + r as f32 + 1.0))
                .unwrap_or(0.0);
            let vec_rrf = vec_entry
                .map(|(r, _)| 0.42 / (20.0 + r as f32 + 1.0))
                .unwrap_or(0.0);
            let prox = compute_phrase_proximity_boost(q, &ch.text);
            let fused = lex_rrf
                + vec_rrf
                + (lex_score.min(12.0) * 0.012)
                + (sem_score * 0.05)
                + (prox * 0.04);

            candidates.push(RagHit {
                doc_id: ch.doc_id.clone(),
                project_id: ch.project_id.clone(),
                filename: ch.filename.clone(),
                rel_path: ch.rel_path.clone(),
                section_title: ch.section_title.clone(),
                chunk_index: ch.index,
                content: ch.text.clone(),
                score: fused,
                lexical_score: lex_score,
                semantic_score: sem_score,
            });
        }

        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        candidates.truncate((k * 3).clamp(k, 36));
        let mut hits = rerank_rag_hits_mmr(candidates, k, 0.72);

        // Bidirectional Small-to-Big Neighbor Expansion (`idx - 1` and `idx + 1`):
        // for the top 2 hits under 1,300 chars, stitch preceding and/or following chunks from the
        // same document/section cleanly (keeping merged passage <= 1,650 chars).
        let mut consumed_neighbors: HashSet<(String, usize)> = HashSet::new();
        for hit in hits.iter_mut().take(2) {
            if hit.content.chars().count() >= 1300 {
                continue;
            }
            if let Some(prev_idx) = hit.chunk_index.checked_sub(1)
                && let Some(prev_ch) = pool
                    .iter()
                    .find(|c| c.doc_id == hit.doc_id && c.index == prev_idx)
            {
                let same_sec = !hit.section_title.is_empty()
                    && hit.section_title == prev_ch.section_title;
                if same_sec {
                    let merged = merge_adjacent_chunk_text(&prev_ch.text, &hit.content);
                    if merged.chars().count() <= 1650 {
                        hit.content = merged;
                        consumed_neighbors.insert((hit.doc_id.clone(), prev_idx));
                    }
                }
            }
            let next_idx = hit.chunk_index + 1;
            if let Some(next_ch) = pool
                .iter()
                .find(|c| c.doc_id == hit.doc_id && c.index == next_idx)
            {
                let same_sec = !hit.section_title.is_empty()
                    && hit.section_title == next_ch.section_title;
                let short_tail = hit.content.chars().count() < 650;
                if same_sec || short_tail {
                    let merged = merge_adjacent_chunk_text(&hit.content, &next_ch.text);
                    if merged.chars().count() <= 1650 {
                        hit.content = merged;
                        consumed_neighbors.insert((hit.doc_id.clone(), next_idx));
                    }
                }
            }
        }
        if !consumed_neighbors.is_empty() {
            hits.retain(|h| !consumed_neighbors.contains(&(h.doc_id.clone(), h.chunk_index)));
        }

        if is_overview_or_author_query(q) {
            let q_terms = tokenize_bm25_terms(q);
            let mut attr_cands: Vec<(usize, &StoredChunk)> = pool
                .iter()
                .copied()
                .filter(|c| is_attribution_metadata_chunk(&c.filename, &c.section_title, &c.text))
                .map(|c| {
                    let hay = normalize_unicode_term(&format!(
                        "{} {} {}",
                        c.filename, c.section_title, c.text
                    ));
                    let ov = q_terms.iter().filter(|t| hay.contains(t.as_str())).count();
                    (ov, c)
                })
                .collect();
            attr_cands.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.rel_path.cmp(&b.1.rel_path))
                    .then_with(|| a.1.index.cmp(&b.1.index))
            });

            let mut prioritized: Vec<RagHit> = Vec::new();
            for (_, c) in attr_cands.into_iter().take(2) {
                if !hits
                    .iter()
                    .any(|h| h.doc_id == c.doc_id && h.chunk_index == c.index)
                {
                    prioritized.push(RagHit {
                        doc_id: c.doc_id.clone(),
                        project_id: c.project_id.clone(),
                        filename: c.filename.clone(),
                        rel_path: c.rel_path.clone(),
                        section_title: if c.section_title.is_empty() {
                            "Metadata & Attribution".to_owned()
                        } else {
                            c.section_title.clone()
                        },
                        chunk_index: c.index,
                        content: c.text.clone(),
                        score: 0.98,
                        lexical_score: 0.0,
                        semantic_score: 0.98,
                    });
                }
            }

            if !hits.iter().any(|h| h.chunk_index == 0) && prioritized.len() < 2 {
                let need = 2 - prioritized.len();
                let mut cover_cands: Vec<(usize, &StoredChunk)> = pool
                    .iter()
                    .copied()
                    .filter(|c| c.index == 0)
                    .map(|c| {
                        let hay = normalize_unicode_term(&format!(
                            "{} {} {}",
                            c.filename, c.section_title, c.text
                        ));
                        let ov = q_terms.iter().filter(|t| hay.contains(t.as_str())).count();
                        (ov, c)
                    })
                    .collect();
                cover_cands.sort_by(|a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.rel_path.cmp(&b.1.rel_path))
                });
                for (_, c) in cover_cands.into_iter().take(need) {
                    if !hits
                        .iter()
                        .any(|h| h.doc_id == c.doc_id && h.chunk_index == 0)
                        && !prioritized
                            .iter()
                            .any(|p| p.doc_id == c.doc_id && p.chunk_index == 0)
                    {
                        prioritized.push(RagHit {
                            doc_id: c.doc_id.clone(),
                            project_id: c.project_id.clone(),
                            filename: c.filename.clone(),
                            rel_path: c.rel_path.clone(),
                            section_title: if c.section_title.is_empty() {
                                "Page 1 / Cover".to_owned()
                            } else {
                                c.section_title.clone()
                            },
                            chunk_index: 0,
                            content: c.text.clone(),
                            score: 0.95,
                            lexical_score: 0.0,
                            semantic_score: 0.95,
                        });
                    }
                }
            }

            if !prioritized.is_empty() {
                for h in hits {
                    if !prioritized
                        .iter()
                        .any(|p| p.doc_id == h.doc_id && p.chunk_index == h.chunk_index)
                    {
                        prioritized.push(h);
                    }
                }
                prioritized.truncate(k);
                hits = prioritized;
            }
        }
        Ok(hits)
    }

    fn cluster_project(
        &self,
        project_id: &str,
        max_clusters: Option<usize>,
    ) -> Result<RagClusterSummary> {
        let st = self
            .state
            .lock()
            .map_err(|_| RuntimeError::Http("rag store lock poisoned".to_owned()))?;
        let cached = self.get_or_build_emeans(&st, project_id, max_clusters);
        let total_chunks = cached.chunk_count;
        if total_chunks == 0 {
            return Ok(RagClusterSummary {
                project_id: project_id.to_owned(),
                algorithm: "e-means (EMA mini-batch)".to_owned(),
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
        for (cid, size, medoid_local) in cached.index.medoids_by_cluster_size() {
            let member_texts: Vec<&str> = cached.index.inverted_lists[cid]
                .iter()
                .take(48)
                .filter_map(|&li| cached.chunk_indices.get(li).and_then(|&gi| st.chunks.get(gi)))
                .map(|c| c.text.as_str())
                .collect();
            let keywords = extract_cluster_keywords(&member_texts, 5);
            let rep = cached
                .chunk_indices
                .get(medoid_local)
                .and_then(|&gi| st.chunks.get(gi));
            let (rep_doc, rep_sec, rep_excerpt) = match rep {
                Some(c) => (
                    c.rel_path.clone(),
                    c.section_title.clone(),
                    clean_excerpt(&c.text, 180),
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
            algorithm: "e-means (EMA mini-batch)".to_owned(),
            total_chunks,
            cluster_count: clusters.len(),
            epochs: cached.index.epochs_run,
            fit_ms: cached.index.fit_ms,
            revived_clusters: cached.index.revived_clusters,
            ivf_active: total_chunks >= EMEANS_IVF_THRESHOLD,
            clusters,
        })
    }
}

fn tokenize_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                terms.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 {
        terms.push(cur);
    }
    terms
}

fn char_trigrams(text: &str) -> HashSet<String> {
    let chars: Vec<char> = text
        .chars()
        .flat_map(|c| c.to_lowercase())
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect();
    let mut set = HashSet::new();
    for w in chars.windows(3) {
        if w.iter().any(|c| c.is_alphanumeric()) {
            set.insert(w.iter().collect());
        }
    }
    set
}

fn serialize_json_state(st: &JsonRagState) -> String {
    let projects_json = st
        .projects
        .iter()
        .map(|p| {
            let fp = p
                .folder_path
                .as_deref()
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            format!(
                r#"{{"id":{},"name":{},"description":{},"system_prompt":{},"folder_path":{fp},"doc_count":{},"chunk_count":{},"total_bytes":{},"created_at":{},"updated_at":{}}}"#,
                json_string(&p.id),
                json_string(&p.name),
                json_string(&p.description),
                json_string(&p.system_prompt),
                p.doc_count,
                p.chunk_count,
                p.total_bytes,
                p.created_at,
                p.updated_at,
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let docs_json = st
        .documents
        .iter()
        .map(|d| {
            let sp = d
                .source_path
                .as_deref()
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            format!(
                r#"{{"id":{},"project_id":{},"filename":{},"rel_path":{},"source_path":{sp},"size_bytes":{},"content_hash":{},"chunk_count":{},"char_count":{},"created_at":{},"updated_at":{}}}"#,
                json_string(&d.id),
                json_string(&d.project_id),
                json_string(&d.filename),
                json_string(&d.rel_path),
                d.size_bytes,
                json_string(&d.content_hash),
                d.chunk_count,
                d.char_count,
                d.created_at,
                d.updated_at,
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let chunks_json = st
        .chunks
        .iter()
        .map(|c| {
            format!(
                r#"{{"doc_id":{},"project_id":{},"filename":{},"rel_path":{},"section_title":{},"index":{},"text":{}}}"#,
                json_string(&c.doc_id),
                json_string(&c.project_id),
                json_string(&c.filename),
                json_string(&c.rel_path),
                json_string(&c.section_title),
                c.index,
                json_string(&c.text),
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    format!(
        r#"{{"projects":[{projects_json}],"documents":[{docs_json}],"chunks":[{chunks_json}]}}"#
    )
}

fn deserialize_json_state(raw: &str) -> Result<JsonRagState> {
    let val = parse_json(raw)?;
    let mut st = JsonRagState::default();
    if let Some(arr) = val.get("projects").and_then(JsonValue::as_array) {
        for item in arr {
            let Some(id) = item.get("id").and_then(JsonValue::as_str) else {
                continue;
            };
            st.projects.push(StudioProject {
                id: id.to_owned(),
                name: item
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("Project")
                    .to_owned(),
                description: item
                    .get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                system_prompt: item
                    .get("system_prompt")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                folder_path: item
                    .get("folder_path")
                    .and_then(JsonValue::as_str)
                    .map(str::to_owned),
                doc_count: item
                    .get("doc_count")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize,
                chunk_count: item
                    .get("chunk_count")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize,
                total_bytes: item
                    .get("total_bytes")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
                created_at: item
                    .get("created_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
                updated_at: item
                    .get("updated_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            });
        }
    }
    if let Some(arr) = val.get("documents").and_then(JsonValue::as_array) {
        for item in arr {
            let (Some(id), Some(project_id)) = (
                item.get("id").and_then(JsonValue::as_str),
                item.get("project_id").and_then(JsonValue::as_str),
            ) else {
                continue;
            };
            st.documents.push(StudioDocument {
                id: id.to_owned(),
                project_id: project_id.to_owned(),
                filename: item
                    .get("filename")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                rel_path: item
                    .get("rel_path")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                source_path: item
                    .get("source_path")
                    .and_then(JsonValue::as_str)
                    .map(str::to_owned),
                size_bytes: item
                    .get("size_bytes")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
                content_hash: item
                    .get("content_hash")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                chunk_count: item
                    .get("chunk_count")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize,
                char_count: item
                    .get("char_count")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize,
                created_at: item
                    .get("created_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
                updated_at: item
                    .get("updated_at")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0),
            });
        }
    }
    if let Some(arr) = val.get("chunks").and_then(JsonValue::as_array) {
        for item in arr {
            let (Some(doc_id), Some(project_id)) = (
                item.get("doc_id").and_then(JsonValue::as_str),
                item.get("project_id").and_then(JsonValue::as_str),
            ) else {
                continue;
            };
            st.chunks.push(StoredChunk {
                doc_id: doc_id.to_owned(),
                project_id: project_id.to_owned(),
                filename: item
                    .get("filename")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                rel_path: item
                    .get("rel_path")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                section_title: item
                    .get("section_title")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                index: item.get("index").and_then(JsonValue::as_u64).unwrap_or(0) as usize,
                text: item
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
            });
        }
    }

    // Reconcile project stats on load.
    let mut stats: BTreeMap<String, (usize, usize, u64)> = BTreeMap::new();
    for d in &st.documents {
        let e = stats.entry(d.project_id.clone()).or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += d.chunk_count;
        e.2 = e.2.saturating_add(d.size_bytes);
    }
    for p in &mut st.projects {
        if let Some(&(dc, cc, tb)) = stats.get(&p.id) {
            p.doc_count = dc;
            p.chunk_count = cc;
            p.total_bytes = tb;
        }
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_paragraph_chunks_avoid_duplicate_overlap_and_midword_starts() {
        let sentence = "Berdasarkan perbahasan ulama, landak termasuk dalam haiwan yang halal untuk dimakan kerana orang Arab menganggapnya makanan yang baik-baik. ";
        let long_para = sentence.repeat(12);
        let chunks = chunk_document(&long_para, DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS);
        assert!(chunks.len() >= 2, "expected multiple chunks for long paragraph");
        for ch in &chunks {
            // Must never duplicate an identical 80-char phrase back-to-back inside the same chunk.
            let parts: Vec<&str> = ch.text.split("\n\n").collect();
            if parts.len() >= 2 {
                assert_ne!(
                    parts[0].trim(),
                    parts[1].trim(),
                    "chunk must not contain duplicated back-to-back overlap blocks"
                );
            }
            // Must start on a full word boundary (first word must be a valid word from `sentence`).
            let first_word = ch.text.split_whitespace().next().unwrap_or("");
            assert!(
                sentence.split_whitespace().any(|w| w == first_word),
                "chunk started mid-word with `{first_word}`"
            );
        }
    }

    #[test]
    fn natural_heading_never_orphans_kesimpulan_and_keeps_verdict_intact() {
        let article = "\
Pendahuluan:\n\n\
Perbahasan mengenai hukum memakan haiwan liar sering ditanyakan dalam masyarakat Islam di Malaysia. \
Ulama membahaskan pelbagai riwayat dan pandangan mazhab tentang jenis haiwan darat.\n\n\
Perbahasan:\n\n\
Sebahagian riwayat yang lemah pernah menyebut larangan, manakala mazhab Hanafi berpendapat makruh. \
Namun majoriti ulama dalam mazhab Syafi'i dan Maliki menilai riwayat larangan tersebut tidak kuat.\n\n\
Kesimpulannya:\n\n\
Berdasarkan kepada perbahasan dan perbincangan di atas, kami berpendapat bahawa landak termasuk dalam haiwan yang halal untuk dimakan sebagaimana pendapat jumhur ulama.\n\n\
Justeru, hukum landak kembali kepada hukum asalnya iaitu harus dan halal untuk dimakan selagi tidak memudaratkan.";

        let chunks = chunk_document(article, 320, 80);
        let kesimpulan_chunk = chunks
            .iter()
            .find(|c| c.section_title.eq_ignore_ascii_case("Kesimpulannya"))
            .expect("expected dedicated Kesimpulannya section chunk");
        assert!(
            kesimpulan_chunk.text.contains("halal untuk dimakan"),
            "Kesimpulannya chunk must keep its verdict intact, got: {}",
            kesimpulan_chunk.text
        );
        // Ensure no earlier chunk ended with an orphaned "Kesimpulannya:" heading.
        for ch in &chunks {
            if !ch.section_title.eq_ignore_ascii_case("Kesimpulannya") {
                assert!(
                    !ch.text.trim_end().ends_with("Kesimpulannya:"),
                    "earlier chunk must not orphan Kesimpulannya heading"
                );
            }
        }
    }

    #[test]
    fn merge_adjacent_chunk_text_deduplicates_shared_overlap() {
        let a = "Perenggan pertama menerangkan dalil.\n\nHadith yang menyatakan larangan itu dinilai lemah oleh ulama.";
        let b = "Hadith yang menyatakan larangan itu dinilai lemah oleh ulama.\n\nJusteru landak adalah halal dimakan.";
        let merged = merge_adjacent_chunk_text(a, b);
        assert_eq!(
            merged.matches("Hadith yang menyatakan larangan itu dinilai lemah oleh ulama.").count(),
            1,
            "overlap sentence must appear exactly once after auto-merge"
        );
        assert!(merged.contains("Justeru landak adalah halal dimakan."));
    }

    #[test]
    fn long_malay_paragraph_always_breaks_at_full_sentence_boundaries() {
        let para = "\
Landak ialah haiwan yang mempunyai bulu yang panjang, lembut dan duri yang kuat keras di belakang, sisi dan ekornya. \
Duri landak adalah bulu kejur yang panjang, tajam yang bercantum (tumbuh bersama). \
Landak mempertahankan dirinya dengan menyerang musuh dengan ekornya yang berduri. \
Duri landak mudah tertanggal dan melekat pada daging penyerang. \
Duri baru tumbuh untuk menggantikan duri yang telah tanggal. \
Landak tidak boleh melepaskan duri pada musuhnya seperti yang disangka oleh sesetengah orang. \
Pada sesetengah jenis landak, hujung setiap durinya diliputi dengan unjuran kecil menghala ke belakang yang dinamakan cangkuk. \
Cangkuk ini mencangkuk daging mangsa dan durinya sukar untuk dicabut. \
Mangsa landak boleh mati akibat jangkitan yang disebabkan oleh kuman pada duri landak atau akibat kerosakan pada organ penting. \
Duri landak boleh tersangkut pada rahang mangsa, menjadikan mangsa tidak dapat makan dan akhirnya mati kebuluran. \
Menurut Dr. Zulkifli Al-Bakri, landak termasuk dalam haiwan yang halal untuk dimakan.";

        let raw_pieces = split_long_block(para, DEFAULT_CHUNK_MAX_CHARS, 0);
        assert!(
            raw_pieces.len() >= 2,
            "expected split_long_block to split >900-char paragraph"
        );
        assert!(
            raw_pieces[0].ends_with("organ penting."),
            "first split piece must end at full sentence boundary, got: `{}`",
            raw_pieces[0]
        );
        assert!(
            raw_pieces[1].starts_with("Duri landak boleh tersangkut"),
            "second split piece must start cleanly at next sentence, got: `{}`",
            raw_pieces[1]
        );

        let chunks = chunk_document(para, 600, 120);
        assert!(chunks.len() >= 2, "expected multiple chunks at 600-char budget");
        for ch in &chunks {
            let t = ch.text.trim();
            assert!(
                t.ends_with('.') || t.ends_with('!') || t.ends_with('?'),
                "chunk ended mid-sentence: `{t}`"
            );
            let first = t.chars().next().unwrap();
            assert!(
                first.is_uppercase(),
                "chunk started mid-sentence instead of a full sentence: `{t}`"
            );
        }
    }

    #[test]
    fn rejects_winansi_binary_mojibake_from_raw_pdf_streams() {
        let mojibake = "¢iÉ£À”Âft1«Óy/ö±·æo^C¬)¨1‹Ñx1b•Âj%$LF#³~² *žá;²<”£¡,gx8À IÚ“b<9ÙWP ‚¬«¨@Ã€êTTÃ$£ #½ôlš<[U]ƒAO";
        assert!(
            !is_readable_grounding_text(mojibake),
            "WinAnsi binary noise must be rejected by is_readable_grounding_text"
        );
        let valid_malay = "Pelan Strategik Pengajian Tinggi USIM 2026-2030 menumpukan kepada lima teras utama termasuk pembangunan akademik dan penyelidikan berimpak tinggi.";
        assert!(is_readable_grounding_text(valid_malay));
    }

    #[test]
    fn global_i18n_readability_diacritics_cjk_arabic_and_stemming() {
        // European, Vietnamese, Arabic & Chinese documents must all pass readability checks cleanly.
        assert!(is_readable_grounding_text(
            "L'architecture mémoire à trois niveaux réduit la latence d'inférence sur les GPU grand public."
        ));
        assert!(is_readable_grounding_text(
            "Überprüfung der Speicherverwaltung und schnelle Verarbeitung für lokale Sprachmodelle."
        ));
        assert!(is_readable_grounding_text(
            "Hệ thống lưu trữ vector cục bộ hỗ trợ tìm kiếm ngữ nghĩa nhanh chóng và chính xác."
        ));
        assert!(is_readable_grounding_text(
            "تعمل قاعدة البيانات المدمجة على تسريع استرجاع النصوص والبحث الدلالي بالذكاء الاصطناعي."
        ));
        assert!(is_readable_grounding_text(
            "本地大模型推理引擎支持三层内存流式传输和混合检索增强生成。"
        ));

        // Unicode normalization & multilingual stemming.
        assert_eq!(normalize_unicode_term("Café"), "cafe");
        assert_eq!(normalize_unicode_term("Tiếng"), "tieng");
        assert_eq!(normalize_unicode_term("الإِسْلَام"), "الاسلام");
        assert_eq!(stem_term_multilingual("العربية"), "عربيه");
        assert_eq!(stem_term_multilingual("databases"), "database");
        assert_eq!(stem_term_multilingual("pemasangan"), "pasang");
        assert_eq!(stem_term_multilingual("memasang"), "pasang");
        // Short English words must not be over-stemmed.
        assert_eq!(stem_term_multilingual("server"), "server");
        assert_eq!(stem_term_multilingual("class"), "class");

        // CJK bigram tokenizer emits bigrams so unspaced queries match documents cleanly.
        let cjk_toks = tokenize_bm25_terms("本地大模型推理");
        assert!(cjk_toks.contains(&"本地".to_owned()));
        assert!(cjk_toks.contains(&"推理".to_owned()));
    }

    #[test]
    fn parallel_hybrid_bm25f_preserves_exact_keyword_at_ivf_scale_and_mmr_diversifies() {
        let dir = std::env::temp_dir().join(format!("cip_rag_test_{}", generate_studio_id("t")));
        let _ = fs::create_dir_all(&dir);
        let store = LocalJsonProjectRagStore::open(dir.join("projects.json")).unwrap();
        let proj = store.create_project("Global Test", "", "", None).unwrap();

        // Build >= 260 chunks to trigger EMEANS_IVF_THRESHOLD plus distinct docs & sections.
        let filler_para = "General distributed systems architecture discussion about disk pages, buffer pools, scheduling queues, and network sockets across clusters. ".repeat(8);
        let mut batch = Vec::new();
        for i in 0..25 {
            batch.push(BatchDocumentInput {
                filename: format!("chapter_{i:02}.md"),
                rel_path: format!("docs/chapter_{i:02}.md"),
                source_path: None,
                content: [filler_para.as_str(); 12].join("\n\n"),
            });
        }
        batch.push(BatchDocumentInput {
            filename: "secret_architecture.md".to_owned(),
            rel_path: "docs/secret_architecture.md".to_owned(),
            source_path: Some("https://tapirusdb.com/docs/secret".to_owned()),
            content: "# Secret Engine Intro\n\nEarlier background text explaining motivation.\n\n# Configuration\n\nConfigure xyzzy_nvme_ring_slots = 42 in cipanion.toml for zero-stall streaming.\n\nFollow up paragraph inside Configuration explaining warmup timing.".to_owned(),
        });
        batch.push(BatchDocumentInput {
            filename: "cjk_guide.md".to_owned(),
            rel_path: "docs/cjk_guide.md".to_owned(),
            source_path: None,
            content: "# 推理优化指南\n\n使用混合检索增强生成可以显著提升长文档问答准确率。".to_owned(),
        });

        let reps = store
            .ingest_documents_batch(&proj.id, &batch, &|_, _, _, _, _| {})
            .unwrap();
        assert_eq!(reps.len(), 27);
        assert!(store.list_project_chunks(&proj.id).unwrap().len() >= 256);

        // Exact rare identifier must ALWAYS be retrieved at >= 256 chunks regardless of IVF centroids!
        let hits = store
            .query_project(&proj.id, "xyzzy_nvme_ring_slots", 4, None)
            .unwrap();
        assert!(
            hits.iter().any(|h| h.content.contains("42")),
            "Parallel BM25F must find rare keyword even above IVF threshold"
        );

        // Unspaced CJK query must retrieve CJK guide.
        let cjk_hits = store
            .query_project(&proj.id, "混合检索准确率", 3, None)
            .unwrap();
        assert!(
            cjk_hits.iter().any(|h| h.filename == "cjk_guide.md"),
            "CJK bigram BM25F must retrieve Chinese doc, got: {:?}",
            cjk_hits.iter().map(|h| &h.filename).collect::<Vec<_>>()
        );

        // Folder sync pointing at empty/small local folder must NOT delete https:// URL docs!
        let sync_dir = dir.join("local_sync");
        let _ = fs::create_dir_all(&sync_dir);
        fs::write(sync_dir.join("local.md"), "# Local File\nLocal workspace specification note.").unwrap();
        store
            .update_project(&proj.id, "Global Test", "", "", Some(&sync_dir.to_string_lossy()))
            .unwrap();
        let sync_rep = store.sync_project_folder(&proj.id).unwrap();
        assert_eq!(sync_rep.removed_missing, 0);
        let docs_after = store.list_documents(&proj.id).unwrap();
        assert!(
            docs_after.iter().any(|d| d.rel_path == "docs/secret_architecture.md"),
            "Folder sync must preserve ingested https:// web URL docs"
        );

        // MMR diversity: distinct docs ranked ahead of near-duplicate passages.
        let dup_hits = vec![
            RagHit {
                doc_id: "d1".to_owned(),
                project_id: proj.id.clone(),
                filename: "a.md".to_owned(),
                rel_path: "a.md".to_owned(),
                section_title: "S1".to_owned(),
                chunk_index: 0,
                content: "alpha beta gamma delta architecture streaming".to_owned(),
                score: 0.90,
                lexical_score: 5.0,
                semantic_score: 0.5,
            },
            RagHit {
                doc_id: "d1".to_owned(),
                project_id: proj.id.clone(),
                filename: "a.md".to_owned(),
                rel_path: "a.md".to_owned(),
                section_title: "S1".to_owned(),
                chunk_index: 1,
                content: "alpha beta gamma delta architecture streaming overview".to_owned(),
                score: 0.89,
                lexical_score: 4.9,
                semantic_score: 0.5,
            },
            RagHit {
                doc_id: "d2".to_owned(),
                project_id: proj.id.clone(),
                filename: "b.md".to_owned(),
                rel_path: "b.md".to_owned(),
                section_title: "S2".to_owned(),
                chunk_index: 0,
                content: "deployment systemd service tls proxy firewall rules".to_owned(),
                score: 0.84,
                lexical_score: 4.5,
                semantic_score: 0.4,
            },
        ];
        let diverse = rerank_rag_hits_mmr(dup_hits, 2, 0.60);
        assert_eq!(diverse.len(), 2);
        assert_eq!(diverse[1].doc_id, "d2");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn neural_vector_store_binary_roundtrip_and_search() {
        let dir = std::env::temp_dir().join(format!("cip_nvec_{}", generate_studio_id("nv")));
        let _ = fs::create_dir_all(&dir);
        {
            let store = NeuralRagVectorStore::open(dir.clone());
            store
                .upsert_vectors(
                    "proj_1",
                    "bge-m3.gguf",
                    4,
                    vec![
                        NeuralChunkVector {
                            doc_id: "d1".to_owned(),
                            chunk_index: 0,
                            content_hash: "h1".to_owned(),
                            vector: vec![1.0, 0.0, 0.0, 0.0],
                        },
                        NeuralChunkVector {
                            doc_id: "d2".to_owned(),
                            chunk_index: 1,
                            content_hash: "h2".to_owned(),
                            vector: vec![0.0, 1.0, 0.0, 0.0],
                        },
                    ],
                )
                .unwrap();
        }
        // Re-open from disk and search.
        let reopened = NeuralRagVectorStore::open(dir.clone());
        let st = reopened.project_status("proj_1", 2);
        assert!(st.ready);
        assert_eq!(st.embedded_chunks, 2);
        assert_eq!(st.dims, 4);
        assert_eq!(st.model_id.as_deref(), Some("bge-m3.gguf"));

        let res = reopened.search("proj_1", Some("bge-m3.gguf"), &[0.1, 0.99, 0.0, 0.0], 2, None);
        assert_eq!(res[0].0, "d2");
        assert_eq!(res[0].1, 1);

        assert_eq!(
            split_expanded_rag_queries("seni bina memori || memory architecture"),
            vec!["seni bina memori".to_owned(), "memory architecture".to_owned()]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multilingual_author_query_surfaces_attribution_metadata_chunk_across_sources() {
        assert!(is_supported_grounding_path(Path::new("/tmp/repo/AUTHORS")));
        assert!(is_supported_grounding_path(Path::new("/tmp/repo/NOTICE")));
        assert!(is_supported_grounding_path(Path::new("/tmp/repo/LICENSE")));

        let dir = std::env::temp_dir().join(format!("cip_attr_{}", generate_studio_id("at")));
        let _ = fs::create_dir_all(&dir);
        let store = LocalJsonProjectRagStore::open(dir.join("projects.json")).unwrap();
        let proj = store
            .create_project("Tapirus Docs", "Docs", "", None)
            .unwrap();

        let mut doc = String::from("# TapirusDB\nEmbedded quad-model database.\n\n");
        for i in 0..8 {
            doc.push_str(&format!(
                "## Section {i}\nTapirusDB supports relational SQL, vectors, graph traversal, and full-text search with ACID durability.\n\n"
            ));
        }
        doc.push_str("## Page Metadata & Attribution\n- Author / Creator: Ahmad Faiz\n- Copyright / Attribution: © 2026 Ahmad Faiz · Tapirus Tech Lab\n");

        store
            .ingest_document(&proj.id, "site.md", "site.md", None, &doc)
            .unwrap();

        for q in [
            "siapa pembangun tapirusdb",
            "who created tapirusdb",
            "TapirusDBの開発者",
        ] {
            let hits = store.query_project(&proj.id, q, 4, None).unwrap();
            assert!(
                hits.iter().any(|h| h.content.contains("Ahmad Faiz")),
                "query `{q}` must surface attribution metadata chunk even when chunk 0 matched"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn folder_scan_indexes_docx_and_xlsx_office_documents() {
        fn stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
            let mut buf = Vec::new();
            let mut cd = Vec::new();
            for (name, data) in entries {
                let off = buf.len() as u32;
                let nb = name.as_bytes();
                let sz = data.len() as u32;
                buf.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
                buf.extend_from_slice(&20u16.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
                buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(nb);
                buf.extend_from_slice(data);

                cd.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
                cd.extend_from_slice(&20u16.to_le_bytes());
                cd.extend_from_slice(&20u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u32.to_le_bytes());
                cd.extend_from_slice(&0u32.to_le_bytes());
                cd.extend_from_slice(&sz.to_le_bytes());
                cd.extend_from_slice(&sz.to_le_bytes());
                cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u32.to_le_bytes());
                cd.extend_from_slice(&off.to_le_bytes());
                cd.extend_from_slice(nb);
            }
            let cd_off = buf.len() as u32;
            let cd_sz = cd.len() as u32;
            let cnt = entries.len() as u16;
            buf.extend_from_slice(&cd);
            buf.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06, 0, 0, 0, 0]);
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&cd_sz.to_le_bytes());
            buf.extend_from_slice(&cd_off.to_le_bytes());
            buf.extend_from_slice(&[0, 0]);
            buf
        }

        let dir = std::env::temp_dir().join(format!("cip_office_{}", generate_studio_id("of")));
        let _ = fs::create_dir_all(&dir);
        let docx = stored_zip(&[(
            "word/document.xml",
            br#"<w:document><w:body><w:p><w:r><w:t>Syllabus Algoritma dan Struktur Data</w:t></w:r></w:p></w:body></w:document>"#,
        )]);
        let xlsx = stored_zip(&[(
            "xl/worksheets/sheet1.xml",
            br#"<worksheet><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Gred</t></is></c><c r="B1"><v>98</v></c></row></sheetData></worksheet>"#,
        )]);
        fs::write(dir.join("syllabus.docx"), docx).unwrap();
        fs::write(dir.join("markah.xlsx"), xlsx).unwrap();

        let outcome = scan_folder_grounding_files(&dir).unwrap();
        assert_eq!(outcome.files.len(), 2);
        assert!(outcome.files.iter().any(|f| f.filename == "syllabus.docx" && f.content.contains("Syllabus Algoritma")));
        assert!(outcome.files.iter().any(|f| f.filename == "markah.xlsx" && f.content.contains("| Gred | 98 |")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn streaming_sha256_file_and_chunked_hasher_match_known_and_large_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(is_valid_sha256_hex(
            "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"
        ));
        assert!(!is_valid_sha256_hex("short"));

        // Multi-block payload (>128 KiB) tested across uneven update() chunks and file streaming.
        let payload: Vec<u8> = (0..(150 * 1024)).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let expected = sha256_hex(&payload);
        let mut streamed = Sha256Hasher::new();
        for chunk in payload.chunks(13) {
            streamed.update(chunk);
        }
        assert_eq!(streamed.finalize_hex(), expected);

        let dir = std::env::temp_dir().join(format!("cip_sha_{}", generate_studio_id("sh")));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("blob.bin");
        fs::write(&p, &payload).unwrap();
        assert_eq!(sha256_file_hex(&p).unwrap(), expected);
        let _ = fs::remove_dir_all(&dir);
    }
}
