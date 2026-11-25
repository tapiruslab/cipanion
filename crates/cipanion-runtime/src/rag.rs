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

/// Standard FIPS 180-4 SHA-256 hex digest (zero external dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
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
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity((data.len() + 9 + 63) & !63);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in msg.chunks_exact(64) {
        for (i, chunk) in block.chunks_exact(4).enumerate() {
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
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
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(hex, "{word:08x}");
    }
    hex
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

/// Returns `true` if `path` has a supported text/code/markdown/PDF grounding extension.
pub fn is_supported_grounding_path(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if lower == "pdf" || SUPPORTED_TEXT_EXTS.contains(&lower.as_str()) {
            return true;
        }
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_ascii_lowercase();
        return matches!(lower.as_str(), "readme" | "license" | "dockerfile" | "makefile");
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

        let is_pdf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));

        let extracted = if is_pdf {
            match pdf_extractor(&path) {
                Some(txt) if is_readable_grounding_text(&txt) => txt,
                _ => {
                    out.skipped_unsupported += 1;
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
                    String::from_utf8_lossy(&bytes).into_owned()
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
                    let clean = tok.trim_matches(|c: char| c.is_ascii_punctuation());
                    clean.chars().count() >= 3
                        && clean.chars().all(|c| {
                            c.is_ascii_alphabetic()
                                || (c.is_alphabetic() && (c as u32) >= 0x0250)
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

/// Returns `true` when `query` and `chunk` use disjoint scripts (e.g. a pure Latin-script query
/// matching an Arabic-script chunk), which cannot be a genuine match for a feature-hashing embedder
/// when BM25 lexical overlap is zero.
pub fn is_cross_script_hash_mismatch(query: &str, chunk: &str) -> bool {
    let is_arabic = |c: char| {
        matches!(
            c as u32,
            0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF
        )
    };
    let mut q_alpha = 0usize;
    let mut q_arabic = 0usize;
    for c in query.chars() {
        if c.is_alphabetic() {
            q_alpha += 1;
            if is_arabic(c) {
                q_arabic += 1;
            }
        }
    }
    let mut c_alpha = 0usize;
    let mut c_arabic = 0usize;
    for c in chunk.chars() {
        if c.is_alphabetic() {
            c_alpha += 1;
            if is_arabic(c) {
                c_arabic += 1;
            }
        }
    }
    if q_alpha == 0 || c_alpha == 0 {
        return false;
    }
    let q_is_arabic = (q_arabic * 100 / q_alpha) >= 35;
    let c_is_arabic = (c_arabic * 100 / c_alpha) >= 35;
    q_is_arabic != c_is_arabic
}

/// Detects document-level cover/author/title/summary questions (BM & EN) where Page 1 / chunk 0
/// should always be considered alongside hybrid BM25/Vector hits.
pub fn is_overview_or_author_query(query: &str) -> bool {
    let q = query.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "siapa tulis",
        "siapa penulis",
        "siapa buat",
        "siapa sedia",
        "penulis",
        "disediakan oleh",
        "pengarang",
        "author",
        "who wrote",
        "written by",
        "prepared by",
        "tajuk",
        "title",
        "ringkasan",
        "rumusan",
        "summary",
        "summarize",
        "overview",
        "tentang apa",
        "pasal apa",
        "mengenai apa",
        "what is this",
        "what is the document",
        "paperwork",
        "kertas kerja",
        "muka surat 1",
        "page 1",
    ];
    PATTERNS.iter().any(|p| q.contains(p))
}

/// Detects cross-document / whole-corpus research synthesis queries (BM & EN) where pulling one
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

/// Zero-dependency pure-Rust Project Folder & Local RAG store persisted as JSON with BM25 +
/// character-trigram hybrid scoring and **E-Means** IVF/topic clustering. Used by CLI `cipanion ui`
/// and unit tests; `cipanion-desktop` plugs in the embedded TapirusDB `.tapir` backend instead.
pub struct LocalJsonProjectRagStore {
    path: PathBuf,
    path_str: String,
    state: Mutex<JsonRagState>,
    emeans_cache: Mutex<HashMap<String, CachedJsonEMeans>>,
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
        })
    }

    fn invalidate_emeans(&self, project_id: &str) {
        if let Ok(mut cache) = self.emeans_cache.lock() {
            cache.remove(project_id);
        }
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

        // Remove folder-sourced docs whose files were deleted from disk.
        let existing_docs = self.list_documents(project_id)?;
        let mut removed_missing = 0usize;
        for doc in existing_docs {
            if doc.source_path.is_some()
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

        // Large-corpus E-Means IVF candidate pruning: when a project grows beyond
        // `EMEANS_IVF_THRESHOLD`, probe only the top nearest E-Means topic centroids before
        // running BM25 + trigram reranking.
        let mut hits = if pool.len() >= EMEANS_IVF_THRESHOLD && allowed_docs.is_none() {
            let cached = self.get_or_build_emeans(&st, project_id, None);
            let q_vec = hash_embed_text(q, DEFAULT_EMEANS_DIMS);
            let nprobe = ((cached.index.k as f32).sqrt().ceil() as usize)
                .clamp(3, 12)
                .min(cached.index.k.max(1));
            let cand_cap = (k * 16).clamp(48, 256);
            let ivf_hits = cached
                .index
                .search_ivf(&q_vec, &cached.vectors, nprobe, cand_cap);
            let ivf_pool: Vec<&StoredChunk> = ivf_hits
                .iter()
                .filter_map(|&(local_idx, _)| {
                    cached
                        .chunk_indices
                        .get(local_idx)
                        .and_then(|&gi| st.chunks.get(gi))
                })
                .collect();
            if ivf_pool.is_empty() {
                rank_chunks_bm25_trigram(&pool, q, k)
            } else {
                rank_chunks_bm25_trigram(&ivf_pool, q, k)
            }
        } else {
            rank_chunks_bm25_trigram(&pool, q, k)
        };

        // Auto-Merge Neighbor Expansion (Small-to-Big): for the top 2 hits, if the immediately
        // following chunk (`index + 1`) belongs to the same document and same section (or the hit
        // is short) and the merged passage stays within 1,550 chars, stitch them into one unbroken
        // passage so multi-chunk conclusions are never severed.
        let mut consumed_neighbors: HashSet<(String, usize)> = HashSet::new();
        for hit in hits.iter_mut().take(2) {
            if hit.content.chars().count() >= 1300 {
                continue;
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
                    if merged.chars().count() <= 1550 {
                        hit.content = merged;
                        consumed_neighbors.insert((hit.doc_id.clone(), next_idx));
                    }
                }
            }
        }
        if !consumed_neighbors.is_empty() {
            hits.retain(|h| !consumed_neighbors.contains(&(h.doc_id.clone(), h.chunk_index)));
        }

        if is_overview_or_author_query(q) && !hits.iter().any(|h| h.chunk_index == 0) {
            let mut covers: Vec<RagHit> = pool
                .iter()
                .filter(|c| c.index == 0)
                .take(2)
                .map(|c| RagHit {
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
                })
                .collect();
            if !covers.is_empty() {
                for h in hits {
                    if !covers
                        .iter()
                        .any(|c| c.doc_id == h.doc_id && c.chunk_index == h.chunk_index)
                    {
                        covers.push(h);
                    }
                }
                covers.truncate(k);
                hits = covers;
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

fn rank_chunks_bm25_trigram(pool: &[&StoredChunk], query: &str, limit: usize) -> Vec<RagHit> {
    let q_terms = tokenize_terms(query);
    let q_trigrams = char_trigrams(query);
    let n_docs = pool.len() as f32;

    let mut doc_terms: Vec<HashMap<String, usize>> = Vec::with_capacity(pool.len());
    let mut doc_lens: Vec<usize> = Vec::with_capacity(pool.len());
    let mut df: HashMap<String, usize> = HashMap::new();

    for ch in pool {
        let mut combined = String::with_capacity(ch.text.len() + ch.filename.len() + ch.section_title.len() + 4);
        combined.push_str(&ch.filename);
        combined.push(' ');
        combined.push_str(&ch.section_title);
        combined.push(' ');
        combined.push_str(&ch.text);
        let terms = tokenize_terms(&combined);
        doc_lens.push(terms.len().max(1));
        let mut tf: HashMap<String, usize> = HashMap::new();
        for t in terms {
            *tf.entry(t).or_insert(0) += 1;
        }
        for k in tf.keys() {
            *df.entry(k.clone()).or_insert(0) += 1;
        }
        doc_terms.push(tf);
    }

    let avg_dl = (doc_lens.iter().sum::<usize>() as f32 / n_docs).max(1.0);
    let k1 = 1.5f32;
    let b = 0.75f32;

    let mut scored: Vec<(usize, f32, f32, f32)> = Vec::with_capacity(pool.len());
    for (idx, ch) in pool.iter().enumerate() {
        let tf_map = &doc_terms[idx];
        let dl = doc_lens[idx] as f32;
        let mut bm25 = 0.0f32;
        for qt in &q_terms {
            if let Some(&tf) = tf_map.get(qt) {
                let d_freq = *df.get(qt).unwrap_or(&1) as f32;
                let idf = ((n_docs - d_freq + 0.5) / (d_freq + 0.5) + 1.0).ln().max(0.05);
                let tf_f = tf as f32;
                bm25 += idf * (tf_f * (k1 + 1.0)) / (tf_f + k1 * (1.0 - b + b * (dl / avg_dl)));
            }
        }
        let sem = if q_trigrams.is_empty() {
            0.0
        } else {
            let d_tri = char_trigrams(&ch.text);
            let overlap = q_trigrams.iter().filter(|g| d_tri.contains(*g)).count();
            overlap as f32 / q_trigrams.len() as f32
        };
        let norm_bm25 = bm25 / (bm25 + 2.0);
        let combined = 0.72 * norm_bm25 + 0.28 * sem;
        if combined > 0.02 {
            scored.push((idx, combined, bm25, sem));
        }
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(limit);

    scored
        .into_iter()
        .map(|(idx, score, lexical, semantic)| {
            let ch = pool[idx];
            RagHit {
                doc_id: ch.doc_id.clone(),
                project_id: ch.project_id.clone(),
                filename: ch.filename.clone(),
                rel_path: ch.rel_path.clone(),
                section_title: ch.section_title.clone(),
                chunk_index: ch.index,
                content: ch.text.clone(),
                score,
                lexical_score: lexical,
                semantic_score: semantic,
            }
        })
        .collect()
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
}
