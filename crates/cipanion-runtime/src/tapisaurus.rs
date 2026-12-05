//! Zero-dependency **TapisaurusDB v0.2.0+** Remote HTTP/1.1 Backend for Cipanion.
//!
//! Connects `cipanion serve`, `cipanion ui`, and `cipanion-studio` to a shared team/enterprise
//! **TapisaurusDB** cluster over pure-Rust `std::net::TcpStream` (zero external Cargo crates):
//!
//! - [`TapisaurusClientConfig`]: Configures endpoint URL, optional Bearer JWT / API key, tenant
//!   collection prefix, and socket timeouts (`--tapisaurus-url`, `--tapisaurus-token`, or env vars
//!   `CIPANION_TAPISAURUS_URL` / `CIPANION_TAPISAURUS_TOKEN`).
//! - [`TapisaurusRemoteMemoryBank`]: Implements [`StudioMemoryBackend`] over TapisaurusDB
//!   collections (`/v1/collections/{ns}_memory_bank/documents`) + native HNSW vector search
//!   (`/v1/vector/*`), preserving full revision lineage, scoping, and conflict resolution.
//! - [`TapisaurusRemoteProjectRagStore`]: Implements [`StudioProjectRagBackend`] over TapisaurusDB
//!   collections (`_studio_projects`, `_studio_docs`, `_studio_chunks`) + per-project native
//!   TapisaurusDB HNSW vector indexes (`/v1/vector/*`) fused with BM25 lexical scoring via RRF.

use std::collections::{HashMap, HashSet};
use std::env;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::emeans::{
    DEFAULT_EMEANS_DIMS, EMEANS_IVF_THRESHOLD, EMeansConfig, EMeansIndex,
    extract_cluster_keywords, hash_embed_text,
};
use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::memory_bank::{
    DEFAULT_MEMORY_SCOPE, StudioMemoryBackend, StudioMemoryItem, normalize_scope,
    rank_memory_candidates,
};
use crate::rag::{
    DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS, FolderSyncReport, IngestReport,
    RagChunkRecord, RagClusterSummary, RagHit, RagProgressReporter, RagTopicCluster, StudioDocument,
    StudioProject, StudioProjectRagBackend, chunk_document, chunked_content_hash, clean_excerpt,
    compute_phrase_proximity_boost, generate_studio_id, is_attribution_metadata_chunk,
    is_cross_script_hash_mismatch, is_global_corpus_overview_query, is_overview_or_author_query,
    is_readable_grounding_text, merge_adjacent_chunk_text, normalize_unicode_term,
    rerank_rag_hits_mmr, scan_folder_grounding_files, sha256_hex, tokenize_bm25_terms,
    unix_timestamp_secs,
};

const DEFAULT_TIMEOUT_SECS: u64 = 15;
const DEFAULT_NAMESPACE: &str = "cipanion";
const PAGE_LIMIT: usize = 500;
const MAX_HTTP_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// Connection configuration for a remote **TapisaurusDB** cluster.
#[derive(Debug, Clone)]
pub struct TapisaurusClientConfig {
    /// Base HTTP URL of the TapisaurusDB server (e.g. `http://127.0.0.1:27018`).
    pub base_url: String,
    /// Optional Bearer JWT or API key sent as `Authorization: Bearer <token>`.
    pub token: Option<String>,
    /// Collection & vector-index namespace prefix (default `"cipanion"`).
    pub namespace: String,
    /// Socket connect / read / write timeout (default 15 seconds).
    pub timeout: Duration,
}

impl TapisaurusClientConfig {
    /// Creates a new configuration targeting `base_url` with default namespace & timeout.
    pub fn new(base_url: impl Into<String>, token: Option<String>) -> Self {
        let trimmed = base_url.into().trim().trim_end_matches('/').to_owned();
        Self {
            base_url: trimmed,
            token: token.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty()),
            namespace: DEFAULT_NAMESPACE.to_owned(),
            timeout: Duration::from_secs(DEFAULT_TIMEOUT_SECS),
        }
    }

    /// Reads TapisaurusDB connection settings from environment variables:
    /// - `CIPANION_TAPISAURUS_URL` (required to activate remote mode)
    /// - `CIPANION_TAPISAURUS_TOKEN` (or fallback `CIPANION_TAPISAURUS_API_KEY`)
    /// - `CIPANION_TAPISAURUS_NAMESPACE` (optional prefix, default `"cipanion"`)
    pub fn from_env() -> Option<Self> {
        let raw_url = env::var("CIPANION_TAPISAURUS_URL").ok()?;
        let url = raw_url.trim();
        if url.is_empty() {
            return None;
        }
        let token = env::var("CIPANION_TAPISAURUS_TOKEN")
            .ok()
            .or_else(|| env::var("CIPANION_TAPISAURUS_API_KEY").ok())
            .map(|t| t.trim().to_owned())
            .filter(|t| !t.is_empty());
        let mut cfg = Self::new(url, token);
        if let Ok(ns) = env::var("CIPANION_TAPISAURUS_NAMESPACE") {
            let clean = sanitize_ident(&ns);
            if !clean.is_empty() {
                cfg.namespace = clean;
            }
        }
        Some(cfg)
    }

    /// Validates that `base_url` uses supported `http://` scheme and has a valid host.
    pub fn validate(&self) -> Result<()> {
        parse_http_url(&self.base_url).map(|_| ())
    }
}

#[derive(Debug, Clone)]
struct ParsedHttpUrl {
    host: String,
    port: u16,
    host_header: String,
    base_path: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if trimmed.starts_with("https://") {
        return Err(RuntimeError::Http(
            "TapisaurusDB zero-dependency client supports http:// directly; for TLS/HTTPS, terminate TLS via a local reverse proxy (e.g., Caddy/Nginx/Tailscale) or point to an http:// endpoint".to_owned(),
        ));
    } else {
        return Err(RuntimeError::Http(format!(
            "invalid TapisaurusDB URL `{raw}`: expected http://host:port"
        )));
    };

    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(RuntimeError::Http(format!(
            "invalid TapisaurusDB URL `{raw}`: missing host"
        )));
    }

    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let close = bracketed.find(']').ok_or_else(|| {
            RuntimeError::Http(format!("invalid IPv6 host in TapisaurusDB URL `{raw}`"))
        })?;
        let h = &bracketed[..close];
        let after = &bracketed[close + 1..];
        let p = if let Some(p_str) = after.strip_prefix(':') {
            p_str.parse::<u16>().map_err(|_| {
                RuntimeError::Http(format!("invalid port in TapisaurusDB URL `{raw}`"))
            })?
        } else {
            80
        };
        (h.to_owned(), p)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let p = p_str.parse::<u16>().map_err(|_| {
            RuntimeError::Http(format!("invalid port in TapisaurusDB URL `{raw}`"))
        })?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), 80)
    };

    if host.is_empty() {
        return Err(RuntimeError::Http(format!(
            "invalid TapisaurusDB URL `{raw}`: empty host"
        )));
    }

    let host_header = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };

    Ok(ParsedHttpUrl {
        host,
        port,
        host_header,
        base_path: path_part.trim_end_matches('/').to_owned(),
    })
}

/// Low-level pure-Rust HTTP/1.1 client speaking the verified **TapisaurusDB v0.2.0** REST API.
#[derive(Debug)]
pub struct TapisaurusHttpClient {
    config: TapisaurusClientConfig,
    endpoint: ParsedHttpUrl,
    token: Mutex<Option<String>>,
    ready_vector_indexes: Mutex<HashSet<String>>,
}

impl TapisaurusHttpClient {
    /// Creates a new validated client for the configured TapisaurusDB endpoint.
    pub fn new(config: TapisaurusClientConfig) -> Result<Self> {
        let endpoint = parse_http_url(&config.base_url)?;
        let token = config.token.clone();
        Ok(Self {
            config,
            endpoint,
            token: Mutex::new(token),
            ready_vector_indexes: Mutex::new(HashSet::new()),
        })
    }

    /// Returns the configured base URL.
    pub fn base_url(&self) -> &str {
        &self.config.base_url
    }

    /// Returns the configured collection/index namespace prefix.
    pub fn namespace(&self) -> &str {
        &self.config.namespace
    }

    /// Updates the active Bearer token (e.g. after calling [`Self::login`]).
    pub fn set_token(&self, token: Option<String>) {
        if let Ok(mut guard) = self.token.lock() {
            *guard = token.map(|t| t.trim().to_owned()).filter(|t| !t.is_empty());
        }
    }

    /// Probes `GET /v1/health` on the remote TapisaurusDB server.
    pub fn health_check(&self) -> Result<String> {
        let (status, body) = self.request("GET", "/v1/health", None)?;
        if !(200..300).contains(&status) {
            return Err(RuntimeError::Http(format!(
                "TapisaurusDB health check failed (HTTP {status}): {}",
                extract_error_msg(&body)
            )));
        }
        Ok(body)
    }

    /// Authenticates via `POST /v1/auth/login` and stores the returned JWT for subsequent requests.
    pub fn login(&self, username: &str, password: &str) -> Result<String> {
        let payload = format!(
            "{{\"username\":{},\"password\":{}}}",
            json_string(username),
            json_string(password)
        );
        let data = self.request_json("POST", "/v1/auth/login", Some(&payload))?;
        let token = data
            .get("token")
            .and_then(JsonValue::as_str)
            .or_else(|| data.get("access_token").and_then(JsonValue::as_str))
            .ok_or_else(|| {
                RuntimeError::Http("TapisaurusDB login response missing JWT token".to_owned())
            })?
            .to_owned();
        self.set_token(Some(token.clone()));
        Ok(token)
    }

    /// Lists all documents in a TapisaurusDB collection via paginated
    /// `GET /v1/collections/{collection}/documents?limit=500&offset=N`.
    pub fn list_documents(&self, collection: &str) -> Result<Vec<JsonValue>> {
        let mut all = Vec::new();
        let mut offset = 0usize;
        let enc_col = percent_encode_segment(collection);
        loop {
            let path = format!(
                "/v1/collections/{enc_col}/documents?limit={PAGE_LIMIT}&offset={offset}"
            );
            let (status, body) = self.request("GET", &path, None)?;
            if status == 404 {
                break;
            }
            if !(200..300).contains(&status) {
                return Err(RuntimeError::Http(format!(
                    "TapisaurusDB list `{collection}` failed (HTTP {status}): {}",
                    extract_error_msg(&body)
                )));
            }
            let data = unwrap_tapisaurus_envelope(&body)?;
            let page = data
                .as_array()
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let count = page.len();
            all.extend(page);
            if count < PAGE_LIMIT {
                break;
            }
            offset += count;
        }
        Ok(all)
    }

    /// Inserts a new document via `POST /v1/collections/{collection}/documents`.
    pub fn insert_document(&self, collection: &str, json_body: &str) -> Result<String> {
        let enc_col = percent_encode_segment(collection);
        let path = format!("/v1/collections/{enc_col}/documents");
        let data = self.request_json("POST", &path, Some(json_body))?;
        Ok(data
            .get("id")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned())
    }

    /// Upserts/replaces a document by `_id` via `PUT /v1/collections/{collection}/documents/{id}`.
    pub fn put_document(&self, collection: &str, id: &str, json_body: &str) -> Result<()> {
        let enc_col = percent_encode_segment(collection);
        let enc_id = percent_encode_segment(id);
        let path = format!("/v1/collections/{enc_col}/documents/{enc_id}");
        let _ = self.request_json("PUT", &path, Some(json_body))?;
        Ok(())
    }

    /// Deletes a document by `_id` via `DELETE /v1/collections/{collection}/documents/{id}`.
    pub fn delete_document(&self, collection: &str, id: &str) -> Result<bool> {
        let enc_col = percent_encode_segment(collection);
        let enc_id = percent_encode_segment(id);
        let path = format!("/v1/collections/{enc_col}/documents/{enc_id}");
        let (status, body) = self.request("DELETE", &path, None)?;
        if status == 404 {
            return Ok(false);
        }
        if !(200..300).contains(&status) {
            return Err(RuntimeError::Http(format!(
                "TapisaurusDB delete `{collection}/{id}` failed (HTTP {status}): {}",
                extract_error_msg(&body)
            )));
        }
        let _ = unwrap_tapisaurus_envelope(&body)?;
        Ok(true)
    }

    /// Ensures a native TapisaurusDB HNSW vector index exists (`POST /v1/vector/index`).
    pub fn ensure_vector_index(&self, index_name: &str, dimensions: usize) -> Result<()> {
        if let Ok(guard) = self.ready_vector_indexes.lock()
            && guard.contains(index_name)
        {
            return Ok(());
        }
        let body = format!(
            "{{\"name\":{},\"dimensions\":{dimensions},\"metric\":\"cosine\",\"quantization\":\"scalar8\"}}",
            json_string(index_name)
        );
        let (status, resp) = self.request("POST", "/v1/vector/index", Some(&body))?;
        if (200..300).contains(&status) || status == 409 {
            if let Ok(mut guard) = self.ready_vector_indexes.lock() {
                guard.insert(index_name.to_owned());
            }
            return Ok(());
        }
        Err(RuntimeError::Http(format!(
            "TapisaurusDB create vector index `{index_name}` failed (HTTP {status}): {}",
            extract_error_msg(&resp)
        )))
    }

    /// Inserts or replaces a vector in a TapisaurusDB vector index (`POST /v1/vector/insert`).
    pub fn upsert_vector(&self, index_name: &str, id: &str, vector: &[f32]) -> Result<()> {
        self.ensure_vector_index(index_name, vector.len())?;
        let payload = format!(
            "{{\"index_name\":{},\"id\":{},\"vector\":{}}}",
            json_string(index_name),
            json_string(id),
            format_f32_json_array(vector)
        );
        let (status, resp) = self.request("POST", "/v1/vector/insert", Some(&payload))?;
        if (200..300).contains(&status) {
            return Ok(());
        }
        // TapisaurusDB rejects duplicate IDs with 400; delete then re-insert for clean upsert semantics.
        if status == 400 && resp.contains("already exists") {
            let _ = self.delete_vector(index_name, id);
            let (status2, resp2) = self.request("POST", "/v1/vector/insert", Some(&payload))?;
            if (200..300).contains(&status2) {
                return Ok(());
            }
            return Err(RuntimeError::Http(format!(
                "TapisaurusDB vector upsert `{index_name}/{id}` failed (HTTP {status2}): {}",
                extract_error_msg(&resp2)
            )));
        }
        Err(RuntimeError::Http(format!(
            "TapisaurusDB vector insert `{index_name}/{id}` failed (HTTP {status}): {}",
            extract_error_msg(&resp)
        )))
    }

    /// Searches a TapisaurusDB native HNSW vector index (`POST /v1/vector/search`).
    /// Returns `(id, similarity_score)` pairs sorted by descending score.
    pub fn search_vector(
        &self,
        index_name: &str,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<(String, f32)>> {
        let payload = format!(
            "{{\"index_name\":{},\"query\":{},\"top_k\":{}}}",
            json_string(index_name),
            format_f32_json_array(query),
            top_k.max(1)
        );
        let (status, resp) = self.request("POST", "/v1/vector/search", Some(&payload))?;
        if status == 404 {
            return Ok(Vec::new());
        }
        if !(200..300).contains(&status) {
            return Err(RuntimeError::Http(format!(
                "TapisaurusDB vector search `{index_name}` failed (HTTP {status}): {}",
                extract_error_msg(&resp)
            )));
        }
        let data = unwrap_tapisaurus_envelope(&resp)?;
        let results = data
            .get("results")
            .and_then(JsonValue::as_array)
            .unwrap_or(&[]);
        let mut out = Vec::with_capacity(results.len());
        for item in results {
            if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                let score = item
                    .get("score")
                    .and_then(JsonValue::as_f64)
                    .map(|v| v as f32)
                    .unwrap_or_else(|| {
                        let d = item
                            .get("distance")
                            .and_then(JsonValue::as_f64)
                            .unwrap_or(1.0) as f32;
                        (1.0 - d).clamp(0.0, 1.0)
                    });
                out.push((id.to_owned(), score));
            }
        }
        Ok(out)
    }

    /// Deletes a single vector entry (`DELETE /v1/vector/{index_name}/{id}`).
    pub fn delete_vector(&self, index_name: &str, id: &str) -> Result<bool> {
        let enc_idx = percent_encode_segment(index_name);
        let enc_id = percent_encode_segment(id);
        let path = format!("/v1/vector/{enc_idx}/{enc_id}");
        let (status, _) = self.request("DELETE", &path, None)?;
        Ok((200..300).contains(&status))
    }

    /// Drops an entire TapisaurusDB vector index (`DELETE /v1/vector/index/{index_name}`).
    pub fn drop_vector_index(&self, index_name: &str) -> Result<bool> {
        if let Ok(mut guard) = self.ready_vector_indexes.lock() {
            guard.remove(index_name);
        }
        let enc_idx = percent_encode_segment(index_name);
        let path = format!("/v1/vector/index/{enc_idx}");
        let (status, _) = self.request("DELETE", &path, None)?;
        Ok((200..300).contains(&status))
    }

    fn request_json(&self, method: &str, path: &str, body: Option<&str>) -> Result<JsonValue> {
        let (status, resp) = self.request(method, path, body)?;
        if !(200..300).contains(&status) {
            return Err(RuntimeError::Http(format!(
                "TapisaurusDB {method} {path} failed (HTTP {status}): {}",
                extract_error_msg(&resp)
            )));
        }
        unwrap_tapisaurus_envelope(&resp)
    }

    fn request(&self, method: &str, path: &str, body: Option<&str>) -> Result<(u16, String)> {
        let full_path = if self.endpoint.base_path.is_empty() {
            path.to_owned()
        } else {
            format!("{}{}", self.endpoint.base_path, path)
        };

        let addr_str = format!("{}:{}", self.endpoint.host, self.endpoint.port);
        let addrs: Vec<_> = addr_str
            .to_socket_addrs()
            .map_err(|e| {
                RuntimeError::Http(format!("TapisaurusDB DNS resolution failed for `{addr_str}`: {e}"))
            })?
            .collect();
        let first_addr = addrs.first().copied().ok_or_else(|| {
            RuntimeError::Http(format!("TapisaurusDB resolved zero addresses for `{addr_str}`"))
        })?;

        let mut stream = TcpStream::connect_timeout(&first_addr, self.config.timeout).map_err(|e| {
            RuntimeError::Http(format!(
                "TapisaurusDB connection to `{}` failed: {e}",
                self.config.base_url
            ))
        })?;
        let _ = stream.set_read_timeout(Some(self.config.timeout));
        let _ = stream.set_write_timeout(Some(self.config.timeout));

        let mut req = String::with_capacity(256 + body.map_or(0, str::len));
        req.push_str(method);
        req.push(' ');
        req.push_str(&full_path);
        req.push_str(" HTTP/1.1\r\nHost: ");
        req.push_str(&self.endpoint.host_header);
        req.push_str("\r\nAccept: application/json\r\nConnection: close\r\n");

        if let Ok(guard) = self.token.lock()
            && let Some(ref tok) = *guard
        {
            req.push_str("Authorization: Bearer ");
            req.push_str(tok);
            req.push_str("\r\n");
        }
        if let Some(b) = body {
            req.push_str("Content-Type: application/json\r\nContent-Length: ");
            req.push_str(&b.len().to_string());
            req.push_str("\r\n\r\n");
            req.push_str(b);
        } else {
            req.push_str("\r\n");
        }

        stream.write_all(req.as_bytes()).map_err(|e| {
            RuntimeError::Http(format!("TapisaurusDB write request failed: {e}"))
        })?;
        let _ = stream.flush();

        let mut raw = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if raw.len() + n > MAX_HTTP_RESPONSE_BYTES {
                        return Err(RuntimeError::Http(
                            "TapisaurusDB HTTP response exceeded 32 MiB limit".to_owned(),
                        ));
                    }
                    raw.extend_from_slice(&buf[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(RuntimeError::Http(format!(
                        "TapisaurusDB read response failed: {e}"
                    )));
                }
            }
        }

        parse_http_response(&raw)
    }
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, String)> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| RuntimeError::Http("malformed HTTP response from TapisaurusDB".to_owned()))?;
    let header_str = String::from_utf8_lossy(&raw[..header_end]);
    let mut lines = header_str.lines();
    let status_line = lines.next().unwrap_or_default();
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            RuntimeError::Http(format!(
                "invalid HTTP status line from TapisaurusDB: `{status_line}`"
            ))
        })?;

    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("transfer-encoding")
            && v.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
    }

    let body_bytes = &raw[header_end + 4..];
    let decoded = if is_chunked {
        decode_chunked_body(body_bytes)?
    } else {
        body_bytes.to_vec()
    };
    Ok((status, String::from_utf8_lossy(&decoded).into_owned()))
}

fn decode_chunked_body(mut input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(crlf) = input.windows(2).position(|w| w == b"\r\n") {
        let size_line = std::str::from_utf8(&input[..crlf])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_line, 16).map_err(|_| {
            RuntimeError::Http(format!("invalid HTTP chunk size from TapisaurusDB: `{size_line}`"))
        })?;
        input = &input[crlf + 2..];
        if chunk_len == 0 {
            break;
        }
        if input.len() < chunk_len {
            out.extend_from_slice(input);
            break;
        }
        out.extend_from_slice(&input[..chunk_len]);
        input = &input[chunk_len..];
        if input.starts_with(b"\r\n") {
            input = &input[2..];
        }
    }
    Ok(out)
}

fn unwrap_tapisaurus_envelope(body: &str) -> Result<JsonValue> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(JsonValue::Null);
    }
    let val = parse_json(trimmed).map_err(|e| {
        RuntimeError::Http(format!("invalid JSON from TapisaurusDB: {e}"))
    })?;
    if let Some(success) = val.get("success").and_then(JsonValue::as_bool) {
        if !success {
            let err = val
                .get("error")
                .and_then(JsonValue::as_str)
                .unwrap_or("unknown TapisaurusDB error");
            return Err(RuntimeError::Http(format!("TapisaurusDB API error: {err}")));
        }
        return Ok(val.get("data").cloned().unwrap_or(JsonValue::Null));
    }
    Ok(val)
}

fn extract_error_msg(body: &str) -> String {
    if let Ok(val) = parse_json(body.trim())
        && let Some(err) = val.get("error").and_then(JsonValue::as_str)
    {
        return err.to_owned();
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "empty response".to_owned()
    } else {
        trimmed.chars().take(240).collect()
    }
}

fn percent_encode_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn sanitize_ident(raw: &str) -> String {
    raw.trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .take(48)
        .collect()
}

fn format_f32_json_array(vec: &[f32]) -> String {
    let mut out = String::with_capacity(vec.len() * 8 + 2);
    out.push('[');
    for (idx, &v) in vec.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        if v.is_finite() {
            out.push_str(&format!("{v:.6}"));
        } else {
            out.push_str("0.0");
        }
    }
    out.push(']');
    out
}

fn format_string_array_json(items: &[String]) -> String {
    let mut out = String::from("[");
    for (idx, s) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&json_string(s));
    }
    out.push(']');
    out
}

fn json_u64(val: &JsonValue, key: &str) -> u64 {
    val.get(key)
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_f64().map(|f| f.max(0.0) as u64))
                .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
        })
        .unwrap_or(0)
}

fn json_f32(val: &JsonValue, key: &str, default: f32) -> f32 {
    val.get(key)
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn json_opt_non_empty(val: &JsonValue, key: &str) -> Option<String> {
    val.get(key)
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

// ============================================================================
// 1. TapisaurusRemoteMemoryBank (`StudioMemoryBackend`)
// ============================================================================

/// Shared team/enterprise Memory Bank backend powered by a remote **TapisaurusDB** cluster.
///
/// Persists structured [`StudioMemoryItem`] documents in collection `<namespace>_memory_bank`
/// and maintains a 256-dim vector index `<namespace>_memory_vec` via `/v1/vector/*`.
pub struct TapisaurusRemoteMemoryBank {
    client: TapisaurusHttpClient,
    collection: String,
    vector_index: String,
    backend_label: String,
    next_id: AtomicU64,
}

impl TapisaurusRemoteMemoryBank {
    /// Connects to a remote TapisaurusDB server and seeds the monotonic ID sequence.
    pub fn connect(config: TapisaurusClientConfig) -> Result<Self> {
        let client = TapisaurusHttpClient::new(config)?;
        let ns = sanitize_ident(client.namespace());
        let prefix = if ns.is_empty() { DEFAULT_NAMESPACE } else { &ns };
        let collection = format!("{prefix}_memory_bank");
        let vector_index = format!("{prefix}_memory_vec");
        let backend_label = format!("TapisaurusDB Remote ({})", client.base_url());
        let seed_base = unix_timestamp_secs().saturating_mul(1000).max(1);
        let bank = Self {
            client,
            collection,
            vector_index,
            backend_label,
            next_id: AtomicU64::new(seed_base),
        };
        if let Ok(existing) = bank.load_all_items()
            && let Some(max_id) = existing.iter().map(|m| m.id).max()
        {
            bank.next_id.fetch_max(max_id.saturating_add(1), Ordering::Relaxed);
        }
        Ok(bank)
    }

    /// Probes remote TapisaurusDB health (`GET /v1/health`).
    pub fn health_check(&self) -> Result<String> {
        self.client.health_check()
    }

    fn alloc_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed).max(1)
    }

    fn doc_id_for(id: u64) -> String {
        format!("mem_{id}")
    }

    fn serialize_memory_item(item: &StudioMemoryItem) -> String {
        let doc_id = Self::doc_id_for(item.id);
        let entity_json = match item.entity {
            Some(ref e) => json_string(e),
            None => "null".to_owned(),
        };
        let attr_json = match item.attribute {
            Some(ref a) => json_string(a),
            None => "null".to_owned(),
        };
        let sup_json = match item.superseded_by {
            Some(s) => s.to_string(),
            None => "null".to_owned(),
        };
        let prev_json = match item.previous_content {
            Some(ref p) => json_string(p),
            None => "null".to_owned(),
        };
        format!(
            "{{\"_id\":{},\"id\":{},\"content\":{},\"importance\":{:.4},\"tags\":{},\"created_at\":{},\"scope\":{},\"topic\":{},\"entity\":{},\"attribute\":{},\"revision\":{},\"updated_at\":{},\"active\":{},\"superseded_by\":{},\"previous_content\":{}}}",
            json_string(&doc_id),
            item.id,
            json_string(&item.content),
            item.importance.clamp(0.05, 1.0),
            format_string_array_json(&item.tags),
            item.created_at,
            json_string(&normalize_scope(&item.scope)),
            json_string(&item.topic),
            entity_json,
            attr_json,
            item.revision.max(1),
            item.updated_at.max(item.created_at),
            if item.active { "true" } else { "false" },
            sup_json,
            prev_json
        )
    }

    fn parse_memory_item(val: &JsonValue) -> Option<StudioMemoryItem> {
        let content = val.get("content").and_then(JsonValue::as_str)?.to_owned();
        let id = json_u64(val, "id");
        if id == 0 {
            return None;
        }
        let importance = json_f32(val, "importance", 0.75);
        let tags: Vec<String> = val
            .get("tags")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let created_at = json_u64(val, "created_at");
        let updated_at = json_u64(val, "updated_at").max(created_at);
        let scope = normalize_scope(
            val.get("scope")
                .and_then(JsonValue::as_str)
                .unwrap_or(DEFAULT_MEMORY_SCOPE),
        );
        let topic = val
            .get("topic")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("fact")
            .to_owned();
        let entity = json_opt_non_empty(val, "entity");
        let attribute = json_opt_non_empty(val, "attribute");
        let revision = json_u64(val, "revision").max(1);
        let active = val.get("active").and_then(JsonValue::as_bool).unwrap_or(true);
        let superseded_by = val
            .get("superseded_by")
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.max(0.0) as u64)))
            .filter(|&n| n > 0);
        let previous_content = json_opt_non_empty(val, "previous_content");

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

    fn load_all_items(&self) -> Result<Vec<StudioMemoryItem>> {
        let docs = self.client.list_documents(&self.collection)?;
        let mut items: Vec<StudioMemoryItem> =
            docs.iter().filter_map(Self::parse_memory_item).collect();
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| b.id.cmp(&a.id)));
        Ok(items)
    }
}

impl StudioMemoryBackend for TapisaurusRemoteMemoryBank {
    fn backend_name(&self) -> &str {
        &self.backend_label
    }

    fn storage_path(&self) -> &str {
        self.client.base_url()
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
            .load_all_items()?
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
            return Err(RuntimeError::Http(
                "memory content cannot be empty".to_owned(),
            ));
        }
        let now = unix_timestamp_secs();
        let item = StudioMemoryItem::simple(
            0,
            trimmed.to_owned(),
            importance.clamp(0.05, 1.0),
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
        let now = unix_timestamp_secs();
        let id = if item.id > 0 {
            self.next_id
                .fetch_max(item.id.saturating_add(1), Ordering::Relaxed);
            item.id
        } else {
            self.alloc_id()
        };
        let mut stored = item.clone();
        stored.id = id;
        stored.content = trimmed.to_owned();
        stored.scope = normalize_scope(&stored.scope);
        if stored.created_at == 0 {
            stored.created_at = now;
        }
        stored.updated_at = stored.updated_at.max(now);
        stored.revision = stored.revision.max(1);

        let doc_id = Self::doc_id_for(id);
        let payload = Self::serialize_memory_item(&stored);
        self.client
            .put_document(&self.collection, &doc_id, &payload)?;

        if stored.active {
            let vec = hash_embed_text(&stored.content, DEFAULT_EMEANS_DIMS);
            let _ = self.client.upsert_vector(&self.vector_index, &doc_id, &vec);
        }
        Ok(id)
    }

    fn mark_superseded(&self, old_id: u64, new_id: u64) -> Result<bool> {
        let all = self.load_all_items()?;
        let Some(mut item) = all.into_iter().find(|m| m.id == old_id) else {
            return Ok(false);
        };
        item.active = false;
        item.superseded_by = Some(new_id);
        item.updated_at = unix_timestamp_secs();
        let doc_id = Self::doc_id_for(old_id);
        let payload = Self::serialize_memory_item(&item);
        self.client
            .put_document(&self.collection, &doc_id, &payload)?;
        let _ = self.client.delete_vector(&self.vector_index, &doc_id);
        Ok(true)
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

        // Optional remote TapisaurusDB HNSW vector boost fused with structured Memory Bank scoring.
        let q_vec = hash_embed_text(query, DEFAULT_EMEANS_DIMS);
        let remote_scores: HashMap<String, f32> = self
            .client
            .search_vector(&self.vector_index, &q_vec, (k * 4).clamp(8, 64))
            .unwrap_or_default()
            .into_iter()
            .collect();

        let now = unix_timestamp_secs();
        let mut ranked = rank_memory_candidates(query, &candidates, norm_scope.as_deref(), now, k);
        if !remote_scores.is_empty() {
            for item in &mut ranked {
                let key = Self::doc_id_for(item.id);
                if let Some(&vscore) = remote_scores.get(&key) {
                    let base = item.score.unwrap_or(0.5);
                    item.score = Some((base + vscore * 0.12).min(1.0));
                }
            }
            ranked.sort_by(|a, b| {
                b.score
                    .unwrap_or(0.0)
                    .partial_cmp(&a.score.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        Ok(ranked)
    }

    fn forget(&self, id: u64) -> Result<bool> {
        let doc_id = Self::doc_id_for(id);
        let _ = self.client.delete_vector(&self.vector_index, &doc_id);
        self.client.delete_document(&self.collection, &doc_id)
    }
}

// ============================================================================
// 2. TapisaurusRemoteProjectRagStore (`StudioProjectRagBackend`)
// ============================================================================

#[derive(Debug, Clone)]
struct RemoteChunkRecord {
    chunk_id: String,
    project_id: String,
    doc_id: String,
    filename: String,
    rel_path: String,
    section_title: String,
    chunk_index: usize,
    content: String,
}

/// Shared team/enterprise Project RAG Knowledge Base powered by a remote **TapisaurusDB** cluster.
///
/// Stores projects, documents, and chunks in TapisaurusDB collections and indexes every chunk's
/// 256-dim embedding inside a per-project native **TapisaurusDB HNSW Vector Index** (`/v1/vector/*`),
/// fusing native vector search with BM25 lexical scoring via Reciprocal Rank Fusion (RRF).
pub struct TapisaurusRemoteProjectRagStore {
    client: TapisaurusHttpClient,
    projects_col: String,
    docs_col: String,
    chunks_col: String,
    vector_prefix: String,
    backend_label: String,
}

impl TapisaurusRemoteProjectRagStore {
    /// Connects to a remote TapisaurusDB server for Project RAG storage and vector search.
    pub fn connect(config: TapisaurusClientConfig) -> Result<Self> {
        let client = TapisaurusHttpClient::new(config)?;
        let ns = sanitize_ident(client.namespace());
        let prefix = if ns.is_empty() { DEFAULT_NAMESPACE } else { &ns };
        let backend_label = format!(
            "TapisaurusDB Remote ({} | Collections + Vector RRF + E-Means)",
            client.base_url()
        );
        Ok(Self {
            projects_col: format!("{prefix}_studio_projects"),
            docs_col: format!("{prefix}_studio_docs"),
            chunks_col: format!("{prefix}_studio_chunks"),
            vector_prefix: format!("{prefix}_rag_"),
            backend_label,
            client,
        })
    }

    /// Probes remote TapisaurusDB health (`GET /v1/health`).
    pub fn health_check(&self) -> Result<String> {
        self.client.health_check()
    }

    fn vector_index_for(&self, project_id: &str) -> String {
        format!("{}{}", self.vector_prefix, sanitize_ident(project_id))
    }

    fn serialize_project(p: &StudioProject) -> String {
        let fp = match p.folder_path {
            Some(ref f) => json_string(f),
            None => "null".to_owned(),
        };
        format!(
            "{{\"_id\":{},\"id\":{},\"name\":{},\"description\":{},\"system_prompt\":{},\"folder_path\":{},\"created_at\":{},\"updated_at\":{}}}",
            json_string(&p.id),
            json_string(&p.id),
            json_string(&p.name),
            json_string(&p.description),
            json_string(&p.system_prompt),
            fp,
            p.created_at,
            p.updated_at
        )
    }

    fn parse_project(val: &JsonValue) -> Option<StudioProject> {
        let id = val
            .get("id")
            .or_else(|| val.get("_id"))
            .and_then(JsonValue::as_str)?
            .to_owned();
        let name = val.get("name").and_then(JsonValue::as_str)?.to_owned();
        Some(StudioProject {
            id,
            name,
            description: val
                .get("description")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_owned(),
            system_prompt: val
                .get("system_prompt")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_owned(),
            folder_path: json_opt_non_empty(val, "folder_path"),
            doc_count: 0,
            chunk_count: 0,
            total_bytes: 0,
            created_at: json_u64(val, "created_at"),
            updated_at: json_u64(val, "updated_at"),
        })
    }

    fn serialize_doc(d: &StudioDocument) -> String {
        let sp = match d.source_path {
            Some(ref s) => json_string(s),
            None => "null".to_owned(),
        };
        format!(
            "{{\"_id\":{},\"id\":{},\"project_id\":{},\"filename\":{},\"rel_path\":{},\"source_path\":{},\"size_bytes\":{},\"content_hash\":{},\"chunk_count\":{},\"char_count\":{},\"created_at\":{},\"updated_at\":{}}}",
            json_string(&d.id),
            json_string(&d.id),
            json_string(&d.project_id),
            json_string(&d.filename),
            json_string(&d.rel_path),
            sp,
            d.size_bytes,
            json_string(&d.content_hash),
            d.chunk_count,
            d.char_count,
            d.created_at,
            d.updated_at
        )
    }

    fn parse_doc(val: &JsonValue) -> Option<StudioDocument> {
        let id = val
            .get("id")
            .or_else(|| val.get("_id"))
            .and_then(JsonValue::as_str)?
            .to_owned();
        let project_id = val
            .get("project_id")
            .and_then(JsonValue::as_str)?
            .to_owned();
        let filename = val
            .get("filename")
            .and_then(JsonValue::as_str)?
            .to_owned();
        let rel_path = val
            .get("rel_path")
            .and_then(JsonValue::as_str)
            .unwrap_or(&filename)
            .to_owned();
        Some(StudioDocument {
            id,
            project_id,
            filename,
            rel_path,
            source_path: json_opt_non_empty(val, "source_path"),
            size_bytes: json_u64(val, "size_bytes"),
            content_hash: val
                .get("content_hash")
                .and_then(JsonValue::as_str)
                .unwrap_or_default()
                .to_owned(),
            chunk_count: json_u64(val, "chunk_count") as usize,
            char_count: json_u64(val, "char_count") as usize,
            created_at: json_u64(val, "created_at"),
            updated_at: json_u64(val, "updated_at"),
        })
    }

    fn serialize_chunk(c: &RemoteChunkRecord) -> String {
        format!(
            "{{\"_id\":{},\"chunk_id\":{},\"project_id\":{},\"doc_id\":{},\"filename\":{},\"rel_path\":{},\"section_title\":{},\"chunk_index\":{},\"content\":{}}}",
            json_string(&c.chunk_id),
            json_string(&c.chunk_id),
            json_string(&c.project_id),
            json_string(&c.doc_id),
            json_string(&c.filename),
            json_string(&c.rel_path),
            json_string(&c.section_title),
            c.chunk_index,
            json_string(&c.content)
        )
    }

    fn parse_chunk(val: &JsonValue) -> Option<RemoteChunkRecord> {
        let chunk_id = val
            .get("chunk_id")
            .or_else(|| val.get("_id"))
            .and_then(JsonValue::as_str)?
            .to_owned();
        let project_id = val
            .get("project_id")
            .and_then(JsonValue::as_str)?
            .to_owned();
        let doc_id = val.get("doc_id").and_then(JsonValue::as_str)?.to_owned();
        let filename = val
            .get("filename")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned();
        let rel_path = val
            .get("rel_path")
            .and_then(JsonValue::as_str)
            .unwrap_or(&filename)
            .to_owned();
        let section_title = val
            .get("section_title")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_owned();
        let chunk_index = json_u64(val, "chunk_index") as usize;
        let content = val.get("content").and_then(JsonValue::as_str)?.to_owned();
        Some(RemoteChunkRecord {
            chunk_id,
            project_id,
            doc_id,
            filename,
            rel_path,
            section_title,
            chunk_index,
            content,
        })
    }

    fn load_project(&self, id: &str) -> Result<Option<StudioProject>> {
        let projects = self.list_projects()?;
        Ok(projects.into_iter().find(|p| p.id == id))
    }

    fn load_project_chunks(&self, project_id: &str) -> Result<Vec<RemoteChunkRecord>> {
        let all = self.client.list_documents(&self.chunks_col)?;
        let mut chunks: Vec<RemoteChunkRecord> = all
            .iter()
            .filter_map(Self::parse_chunk)
            .filter(|c| c.project_id == project_id)
            .collect();
        chunks.sort_by(|a, b| {
            a.rel_path
                .cmp(&b.rel_path)
                .then_with(|| a.chunk_index.cmp(&b.chunk_index))
        });
        Ok(chunks)
    }
}

impl StudioProjectRagBackend for TapisaurusRemoteProjectRagStore {
    fn backend_name(&self) -> &str {
        &self.backend_label
    }

    fn storage_path(&self) -> &str {
        self.client.base_url()
    }

    fn list_projects(&self) -> Result<Vec<StudioProject>> {
        let proj_raw = self.client.list_documents(&self.projects_col)?;
        let doc_raw = self.client.list_documents(&self.docs_col)?;

        let mut stats: HashMap<String, (usize, usize, u64)> = HashMap::new();
        for d in doc_raw.iter().filter_map(Self::parse_doc) {
            let e = stats.entry(d.project_id).or_insert((0, 0, 0));
            e.0 += 1;
            e.1 += d.chunk_count;
            e.2 = e.2.saturating_add(d.size_bytes);
        }

        let mut projects: Vec<StudioProject> = proj_raw
            .iter()
            .filter_map(Self::parse_project)
            .map(|mut p| {
                let (dc, cc, tb) = stats.get(&p.id).copied().unwrap_or((0, 0, 0));
                p.doc_count = dc;
                p.chunk_count = cc;
                p.total_bytes = tb;
                p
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
        let payload = Self::serialize_project(&proj);
        self.client
            .put_document(&self.projects_col, &proj.id, &payload)?;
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
        let mut proj = self
            .load_project(id)?
            .ok_or_else(|| RuntimeError::Http(format!("project not found: {id}")))?;
        proj.name = clean_name.to_owned();
        proj.description = description.trim().to_owned();
        proj.system_prompt = system_prompt.trim().to_owned();
        proj.folder_path = folder_path
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        proj.updated_at = unix_timestamp_secs();
        let payload = Self::serialize_project(&proj);
        self.client
            .put_document(&self.projects_col, &proj.id, &payload)?;
        Ok(proj)
    }

    fn delete_project(&self, id: &str) -> Result<bool> {
        if self.load_project(id)?.is_none() {
            return Ok(false);
        }
        for c in self.load_project_chunks(id)? {
            let _ = self.client.delete_document(&self.chunks_col, &c.chunk_id);
        }
        for d in self.list_documents(id)? {
            let _ = self.client.delete_document(&self.docs_col, &d.id);
        }
        let _ = self.client.drop_vector_index(&self.vector_index_for(id));
        self.client.delete_document(&self.projects_col, id)
    }

    fn list_documents(&self, project_id: &str) -> Result<Vec<StudioDocument>> {
        let raw = self.client.list_documents(&self.docs_col)?;
        let mut docs: Vec<StudioDocument> = raw
            .iter()
            .filter_map(Self::parse_doc)
            .filter(|d| d.project_id == project_id)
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
        let mut proj = self
            .load_project(project_id)?
            .ok_or_else(|| RuntimeError::Http(format!("project not found: {project_id}")))?;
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

        for old in existing_docs.iter().filter(|d| d.rel_path == clean_rel) {
            let _ = self.delete_document(project_id, &old.id);
        }

        on_progress(
            "chunking",
            &format!("Semantic chunking {clean_name}..."),
            0,
            1,
            65,
        );
        let chunks = chunk_document(content, DEFAULT_CHUNK_MAX_CHARS, DEFAULT_CHUNK_OVERLAP_CHARS);
        if chunks.is_empty() {
            return Err(RuntimeError::Http(
                "document contains no indexable text content".to_owned(),
            ));
        }
        let total_chunks = chunks.len();
        let now = unix_timestamp_secs();
        let doc_id = generate_studio_id("doc");
        let vec_idx = self.vector_index_for(project_id);

        for (i, ch) in chunks.iter().enumerate() {
            let chunk_id = format!("{doc_id}_{}", ch.index);
            let rec = RemoteChunkRecord {
                chunk_id: chunk_id.clone(),
                project_id: project_id.to_owned(),
                doc_id: doc_id.clone(),
                filename: clean_name.to_owned(),
                rel_path: clean_rel.to_owned(),
                section_title: ch.section_title.clone(),
                chunk_index: ch.index,
                content: ch.text.clone(),
            };
            let payload = Self::serialize_chunk(&rec);
            self.client
                .put_document(&self.chunks_col, &chunk_id, &payload)?;

            let embed_input = if ch.section_title.is_empty() {
                format!("{clean_rel}\n{}", ch.text)
            } else {
                format!("{clean_rel} — {}\n{}", ch.section_title, ch.text)
            };
            let vec = hash_embed_text(&embed_input, DEFAULT_EMEANS_DIMS);
            let _ = self.client.upsert_vector(&vec_idx, &chunk_id, &vec);

            if i % 16 == 0 || i + 1 == total_chunks {
                let pct = 70 + (((i + 1) * 28) / total_chunks.max(1)).min(28) as u8;
                on_progress(
                    "indexing",
                    &format!("Indexing to TapisaurusDB ({}/{total_chunks} chunks)...", i + 1),
                    i + 1,
                    total_chunks,
                    pct,
                );
            }
        }

        let doc = StudioDocument {
            id: doc_id.clone(),
            project_id: project_id.to_owned(),
            filename: clean_name.to_owned(),
            rel_path: clean_rel.to_owned(),
            source_path: source_path
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            size_bytes: content.len() as u64,
            content_hash: hash,
            chunk_count: total_chunks,
            char_count: content.chars().count(),
            created_at: now,
            updated_at: now,
        };
        let doc_payload = Self::serialize_doc(&doc);
        self.client
            .put_document(&self.docs_col, &doc.id, &doc_payload)?;

        proj.updated_at = now;
        let proj_payload = Self::serialize_project(&proj);
        let _ = self
            .client
            .put_document(&self.projects_col, &proj.id, &proj_payload);

        on_progress(
            "done",
            &format!("Indexed {total_chunks} chunks into TapisaurusDB"),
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
        let vec_idx = self.vector_index_for(project_id);
        for c in self
            .load_project_chunks(project_id)?
            .into_iter()
            .filter(|c| c.doc_id == doc_id)
        {
            let _ = self.client.delete_vector(&vec_idx, &c.chunk_id);
            let _ = self.client.delete_document(&self.chunks_col, &c.chunk_id);
        }
        self.client.delete_document(&self.docs_col, doc_id)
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
            .load_project(project_id)?
            .ok_or_else(|| RuntimeError::Http(format!("project not found: {project_id}")))?;
        let folder_path = project.folder_path.ok_or_else(|| {
            RuntimeError::Http("project has no linked local folder_path".to_owned())
        })?;

        on_progress("scanning", "Scanning linked folder...", 0, 1, 10);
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
        let chunks = self.load_project_chunks(project_id)?;
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        // Cross-document overview synthesis via E-Means medoids.
        if is_global_corpus_overview_query(q) && doc_ids.is_none() && chunks.len() >= 4 {
            let vectors: Vec<Vec<f32>> = chunks
                .iter()
                .map(|c| hash_embed_text(&c.content, DEFAULT_EMEANS_DIMS))
                .collect();
            let emeans = EMeansIndex::fit(&vectors, EMeansConfig::default());
            let medoids = emeans.medoids_by_cluster_size();
            if medoids.len() >= 2 {
                let mut overview_hits = Vec::with_capacity(k);
                for (cid, size, idx) in medoids.into_iter().take(k) {
                    if let Some(c) = chunks.get(idx) {
                        let sec_label = if c.section_title.is_empty() {
                            format!("Topic Cluster #{} ({size} chunks)", cid + 1)
                        } else {
                            format!("{} • Cluster #{} ({size} chunks)", c.section_title, cid + 1)
                        };
                        overview_hits.push(RagHit {
                            doc_id: c.doc_id.clone(),
                            project_id: project_id.to_owned(),
                            filename: c.filename.clone(),
                            rel_path: c.rel_path.clone(),
                            section_title: sec_label,
                            chunk_index: c.chunk_index,
                            content: c.content.clone(),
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

        let allowed_docs: Option<HashSet<&str>> =
            doc_ids.map(|ids| ids.iter().map(String::as_str).collect());

        // 1. Native TapisaurusDB HNSW Vector Search (`/v1/vector/search`).
        let q_vec = hash_embed_text(q, DEFAULT_EMEANS_DIMS);
        let vec_idx = self.vector_index_for(project_id);
        let remote_vec_hits = self
            .client
            .search_vector(&vec_idx, &q_vec, (k * 6).clamp(16, 96))
            .unwrap_or_default();
        let remote_vec_rank: HashMap<String, (usize, f32)> = remote_vec_hits
            .into_iter()
            .enumerate()
            .map(|(rank, (id, score))| (id, (rank, score)))
            .collect();

        // 2. Field-weighted BM25F lexical scoring (global script-aware tokenization + stemming) + cosine fallback.
        let q_tokens = tokenize_bm25_terms(q);
        let n_docs = chunks.len().max(1) as f32;
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut doc_tf_maps: Vec<(HashMap<String, f32>, f32)> = Vec::with_capacity(chunks.len());
        let mut total_len = 0.0f32;
        for c in &chunks {
            let mut tf_map: HashMap<String, f32> = HashMap::new();
            let mut dl = 0.0f32;
            for t in tokenize_bm25_terms(&c.filename) {
                *tf_map.entry(t).or_insert(0.0) += 3.0;
                dl += 1.5;
            }
            if !c.section_title.is_empty() {
                for t in tokenize_bm25_terms(&c.section_title) {
                    *tf_map.entry(t).or_insert(0.0) += 2.2;
                    dl += 1.2;
                }
            }
            for t in tokenize_bm25_terms(&c.content) {
                *tf_map.entry(t).or_insert(0.0) += 1.0;
                dl += 1.0;
            }
            let dl_safe = dl.max(1.0);
            total_len += dl_safe;
            for key in tf_map.keys() {
                *df.entry(key.clone()).or_insert(0) += 1;
            }
            doc_tf_maps.push((tf_map, dl_safe));
        }
        let avgdl = (total_len / n_docs).max(1.0);

        let mut lexical_ranked: Vec<(usize, f32)> = Vec::new();
        let mut semantic_scores: Vec<f32> = vec![0.0; chunks.len()];

        for (idx, c) in chunks.iter().enumerate() {
            if let Some(ref allow) = allowed_docs
                && !allow.contains(c.doc_id.as_str())
            {
                continue;
            }
            if !is_readable_grounding_text(&c.content) {
                continue;
            }

            let bm25 = compute_bm25(&q_tokens, &doc_tf_maps[idx].0, doc_tf_maps[idx].1, &df, n_docs, avgdl);
            if is_cross_script_hash_mismatch(q, &c.content) && bm25 <= 0.0 {
                continue;
            }
            if bm25 > 0.0 {
                lexical_ranked.push((idx, bm25));
            }
            let sem = if let Some(&(_, r_score)) = remote_vec_rank.get(&c.chunk_id) {
                r_score
            } else {
                let c_vec = hash_embed_text(&c.content, DEFAULT_EMEANS_DIMS);
                cosine_sim(&q_vec, &c_vec)
            };
            semantic_scores[idx] = sem;
        }

        lexical_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let lex_rank_map: HashMap<usize, (usize, f32)> = lexical_ranked
            .into_iter()
            .enumerate()
            .map(|(rank, (idx, score))| (idx, (rank, score)))
            .collect();

        // 3. Reciprocal Rank Fusion (RRF) + phrase/proximity boost + MMR diversity reranking.
        let mut hits: Vec<RagHit> = Vec::new();
        for (idx, c) in chunks.iter().enumerate() {
            if let Some(ref allow) = allowed_docs
                && !allow.contains(c.doc_id.as_str())
            {
                continue;
            }
            if !is_readable_grounding_text(&c.content) {
                continue;
            }
            let lex = lex_rank_map.get(&idx).copied();
            let lex_score = lex.map(|(_, s)| s).unwrap_or(0.0);
            let sem_score = semantic_scores[idx];
            if lex_score <= 0.0 && sem_score < 0.55 {
                continue;
            }

            let lex_rrf = lex
                .map(|(r, _)| 0.58 / (20.0 + r as f32 + 1.0))
                .unwrap_or(0.0);
            let vec_rrf = remote_vec_rank
                .get(&c.chunk_id)
                .map(|&(r, _)| 0.42 / (20.0 + r as f32 + 1.0))
                .unwrap_or_else(|| if sem_score >= 0.55 { sem_score * 0.02 } else { 0.0 });
            let prox = compute_phrase_proximity_boost(q, &c.content);
            let combined = lex_rrf + vec_rrf + (lex_score.min(12.0) * 0.012) + (prox * 0.04);

            hits.push(RagHit {
                doc_id: c.doc_id.clone(),
                project_id: project_id.to_owned(),
                filename: c.filename.clone(),
                rel_path: c.rel_path.clone(),
                section_title: c.section_title.clone(),
                chunk_index: c.chunk_index,
                content: c.content.clone(),
                score: combined,
                lexical_score: lex_score,
                semantic_score: sem_score,
            });
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate((k * 3).clamp(k, 36));
        let mut hits = rerank_rag_hits_mmr(hits, k, 0.72);

        // Bidirectional Neighbor expansion (`idx - 1` and `idx + 1`) for top 2 hits.
        let mut consumed: HashSet<(String, usize)> = HashSet::new();
        for hit in hits.iter_mut().take(2) {
            if hit.content.chars().count() >= 1300 {
                continue;
            }
            if let Some(prev_idx) = hit.chunk_index.checked_sub(1)
                && let Some(pe) = chunks
                    .iter()
                    .find(|c| c.doc_id == hit.doc_id && c.chunk_index == prev_idx)
            {
                let same_sec = !hit.section_title.is_empty() && hit.section_title == pe.section_title;
                if same_sec {
                    let merged = merge_adjacent_chunk_text(&pe.content, &hit.content);
                    if merged.chars().count() <= 1650 {
                        hit.content = merged;
                        consumed.insert((hit.doc_id.clone(), prev_idx));
                    }
                }
            }
            let next_idx = hit.chunk_index + 1;
            if let Some(ne) = chunks
                .iter()
                .find(|c| c.doc_id == hit.doc_id && c.chunk_index == next_idx)
            {
                let same_sec = !hit.section_title.is_empty() && hit.section_title == ne.section_title;
                if same_sec || hit.content.chars().count() < 650 {
                    let merged = merge_adjacent_chunk_text(&hit.content, &ne.content);
                    if merged.chars().count() <= 1650 {
                        hit.content = merged;
                        consumed.insert((hit.doc_id.clone(), next_idx));
                    }
                }
            }
        }
        if !consumed.is_empty() {
            hits.retain(|h| !consumed.contains(&(h.doc_id.clone(), h.chunk_index)));
        }

        // Cover & attribution metadata injection for author/title/summary/license queries.
        if is_overview_or_author_query(q) {
            let q_terms = tokenize_bm25_terms(q);
            let mut attr_cands: Vec<(usize, &_)> = chunks
                .iter()
                .filter(|c| {
                    allowed_docs
                        .as_ref()
                        .is_none_or(|allow| allow.contains(c.doc_id.as_str()))
                        && is_attribution_metadata_chunk(&c.filename, &c.section_title, &c.content)
                })
                .map(|c| {
                    let hay = normalize_unicode_term(&format!(
                        "{} {} {}",
                        c.filename, c.section_title, c.content
                    ));
                    let ov = q_terms.iter().filter(|t| hay.contains(t.as_str())).count();
                    (ov, c)
                })
                .collect();
            attr_cands.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.rel_path.cmp(&b.1.rel_path))
                    .then_with(|| a.1.chunk_index.cmp(&b.1.chunk_index))
            });

            let mut prioritized: Vec<RagHit> = Vec::new();
            for (_, c) in attr_cands.into_iter().take(2) {
                if !hits
                    .iter()
                    .any(|h| h.doc_id == c.doc_id && h.chunk_index == c.chunk_index)
                {
                    prioritized.push(RagHit {
                        doc_id: c.doc_id.clone(),
                        project_id: project_id.to_owned(),
                        filename: c.filename.clone(),
                        rel_path: c.rel_path.clone(),
                        section_title: if c.section_title.is_empty() {
                            "Metadata & Attribution".to_owned()
                        } else {
                            c.section_title.clone()
                        },
                        chunk_index: c.chunk_index,
                        content: c.content.clone(),
                        score: 0.94,
                        lexical_score: 0.0,
                        semantic_score: 0.94,
                    });
                }
            }

            if !hits.iter().any(|h| h.chunk_index == 0) && prioritized.len() < 2 {
                let need = 2 - prioritized.len();
                let cover_hits: Vec<RagHit> = chunks
                    .iter()
                    .filter(|c| c.chunk_index == 0)
                    .filter(|c| {
                        allowed_docs
                            .as_ref()
                            .is_none_or(|allow| allow.contains(c.doc_id.as_str()))
                    })
                    .take(need)
                    .filter(|c| {
                        !hits
                            .iter()
                            .any(|h| h.doc_id == c.doc_id && h.chunk_index == 0)
                            && !prioritized
                                .iter()
                                .any(|p| p.doc_id == c.doc_id && p.chunk_index == 0)
                    })
                    .map(|c| RagHit {
                        doc_id: c.doc_id.clone(),
                        project_id: project_id.to_owned(),
                        filename: c.filename.clone(),
                        rel_path: c.rel_path.clone(),
                        section_title: c.section_title.clone(),
                        chunk_index: 0,
                        content: c.content.clone(),
                        score: 0.90,
                        lexical_score: 0.0,
                        semantic_score: 0.90,
                    })
                    .collect();
                prioritized.extend(cover_hits);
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
                return Ok(prioritized);
            }
        }

        Ok(hits)
    }

    fn list_project_chunks(&self, project_id: &str) -> Result<Vec<RagChunkRecord>> {
        let chunks = self.load_project_chunks(project_id)?;
        Ok(chunks
            .into_iter()
            .map(|c| RagChunkRecord {
                doc_id: c.doc_id,
                filename: c.filename,
                rel_path: c.rel_path,
                section_title: c.section_title,
                chunk_index: c.chunk_index,
                content_hash: sha256_hex(c.content.as_bytes()),
                content: c.content,
            })
            .collect())
    }

    fn cluster_project(
        &self,
        project_id: &str,
        max_clusters: Option<usize>,
    ) -> Result<RagClusterSummary> {
        let chunks = self.load_project_chunks(project_id)?;
        let total_chunks = chunks.len();
        if total_chunks == 0 {
            return Ok(RagClusterSummary {
                project_id: project_id.to_owned(),
                algorithm: "TapisaurusDB Remote Vector + E-Means".to_owned(),
                total_chunks: 0,
                cluster_count: 0,
                epochs: 0.0,
                fit_ms: 0,
                revived_clusters: 0,
                ivf_active: false,
                clusters: Vec::new(),
            });
        }

        let vectors: Vec<Vec<f32>> = chunks
            .iter()
            .map(|c| hash_embed_text(&c.content, DEFAULT_EMEANS_DIMS))
            .collect();
        let cfg = EMeansConfig {
            k: max_clusters,
            ..EMeansConfig::default()
        };
        let index = EMeansIndex::fit(&vectors, cfg);
        let mut clusters = Vec::new();
        for (cid, size, medoid_idx) in index.medoids_by_cluster_size() {
            let member_texts: Vec<&str> = index.inverted_lists[cid]
                .iter()
                .take(48)
                .filter_map(|&si| chunks.get(si))
                .map(|c| c.content.as_str())
                .collect();
            let keywords = extract_cluster_keywords(&member_texts, 5);
            let (rep_doc, rep_sec, rep_excerpt) = match chunks.get(medoid_idx) {
                Some(c) => (
                    c.rel_path.clone(),
                    c.section_title.clone(),
                    clean_excerpt(&c.content, 180),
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
            algorithm: "TapisaurusDB Remote Vector + E-Means".to_owned(),
            total_chunks,
            cluster_count: clusters.len(),
            epochs: index.epochs_run,
            fit_ms: index.fit_ms,
            revived_clusters: index.revived_clusters,
            ivf_active: total_chunks >= EMEANS_IVF_THRESHOLD,
            clusters,
        })
    }
}

fn compute_bm25(
    query_tokens: &[String],
    tf_map: &HashMap<String, f32>,
    dl: f32,
    df: &HashMap<String, usize>,
    n_docs: f32,
    avgdl: f32,
) -> f32 {
    if query_tokens.is_empty() || tf_map.is_empty() {
        return 0.0;
    }
    let k1 = 1.5f32;
    let b = 0.75f32;
    let mut score = 0.0f32;
    let seen_q: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();
    for q in seen_q {
        let Some(&tf_f) = tf_map.get(q) else {
            continue;
        };
        let n_q = *df.get(q).unwrap_or(&0) as f32;
        let idf = ((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0).ln().max(0.01);
        let denom = tf_f + k1 * (1.0 - b + b * (dl / avgdl));
        score += idf * (tf_f * (k1 + 1.0)) / denom.max(1e-6);
    }
    score
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-8 {
        (dot / denom).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_bank::{CandidateFact, consolidate_facts};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    #[derive(Default)]
    struct MockTapisaurusState {
        required_token: Option<String>,
        collections: HashMap<String, HashMap<String, String>>,
        vectors: HashMap<String, HashMap<String, Vec<f32>>>,
        vector_search_calls: usize,
        dropped_vector_indexes: Vec<String>,
    }

    struct MockTapisaurusServer {
        base_url: String,
        state: Arc<Mutex<MockTapisaurusState>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockTapisaurusServer {
        fn start(required_token: Option<&str>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            listener.set_nonblocking(true).unwrap();

            let state = Arc::new(Mutex::new(MockTapisaurusState {
                required_token: required_token.map(str::to_owned),
                ..Default::default()
            }));
            let shutdown = Arc::new(AtomicBool::new(false));

            let srv_state = Arc::clone(&state);
            let srv_stop = Arc::clone(&shutdown);
            let handle = thread::spawn(move || {
                while !srv_stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            handle_mock_conn(&mut stream, &srv_state);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                base_url: format!("http://127.0.0.1:{port}"),
                state,
                shutdown,
                handle: Some(handle),
            }
        }
    }

    impl Drop for MockTapisaurusServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            let _ = TcpStream::connect(self.base_url.trim_start_matches("http://"));
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn handle_mock_conn(stream: &mut TcpStream, state: &Arc<Mutex<MockTapisaurusState>>) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let mut expected_total: Option<usize> = None;

        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    raw.extend_from_slice(&buf[..n]);
                    if expected_total.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let hdr = String::from_utf8_lossy(&raw[..pos]);
                        let cl = hdr
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.trim()
                                    .eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())?
                            })
                            .unwrap_or(0);
                        expected_total = Some(pos + 4 + cl);
                    }
                    if let Some(tot) = expected_total
                        && raw.len() >= tot
                    {
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            return;
        };
        let hdr = String::from_utf8_lossy(&raw[..pos]).into_owned();
        let body = String::from_utf8_lossy(&raw[pos + 4..]).into_owned();
        let mut lines = hdr.lines();
        let first = lines.next().unwrap_or_default();
        let mut parts = first.split_whitespace();
        let method = parts.next().unwrap_or("GET");
        let target = parts.next().unwrap_or("/");
        let auth = lines
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim()
                    .eq_ignore_ascii_case("authorization")
                    .then(|| v.trim().to_owned())
            });

        let (path, query) = target.split_once('?').unwrap_or((target, ""));

        if path == "/v1/health" {
            send_mock_json(stream, 200, r#"{"success":true,"data":{"status":"ok","engine":"tapisaurus-0.2.0"}}"#);
            return;
        }
        if path == "/v1/auth/login" && method == "POST" {
            send_mock_json(
                stream,
                200,
                r#"{"success":true,"data":{"token":"mock-jwt-token-2026"}}"#,
            );
            return;
        }

        let mut guard = state.lock().unwrap();
        if let Some(ref req_tok) = guard.required_token {
            let expected = format!("Bearer {req_tok}");
            if auth.as_deref() != Some(expected.as_str()) {
                send_mock_json(stream, 401, r#"{"success":false,"error":"unauthorized"}"#);
                return;
            }
        }

        // Collections routes: /v1/collections/{col}/documents[/{id}]
        if let Some(rest) = path.strip_prefix("/v1/collections/") {
            let segs: Vec<&str> = rest.split('/').collect();
            if segs.len() == 2 && segs[1] == "documents" && method == "GET" {
                let col = segs[0];
                let mut offset = 0usize;
                let mut limit = 500usize;
                for kv in query.split('&') {
                    if let Some((k, v)) = kv.split_once('=') {
                        if k == "offset" {
                            offset = v.parse().unwrap_or(0);
                        } else if k == "limit" {
                            limit = v.parse().unwrap_or(500);
                        }
                    }
                }
                let mut docs: Vec<String> = guard
                    .collections
                    .get(col)
                    .map(|m| m.values().cloned().collect())
                    .unwrap_or_default();
                docs.sort();
                let page: Vec<String> = docs.into_iter().skip(offset).take(limit).collect();
                let resp = format!("{{\"success\":true,\"data\":[{}]}}", page.join(","));
                send_mock_json(stream, 200, &resp);
                return;
            }
            if segs.len() == 3 && segs[1] == "documents" && method == "PUT" {
                let col = segs[0].to_owned();
                let id = segs[2].to_owned();
                guard
                    .collections
                    .entry(col)
                    .or_default()
                    .insert(id.clone(), body);
                let resp = format!("{{\"success\":true,\"data\":{{\"id\":{}}}}}", json_string(&id));
                send_mock_json(stream, 200, &resp);
                return;
            }
            if segs.len() == 3 && segs[1] == "documents" && method == "DELETE" {
                let col = segs[0];
                let id = segs[2];
                let removed = guard
                    .collections
                    .get_mut(col)
                    .and_then(|m| m.remove(id))
                    .is_some();
                if removed {
                    send_mock_json(stream, 200, r#"{"success":true,"data":{"deleted":true}}"#);
                } else {
                    send_mock_json(stream, 404, r#"{"success":false,"error":"not found"}"#);
                }
                return;
            }
        }

        // Vector routes: /v1/vector/*
        if path == "/v1/vector/index"
            && method == "POST"
            && let Ok(v) = parse_json(&body)
            && let Some(name) = v.get("name").and_then(JsonValue::as_str)
        {
            guard.vectors.entry(name.to_owned()).or_default();
            send_mock_json(stream, 201, r#"{"success":true,"data":{"status":"Ready"}}"#);
            return;
        }
        if path == "/v1/vector/insert"
            && method == "POST"
            && let Ok(v) = parse_json(&body)
            && let (Some(idx), Some(id), Some(arr)) = (
                v.get("index_name").and_then(JsonValue::as_str),
                v.get("id").and_then(JsonValue::as_str),
                v.get("vector").and_then(JsonValue::as_array),
            )
        {
            let vec: Vec<f32> = arr
                .iter()
                .filter_map(JsonValue::as_f64)
                .map(|n| n as f32)
                .collect();
            guard
                .vectors
                .entry(idx.to_owned())
                .or_default()
                .insert(id.to_owned(), vec);
            send_mock_json(stream, 200, r#"{"success":true,"data":{"inserted":true}}"#);
            return;
        }
        if path == "/v1/vector/search"
            && method == "POST"
            && let Ok(v) = parse_json(&body)
            && let (Some(idx), Some(arr)) = (
                v.get("index_name").and_then(JsonValue::as_str),
                v.get("query").and_then(JsonValue::as_array),
            )
        {
            guard.vector_search_calls += 1;
            let top_k = v.get("top_k").and_then(JsonValue::as_u64).unwrap_or(10) as usize;
            let q: Vec<f32> = arr
                .iter()
                .filter_map(JsonValue::as_f64)
                .map(|n| n as f32)
                .collect();
            let mut scored: Vec<(String, f32)> = guard
                .vectors
                .get(idx)
                .map(|m| {
                    m.iter()
                        .map(|(id, vec)| (id.clone(), cosine_sim(&q, vec)))
                        .collect()
                })
                .unwrap_or_default();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(top_k);
            let items: Vec<String> = scored
                .into_iter()
                .map(|(id, sim)| {
                    format!(
                        "{{\"id\":{},\"distance\":{:.6},\"score\":{:.6}}}",
                        json_string(&id),
                        (1.0 - sim).max(0.0),
                        sim
                    )
                })
                .collect();
            let resp = format!(
                "{{\"success\":true,\"data\":{{\"results\":[{}]}}}}",
                items.join(",")
            );
            send_mock_json(stream, 200, &resp);
            return;
        }
        if let Some(rest) = path.strip_prefix("/v1/vector/index/")
            && method == "DELETE"
        {
            guard.vectors.remove(rest);
            guard.dropped_vector_indexes.push(rest.to_owned());
            send_mock_json(stream, 200, r#"{"success":true,"data":{"dropped":true}}"#);
            return;
        }
        if let Some(rest) = path.strip_prefix("/v1/vector/")
            && method == "DELETE"
            && let Some((idx, id)) = rest.split_once('/')
        {
            if let Some(m) = guard.vectors.get_mut(idx) {
                m.remove(id);
            }
            send_mock_json(stream, 200, r#"{"success":true,"data":{"deleted":true}}"#);
            return;
        }

        send_mock_json(stream, 404, r#"{"success":false,"error":"route not found"}"#);
    }

    fn send_mock_json(stream: &mut TcpStream, status: u16, body: &str) {
        let reason = match status {
            200 => "OK",
            201 => "Created",
            401 => "Unauthorized",
            404 => "Not Found",
            _ => "Error",
        };
        let resp = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
    }

    #[test]
    fn tapisaurus_http_client_auth_health_and_login() {
        let srv = MockTapisaurusServer::start(Some("mock-jwt-token-2026"));
        let client = TapisaurusHttpClient::new(TapisaurusClientConfig::new(&srv.base_url, None)).unwrap();

        let health = client.health_check().unwrap();
        assert!(health.contains("tapisaurus"));

        // Protected collection request without token must fail with 401.
        let unauth = client.list_documents("cipanion_memory_bank");
        assert!(unauth.is_err());

        // Login obtains token and unlocks authenticated requests.
        let tok = client.login("admin", "secret").unwrap();
        assert_eq!(tok, "mock-jwt-token-2026");
        let docs = client.list_documents("cipanion_memory_bank").unwrap();
        assert!(docs.is_empty());
    }

    #[test]
    fn tapisaurus_remote_memory_bank_full_lifecycle_and_conflict_resolution() {
        let srv = MockTapisaurusServer::start(Some("team-jwt-secret"));
        let cfg = TapisaurusClientConfig::new(&srv.base_url, Some("team-jwt-secret".to_owned()));
        let bank = TapisaurusRemoteMemoryBank::connect(cfg).unwrap();
        assert!(bank.backend_name().contains("TapisaurusDB Remote"));

        // Add initial fact via structured consolidation.
        let r1 = consolidate_facts(
            &bank,
            &[CandidateFact {
                content: "Team GPU server runs RTX 3050 4GB".to_owned(),
                scope: "global".to_owned(),
                topic: "hardware".to_owned(),
                entity: Some("team".to_owned()),
                attribute: Some("gpu".to_owned()),
                importance: 0.9,
                tags: vec!["gpu".to_owned()],
            }],
            "global",
        )
        .unwrap();
        assert_eq!(r1.added, 1);

        // Conflicting update supersedes old revision on TapisaurusDB cleanly.
        let r2 = consolidate_facts(
            &bank,
            &[CandidateFact {
                content: "Team GPU server upgraded to RTX 4090 24GB".to_owned(),
                scope: "global".to_owned(),
                topic: "hardware".to_owned(),
                entity: Some("team".to_owned()),
                attribute: Some("gpu".to_owned()),
                importance: 0.95,
                tags: vec!["gpu".to_owned()],
            }],
            "global",
        )
        .unwrap();
        assert_eq!(r2.updated, 1);

        let stats = bank.stats().unwrap();
        assert_eq!(stats.active_count, 1);
        assert_eq!(stats.superseded_count, 1);

        let recalled = bank.recall("what GPU does team server use?", 3).unwrap();
        assert_eq!(recalled.len(), 1);
        assert!(recalled[0].content.contains("RTX 4090"));
        assert_eq!(recalled[0].revision, 2);

        assert!(bank.forget(recalled[0].id).unwrap());
        assert!(bank.list().unwrap().is_empty());
    }

    #[test]
    fn tapisaurus_remote_project_rag_store_ingest_vector_search_and_cluster() {
        let srv = MockTapisaurusServer::start(Some("rag-jwt-secret"));
        let cfg = TapisaurusClientConfig::new(&srv.base_url, Some("rag-jwt-secret".to_owned()));
        let store = TapisaurusRemoteProjectRagStore::connect(cfg).unwrap();
        assert!(store.backend_name().contains("TapisaurusDB Remote"));

        let proj = store
            .create_project(
                "Enterprise Architecture",
                "Shared team knowledge base",
                "Answer strictly from company architecture docs.",
                None,
            )
            .unwrap();

        let rep1 = store
            .ingest_document(
                &proj.id,
                "storage.md",
                "docs/storage.md",
                None,
                "# Storage Architecture\n\nCipanion embeds TapirusDB v1.3.0 with Disk IVF-EMEANS for single-node local desktop apps and connects to TapisaurusDB v0.2.0 over HTTP REST for shared multi-user teams.\n\n# Security\n\nAll TapisaurusDB endpoints enforce RBAC roles and JWT Bearer authentication.",
            )
            .unwrap();
        assert!(!rep1.deduplicated);
        assert!(rep1.document.chunk_count >= 1);

        // Exact SHA-256 deduplication skips re-indexing unchanged doc.
        let rep2 = store
            .ingest_document(
                &proj.id,
                "storage.md",
                "docs/storage.md",
                None,
                "# Storage Architecture\n\nCipanion embeds TapirusDB v1.3.0 with Disk IVF-EMEANS for single-node local desktop apps and connects to TapisaurusDB v0.2.0 over HTTP REST for shared multi-user teams.\n\n# Security\n\nAll TapisaurusDB endpoints enforce RBAC roles and JWT Bearer authentication.",
            )
            .unwrap();
        assert!(rep2.deduplicated);

        let hits = store
            .query_project(&proj.id, "How does TapisaurusDB handle RBAC security?", 3, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().any(|h| h.content.contains("RBAC roles")));
        assert!(
            srv.state.lock().unwrap().vector_search_calls >= 1,
            "expected native TapisaurusDB /v1/vector/search to be invoked"
        );

        let summary = store.cluster_project(&proj.id, None).unwrap();
        assert_eq!(summary.algorithm, "TapisaurusDB Remote Vector + E-Means");
        assert!(summary.total_chunks >= 1);

        // Delete project cascades docs, chunks, and drops remote vector index.
        assert!(store.delete_project(&proj.id).unwrap());
        assert!(store.list_projects().unwrap().is_empty());
        assert!(
            !srv.state.lock().unwrap().dropped_vector_indexes.is_empty(),
            "expected remote TapisaurusDB vector index to be dropped on delete_project"
        );
    }
}
