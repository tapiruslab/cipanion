//! Enterprise Governance Pack: Multi-Key RBAC, Per-Key Rate & Token Quotas, and Tamper-Evident
//! Chained SHA-256 JSONL Audit Logging.
//!
//! Designed for corporate, government, healthcare, and financial deployments requiring:
//! - Role-based access control (`admin`, `inference`, `readonly`)
//! - Constant-time API key authentication with model allowlists
//! - Sliding-window RPM rate limits and daily token budgets per API key
//! - Cryptographically hash-chained JSONL audit logs (`prev_hash` -> `entry_hash`) verifiable
//!   offline for PDPA, ISO 27001, SOC 2, and HIPAA compliance.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::rag::sha256_hex;

/// Enterprise RBAC permission tier assigned to an API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ApiRole {
    /// Read-only status, model listing, health, and Prometheus telemetry.
    ReadOnly = 1,
    /// Inference (`/v1/chat/completions`, `/v1/embeddings`, `/v1/messages`, `/api/chat`, `/v1/memory/*`).
    Inference = 2,
    /// Full operational control (load/unload/delete/pull models, sleep consolidation, governance).
    Admin = 3,
}

impl ApiRole {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "admin" | "owner" | "root" => Self::Admin,
            "readonly" | "read_only" | "read-only" | "viewer" | "metrics" => Self::ReadOnly,
            _ => Self::Inference,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "readonly",
            Self::Inference => "inference",
            Self::Admin => "admin",
        }
    }
}

/// Declarative access rule for a single enterprise API key.
#[derive(Debug, Clone)]
pub struct ApiKeyRule {
    pub id: String,
    pub key: String,
    pub role: ApiRole,
    /// Optional maximum requests per rolling 60-second window.
    pub rpm_limit: Option<u32>,
    /// Optional maximum total tokens (prompt + completion) per UTC day.
    pub daily_token_budget: Option<u64>,
    /// Optional list of permitted model name substrings (empty = all models allowed).
    pub allowed_models: Vec<String>,
}

/// Authenticated principal returned after passing RBAC + rate/quota verification.
#[derive(Debug, Clone)]
pub struct AuthPrincipal {
    pub key_id: String,
    pub role: ApiRole,
}

/// Reason why a request was denied by [`RbacAuthorizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthDenial {
    Unauthorized(&'static str),
    Forbidden(String),
    RateLimited(String),
    QuotaExceeded(String),
}

impl AuthDenial {
    pub fn http_status(&self) -> (u16, &'static str) {
        match self {
            Self::Unauthorized(_) => (401, "Unauthorized"),
            Self::Forbidden(_) => (403, "Forbidden"),
            Self::RateLimited(_) | Self::QuotaExceeded(_) => (429, "Too Many Requests"),
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Unauthorized(m) => m,
            Self::Forbidden(m) | Self::RateLimited(m) | Self::QuotaExceeded(m) => m.as_str(),
        }
    }
}

struct KeyUsageState {
    recent_requests: VecDeque<Instant>,
    utc_day: u64,
    daily_tokens_used: u64,
    total_requests: u64,
}

impl Default for KeyUsageState {
    fn default() -> Self {
        Self {
            recent_requests: VecDeque::new(),
            utc_day: current_utc_day(),
            daily_tokens_used: 0,
            total_requests: 0,
        }
    }
}

/// Multi-key RBAC authorizer with sliding-window RPM rate limiter and daily token budget tracker.
pub struct RbacAuthorizer {
    rules: Vec<ApiKeyRule>,
    usage: Mutex<HashMap<String, KeyUsageState>>,
}

impl RbacAuthorizer {
    /// Creates an open (no-auth) authorizer when neither `--api-key` nor `--rbac-file` is set.
    pub fn open() -> Self {
        Self {
            rules: Vec::new(),
            usage: Mutex::new(HashMap::new()),
        }
    }

    /// Creates an authorizer from explicit rules.
    pub fn from_rules(rules: Vec<ApiKeyRule>) -> Self {
        Self {
            rules,
            usage: Mutex::new(HashMap::new()),
        }
    }

    /// Creates a backwards-compatible single-key Admin authorizer (`--api-key`).
    pub fn single_admin_key(key: String) -> Self {
        Self::from_rules(vec![ApiKeyRule {
            id: "default-admin".to_owned(),
            key,
            role: ApiRole::Admin,
            rpm_limit: None,
            daily_token_budget: None,
            allowed_models: Vec::new(),
        }])
    }

    /// Loads RBAC rules from a JSON file of format:
    /// `{ "keys": [ { "id": "finance-bot", "key": "sk-...", "role": "inference", "rpm_limit": 60, "daily_token_budget": 500000, "allowed_models": ["qwen3"] } ] }`.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let raw = fs::read_to_string(path.as_ref()).map_err(|e| {
            RuntimeError::Http(format!(
                "failed to read RBAC policy file `{}`: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let doc = parse_json(raw)?;
        let arr = doc
            .get("keys")
            .and_then(JsonValue::as_array)
            .or_else(|| doc.as_array())
            .ok_or_else(|| {
                RuntimeError::Http("RBAC JSON must contain a `keys` array".to_owned())
            })?;
        let mut rules = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let Some(key) = item
                .get("key")
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let id = item
                .get("id")
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("key-{}", idx + 1));
            let role = item
                .get("role")
                .and_then(JsonValue::as_str)
                .map(ApiRole::from_str_lossy)
                .unwrap_or(ApiRole::Inference);
            let rpm_limit = item
                .get("rpm_limit")
                .and_then(JsonValue::as_u64)
                .map(|v| v.min(u32::MAX as u64) as u32);
            let daily_token_budget = item.get("daily_token_budget").and_then(JsonValue::as_u64);
            let allowed_models = item
                .get("allowed_models")
                .and_then(JsonValue::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.trim().to_ascii_lowercase()))
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            rules.push(ApiKeyRule {
                id,
                key: key.to_owned(),
                role,
                rpm_limit,
                daily_token_budget,
                allowed_models,
            });
        }
        Ok(Self::from_rules(rules))
    }

    pub fn is_enabled(&self) -> bool {
        !self.rules.is_empty()
    }

    /// Authenticates `token`, verifies role >= `required_role`, enforces model allowlist,
    /// sliding-window RPM rate limit, and daily token budget.
    pub fn authorize(
        &self,
        token: Option<&str>,
        required_role: ApiRole,
        requested_model: Option<&str>,
    ) -> std::result::Result<AuthPrincipal, AuthDenial> {
        if self.rules.is_empty() {
            return Ok(AuthPrincipal {
                key_id: "anonymous".to_owned(),
                role: ApiRole::Admin,
            });
        }
        let Some(tok) = token.filter(|s| !s.is_empty()) else {
            return Err(AuthDenial::Unauthorized(
                "missing API key (provide Authorization: Bearer or x-api-key)",
            ));
        };

        let mut matched: Option<&ApiKeyRule> = None;
        for rule in &self.rules {
            if constant_time_eq(tok.as_bytes(), rule.key.as_bytes()) {
                matched = Some(rule);
            }
        }
        let Some(rule) = matched else {
            return Err(AuthDenial::Unauthorized("invalid API key"));
        };

        if rule.role < required_role {
            return Err(AuthDenial::Forbidden(format!(
                "key `{}` (role `{}`) lacks required role `{}`",
                rule.id,
                rule.role.as_str(),
                required_role.as_str()
            )));
        }

        if let Some(model) = requested_model.map(str::trim).filter(|s| !s.is_empty())
            && !rule.allowed_models.is_empty()
        {
            let ml = model.to_ascii_lowercase();
            let allowed = rule
                .allowed_models
                .iter()
                .any(|pat| pat == "*" || ml.contains(pat) || pat.contains(&ml));
            if !allowed {
                return Err(AuthDenial::Forbidden(format!(
                    "key `{}` is not permitted to access model `{model}`",
                    rule.id
                )));
            }
        }

        let mut usage_map = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        let state = usage_map.entry(rule.id.clone()).or_default();
        let today = current_utc_day();
        if state.utc_day != today {
            state.utc_day = today;
            state.daily_tokens_used = 0;
        }

        let now = Instant::now();
        while let Some(&front) = state.recent_requests.front() {
            if now.duration_since(front).as_secs() >= 60 {
                state.recent_requests.pop_front();
            } else {
                break;
            }
        }

        if let Some(rpm) = rule.rpm_limit
            && state.recent_requests.len() >= rpm as usize
        {
            return Err(AuthDenial::RateLimited(format!(
                "rate limit exceeded for key `{}` ({rpm} requests/min)",
                rule.id
            )));
        }

        if let Some(budget) = rule.daily_token_budget
            && state.daily_tokens_used >= budget
        {
            return Err(AuthDenial::QuotaExceeded(format!(
                "daily token budget exceeded for key `{}` ({}/{budget} tokens)",
                rule.id, state.daily_tokens_used
            )));
        }

        state.recent_requests.push_back(now);
        state.total_requests += 1;

        Ok(AuthPrincipal {
            key_id: rule.id.clone(),
            role: rule.role,
        })
    }

    /// Charges `tokens` (prompt + completion) against `key_id`'s daily token quota.
    pub fn record_token_usage(&self, key_id: &str, tokens: u64) {
        if self.rules.is_empty() || tokens == 0 {
            return;
        }
        let mut usage_map = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        let state = usage_map.entry(key_id.to_owned()).or_default();
        let today = current_utc_day();
        if state.utc_day != today {
            state.utc_day = today;
            state.daily_tokens_used = 0;
        }
        state.daily_tokens_used = state.daily_tokens_used.saturating_add(tokens);
    }

    /// Renders sanitized RBAC policy & live quota status JSON (never leaks raw API keys).
    pub fn format_status_json(&self) -> String {
        let usage_map = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let today = current_utc_day();
        let mut items = Vec::with_capacity(self.rules.len());
        for r in &self.rules {
            let (rpm_used, daily_used, total_reqs) = usage_map
                .get(&r.id)
                .map(|s| {
                    let rpm = s
                        .recent_requests
                        .iter()
                        .filter(|t| now.duration_since(**t).as_secs() < 60)
                        .count();
                    let daily = if s.utc_day == today {
                        s.daily_tokens_used
                    } else {
                        0
                    };
                    (rpm, daily, s.total_requests)
                })
                .unwrap_or((0, 0, 0));
            let rpm_lim = r
                .rpm_limit
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".to_owned());
            let tok_lim = r
                .daily_token_budget
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".to_owned());
            items.push(format!(
                r#"{{"id":{},"role":{},"rpm_used":{rpm_used},"rpm_limit":{rpm_lim},"daily_tokens_used":{daily_used},"daily_token_budget":{tok_lim},"total_requests":{total_reqs}}}"#,
                json_string(&r.id),
                json_string(r.role.as_str()),
            ));
        }
        format!(
            r#"{{"rbac_enabled":{},"key_count":{},"keys":[{}]}}"#,
            !self.rules.is_empty(),
            self.rules.len(),
            items.join(",")
        )
    }
}

/// Determines the minimum [`ApiRole`] required for an HTTP `(method, path)` pair.
pub fn required_role_for_route(method: &str, path: &str) -> Option<ApiRole> {
    if matches!(
        path,
        "/api/models/load"
            | "/api/models/unload"
            | "/api/models/offload"
            | "/api/models/download"
            | "/api/models/download/cancel"
            | "/api/delete"
            | "/api/pull"
            | "/api/create"
            | "/api/copy"
            | "/api/cache/clear"
            | "/api/cache/save"
            | "/api/cache/load"
            | "/api/tap/load"
            | "/v1/memory/sleep"
            | "/api/studio/memory/sleep"
            | "/v1/admin/governance"
            | "/v1/admin/audit/verify"
            | "/api/system/update"
            | "/api/system/agents/connect"
            | "/api/system/autotune"
    ) {
        return Some(ApiRole::Admin);
    }
    if method != "GET" && path == "/api/mcp/servers" {
        return Some(ApiRole::Admin);
    }
    if method == "DELETE" && path.starts_with("/v1/memory/") {
        return Some(ApiRole::Admin);
    }
    if matches!(
        path,
        "/v1/models"
            | "/metrics"
            | "/api/tags"
            | "/api/ps"
            | "/api/show"
            | "/api/version"
            | "/api/tap/status"
            | "/api/mcp/servers"
            | "/api/system/advisor"
            | "/api/audio/status"
    ) {
        return Some(ApiRole::ReadOnly);
    }
    if path.starts_with("/v1/")
        || matches!(
            path,
            "/api/chat"
                | "/api/generate"
                | "/api/generation/stop"
                | "/api/stop"
                | "/api/embed"
                | "/api/embeddings"
                | "/api/systemone"
                | "/systemone"
                | "/mcp"
                | "/api/mcp/call"
                | "/api/audio/transcribe"
                | "/api/studio/extract-document"
                | "/api/studio/rag/ingest"
        )
    {
        return Some(ApiRole::Inference);
    }
    None
}

/// Structured audit record persisted by [`AuditLogger`].
#[derive(Debug, Clone)]
pub struct AuditEvent {
    pub key_id: String,
    pub role: String,
    pub client_ip: String,
    pub method: String,
    pub path: String,
    pub model: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub latency_ms: u64,
    pub status: u16,
}

/// Result of offline tamper verification on a hash-chained JSONL audit log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditVerifyReport {
    pub valid: bool,
    pub entries_checked: usize,
    pub first_corrupt_line: Option<usize>,
    pub head_hash: String,
}

struct AuditChainState {
    seq: u64,
    prev_hash: String,
}

/// Append-only cryptographically hash-chained JSONL audit logger (`prev_hash` -> `entry_hash`).
pub struct AuditLogger {
    path: PathBuf,
    state: Mutex<AuditChainState>,
}

const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

impl AuditLogger {
    /// Opens or creates a hash-chained JSONL audit log, resuming from the last valid entry hash.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let pb = path.as_ref().to_path_buf();
        if let Some(parent) = pb.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut seq = 0u64;
        let mut prev_hash = GENESIS_HASH.to_owned();
        if pb.exists()
            && let Ok(file) = fs::File::open(&pb)
        {
            for line in BufReader::new(file).lines().map_while(std::result::Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(val) = parse_json(trimmed) {
                    if let Some(s) = val.get("seq").and_then(JsonValue::as_u64) {
                        seq = s;
                    }
                    if let Some(h) = val.get("entry_hash").and_then(JsonValue::as_str) {
                        prev_hash = h.to_owned();
                    }
                }
            }
        }
        Ok(Self {
            path: pb,
            state: Mutex::new(AuditChainState { seq, prev_hash }),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends one tamper-evident hash-chained JSONL audit record and flushes to disk.
    pub fn record(&self, ev: &AuditEvent) -> Result<String> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let seq = st.seq + 1;
        let ts_ms = now_ms();
        let canonical = format!(
            "{seq}|{ts_ms}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            ev.key_id,
            ev.role,
            ev.client_ip,
            ev.method,
            ev.path,
            ev.model,
            ev.prompt_tokens,
            ev.completion_tokens,
            ev.latency_ms,
            ev.status,
            st.prev_hash
        );
        let entry_hash = sha256_hex(canonical.as_bytes());
        let line = format!(
            "{{\"seq\":{seq},\"ts_ms\":{ts_ms},\"key_id\":{},\"role\":{},\"client_ip\":{},\"method\":{},\"path\":{},\"model\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"latency_ms\":{},\"status\":{},\"prev_hash\":{},\"entry_hash\":{}}}\n",
            json_string(&ev.key_id),
            json_string(&ev.role),
            json_string(&ev.client_ip),
            json_string(&ev.method),
            json_string(&ev.path),
            json_string(&ev.model),
            ev.prompt_tokens,
            ev.completion_tokens,
            ev.latency_ms,
            ev.status,
            json_string(&st.prev_hash),
            json_string(&entry_hash),
        );

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(line.as_bytes())?;
        file.flush()?;

        st.seq = seq;
        st.prev_hash = entry_hash.clone();
        Ok(entry_hash)
    }
}

/// Verifies the entire SHA-256 hash chain of an audit JSONL file from genesis to head.
pub fn verify_audit_log_chain<P: AsRef<Path>>(path: P) -> Result<AuditVerifyReport> {
    let file = fs::File::open(path.as_ref())?;
    let mut expected_prev = GENESIS_HASH.to_owned();
    let mut checked = 0usize;

    for (idx, line_res) in BufReader::new(file).lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let Ok(val) = parse_json(trimmed) else {
            return Ok(AuditVerifyReport {
                valid: false,
                entries_checked: checked,
                first_corrupt_line: Some(line_no),
                head_hash: expected_prev,
            });
        };
        let seq = val.get("seq").and_then(JsonValue::as_u64).unwrap_or(0);
        let ts_ms = val.get("ts_ms").and_then(JsonValue::as_u64).unwrap_or(0);
        let key_id = val.get("key_id").and_then(JsonValue::as_str).unwrap_or("");
        let role = val.get("role").and_then(JsonValue::as_str).unwrap_or("");
        let client_ip = val
            .get("client_ip")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let method = val.get("method").and_then(JsonValue::as_str).unwrap_or("");
        let rpath = val.get("path").and_then(JsonValue::as_str).unwrap_or("");
        let model = val.get("model").and_then(JsonValue::as_str).unwrap_or("");
        let pt = val
            .get("prompt_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let ct = val
            .get("completion_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let lat = val
            .get("latency_ms")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let status = val.get("status").and_then(JsonValue::as_u64).unwrap_or(0);
        let prev_hash = val
            .get("prev_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let entry_hash = val
            .get("entry_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("");

        if prev_hash != expected_prev {
            return Ok(AuditVerifyReport {
                valid: false,
                entries_checked: checked,
                first_corrupt_line: Some(line_no),
                head_hash: expected_prev,
            });
        }
        let canonical = format!(
            "{seq}|{ts_ms}|{key_id}|{role}|{client_ip}|{method}|{rpath}|{model}|{pt}|{ct}|{lat}|{status}|{prev_hash}"
        );
        let recomputed = sha256_hex(canonical.as_bytes());
        if recomputed != entry_hash {
            return Ok(AuditVerifyReport {
                valid: false,
                entries_checked: checked,
                first_corrupt_line: Some(line_no),
                head_hash: expected_prev,
            });
        }
        expected_prev = entry_hash.to_owned();
        checked += 1;
    }

    Ok(AuditVerifyReport {
        valid: true,
        entries_checked: checked,
        first_corrupt_line: None,
        head_hash: expected_prev,
    })
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn current_utc_day() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() / 86_400)
        .unwrap_or(0)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rbac_enforces_roles_model_allowlist_rpm_and_token_budget() {
        let auth = RbacAuthorizer::from_json_str(
            r#"{
                "keys": [
                    { "id": "ops", "key": "sk-admin", "role": "admin" },
                    {
                        "id": "eng",
                        "key": "sk-eng",
                        "role": "inference",
                        "rpm_limit": 2,
                        "daily_token_budget": 100,
                        "allowed_models": ["qwen3"]
                    },
                    { "id": "prom", "key": "sk-ro", "role": "readonly" }
                ]
            }"#,
        )
        .unwrap();

        // Readonly cannot run inference
        assert!(matches!(
            auth.authorize(Some("sk-ro"), ApiRole::Inference, None),
            Err(AuthDenial::Forbidden(_))
        ));
        assert!(auth.authorize(Some("sk-ro"), ApiRole::ReadOnly, None).is_ok());

        // Inference cannot call admin endpoints or disallowed models
        assert!(matches!(
            auth.authorize(Some("sk-eng"), ApiRole::Admin, None),
            Err(AuthDenial::Forbidden(_))
        ));
        assert!(matches!(
            auth.authorize(Some("sk-eng"), ApiRole::Inference, Some("llama4")),
            Err(AuthDenial::Forbidden(_))
        ));

        // Permitted model succeeds up to RPM=2 then rate-limits
        assert!(auth.authorize(Some("sk-eng"), ApiRole::Inference, Some("qwen3-8b")).is_ok());
        assert!(auth.authorize(Some("sk-eng"), ApiRole::Inference, Some("qwen3-8b")).is_ok());
        assert!(matches!(
            auth.authorize(Some("sk-eng"), ApiRole::Inference, Some("qwen3-8b")),
            Err(AuthDenial::RateLimited(_))
        ));

        // Token budget exhaustion
        let auth2 = RbacAuthorizer::from_rules(vec![ApiKeyRule {
            id: "budget-key".to_owned(),
            key: "sk-b".to_owned(),
            role: ApiRole::Inference,
            rpm_limit: None,
            daily_token_budget: Some(50),
            allowed_models: Vec::new(),
        }]);
        assert!(auth2.authorize(Some("sk-b"), ApiRole::Inference, None).is_ok());
        auth2.record_token_usage("budget-key", 50);
        assert!(matches!(
            auth2.authorize(Some("sk-b"), ApiRole::Inference, None),
            Err(AuthDenial::QuotaExceeded(_))
        ));
    }

    #[test]
    fn audit_logger_hash_chain_detects_tampering() {
        let p = std::env::temp_dir().join(format!(
            "cipanion_audit_test_{}.jsonl",
            std::process::id()
        ));
        let _ = fs::remove_file(&p);

        let logger = AuditLogger::open(&p).unwrap();
        logger
            .record(&AuditEvent {
                key_id: "ops".to_owned(),
                role: "admin".to_owned(),
                client_ip: "127.0.0.1".to_owned(),
                method: "POST".to_owned(),
                path: "/v1/chat/completions".to_owned(),
                model: "qwen3-8b".to_owned(),
                prompt_tokens: 120,
                completion_tokens: 45,
                latency_ms: 310,
                status: 200,
            })
            .unwrap();
        logger
            .record(&AuditEvent {
                key_id: "eng".to_owned(),
                role: "inference".to_owned(),
                client_ip: "10.0.0.5".to_owned(),
                method: "POST".to_owned(),
                path: "/v1/embeddings".to_owned(),
                model: "gemma-embed".to_owned(),
                prompt_tokens: 32,
                completion_tokens: 0,
                latency_ms: 14,
                status: 200,
            })
            .unwrap();

        let ok_rep = verify_audit_log_chain(&p).unwrap();
        assert!(ok_rep.valid);
        assert_eq!(ok_rep.entries_checked, 2);

        // Tamper with line 1 token count and verify detection!
        let contents = fs::read_to_string(&p).unwrap().replace("120", "999");
        fs::write(&p, contents).unwrap();
        let bad_rep = verify_audit_log_chain(&p).unwrap();
        assert!(!bad_rep.valid);
        assert_eq!(bad_rep.first_corrupt_line, Some(1));

        let _ = fs::remove_file(&p);
    }
}
