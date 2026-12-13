//! Zero-dependency Universal Local & Self-Hosted AI Gateway HTTP/1.1 server supporting:
//! - **OpenAI API**: `GET /v1/models`, `POST /v1/chat/completions` (SSE + Vision + Tool Calling + JSON mode),
//!   `POST /v1/completions`, `POST /v1/embeddings`
//! - **Anthropic Messages API** (Claude Code & SDKs): `POST /v1/messages` (SSE + Vision + Tool Calling),
//!   `POST /v1/messages/count_tokens`
//! - **Ollama Native API** (VS Code, OpenCode, Open WebUI, n8n): `GET /api/version`, `GET /api/tags`,
//!   `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`, `POST /api/embed`, `POST /api/embeddings`
//! - **TAP System-1 Decision API** (JEV & Laya wire-compatible): `POST /v1/systemone`, `POST /api/systemone`,
//!   `POST /v1/tap/route`, `GET /api/tap/status`, `POST /api/tap/load`
//! - **Cipanion Studio & Ops**: `GET /`, `GET /api/status`, `GET /api/models/local`, `POST /api/models/load`,
//!   `POST /api/models/unload`, `POST /api/models/download`, `POST /api/cache/clear`,
//!   `GET /api/studio/memory*`, `GET /metrics`, `GET /health`
//! - Optional Bearer / `x-api-key` authentication (`CIPANION_API_KEY` or `--api-key`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cipanion_compute::{ComputeConfig, ComputeEngine, KvCachePrecision, SimdIsa, load_or_run_autotune};
use cipanion_scheduler::{HardwareProfile, MemoryTier};

use crate::ChatMessage;
use crate::advisor::{build_hardware_advice, format_hardware_advice_json};
use crate::agent_connect::{
    CodingAgentKind, connect_agent, disconnect_agent, format_agents_status_json,
};
use crate::dflash::DFlashDraftEngine;
use crate::continuous_batch::{
    BatchStreamEvent, ContinuousBatchQueue, ContinuousBatchRequest, ContinuousBatchTelemetry,
    ContinuousBatchTelemetrySnapshot,
};
use crate::error::{Result, RuntimeError};
use crate::governance::{
    AuditEvent, AuditLogger, AuthPrincipal, RbacAuthorizer, required_role_for_route,
    verify_audit_log_chain,
};
use crate::hf_discover::{
    DiscoveryCache, discover_live_models_json, inspect_live_repo_json, is_safe_model_download_url,
};
use crate::json::{JsonValue, json_string, parse_json};
use crate::knowledge_graph::KnowledgeGraphStore;
use crate::mcp::{McpClientRegistry, McpHostBridge, McpServerEntry, handle_mcp_jsonrpc};
use crate::pool::MultiModelPool;
use crate::memory_bank::{
    AsyncMemoryBankWorker, CandidateFact, ConsolidationJobSnapshot, DEFAULT_MEMORY_SCOPE,
    LocalJsonMemoryBank, StudioMemoryBackend, StudioMemoryItem, classify_fact_structure,
    consolidate_facts, extract_candidate_facts, format_consolidation_report_json, normalize_scope,
    parse_candidate_facts_json,
};
use crate::model_hub::{
    CURATED_MODELS, DownloadManager, LocalModelInfo, format_models_hub_json,
    is_embedding_only_model, models_dir, offload_local_model, resolve_managed_model_files,
    scan_local_models,
};
use crate::modelfile::{
    Modelfile, copy_model_alias, list_model_aliases, load_model_alias, resolve_local_model_spec,
    save_model_alias,
};
use crate::rag::{
    BatchDocumentInput, FolderSyncReport, LocalJsonProjectRagStore, NeuralChunkVector,
    NeuralRagVectorStore, RagChunkRecord, RagHit, RagProgressSnapshot, StudioDocument,
    StudioProject, StudioProjectRagBackend, is_attribution_metadata_chunk,
    is_overview_or_author_query, normalize_unicode_term, rerank_rag_hits_mmr,
    split_expanded_rag_queries, stem_term_multilingual,
};
use crate::sampler::SamplingParams;
use crate::session::{CipanionRuntime, GenerationParams, RuntimeConfig, RuntimeProfile, StopReason};
use crate::system_one::TapSystemOneEngine;
use crate::tokenizer::{ChatRole, MultimodalMessage};
use crate::tools::{
    ParsedToolCall, ReasoningStreamSplitter, StreamToolEvent, StreamingToolCallParser, ToolDef,
    extract_tool_calls, format_assistant_tool_calls_for_prompt, inject_tools_into_messages,
    parse_anthropic_tools, parse_openai_tools, split_reasoning_text,
};
use crate::updater::{
    UpdateCheckCache, format_update_info_json, is_running_desktop_studio_binary,
    resolve_http_restart_mode, trigger_self_update_with_options,
};
use crate::web_crawler::{WebCrawlConfig, crawl_website_with_progress, fetch_url_resource};
use crate::webui::{ICON_192_PNG, ICON_512_PNG, INDEX_HTML, MANIFEST_JSON, SERVICE_WORKER_JS};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 72 * 1024 * 1024;

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Default)]
struct RequestAuditTelemetry {
    status: u16,
    prompt_tokens: usize,
    completion_tokens: usize,
    model: Option<String>,
}

thread_local! {
    static REQ_AUDIT_TELEMETRY: std::cell::RefCell<RequestAuditTelemetry> =
        std::cell::RefCell::new(RequestAuditTelemetry::default());
}

fn reset_request_telemetry() {
    REQ_AUDIT_TELEMETRY.with(|cell| {
        *cell.borrow_mut() = RequestAuditTelemetry {
            status: 200,
            prompt_tokens: 0,
            completion_tokens: 0,
            model: None,
        };
    });
}

fn record_http_status(status: u16) {
    REQ_AUDIT_TELEMETRY.with(|cell| {
        cell.borrow_mut().status = status;
    });
}

fn record_request_usage(model_id: &str, prompt_tokens: usize, completion_tokens: usize) {
    REQ_AUDIT_TELEMETRY.with(|cell| {
        let mut t = cell.borrow_mut();
        t.prompt_tokens = t.prompt_tokens.saturating_add(prompt_tokens);
        t.completion_tokens = t.completion_tokens.saturating_add(completion_tokens);
        if !model_id.is_empty() {
            t.model = Some(model_id.to_owned());
        }
    });
}

fn take_request_telemetry() -> RequestAuditTelemetry {
    REQ_AUDIT_TELEMETRY.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
}

/// Configuration for the local Universal AI Gateway HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub read_timeout: Option<Duration>,
    /// Optional API key required via `Authorization: Bearer <key>` or `x-api-key: <key>`.
    /// Automatically populated from `CIPANION_API_KEY` when using [`ServerConfig::default`].
    pub api_key: Option<String>,
    /// Optional Enterprise RBAC JSON policy file (`CIPANION_RBAC_FILE`).
    pub rbac_file: Option<PathBuf>,
    /// Optional tamper-evident hash-chained JSONL audit log path (`CIPANION_AUDIT_LOG`).
    pub audit_log: Option<PathBuf>,
    /// Maximum co-resident loaded models in [`MultiModelPool`] (`CIPANION_MAX_LOADED_MODELS`).
    pub max_loaded_models: usize,
    /// Maximum concurrent parallel serving slots (`CIPANION_NUM_PARALLEL`).
    pub num_parallel: usize,
    /// Maximum OS worker threads in the bounded HTTP server pool (`CIPANION_MAX_HTTP_WORKERS`).
    pub max_http_workers: usize,
    /// Maximum queued accepted TCP sockets waiting for a worker thread (`CIPANION_MAX_PENDING_CONNS`).
    pub max_pending_connections: usize,
    /// Maximum waiting inference requests per continuous-batch queue (`CIPANION_MAX_QUEUE_DEPTH`).
    pub max_queue_depth: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let env_key = std::env::var("CIPANION_API_KEY")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let rbac_file = std::env::var("CIPANION_RBAC_FILE")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let audit_log = std::env::var("CIPANION_AUDIT_LOG")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let max_loaded_models = std::env::var("CIPANION_MAX_LOADED_MODELS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2);
        let num_parallel = std::env::var("CIPANION_NUM_PARALLEL")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4);
        let max_http_workers = std::env::var("CIPANION_MAX_HTTP_WORKERS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(128);
        let max_pending_connections = std::env::var("CIPANION_MAX_PENDING_CONNS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1024);
        let max_queue_depth = std::env::var("CIPANION_MAX_QUEUE_DEPTH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(512);
        Self {
            host: "127.0.0.1".to_owned(),
            port: 11434,
            read_timeout: Some(Duration::from_secs(60)),
            api_key: env_key,
            rbac_file,
            audit_log,
            max_loaded_models,
            num_parallel,
            max_http_workers,
            max_pending_connections,
            max_queue_depth,
        }
    }
}

/// Zero-dependency multi-NIC LAN IPv4 discovery using local OS routing table lookups (no packets sent).
/// Prioritizes common Wi-Fi router subnets (`192.168.*`) before general private/VPN routes so dual-NIC
/// laptops/desktops (e.g., Ethernet + Wi-Fi) surface and bind the phone-reachable Wi-Fi IP cleanly.
fn detect_all_lan_ipv4s() -> Vec<String> {
    let mut preferred_192 = Vec::new();
    let mut other_ips = Vec::new();
    for target in [
        "192.168.0.1:80",
        "192.168.1.1:80",
        "192.168.100.1:80",
        "1.1.1.1:80",
        "8.8.8.8:80",
        "10.0.0.1:80",
        "172.16.0.1:80",
    ] {
        if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0")
            && sock.connect(target).is_ok()
            && let Ok(addr) = sock.local_addr()
            && let std::net::IpAddr::V4(v4) = addr.ip()
            && !v4.is_loopback()
            && !v4.is_unspecified()
            && !v4.is_link_local()
        {
            let ip = v4.to_string();
            if ip.starts_with("192.168.") {
                if !preferred_192.contains(&ip) {
                    preferred_192.push(ip);
                }
            } else if !other_ips.contains(&ip) {
                other_ips.push(ip);
            }
        }
    }
    preferred_192.extend(other_ips);
    preferred_192
}

fn detect_primary_lan_ipv4() -> Option<String> {
    detect_all_lan_ipv4s().into_iter().next()
}

#[cfg(windows)]
fn windows_firewall_rule_name(port: u16) -> String {
    format!("Cipanion Studio Wi-Fi (TCP {port})")
}

#[cfg(windows)]
fn check_windows_firewall_allowed(port: u16) -> Option<bool> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let rule_name = windows_firewall_rule_name(port);
    if let Ok(out) = std::process::Command::new("netsh")
        .args(["advfirewall", "firewall", "show", "rule", &format!("name={rule_name}")])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        let stdout = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        if out.status.success() && !stdout.contains("no rules match") && stdout.contains("rule name") {
            return Some(true);
        }
    }
    if let Ok(out) = std::process::Command::new("netsh")
        .args(["advfirewall", "show", "currentprofile", "state"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        let stdout = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        if stdout.contains("off") && !stdout.contains(" on") {
            return Some(true);
        }
    }
    Some(false)
}

#[cfg(not(windows))]
fn check_windows_firewall_allowed(_port: u16) -> Option<bool> {
    None
}

#[cfg(windows)]
fn request_windows_firewall_allow(port: u16) -> std::result::Result<String, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let rule_name = windows_firewall_rule_name(port);
    let netsh_cmd = format!(
        "/c netsh advfirewall firewall delete rule name=\"{rule_name}\" >nul 2>&1 & netsh advfirewall firewall add rule name=\"{rule_name}\" dir=in action=allow protocol=TCP localport={port} profile=private,public,domain enable=yes"
    );
    let ps_arg = netsh_cmd.replace('\'', "''");
    let ps_script = format!(
        "try {{ $p = Start-Process -FilePath 'cmd.exe' -Verb RunAs -WindowStyle Hidden -Wait -PassThru -ArgumentList '{ps_arg}'; if ($null -ne $p) {{ exit $p.ExitCode }} else {{ exit 1 }} }} catch {{ exit 1 }}"
    );
    let output = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps_script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Failed to invoke Windows Firewall setup: {e}"))?;

    if output.status.success() && check_windows_firewall_allowed(port) == Some(true) {
        return Ok(format!(
            "Windows Firewall now allows phone Wi-Fi access on TCP port {port}."
        ));
    }
    Err(
        "Windows Firewall permission was cancelled or not applied. Approve the Windows prompt to allow phone Wi-Fi access."
            .to_owned(),
    )
}

#[cfg(not(windows))]
fn request_windows_firewall_allow(_port: u16) -> std::result::Result<String, String> {
    Err("Windows Firewall helper is only needed on Windows.".to_owned())
}

fn is_lan_accessible_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    !(h.is_empty() || h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]")
}

fn format_network_info_json(shared: &ServerShared, message: Option<&str>) -> String {
    let dynamic_ips = shared.dynamic_lan_ips();
    let lan_dynamic = !dynamic_ips.is_empty();
    let lan_ips = if lan_dynamic {
        dynamic_ips
    } else {
        detect_all_lan_ipv4s()
    };
    let lan_ip = lan_ips.first().cloned();
    let lan_accessible = is_lan_accessible_host(&shared.bind_host) || lan_dynamic;
    let lan_url = lan_ip
        .as_ref()
        .map(|ip| format!("http://{ip}:{}", shared.bind_port));
    let lan_ips_json = format!(
        "[{}]",
        lan_ips
            .iter()
            .map(|ip| json_string(ip))
            .collect::<Vec<_>>()
            .join(",")
    );
    let lan_urls_json = format!(
        "[{}]",
        lan_ips
            .iter()
            .map(|ip| json_string(&format!("http://{ip}:{}", shared.bind_port)))
            .collect::<Vec<_>>()
            .join(",")
    );
    let lan_ip_json = lan_ip
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let lan_url_json = lan_url
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let firewall_allowed_json = match shared.cached_firewall_allowed() {
        Some(true) => "true",
        Some(false) => "false",
        None => "null",
    };
    let msg_field = match message {
        Some(m) => format!(r#","message":{}"#, json_string(m)),
        None => String::new(),
    };
    format!(
        r#"{{"bind_host":{},"port":{},"lan_ip":{},"lan_ips":{},"lan_accessible":{},"lan_dynamic":{},"lan_toggle_supported":true,"lan_url":{},"lan_urls":{},"firewall_allowed":{},"firewall_fix_supported":{},"api_key_required":{}{msg_field}}}"#,
        json_string(&shared.bind_host),
        shared.bind_port,
        lan_ip_json,
        lan_ips_json,
        lan_accessible,
        lan_dynamic,
        lan_url_json,
        lan_urls_json,
        firewall_allowed_json,
        cfg!(windows),
        shared.auth_required
    )
}

fn current_active_model_label(shared: &ServerShared) -> String {
    let slot_id = match &shared.slot {
        RuntimeSlot::Fixed(m) => m.try_lock().ok().map(|r| r.model_id().to_owned()),
        RuntimeSlot::Optional(m) => m
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|r| r.model_id().to_owned())),
    };
    if let Some(rt) = slot_id.filter(|s| !s.trim().is_empty()) {
        return rt;
    }
    if let Some(id) = shared
        .pool
        .list_loaded()
        .into_iter()
        .next()
        .map(|s| s.model_id)
        .filter(|s| !s.trim().is_empty())
    {
        return id;
    }
    scan_local_models(&shared.host_hw)
        .into_iter()
        .next()
        .map(|m| {
            Path::new(&m.filename)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&m.name)
                .to_owned()
        })
        .unwrap_or_else(|| "cipanion".to_owned())
}

fn format_connect_info_json(shared: &ServerShared) -> String {
    let dynamic_ip = shared.dynamic_lan_ip();
    let lan_dynamic = dynamic_ip.is_some();
    let lan_ip = dynamic_ip.or_else(detect_primary_lan_ipv4);
    let bind_all_interfaces = is_lan_accessible_host(&shared.bind_host);
    let lan_accessible = bind_all_interfaces || lan_dynamic;
    let lan_url = lan_ip
        .as_ref()
        .map(|ip| format!("http://{ip}:{}/", shared.bind_port));
    let local_url = format!("http://127.0.0.1:{}/", shared.bind_port);
    let lan_command = format!("cipanion serve --host 0.0.0.0 --port {}", shared.bind_port);
    let lan_ip_json = lan_ip
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let lan_url_json = lan_url
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    format!(
        r#"{{"lan_ip":{},"port":{},"lan_url":{},"local_url":{},"bind_all_interfaces":{},"lan_accessible":{},"edition":{},"profile":{},"auth_required":{},"lan_command":{}}}"#,
        lan_ip_json,
        shared.bind_port,
        lan_url_json,
        json_string(&local_url),
        bind_all_interfaces,
        lan_accessible,
        json_string(crate::webui::EDITION_NAME),
        json_string(shared.current_profile().as_str()),
        shared.auth_required,
        json_string(&lan_command),
    )
}

fn build_rbac_and_audit(config: &ServerConfig) -> (RbacAuthorizer, Option<AuditLogger>) {
    let rbac = if let Some(ref p) = config.rbac_file {
        match RbacAuthorizer::from_json_file(p) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("[cipanion governance] failed to load RBAC file `{}`: {e}", p.display());
                if let Some(ref k) = config.api_key {
                    RbacAuthorizer::single_admin_key(k.clone())
                } else {
                    RbacAuthorizer::open()
                }
            }
        }
    } else if let Some(ref k) = config.api_key {
        RbacAuthorizer::single_admin_key(k.clone())
    } else {
        RbacAuthorizer::open()
    };

    let audit = config.audit_log.as_ref().and_then(|p| {
        match AuditLogger::open(p) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("[cipanion governance] failed to open audit log `{}`: {e}", p.display());
                None
            }
        }
    });
    (rbac, audit)
}

/// Binds `{host}:{port}` and serves OpenAI-compatible inference requests until stopped.
pub fn serve_http(runtime: CipanionRuntime, config: ServerConfig) -> Result<()> {
    let profile = runtime.profile();
    serve_http_optional(Some(runtime), profile, config)
}

/// Binds `{host}:{port}` and serves Cipanion Studio Web UI + OpenAI API, starting either with
/// an already-loaded model (`Some(runtime)`) or in zero-CLI Model Hub standby mode (`None`).
pub fn serve_http_optional(
    runtime: Option<CipanionRuntime>,
    default_profile: RuntimeProfile,
    config: ServerConfig,
) -> Result<()> {
    serve_http_optional_with_backends(runtime, default_profile, config, None, None)
}

/// Binds `{host}:{port}` and serves Cipanion Studio Web UI + Universal AI Gateway with optional
/// pluggable persistent Memory Bank and Project RAG backends (e.g., remote **TapisaurusDB** or
/// embedded **TapirusDB**).
pub fn serve_http_optional_with_backends(
    runtime: Option<CipanionRuntime>,
    default_profile: RuntimeProfile,
    config: ServerConfig,
    memory: Option<Arc<dyn StudioMemoryBackend>>,
    rag: Option<Arc<dyn StudioProjectRagBackend>>,
) -> Result<()> {
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let resolved_rag = rag.or_else(|| {
        LocalJsonProjectRagStore::open_default()
            .ok()
            .map(|r| Arc::new(r) as Arc<dyn StudioProjectRagBackend>)
    });
    serve_on_listener_optional_with_backends(
        listener,
        Arc::new(Mutex::new(runtime)),
        default_profile,
        config,
        shutdown,
        memory,
        resolved_rag,
    )
}

/// Runs the HTTP accept loop on an already-bound [`TcpListener`] with cooperative `shutdown`.
pub fn serve_on_listener(
    listener: TcpListener,
    runtime: Arc<Mutex<CipanionRuntime>>,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let (host_hw, profile, initial_status, initial_metrics) = runtime
        .lock()
        .map(|rt| {
            (
                rt.hardware().clone(),
                rt.profile(),
                format_status_inner(&rt),
                format_prometheus_metrics(&rt, false),
            )
        })
        .unwrap_or_else(|_| {
            let hw = HardwareProfile::detect();
            let rec = RuntimeProfile::recommended_for_hardware(&hw);
            let st = format_standby_status_inner(&hw, rec);
            (hw, rec, st, "cipanion_up 1\n".to_owned())
        });

    let (bind_host, bind_port) = listener
        .local_addr()
        .map(|a| (a.ip().to_string(), a.port()))
        .unwrap_or_else(|_| (config.host.clone(), config.port));
    let auth_required = config.api_key.is_some() || config.rbac_file.is_some();
    let (rbac, audit) = build_rbac_and_audit(&config);
    let http_pool_stats = Arc::new(HttpPoolStats::default());
    let shared = Arc::new(ServerShared {
        slot: RuntimeSlot::Fixed(runtime),
        pool: MultiModelPool::new(config.max_loaded_models, config.num_parallel),
        batcher: HttpMicroBatcher::new(),
        tap_engine: TapSystemOneEngine::default(),
        rbac,
        audit,
        bind_host,
        bind_port,
        auth_required,
        lan_listeners: Mutex::new(Vec::new()),
        firewall_cache: Mutex::new(None),
        host_hw,
        active_profile: Mutex::new(profile),
        downloader: DownloadManager::new(),
        discovery_cache: DiscoveryCache::new(),
        update_cache: UpdateCheckCache::new(),
        memory: LocalJsonMemoryBank::open_default()
            .ok()
            .map(|b| Arc::new(b) as Arc<dyn StudioMemoryBackend>),
        memory_worker: AsyncMemoryBankWorker::spawn(),
        rag: None,
        neural_rag: Arc::new(NeuralRagVectorStore::open_default()),
            knowledge_graph: Arc::new(KnowledgeGraphStore::open_default()),
        rag_jobs: Mutex::new(HashMap::new()),
        generating: AtomicBool::new(false),
        active_generations: AtomicUsize::new(0),
        cancel_generation: Arc::new(AtomicBool::new(false)),
        primary_last_used_ms: AtomicU64::new(unix_timestamp_ms()),
        primary_keep_alive_ms: AtomicI64::new(-1),
        mcp_registry: McpClientRegistry::open_default(),
        cached_status_inner: Mutex::new(initial_status),
        cached_metrics: Mutex::new(initial_metrics),
        vision_bridge_cache: Mutex::new(HashMap::new()),
        whisper_cache: Mutex::new(None),
        http_pool_stats: Arc::clone(&http_pool_stats),
        max_queue_depth: config.max_queue_depth.clamp(8, 8192),
    });

    run_accept_loop(listener, shared, http_pool_stats, config, shutdown)
}

/// Runs the HTTP accept loop with a hot-swappable / optional [`CipanionRuntime`] slot.
pub fn serve_on_listener_optional(
    listener: TcpListener,
    runtime: Arc<Mutex<Option<CipanionRuntime>>>,
    default_profile: RuntimeProfile,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    serve_on_listener_optional_with_backends(
        listener,
        runtime,
        default_profile,
        config,
        shutdown,
        None,
        None,
    )
}

/// Runs the HTTP accept loop with an optional [`CipanionRuntime`] slot and an optional
/// Studio-only persistent memory backend (e.g., TapirusDB AI Brain).
pub fn serve_on_listener_optional_with_memory(
    listener: TcpListener,
    runtime: Arc<Mutex<Option<CipanionRuntime>>>,
    default_profile: RuntimeProfile,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
    memory: Option<Arc<dyn StudioMemoryBackend>>,
) -> Result<()> {
    serve_on_listener_optional_with_backends(
        listener,
        runtime,
        default_profile,
        config,
        shutdown,
        memory,
        None,
    )
}

/// Runs the HTTP accept loop with an optional [`CipanionRuntime`] slot plus optional Studio-only
/// persistent memory and Project/RAG knowledge backends (e.g., embedded TapirusDB).
pub fn serve_on_listener_optional_with_backends(
    listener: TcpListener,
    runtime: Arc<Mutex<Option<CipanionRuntime>>>,
    default_profile: RuntimeProfile,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
    memory: Option<Arc<dyn StudioMemoryBackend>>,
    rag: Option<Arc<dyn StudioProjectRagBackend>>,
) -> Result<()> {
    let (host_hw, profile, initial_status, initial_metrics) = match runtime.lock() {
        Ok(guard) => {
            if let Some(ref rt) = *guard {
                (
                    rt.hardware().clone(),
                    rt.profile(),
                    format_status_inner(rt),
                    format_prometheus_metrics(rt, false),
                )
            } else {
                let hw = HardwareProfile::detect();
                let st = format_standby_status_inner(&hw, default_profile);
                (hw, default_profile, st, "cipanion_up 1\ncipanion_generating 0\n".to_owned())
            }
        }
        Err(_) => {
            let hw = HardwareProfile::detect();
            let st = format_standby_status_inner(&hw, default_profile);
            (hw, default_profile, st, "cipanion_up 1\n".to_owned())
        }
    };

    let resolved_memory = memory.or_else(|| {
        LocalJsonMemoryBank::open_default()
            .ok()
            .map(|b| Arc::new(b) as Arc<dyn StudioMemoryBackend>)
    });

    let (bind_host, bind_port) = listener
        .local_addr()
        .map(|a| (a.ip().to_string(), a.port()))
        .unwrap_or_else(|_| (config.host.clone(), config.port));
    let auth_required = config.api_key.is_some() || config.rbac_file.is_some();
    let (rbac, audit) = build_rbac_and_audit(&config);
    let http_pool_stats = Arc::new(HttpPoolStats::default());
    let shared = Arc::new(ServerShared {
        slot: RuntimeSlot::Optional(runtime),
        pool: MultiModelPool::new(config.max_loaded_models, config.num_parallel),
        batcher: HttpMicroBatcher::new(),
        tap_engine: TapSystemOneEngine::default(),
        rbac,
        audit,
        bind_host,
        bind_port,
        auth_required,
        lan_listeners: Mutex::new(Vec::new()),
        firewall_cache: Mutex::new(None),
        host_hw,
        active_profile: Mutex::new(profile),
        downloader: DownloadManager::new(),
        discovery_cache: DiscoveryCache::new(),
        update_cache: UpdateCheckCache::new(),
        memory: resolved_memory,
        memory_worker: AsyncMemoryBankWorker::spawn(),
        rag,
        neural_rag: Arc::new(NeuralRagVectorStore::open_default()),
            knowledge_graph: Arc::new(KnowledgeGraphStore::open_default()),
        rag_jobs: Mutex::new(HashMap::new()),
        generating: AtomicBool::new(false),
        active_generations: AtomicUsize::new(0),
        cancel_generation: Arc::new(AtomicBool::new(false)),
        primary_last_used_ms: AtomicU64::new(unix_timestamp_ms()),
        primary_keep_alive_ms: AtomicI64::new(-1),
        mcp_registry: McpClientRegistry::open_default(),
        cached_status_inner: Mutex::new(initial_status),
        cached_metrics: Mutex::new(initial_metrics),
        vision_bridge_cache: Mutex::new(HashMap::new()),
        whisper_cache: Mutex::new(None),
        http_pool_stats: Arc::clone(&http_pool_stats),
        max_queue_depth: config.max_queue_depth.clamp(8, 8192),
    });

    run_accept_loop(listener, shared, http_pool_stats, config, shutdown)
}

#[derive(Default)]
struct HttpPoolStats {
    spawned_workers: AtomicUsize,
    active_workers: AtomicUsize,
    peak_active_workers: AtomicUsize,
    queued_conns: AtomicUsize,
    total_accepted: AtomicU64,
    rejected_503: AtomicU64,
}

impl HttpPoolStats {
    #[inline]
    fn record_peak(&self, active: usize) {
        let mut prev = self.peak_active_workers.load(Ordering::Relaxed);
        while active > prev {
            match self.peak_active_workers.compare_exchange_weak(
                prev,
                active,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(cur) => prev = cur,
            }
        }
    }
}

struct HttpWorkerItem {
    stream: TcpStream,
    shared: Arc<ServerShared>,
    read_timeout: Option<Duration>,
}

struct HttpWorkerPool {
    queue: Mutex<VecDeque<HttpWorkerItem>>,
    cv: Condvar,
    shutdown: AtomicBool,
    max_workers: usize,
    max_pending: usize,
    stats: Arc<HttpPoolStats>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl HttpWorkerPool {
    fn new(max_workers: usize, max_pending: usize, stats: Arc<HttpPoolStats>) -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(VecDeque::with_capacity(max_pending.min(1024))),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            max_workers: max_workers.clamp(8, 1024),
            max_pending: max_pending.clamp(16, 8192),
            stats,
            handles: Mutex::new(Vec::new()),
        })
    }

    fn run_one(mut stream: TcpStream, shared: &Arc<ServerShared>, read_timeout: Option<Duration>) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(read_timeout);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Err(err) = handle_connection(&mut stream, shared) {
                match err {
                    RuntimeError::Overloaded(msg) => {
                        let _ = write_overloaded_response(&mut stream, &msg);
                    }
                    other => eprintln!("[cipanion server] connection error: {other}"),
                }
            }
        }));
        if res.is_err() {
            shared.generating.store(false, Ordering::Relaxed);
            let _ = write_json_response(
                &mut stream,
                500,
                "Internal Server Error",
                r#"{"error":{"message":"internal request handler recovered from an unexpected panic; runtime cache reset cleanly","type":"server_error"}}"#,
            );
        }
    }

    fn spawn_worker(self: &Arc<Self>, id: usize) {
        let pool_ref = Arc::clone(self);
        let builder = std::thread::Builder::new()
            .name(format!("cipanion-http-{id}"))
            .stack_size(1024 * 1024);
        match builder.spawn(move || {
            loop {
                let item = {
                    let mut q = pool_ref.queue.lock().unwrap_or_else(|e| e.into_inner());
                    while q.is_empty() && !pool_ref.shutdown.load(Ordering::Relaxed) {
                        q = pool_ref.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                    let popped = q.pop_front();
                    pool_ref.stats.queued_conns.store(q.len(), Ordering::Relaxed);
                    popped
                };
                let Some(item) = item else {
                    if pool_ref.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    continue;
                };
                let active_now = pool_ref.stats.active_workers.fetch_add(1, Ordering::Relaxed) + 1;
                pool_ref.stats.record_peak(active_now);
                Self::run_one(item.stream, &item.shared, item.read_timeout);
                pool_ref.stats.active_workers.fetch_sub(1, Ordering::Relaxed);
            }
        }) {
            Ok(handle) => {
                if let Ok(mut hs) = self.handles.lock() {
                    hs.push(handle);
                }
            }
            Err(err) => {
                self.stats.spawned_workers.fetch_sub(1, Ordering::Relaxed);
                eprintln!("[cipanion server] failed to spawn HTTP worker #{id}: {err}");
            }
        }
    }

    fn submit(
        self: &Arc<Self>,
        mut stream: TcpStream,
        shared: &Arc<ServerShared>,
        read_timeout: Option<Duration>,
    ) {
        let (queued_len, need_spawn_id) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= self.max_pending {
                drop(q);
                self.stats.rejected_503.fetch_add(1, Ordering::Relaxed);
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));
                let _ = write_overloaded_response(
                    &mut stream,
                    "HTTP connection queue full; please retry shortly",
                );
                return;
            }
            q.push_back(HttpWorkerItem {
                stream,
                shared: Arc::clone(shared),
                read_timeout,
            });
            let qlen = q.len();
            self.stats.queued_conns.store(qlen, Ordering::Relaxed);
            self.stats.total_accepted.fetch_add(1, Ordering::Relaxed);
            let active = self.stats.active_workers.load(Ordering::Relaxed);
            let spawned = self.stats.spawned_workers.load(Ordering::Relaxed);
            let spawn_id = if spawned < self.max_workers && active.saturating_add(qlen) > spawned {
                let prev = self.stats.spawned_workers.fetch_add(1, Ordering::Relaxed);
                if prev < self.max_workers {
                    Some(prev)
                } else {
                    self.stats.spawned_workers.fetch_sub(1, Ordering::Relaxed);
                    None
                }
            } else {
                None
            };
            (qlen, spawn_id)
        };
        let _ = queued_len;
        if let Some(id) = need_spawn_id {
            self.spawn_worker(id);
        }
        self.cv.notify_one();
    }

    fn shutdown_and_join(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.cv.notify_all();
        if let Ok(mut hs) = self.handles.lock() {
            for h in hs.drain(..) {
                let _ = h.join();
            }
        }
    }
}

fn run_accept_loop(
    listener: TcpListener,
    shared: Arc<ServerShared>,
    http_pool_stats: Arc<HttpPoolStats>,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    listener.set_nonblocking(true)?;
    let http_pool = HttpWorkerPool::new(
        config.max_http_workers,
        config.max_pending_connections,
        http_pool_stats,
    );
    let mut last_reap = std::time::Instant::now();

    while !shutdown.load(Ordering::Relaxed) {
        if last_reap.elapsed() >= Duration::from_millis(200) {
            shared.reap_expired_models();
            last_reap = std::time::Instant::now();
        }
        let mut accepted = false;
        for _ in 0..128 {
            match listener.accept() {
                Ok((stream, _peer)) => {
                    accepted = true;
                    http_pool.submit(stream, &shared, config.read_timeout);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    http_pool.shutdown_and_join();
                    return Err(RuntimeError::Io(e));
                }
            }
        }
        let lan_streams = if let Ok(guard) = shared.lan_listeners.lock() {
            let mut accepted_list = Vec::new();
            for (_, lan_l) in guard.iter() {
                for _ in 0..32 {
                    match lan_l.accept() {
                        Ok((stream, _peer)) => accepted_list.push(stream),
                        Err(_) => break,
                    }
                }
            }
            accepted_list
        } else {
            Vec::new()
        };
        for stream in lan_streams {
            accepted = true;
            http_pool.submit(stream, &shared, config.read_timeout);
        }
        if !accepted {
            std::thread::sleep(Duration::from_micros(500));
        }
    }

    http_pool.shutdown_and_join();
    Ok(())
}

enum RuntimeSlot {
    Fixed(Arc<Mutex<CipanionRuntime>>),
    Optional(Arc<Mutex<Option<CipanionRuntime>>>),
}

struct BatcherState {
    active_models: HashSet<String>,
    active_model_ids: HashMap<String, String>,
    queues: HashMap<String, Arc<ContinuousBatchQueue>>,
}

/// Iteration-level continuous batcher allowing concurrent HTTP & SSE requests for the same
/// model to join mid-decode with 0 ms wait and zero lock contention on active inference.
struct HttpMicroBatcher {
    state: Mutex<BatcherState>,
    telemetry: Arc<ContinuousBatchTelemetry>,
}

impl HttpMicroBatcher {
    fn new() -> Self {
        Self {
            state: Mutex::new(BatcherState {
                active_models: HashSet::new(),
                active_model_ids: HashMap::new(),
                queues: HashMap::new(),
            }),
            telemetry: Arc::new(ContinuousBatchTelemetry::default()),
        }
    }

    fn telemetry_snapshot(&self) -> ContinuousBatchTelemetrySnapshot {
        self.telemetry.snapshot()
    }
}

struct ContinuousWorkerGuard<'a> {
    batcher: &'a HttpMicroBatcher,
    key: String,
    queue: Arc<ContinuousBatchQueue>,
    disarmed: AtomicBool,
}

impl ContinuousWorkerGuard<'_> {
    fn disarm(&self) {
        self.disarmed.store(true, Ordering::Relaxed);
    }
}

impl Drop for ContinuousWorkerGuard<'_> {
    fn drop(&mut self) {
        if self.disarmed.load(Ordering::Relaxed) {
            return;
        }
        {
            let mut st = self
                .batcher
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.active_models.remove(&self.key);
            st.active_model_ids.remove(&self.key);
            st.queues.remove(&self.key);
        }
        for req in self.queue.pop_up_to(usize::MAX) {
            let _ = req.tx.send(BatchStreamEvent::Error(
                "continuous batch worker exited unexpectedly".to_owned(),
            ));
        }
    }
}

type BatchedCompletionResult = (
    String,
    crate::session::GenerationStats,
    Option<(String, String)>,
);

struct ServerShared {
    slot: RuntimeSlot,
    pool: MultiModelPool,
    batcher: HttpMicroBatcher,
    tap_engine: TapSystemOneEngine,
    rbac: RbacAuthorizer,
    audit: Option<AuditLogger>,
    bind_host: String,
    bind_port: u16,
    auth_required: bool,
    lan_listeners: Mutex<Vec<(String, TcpListener)>>,
    firewall_cache: Mutex<Option<(std::time::Instant, Option<bool>)>>,
    host_hw: HardwareProfile,
    active_profile: Mutex<RuntimeProfile>,
    downloader: DownloadManager,
    discovery_cache: DiscoveryCache,
    update_cache: UpdateCheckCache,
    memory: Option<Arc<dyn StudioMemoryBackend>>,
    memory_worker: AsyncMemoryBankWorker,
    rag: Option<Arc<dyn StudioProjectRagBackend>>,
    neural_rag: Arc<NeuralRagVectorStore>,
    knowledge_graph: Arc<KnowledgeGraphStore>,
    rag_jobs: Mutex<HashMap<String, RagProgressSnapshot>>,
    generating: AtomicBool,
    active_generations: AtomicUsize,
    cancel_generation: Arc<AtomicBool>,
    primary_last_used_ms: AtomicU64,
    primary_keep_alive_ms: AtomicI64,
    mcp_registry: McpClientRegistry,
    cached_status_inner: Mutex<String>,
    cached_metrics: Mutex<String>,
    vision_bridge_cache: Mutex<HashMap<u64, (String, String)>>,
    whisper_cache: Mutex<Option<(PathBuf, CachedSttModel)>>,
    http_pool_stats: Arc<HttpPoolStats>,
    max_queue_depth: usize,
}

#[derive(Clone)]
enum CachedSttModel {
    Whisper(Arc<crate::audio::WhisperModel>),
    Qwen3Asr(Arc<Mutex<crate::qwen3_asr::Qwen3AsrModel>>, String),
}

impl CachedSttModel {
    fn model_name(&self) -> &str {
        match self {
            Self::Whisper(m) => &m.model_name,
            Self::Qwen3Asr(_, name) => name,
        }
    }
}

impl ServerShared {
    fn dynamic_lan_ips(&self) -> Vec<String> {
        self.lan_listeners
            .lock()
            .map(|g| g.iter().map(|(ip, _)| ip.clone()).collect())
            .unwrap_or_default()
    }

    fn dynamic_lan_ip(&self) -> Option<String> {
        self.lan_listeners
            .lock()
            .ok()
            .and_then(|g| g.first().map(|(ip, _)| ip.clone()))
    }

    fn cached_firewall_allowed(&self) -> Option<bool> {
        const TTL: Duration = Duration::from_secs(4);
        if let Ok(guard) = self.firewall_cache.lock()
            && let Some((ts, val)) = *guard
            && ts.elapsed() < TTL
        {
            return val;
        }
        let fresh = check_windows_firewall_allowed(self.bind_port);
        if let Ok(mut guard) = self.firewall_cache.lock() {
            *guard = Some((std::time::Instant::now(), fresh));
        }
        fresh
    }

    fn invalidate_firewall_cache(&self) {
        if let Ok(mut guard) = self.firewall_cache.lock() {
            *guard = None;
        }
    }

    fn set_lan_access(&self, enable: bool) -> std::result::Result<Option<String>, String> {
        if enable {
            if is_lan_accessible_host(&self.bind_host) {
                return Ok(Some(format!(
                    "Wi-Fi LAN access is already enabled on {}:{}.",
                    self.bind_host, self.bind_port
                )));
            }
            let mut guard = self
                .lan_listeners
                .lock()
                .map_err(|_| "Internal network lock poisoned.".to_owned())?;
            if !guard.is_empty() {
                let urls = guard
                    .iter()
                    .map(|(ip, _)| format!("http://{ip}:{}", self.bind_port))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Ok(Some(format!("Wi-Fi LAN access is already enabled on {urls}.")));
            }
            let lan_ips = detect_all_lan_ipv4s();
            if lan_ips.is_empty() {
                return Err(
                    "No active Wi-Fi or Ethernet IPv4 address was detected on this computer."
                        .to_owned(),
                );
            }
            let mut bound = Vec::with_capacity(lan_ips.len());
            let mut last_err = None;
            for ip in lan_ips {
                let bind_addr = format!("{ip}:{}", self.bind_port);
                match TcpListener::bind(&bind_addr) {
                    Ok(lan_l) => {
                        if let Err(e) = lan_l.set_nonblocking(true) {
                            last_err = Some(format!(
                                "Could not configure Wi-Fi listener on {bind_addr}: {e}"
                            ));
                            continue;
                        }
                        bound.push((ip, lan_l));
                    }
                    Err(e) => {
                        last_err = Some(format!(
                            "Could not open Wi-Fi listener on {bind_addr}: {e}"
                        ));
                    }
                }
            }
            if bound.is_empty() {
                return Err(last_err.unwrap_or_else(|| {
                    "Could not open Wi-Fi listener on any local IPv4 address.".to_owned()
                }));
            }
            let urls = bound
                .iter()
                .map(|(ip, _)| format!("http://{ip}:{}", self.bind_port))
                .collect::<Vec<_>>()
                .join(", ");
            *guard = bound;
            Ok(Some(format!("Wi-Fi access enabled on {urls}.")))
        } else {
            let mut guard = self
                .lan_listeners
                .lock()
                .map_err(|_| "Internal network lock poisoned.".to_owned())?;
            if !guard.is_empty() {
                guard.clear();
                return Ok(Some(
                    "Wi-Fi access disabled. Engine is now local-only (127.0.0.1).".to_owned(),
                ));
            }
            if is_lan_accessible_host(&self.bind_host) {
                return Err(
                    "Engine was started with --host 0.0.0.0. Restart without --host to restrict to 127.0.0.1."
                        .to_owned(),
                );
            }
            Ok(Some("Wi-Fi access is already off.".to_owned()))
        }
    }
}

fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Parses an Ollama/OpenAI `keep_alive` value into milliseconds:
/// - `-1`, `"-1"`, `"-1m"`, `"forever"` -> `Some(-1)` (keep resident indefinitely)
/// - `0`, `"0"`, `"0s"` -> `Some(0)` (unload immediately after request)
/// - positive number `N` -> `Some(N * 1000)` (seconds)
/// - duration string (`"500ms"`, `"30s"`, `"5m"`, `"2h"`) -> exact milliseconds.
pub(crate) fn parse_keep_alive_ms(val: &JsonValue) -> Option<i64> {
    if let Some(n) = val.as_f64() {
        if !n.is_finite() {
            return None;
        }
        if n < 0.0 {
            return Some(-1);
        }
        if n == 0.0 {
            return Some(0);
        }
        return Some((n * 1000.0).round() as i64);
    }
    let raw = val.as_str()?.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return None;
    }
    if raw == "forever" || raw == "inf" || raw == "infinite" || raw.starts_with('-') {
        return Some(-1);
    }
    if raw == "0" || raw == "0s" || raw == "0m" || raw == "0ms" {
        return Some(0);
    }
    let (num_str, mult_ms) = if let Some(s) = raw.strip_suffix("ms") {
        (s, 1.0)
    } else if let Some(s) = raw.strip_suffix('s') {
        (s, 1_000.0)
    } else if let Some(s) = raw.strip_suffix('m') {
        (s, 60_000.0)
    } else if let Some(s) = raw.strip_suffix('h') {
        (s, 3_600_000.0)
    } else {
        (raw.as_str(), 1_000.0)
    };
    let v = num_str.trim().parse::<f64>().ok()?;
    if !v.is_finite() {
        return None;
    }
    if v < 0.0 {
        Some(-1)
    } else {
        Some((v * mult_ms).round() as i64)
    }
}

fn default_autoload_keep_alive_ms() -> i64 {
    if let Ok(raw) = std::env::var("CIPANION_KEEP_ALIVE")
        && let Some(ms) = parse_keep_alive_ms(&JsonValue::String(raw))
    {
        return ms;
    }
    5 * 60 * 1000 // 5 minutes (Ollama parity)
}

fn primary_matches_requested(rt: &CipanionRuntime, req: &str) -> bool {
    let needle = req
        .trim()
        .trim_end_matches(".gguf")
        .trim_end_matches(".GGUF")
        .to_ascii_lowercase();
    if needle.is_empty() {
        return true;
    }
    let mid = rt.model_id().to_ascii_lowercase();
    let stem = rt
        .model_path()
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fname = rt
        .model_path()
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    mid == needle
        || stem == needle
        || fname == needle
        || mid.contains(&needle)
        || needle.contains(&mid)
        || (!stem.is_empty() && (stem.contains(&needle) || needle.contains(&stem)))
}

impl ServerShared {
    fn update_rag_job(
        &self,
        job_id: Option<&str>,
        phase: &str,
        detail: &str,
        current: usize,
        total: usize,
        percent: u8,
    ) {
        self.set_rag_job_state(job_id, phase, detail, current, total, percent, None);
    }

    fn fail_rag_job(&self, job_id: Option<&str>, err: &str) {
        self.set_rag_job_state(job_id, "error", err, 0, 1, 100, Some(err.to_owned()));
    }

    #[allow(clippy::too_many_arguments)]
    fn set_rag_job_state(
        &self,
        job_id: Option<&str>,
        phase: &str,
        detail: &str,
        current: usize,
        total: usize,
        percent: u8,
        error: Option<String>,
    ) {
        let Some(jid) = job_id.filter(|s| !s.is_empty()) else {
            return;
        };
        let done = phase == "done" || error.is_some();
        let now = unix_timestamp_ms();
        if let Ok(mut jobs) = self.rag_jobs.lock() {
            if jobs.len() >= 64
                && !jobs.contains_key(jid)
                && let Some(oldest_key) = jobs
                    .iter()
                    .min_by_key(|(_, v)| v.updated_ms)
                    .map(|(k, _)| k.clone())
            {
                jobs.remove(&oldest_key);
            }
            let started_ms = jobs.get(jid).map(|j| j.started_ms).unwrap_or(now);
            jobs.insert(
                jid.to_owned(),
                RagProgressSnapshot {
                    job_id: jid.to_owned(),
                    phase: phase.to_owned(),
                    detail: detail.to_owned(),
                    current,
                    total,
                    percent: percent.min(100),
                    done,
                    error,
                    started_ms,
                    updated_ms: now,
                },
            );
        }
    }
    fn current_profile(&self) -> RuntimeProfile {
        self.active_profile
            .lock()
            .map(|p| *p)
            .unwrap_or(RuntimeProfile::Balanced)
    }

    fn lock_fixed_recover(m: &Mutex<CipanionRuntime>) -> std::sync::MutexGuard<'_, CipanionRuntime> {
        match m.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                g.clear_kv_cache();
                m.clear_poison();
                g
            }
        }
    }

    fn lock_optional_recover(
        m: &Mutex<Option<CipanionRuntime>>,
    ) -> std::sync::MutexGuard<'_, Option<CipanionRuntime>> {
        match m.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                let mut g = poisoned.into_inner();
                if let Some(rt) = g.as_mut() {
                    rt.clear_kv_cache();
                }
                m.clear_poison();
                g
            }
        }
    }

    /// Attempts a non-blocking read of the active runtime.
    /// Returns `Err(())` if the lock is currently held by generation, `Ok(None)` if no model is loaded.
    fn try_with_runtime<F, R>(&self, f: F) -> std::result::Result<Option<R>, ()>
    where
        F: FnOnce(&CipanionRuntime) -> R,
    {
        use std::sync::TryLockError;
        match &self.slot {
            RuntimeSlot::Fixed(m) => match m.try_lock() {
                Ok(g) => Ok(Some(f(&g))),
                Err(TryLockError::Poisoned(p)) => {
                    let mut g = p.into_inner();
                    g.clear_kv_cache();
                    m.clear_poison();
                    Ok(Some(f(&g)))
                }
                Err(TryLockError::WouldBlock) => Err(()),
            },
            RuntimeSlot::Optional(m) => match m.try_lock() {
                Ok(g) => Ok(g.as_ref().map(f)),
                Err(TryLockError::Poisoned(p)) => {
                    let mut g = p.into_inner();
                    if let Some(rt) = g.as_mut() {
                        rt.clear_kv_cache();
                    }
                    m.clear_poison();
                    Ok(g.as_ref().map(f))
                }
                Err(TryLockError::WouldBlock) => Err(()),
            },
        }
    }

    /// Acquires a blocking mutable lock on the active runtime, recovering cleanly with a reset
    /// KV-cache if an earlier request panicked while holding the lock.
    /// Returns `Ok(None)` if in standby mode with no model loaded.
    fn with_runtime_mut<F, R>(&self, f: F) -> Result<Option<R>>
    where
        F: FnOnce(&mut CipanionRuntime) -> R,
    {
        match &self.slot {
            RuntimeSlot::Fixed(m) => {
                let mut g = Self::lock_fixed_recover(m);
                g.set_cancel_flag(Some(Arc::clone(&self.cancel_generation)));
                Ok(Some(f(&mut g)))
            }
            RuntimeSlot::Optional(m) => {
                let mut g = Self::lock_optional_recover(m);
                Ok(g.as_mut().map(|rt| {
                    rt.set_cancel_flag(Some(Arc::clone(&self.cancel_generation)));
                    f(rt)
                }))
            }
        }
    }

    /// Acquires the specific co-resident model matching `requested` from [`MultiModelPool`]
    /// (without contending on the primary slot's mutex!), or falls back to the primary runtime.
    ///
    /// When `requested` names a local GGUF, Modelfile alias, Ollama blob, or LM Studio checkpoint
    /// that is not currently loaded (e.g. standby mode or switching models on demand), automatically
    /// opens and installs it just like Ollama's on-demand daemon.
    fn with_target_model_mut<F, R>(&self, requested: Option<&str>, f: F) -> Result<Option<R>>
    where
        F: FnOnce(&mut CipanionRuntime) -> R,
    {
        let cleaned_req = requested
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if let Some(req_raw) = cleaned_req {
            let req_stripped = req_raw.strip_suffix(":latest").unwrap_or(req_raw);
            let resolved_name = load_model_alias(req_raw)
                .or_else(|| load_model_alias(req_stripped))
                .map(|a| a.modelfile.from)
                .unwrap_or_else(|| req_stripped.to_owned());

            if let Some(arc_rt) = self.pool.acquire(Some(&resolved_name)) {
                let mut g = Self::lock_fixed_recover(&arc_rt);
                g.set_cancel_flag(Some(Arc::clone(&self.cancel_generation)));
                return Ok(Some(f(&mut g)));
            }

            // Check if primary already matches; otherwise attempt zero-friction on-demand auto-load.
            let need_autoload = match &self.slot {
                RuntimeSlot::Fixed(_) => false,
                RuntimeSlot::Optional(m) => {
                    let g = Self::lock_optional_recover(m);
                    match g.as_ref() {
                        None => true,
                        Some(rt) => {
                            !primary_matches_requested(rt, req_raw)
                                && !primary_matches_requested(rt, &resolved_name)
                        }
                    }
                }
            };

            if need_autoload
                && let Some((model_path, alias_mf)) =
                    resolve_local_model_spec(req_raw).or_else(|| resolve_local_model_spec(&resolved_name))
            {
                let mut cfg = RuntimeConfig::for_profile(self.current_profile());
                if let Some(ref mf) = alias_mf
                    && let Some(ctx) = mf.num_ctx
                {
                    cfg.context_len = Some(ctx);
                }
                if let Ok(mut rt) = CipanionRuntime::open(&model_path, cfg) {
                    if let Some(ref mf) = alias_mf {
                        for adapter in &mf.adapters {
                            let _ = rt.attach_lora_adapter(adapter, 1.0);
                        }
                    }
                    let _ = self.install_runtime(rt);
                    self.primary_keep_alive_ms
                        .store(default_autoload_keep_alive_ms(), Ordering::Relaxed);
                }
            }
        }

        self.primary_last_used_ms
            .store(unix_timestamp_ms(), Ordering::Relaxed);
        self.with_runtime_mut(f)
    }

    /// Updates `keep_alive_ms` on the model targeted by a request (and immediately reaps if `0`).
    fn apply_keep_alive(&self, requested: Option<&str>, keep_alive_ms: i64) {
        let now = unix_timestamp_ms();
        let resolved_req = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|req| {
                load_model_alias(req)
                    .map(|a| a.modelfile.from)
                    .unwrap_or_else(|| req.strip_suffix(":latest").unwrap_or(req).to_owned())
            });
        let applied_pool = if let Some(ref resolved) = resolved_req {
            self.pool.set_keep_alive(Some(resolved), keep_alive_ms)
        } else {
            false
        };
        let primary_matches = match &self.slot {
            RuntimeSlot::Fixed(_) => false,
            RuntimeSlot::Optional(m) => {
                let g = Self::lock_optional_recover(m);
                match g.as_ref() {
                    None => false,
                    Some(rt) => match resolved_req.as_deref() {
                        None => true,
                        Some(req_s) => primary_matches_requested(rt, req_s),
                    },
                }
            }
        };
        if primary_matches || !applied_pool {
            self.primary_keep_alive_ms
                .store(keep_alive_ms, Ordering::Relaxed);
            self.primary_last_used_ms.store(now, Ordering::Relaxed);
        }
        if keep_alive_ms == 0 {
            self.reap_expired_models();
        }
    }

    /// Unloads idle models whose `keep_alive` TTL has expired (both primary slot and pool).
    fn reap_expired_models(&self) -> usize {
        let now = unix_timestamp_ms();
        let mut reaped = self.pool.reap_expired(now);

        let ttl = self.primary_keep_alive_ms.load(Ordering::Relaxed);
        if ttl >= 0 && !self.generating.load(Ordering::Relaxed) {
            let last = self.primary_last_used_ms.load(Ordering::Relaxed);
            if now.saturating_sub(last) >= (ttl as u64)
                && let RuntimeSlot::Optional(m) = &self.slot
                && let Ok(mut g) = m.try_lock()
                && g.is_some()
            {
                *g = None;
                self.primary_keep_alive_ms.store(-1, Ordering::Relaxed);
                let prof = self.current_profile();
                if let Ok(mut slot) = self.cached_status_inner.lock() {
                    *slot = format_standby_status_inner(&self.host_hw, prof);
                }
                if let Ok(mut slot) = self.cached_metrics.lock() {
                    *slot = "cipanion_up 1\ncipanion_generating 0\n".to_owned();
                }
                reaped += 1;
            }
        }
        reaped
    }

    /// Total number of resident models across both the primary slot and [`MultiModelPool`].
    fn total_loaded_models(&self) -> usize {
        let primary_loaded = match &self.slot {
            RuntimeSlot::Fixed(_) => 1,
            RuntimeSlot::Optional(m) => match m.try_lock() {
                Ok(g) => usize::from(g.is_some()),
                Err(_) => 1,
            },
        };
        primary_loaded + self.pool.telemetry().loaded_models
    }

    /// Submits a text-only completion/chat request (streaming or non-streaming) into the
    /// iteration-level continuous batcher when `num_parallel > 1`, returning a receiver for
    /// real-time [`BatchStreamEvent`] items without blocking concurrent callers.
    fn submit_continuous_batch(
        self: &Arc<Self>,
        req_model: Option<&str>,
        prompt_text: Option<String>,
        chat_messages: Option<Vec<ChatMessage>>,
        params: GenerationParams,
        cancel: Arc<AtomicBool>,
    ) -> Result<Option<(String, mpsc::Receiver<BatchStreamEvent>)>> {
        let model_key = req_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("__default__")
            .to_ascii_lowercase();

        // Fast path without touching the runtime mutex when a continuous batch worker is already running!
        {
            let mut st = self.batcher.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.active_models.contains(&model_key) {
                let model_id = st
                    .active_model_ids
                    .get(&model_key)
                    .cloned()
                    .unwrap_or_else(|| "cipanion".to_owned());
                let queue = st
                    .queues
                    .entry(model_key.clone())
                    .or_insert_with(|| {
                        Arc::new(ContinuousBatchQueue::with_telemetry_and_limit(
                            Arc::clone(&self.batcher.telemetry),
                            self.max_queue_depth,
                        ))
                    })
                    .clone();
                let (tx, rx) = mpsc::channel();
                if queue
                    .try_push(ContinuousBatchRequest {
                        prompt_text,
                        chat_messages,
                        params,
                        tx,
                        cancel,
                    })
                    .is_err()
                {
                    return Err(RuntimeError::Overloaded(format!(
                        "inference batch queue full ({} waiting); retry shortly",
                        self.max_queue_depth
                    )));
                }
                return Ok(Some((model_id, rx)));
            }
        }

        // No active worker yet: briefly resolve/ensure model ID via `with_target_model_mut`.
        let preflight = self.with_target_model_mut(req_model, |rt| -> Result<String> {
            if chat_messages.is_some() && rt.is_embedding_only() {
                return Err(RuntimeError::Http(format!(
                    "Active model `{}` is an Embedding-Only model (for vector search / RAG via POST /v1/embeddings), not a Chat/Instruct LLM. Please switch to a Chat/Instruct model (e.g., Qwen2.5, Qwen3, Gemma 3/4, Llama 3) in Model Hub.",
                    rt.model_id()
                )));
            }
            Ok(rt.model_id().to_owned())
        })?;
        let model_id = match preflight {
            Some(Ok(id)) => id,
            Some(Err(e)) => return Err(e),
            None => return Ok(None),
        };

        let (tx, rx) = mpsc::channel();
        let batch_req = ContinuousBatchRequest {
            prompt_text,
            chat_messages,
            params,
            tx,
            cancel,
        };

        let (queue, need_spawn) = {
            let mut st = self.batcher.state.lock().unwrap_or_else(|e| e.into_inner());
            let q = st
                .queues
                .entry(model_key.clone())
                .or_insert_with(|| {
                    Arc::new(ContinuousBatchQueue::with_telemetry_and_limit(
                        Arc::clone(&self.batcher.telemetry),
                        self.max_queue_depth,
                    ))
                })
                .clone();
            if q.try_push(batch_req).is_err() {
                return Err(RuntimeError::Overloaded(format!(
                    "inference batch queue full ({} waiting); retry shortly",
                    self.max_queue_depth
                )));
            }
            let spawn = st.active_models.insert(model_key.clone());
            st.active_model_ids.insert(model_key.clone(), model_id.clone());
            (q, spawn)
        };

        if need_spawn {
            let shared_bg = Arc::clone(self);
            let req_model_owned = req_model.map(str::to_owned);
            let key_bg = model_key;
            let q_bg = queue;
            std::thread::Builder::new()
                .name("cipanion-cbatch".to_owned())
                .spawn(move || {
                    let guard = ContinuousWorkerGuard {
                        batcher: &shared_bg.batcher,
                        key: key_bg.clone(),
                        queue: Arc::clone(&q_bg),
                        disarmed: AtomicBool::new(false),
                    };
                    let max_batch = shared_bg.pool.num_parallel().max(1);
                    loop {
                        let res = shared_bg.with_target_model_mut(
                            req_model_owned.as_deref(),
                            |rt| -> Result<(String, String)> {
                                rt.run_continuous_batch_queue(&q_bg, max_batch)?;
                                Ok((
                                    format_status_inner(rt),
                                    format_prometheus_metrics(rt, false),
                                ))
                            },
                        );
                        match res {
                            Ok(Some(Ok((fresh_st, fresh_m)))) => {
                                if let Ok(mut slot) = shared_bg.cached_status_inner.lock() {
                                    *slot = fresh_st;
                                }
                                if let Ok(mut slot) = shared_bg.cached_metrics.lock() {
                                    *slot = fresh_m;
                                }
                            }
                            Ok(Some(Err(e))) => {
                                let msg = e.to_string();
                                for req in q_bg.pop_up_to(usize::MAX) {
                                    let _ = req.tx.send(BatchStreamEvent::Error(msg.clone()));
                                }
                            }
                            Ok(None) => {
                                for req in q_bg.pop_up_to(usize::MAX) {
                                    let _ = req.tx.send(BatchStreamEvent::Error(
                                        "no model loaded".to_owned(),
                                    ));
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                for req in q_bg.pop_up_to(usize::MAX) {
                                    let _ = req.tx.send(BatchStreamEvent::Error(msg.clone()));
                                }
                            }
                        }

                        // Atomically exit only if the queue is still empty while holding batcher.state.
                        let mut st = shared_bg
                            .batcher
                            .state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if q_bg.is_empty() {
                            st.active_models.remove(&key_bg);
                            st.active_model_ids.remove(&key_bg);
                            st.queues.remove(&key_bg);
                            guard.disarm();
                            break;
                        }
                    }
                })
                .map_err(RuntimeError::Io)?;
        }

        Ok(Some((model_id, rx)))
    }

    fn should_use_continuous_batch(&self, req_model: Option<&str>) -> bool {
        if self.pool.num_parallel() <= 1 {
            return false;
        }
        let model_key = req_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("__default__")
            .to_ascii_lowercase();
        {
            let st = self.batcher.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.active_models.contains(&model_key) {
                return true;
            }
        }
        !matches!(
            self.with_target_model_mut(req_model, |rt| rt.prefers_direct_gpu_resident()),
            Ok(Some(true))
        )
    }

    /// Executes a non-streaming completion or text-only chat request via the iteration-level
    /// continuous batcher when `num_parallel > 1`, or synchronously otherwise.
    fn run_text_completion_batched(
        self: &Arc<Self>,
        req_model: Option<&str>,
        prompt_text: Option<String>,
        chat_messages: Option<Vec<ChatMessage>>,
        params: GenerationParams,
    ) -> Result<Option<BatchedCompletionResult>> {
        if self.should_use_continuous_batch(req_model) {
            let cancel = Arc::new(AtomicBool::new(false));
            let Some((model_id, rx)) = self.submit_continuous_batch(
                req_model,
                prompt_text,
                chat_messages,
                params,
                cancel,
            )? else {
                return Ok(None);
            };
            while let Ok(ev) = rx.recv() {
                match ev {
                    BatchStreamEvent::Token { .. } => {}
                    BatchStreamEvent::Done(stats) => {
                        return Ok(Some((model_id, stats, None)));
                    }
                    BatchStreamEvent::Error(msg) => {
                        return Err(RuntimeError::Http(msg));
                    }
                }
            }
            return Err(RuntimeError::Http(
                "continuous batch worker closed before completion".to_owned(),
            ));
        }

        let outcome = self.with_target_model_mut(
            req_model,
            |rt| -> Result<(String, crate::session::GenerationStats, String, String)> {
                if chat_messages.is_some() && rt.is_embedding_only() {
                    return Err(RuntimeError::Http(format!(
                        "Active model `{}` is an Embedding-Only model (for vector search / RAG via POST /v1/embeddings), not a Chat/Instruct LLM. Please switch to a Chat/Instruct model (e.g., Qwen2.5, Qwen3, Gemma 3/4, Llama 3) in Model Hub.",
                        rt.model_id()
                    )));
                }
                let model_id = rt.model_id().to_owned();
                let stats = if let Some(ref msgs) = chat_messages {
                    rt.generate_chat(msgs, &params, |_| true)?
                } else {
                    rt.generate(prompt_text.as_deref().unwrap_or(""), &params, |_| true)?
                };
                Ok((
                    model_id,
                    stats,
                    format_status_inner(rt),
                    format_prometheus_metrics(rt, false),
                ))
            },
        )?;

        match outcome {
            Some(Ok((mid, stats, st, met))) => Ok(Some((mid, stats, Some((st, met))))),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }

    fn install_runtime(&self, new_rt: CipanionRuntime) -> Result<()> {
        let profile = new_rt.profile();
        let fresh_status = format_status_inner(&new_rt);
        let fresh_metrics = format_prometheus_metrics(&new_rt, false);
        match &self.slot {
            RuntimeSlot::Fixed(m) => {
                let mut g = Self::lock_fixed_recover(m);
                *g = new_rt;
            }
            RuntimeSlot::Optional(m) => {
                let mut g = Self::lock_optional_recover(m);
                // Preserve outgoing model in MultiModelPool when max_loaded_models > 1.
                if self.pool.max_loaded_models() > 1
                    && let Some(prev_rt) = g.take()
                {
                    let same_file = prev_rt.model_path() == new_rt.model_path();
                    let prev_path = Some(prev_rt.model_path().to_path_buf());
                    if !same_file {
                        self.pool.insert(prev_rt, prev_path, false);
                        self.pool
                            .evict_lru_if_over(self.pool.max_loaded_models().saturating_sub(1));
                    }
                }
                *g = Some(new_rt);
            }
        }
        if let Ok(mut p) = self.active_profile.lock() {
            *p = profile;
        }
        if let Ok(mut slot) = self.cached_status_inner.lock() {
            *slot = fresh_status;
        }
        if let Ok(mut slot) = self.cached_metrics.lock() {
            *slot = fresh_metrics;
        }
        self.primary_last_used_ms
            .store(unix_timestamp_ms(), Ordering::Relaxed);
        self.primary_keep_alive_ms.store(-1, Ordering::Relaxed);
        Ok(())
    }

    fn unload_runtime(&self) -> Result<bool> {
        let prof = self.current_profile();
        let unloaded = match &self.slot {
            RuntimeSlot::Fixed(m) => {
                let mut g = Self::lock_fixed_recover(m);
                g.clear_kv_cache();
                if let Ok(mut slot) = self.cached_status_inner.lock() {
                    *slot = format_status_inner(&g);
                }
                false
            }
            RuntimeSlot::Optional(m) => {
                let mut g = Self::lock_optional_recover(m);
                *g = None;
                if let Ok(mut slot) = self.cached_status_inner.lock() {
                    *slot = format_standby_status_inner(&self.host_hw, prof);
                }
                if let Ok(mut slot) = self.cached_metrics.lock() {
                    *slot = "cipanion_up 1\ncipanion_generating 0\n".to_owned();
                }
                true
            }
        };
        Ok(unloaded)
    }
}

struct BusyGuard<'a> {
    generating: &'a AtomicBool,
    active_generations: &'a AtomicUsize,
    cancel: &'a AtomicBool,
}

impl<'a> BusyGuard<'a> {
    fn enter(shared: &'a ServerShared) -> Self {
        let prev = shared.active_generations.fetch_add(1, Ordering::SeqCst);
        if prev == 0 {
            shared.cancel_generation.store(false, Ordering::SeqCst);
        }
        shared.generating.store(true, Ordering::SeqCst);
        Self {
            generating: &shared.generating,
            active_generations: &shared.active_generations,
            cancel: &shared.cancel_generation,
        }
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        if self.active_generations.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.cancel.store(false, Ordering::SeqCst);
            self.generating.store(false, Ordering::SeqCst);
        }
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: String,
    raw_body: Vec<u8>,
    content_type: Option<String>,
    auth_token: Option<String>,
}

fn handle_connection(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let req = match read_http_request(stream) {
        Ok(r) => r,
        Err(RuntimeError::Http(msg)) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
            return Ok(());
        }
        Err(e) => return Err(e),
    };

    let path = req.path.split('?').next().unwrap_or(&req.path);

    if req.method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS\r\n\
            Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, HTTP-Referer, X-Title\r\n\
            Access-Control-Allow-Private-Network: true\r\n\
            Access-Control-Max-Age: 600\r\n\
            Content-Length: 0\r\n\
            Connection: close\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        let _ = stream.flush();
        return Ok(());
    }

    let req_started = std::time::Instant::now();
    reset_request_telemetry();
    let client_ip = stream
        .peer_addr()
        .map(|a| a.ip().to_string())
        .unwrap_or_else(|_| "unknown".to_owned());

    let requested_model_hint: Option<String> = if req.body.contains("\"model\"") {
        parse_json(&req.body)
            .ok()
            .and_then(|v| v.get("model").and_then(JsonValue::as_str).map(str::to_owned))
    } else {
        None
    };

    let principal: AuthPrincipal = if let Some(req_role) =
        required_role_for_route(req.method.as_str(), path)
    {
        match shared.rbac.authorize(
            req.auth_token.as_deref(),
            req_role,
            requested_model_hint.as_deref(),
        ) {
            Ok(p) => p,
            Err(denial) => {
                let (code, reason) = denial.http_status();
                let msg = denial.message();
                if let Some(ref audit) = shared.audit {
                    let _ = audit.record(&AuditEvent {
                        key_id: "denied".to_owned(),
                        role: "none".to_owned(),
                        client_ip,
                        method: req.method.clone(),
                        path: path.to_owned(),
                        model: requested_model_hint.unwrap_or_default(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        latency_ms: req_started.elapsed().as_millis() as u64,
                        status: code,
                    });
                }
                let err_body = if path.starts_with("/v1/messages") {
                    format!(
                        r#"{{"type":"error","error":{{"type":"authentication_error","message":{}}}}}"#,
                        json_string(msg)
                    )
                } else {
                    format!(
                        r#"{{"error":{{"message":{},"type":"authentication_error","code":{code}}}}}"#,
                        json_string(msg)
                    )
                };
                write_json_response(stream, code, reason, &err_body)?;
                return Ok(());
            }
        }
    } else {
        AuthPrincipal {
            key_id: "public".to_owned(),
            role: crate::governance::ApiRole::ReadOnly,
        }
    };
    let _slot_guard = shared.pool.enter_slot();

    match (req.method.as_str(), path) {
        ("GET", "/v1/admin/governance") => {
            let pool_t = shared.pool.telemetry();
            let total_loaded = shared.total_loaded_models();
            let cb_t = shared.batcher.telemetry_snapshot();
            let http_active = shared.http_pool_stats.active_workers.load(Ordering::Relaxed);
            let http_peak = shared.http_pool_stats.peak_active_workers.load(Ordering::Relaxed);
            let http_queued = shared.http_pool_stats.queued_conns.load(Ordering::Relaxed);
            let http_503 = shared.http_pool_stats.rejected_503.load(Ordering::Relaxed);
            let body = format!(
                r#"{{"governance":{},"pool":{{"max_loaded_models":{},"loaded_models":{},"num_parallel":{},"active_slots":{},"total_evictions":{},"batcher_runs":{},"batcher_requests":{}}},"continuous_batch":{{"active_slots":{},"waiting_requests":{},"total_batches":{},"total_requests":{},"paged_kv_blocks_used":{},"paged_kv_blocks_total":{},"paged_kv_prefix_hits":{},"rejected_requests":{}}},"http_pool":{{"active_workers":{},"peak_active_workers":{},"queued_connections":{},"rejected_503":{}}},"audit_enabled":{}}}"#,
                shared.rbac.format_status_json(),
                pool_t.max_loaded_models,
                total_loaded,
                pool_t.num_parallel,
                pool_t.active_slots,
                pool_t.total_evictions,
                cb_t.total_batches,
                cb_t.total_requests,
                cb_t.active_slots,
                cb_t.waiting_requests,
                cb_t.total_batches,
                cb_t.total_requests,
                cb_t.paged_kv_blocks_used,
                cb_t.paged_kv_blocks_total,
                cb_t.paged_kv_prefix_hits,
                cb_t.rejected_requests,
                http_active,
                http_peak,
                http_queued,
                http_503,
                shared.audit.is_some(),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("GET", "/v1/admin/audit/verify") => {
            if let Some(ref audit) = shared.audit {
                match verify_audit_log_chain(audit.path()) {
                    Ok(rep) => {
                        let corrupt = rep
                            .first_corrupt_line
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| "null".to_owned());
                        let body = format!(
                            r#"{{"valid":{},"entries_checked":{},"first_corrupt_line":{corrupt},"head_hash":{}}}"#,
                            rep.valid,
                            rep.entries_checked,
                            json_string(&rep.head_hash)
                        );
                        write_json_response(stream, 200, "OK", &body)?;
                    }
                    Err(e) => {
                        write_json_response(
                            stream,
                            500,
                            "Internal Server Error",
                            &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
                        )?;
                    }
                }
            } else {
                write_json_response(
                    stream,
                    200,
                    "OK",
                    r#"{"valid":true,"entries_checked":0,"first_corrupt_line":null,"audit_enabled":false}"#,
                )?;
            }
        }
        ("GET", "/") | ("GET", "/index.html") => {
            write_html_response(stream, 200, "OK", INDEX_HTML)?;
        }
        ("GET", "/manifest.webmanifest") | ("GET", "/manifest.json") => {
            write_text_response(
                stream,
                200,
                "OK",
                "application/manifest+json; charset=utf-8",
                MANIFEST_JSON,
            )?;
        }
        ("GET", "/sw.js") => {
            write_service_worker_response(stream, SERVICE_WORKER_JS)?;
        }
        ("GET", "/icons/icon-192.png") => {
            write_binary_response(stream, 200, "OK", "image/png", ICON_192_PNG)?;
        }
        ("GET", "/icons/icon-512.png") => {
            write_binary_response(stream, 200, "OK", "image/png", ICON_512_PNG)?;
        }
        ("HEAD", "/") => {
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            stream.write_all(resp.as_bytes())?;
            let _ = stream.flush();
        }
        ("GET", "/health") => {
            let body = format!(
                r#"{{"status":"ok","engine":"cipanion","edition":"{}"}}"#,
                crate::webui::EDITION_NAME
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("POST", "/api/generation/stop") | ("POST", "/api/stop") => {
            let was_generating = shared.generating.load(Ordering::Relaxed);
            if was_generating {
                shared.cancel_generation.store(true, Ordering::SeqCst);
            } else {
                shared.cancel_generation.store(false, Ordering::SeqCst);
            }
            let body = format!(
                r#"{{"ok":true,"was_generating":{was_generating},"stopping":{was_generating}}}"#
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("GET", "/api/system/network") => {
            let body = format_network_info_json(shared, None);
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("GET", "/api/system/connect-info") => {
            let body = format_connect_info_json(shared);
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("POST", "/api/system/network/lan") => {
            let is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !is_loopback {
                write_json_response(
                    stream,
                    403,
                    "Forbidden",
                    r#"{"error":{"message":"Wi-Fi LAN access can only be toggled from the local computer.","type":"forbidden"}}"#,
                )?;
            } else {
                let parsed = if req.body.trim().is_empty() {
                    None
                } else {
                    parse_json(&req.body).ok()
                };
                let enable = parsed
                    .as_ref()
                    .and_then(|v| v.get("enabled"))
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(true);
                match shared.set_lan_access(enable) {
                    Ok(msg) => {
                        let body = format_network_info_json(shared, msg.as_deref());
                        write_json_response(stream, 200, "OK", &body)?;
                    }
                    Err(msg) => {
                        let body = format!(
                            r#"{{"error":{{"message":{},"type":"lan_access_error"}}}}"#,
                            json_string(&msg)
                        );
                        write_json_response(stream, 400, "Bad Request", &body)?;
                    }
                }
            }
        }
        ("POST", "/api/system/network/firewall") => {
            let is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !is_loopback {
                write_json_response(
                    stream,
                    403,
                    "Forbidden",
                    r#"{"error":{"message":"Firewall configuration can only be triggered from the local computer.","type":"forbidden"}}"#,
                )?;
            } else {
                match request_windows_firewall_allow(shared.bind_port) {
                    Ok(msg) => {
                        shared.invalidate_firewall_cache();
                        let body = format_network_info_json(shared, Some(&msg));
                        write_json_response(stream, 200, "OK", &body)?;
                    }
                    Err(msg) => {
                        shared.invalidate_firewall_cache();
                        let body = format!(
                            r#"{{"error":{{"message":{},"type":"firewall_error"}}}}"#,
                            json_string(&msg)
                        );
                        write_json_response(stream, 400, "Bad Request", &body)?;
                    }
                }
            }
        }
        ("GET", "/api/system/agents") => {
            let is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !is_loopback {
                write_json_response(
                    stream,
                    403,
                    "Forbidden",
                    r#"{"error":{"message":"Agent status can only be inspected from the local computer.","type":"forbidden"}}"#,
                )?;
            } else {
                let base_url = format!("http://127.0.0.1:{}", shared.bind_port);
                let model_id = current_active_model_label(shared);
                let body = format_agents_status_json(&base_url, &model_id);
                write_json_response(stream, 200, "OK", &body)?;
            }
        }
        ("POST", "/api/system/agents/connect") => {
            let is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !is_loopback {
                write_json_response(
                    stream,
                    403,
                    "Forbidden",
                    r#"{"error":{"message":"Coding agent auto-configuration can only run from the local computer.","type":"forbidden"}}"#,
                )?;
            } else {
                let parsed = parse_json(&req.body).ok();
                let agent_raw = parsed
                    .as_ref()
                    .and_then(|v| v.get("agent"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("");
                let disconnect = parsed
                    .as_ref()
                    .and_then(|v| v.get("disconnect"))
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                let model_id = parsed
                    .as_ref()
                    .and_then(|v| v.get("model"))
                    .and_then(JsonValue::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| current_active_model_label(shared));
                let base_url = format!("http://127.0.0.1:{}", shared.bind_port);
                let agents: Vec<CodingAgentKind> = if agent_raw.eq_ignore_ascii_case("all") {
                    CodingAgentKind::ALL.to_vec()
                } else if let Some(kind) = CodingAgentKind::parse(agent_raw) {
                    vec![kind]
                } else {
                    Vec::new()
                };
                if agents.is_empty() {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        r#"{"error":{"message":"Invalid agent name (expected claude, codex, cline, cursor, opencode, or all).","type":"invalid_request_error"}}"#,
                    )?;
                } else {
                    let mut messages = Vec::new();
                    let mut err_msg: Option<String> = None;
                    for a in agents {
                        let res = if disconnect {
                            disconnect_agent(a, false)
                        } else {
                            connect_agent(a, &base_url, "cipanion", &model_id, false)
                        };
                        match res {
                            Ok(r) => messages.push(r.message),
                            Err(e) => {
                                err_msg = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(msg) = err_msg {
                        let body = format!(
                            r#"{{"error":{{"message":{},"type":"agent_connect_error"}}}}"#,
                            json_string(&msg)
                        );
                        write_json_response(stream, 400, "Bad Request", &body)?;
                    } else {
                        let status_json = format_agents_status_json(&base_url, &model_id);
                        let joined = messages.join(" • ");
                        let body = format!(
                            r#"{{"ok":true,"message":{},"state":{}}}"#,
                            json_string(&joined),
                            status_json
                        );
                        write_json_response(stream, 200, "OK", &body)?;
                    }
                }
            }
        }
        ("GET", "/api/system/advisor") => {
            let live_hw = advisor_hardware_profile(shared);
            let rep = build_hardware_advice(&live_hw);
            let body = format_hardware_advice_json(&rep);
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("GET", "/api/system/autotune") => {
            let engine = ComputeEngine::new(ComputeConfig::default());
            let profile = load_or_run_autotune(&engine, false);
            write_json_response(stream, 200, "OK", &profile.to_json())?;
        }
        ("POST", "/api/system/autotune") => {
            let is_loopback = stream
                .peer_addr()
                .map(|a| a.ip().is_loopback())
                .unwrap_or(false);
            if !is_loopback {
                write_json_response(
                    stream,
                    403,
                    "Forbidden",
                    r#"{"error":{"message":"Kernel auto-tuning can only be triggered from the local computer.","type":"forbidden"}}"#,
                )?;
            } else {
                let engine = ComputeEngine::new(ComputeConfig::default());
                let profile = load_or_run_autotune(&engine, true);
                write_json_response(stream, 200, "OK", &profile.to_json())?;
            }
        }
        ("GET", "/api/system/update-check") => {
            let force_refresh = req.path.contains("refresh=1") || req.path.contains("refresh=true");
            let info = shared.update_cache.check(force_refresh);
            let body = format_update_info_json(&info);
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("POST", "/api/system/update") => {
            let parsed = if req.body.trim().is_empty() {
                None
            } else {
                parse_json(&req.body).ok()
            };
            let requested_version = parsed
                .as_ref()
                .and_then(|v| v.get("version"))
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let restart_ui = parsed
                .as_ref()
                .and_then(|v| v.get("restart_ui"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            let restart_mode_str = parsed
                .as_ref()
                .and_then(|v| v.get("restart_mode"))
                .and_then(JsonValue::as_str);
            let force = parsed
                .as_ref()
                .and_then(|v| v.get("force"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);

            let info = shared.update_cache.check(true);
            if !force && requested_version.is_none() && !info.update_available {
                let body = format!(
                    r#"{{"started":false,"from_version":{},"to_version":{},"message":{}}}"#,
                    json_string(&info.current_version),
                    json_string(&info.latest_version),
                    json_string(&format!(
                        "Already up to date on Cipanion v{}.",
                        info.current_version
                    ))
                );
                write_json_response(stream, 200, "OK", &body)?;
            } else {
                let target_ver = requested_version.unwrap_or(info.latest_version.as_str());
                let restart_mode = resolve_http_restart_mode(
                    restart_mode_str,
                    restart_ui,
                    is_running_desktop_studio_binary(),
                );
                let effective_host = if shared.dynamic_lan_ip().is_some() {
                    "0.0.0.0"
                } else {
                    shared.bind_host.as_str()
                };
                match trigger_self_update_with_options(
                    Some(target_ver),
                    restart_mode,
                    true,
                    Some(effective_host),
                    Some(shared.bind_port),
                ) {
                    Ok(rep) => {
                        let body = format!(
                            r#"{{"started":{},"from_version":{},"to_version":{},"detached":{},"message":{}}}"#,
                            rep.started,
                            json_string(&rep.from_version),
                            json_string(&rep.to_version),
                            rep.detached,
                            json_string(&rep.message)
                        );
                        write_json_response(stream, 200, "OK", &body)?;
                    }
                    Err(e) => {
                        let body = format!(
                            r#"{{"error":{{"message":{},"type":"update_error"}}}}"#,
                            json_string(&e.to_string())
                        );
                        write_json_response(stream, 400, "Bad Request", &body)?;
                    }
                }
            }
        }
        ("GET", "/metrics") => {
            let is_gen = shared.generating.load(Ordering::Relaxed);
            let mut body = match shared.try_with_runtime(|rt| format_prometheus_metrics(rt, is_gen)) {
                Ok(Some(fresh)) => {
                    if let Ok(mut slot) = shared.cached_metrics.lock() {
                        *slot = fresh.clone();
                    }
                    fresh
                }
                Ok(None) => format!("cipanion_up 1\ncipanion_generating {}\n", u8::from(is_gen)),
                Err(()) => shared
                    .cached_metrics
                    .lock()
                    .map(|s| s.clone())
                    .unwrap_or_else(|_| "cipanion_up 1\n".to_owned()),
            };
            let tap_tel = shared.tap_engine.telemetry();
            let cb_t = shared.batcher.telemetry_snapshot();
            let hp = &shared.http_pool_stats;
            body.push_str(&format!(
                "cipanion_tap_requests_total {}\ncipanion_tap_questions_total {}\ncipanion_tap_avg_latency_us {:.2}\n\
                 cipanion_continuous_batch_active_slots {}\n\
                 cipanion_continuous_batch_waiting_requests {}\n\
                 cipanion_continuous_batch_batches_total {}\n\
                 cipanion_continuous_batch_requests_total {}\n\
                 cipanion_paged_kv_blocks_used {}\n\
                 cipanion_paged_kv_blocks_total {}\n\
                 cipanion_paged_kv_prefix_hits_total {}\n\
                 cipanion_batch_queue_rejected_total {}\n\
                 cipanion_http_workers_active {}\n\
                 cipanion_http_workers_peak {}\n\
                 cipanion_http_connections_queued {}\n\
                 cipanion_http_503_rejected_total {}\n\
                 cipanion_num_parallel_limit {}\n",
                tap_tel.total_requests,
                tap_tel.total_questions,
                tap_tel.avg_latency_us,
                cb_t.active_slots,
                cb_t.waiting_requests,
                cb_t.total_batches,
                cb_t.total_requests,
                cb_t.paged_kv_blocks_used,
                cb_t.paged_kv_blocks_total,
                cb_t.paged_kv_prefix_hits,
                cb_t.rejected_requests,
                hp.active_workers.load(Ordering::Relaxed),
                hp.peak_active_workers.load(Ordering::Relaxed),
                hp.queued_conns.load(Ordering::Relaxed),
                hp.rejected_503.load(Ordering::Relaxed),
                shared.pool.num_parallel(),
            ));
            write_text_response(
                stream,
                200,
                "OK",
                "text/plain; version=0.0.4; charset=utf-8",
                &body,
            )?;
        }
        ("GET", "/api/status") => {
            let is_gen = shared.generating.load(Ordering::Relaxed);
            let prof = shared.current_profile();
            let inner = match shared.try_with_runtime(format_status_inner) {
                Ok(Some(fresh)) => {
                    if let Ok(mut slot) = shared.cached_status_inner.lock() {
                        *slot = fresh.clone();
                    }
                    fresh
                }
                Ok(None) => {
                    let st = format_standby_status_inner(&shared.host_hw, prof);
                    if let Ok(mut slot) = shared.cached_status_inner.lock() {
                        *slot = st.clone();
                    }
                    st
                }
                Err(()) => shared
                    .cached_status_inner
                    .lock()
                    .map(|s| s.clone())
                    .unwrap_or_default(),
            };
            let dl_json = shared.downloader.snapshot_json();
            let body = if inner.is_empty() {
                format!(r#"{{"generating":{is_gen},"download":{dl_json}}}"#)
            } else {
                format!(r#"{{"generating":{is_gen},{inner},"download":{dl_json}}}"#)
            };
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("GET", "/api/models/local") => {
            let live_hw = advisor_hardware_profile(shared);
            let body = format_models_hub_json(&live_hw, &shared.downloader);
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("GET", "/api/models/discover") => {
            handle_models_discover(stream, shared, &req.path)?;
        }
        ("GET", "/api/models/hf-repo") => {
            handle_models_hf_repo(stream, shared, &req.path)?;
        }
        ("POST", "/api/models/load") => {
            handle_model_load(stream, shared, &req.body)?;
        }
        ("GET", "/api/models/lora") => {
            let body = shared
                .with_runtime_mut(|rt| {
                    let items: Vec<String> = rt
                        .lora_adapters()
                        .adapters()
                        .iter()
                        .map(|a| {
                            format!(
                                r#"{{"name":{},"path":{},"scale":{:.4},"alpha":{:.4},"adapted_tensors":{}}}"#,
                                json_string(&a.name),
                                json_string(&a.path.to_string_lossy()),
                                a.scale,
                                a.alpha,
                                a.num_adapted_tensors()
                            )
                        })
                        .collect();
                    format!(r#"{{"adapters":[{}]}}"#, items.join(","))
                })?
                .unwrap_or_else(|| r#"{"adapters":[]}"#.to_owned());
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("POST", "/api/models/lora") => {
            handle_model_lora_attach(stream, shared, &req.body)?;
        }
        ("POST", "/api/models/lora/clear") => {
            let cleared = shared
                .with_runtime_mut(|rt| {
                    rt.clear_lora_adapters();
                    true
                })?
                .unwrap_or(false);
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"ok":true,"cleared":{cleared}}}"#),
            )?;
        }
        ("POST", "/api/models/unload") => {
            let target_model = parse_json(&req.body)
                .ok()
                .and_then(|v| v.get("model").and_then(JsonValue::as_str).map(str::to_owned));
            if let Some(ref target) = target_model {
                let removed = shared.pool.unload(Some(target));
                if removed == 0 {
                    let _ = shared.unload_runtime()?;
                }
            } else {
                let _ = shared.pool.unload(None);
                let _ = shared.unload_runtime()?;
            }
            let remaining = shared.total_loaded_models();
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"ok":true,"loaded":{},"loaded_models":{remaining}}}"#, remaining > 0),
            )?;
        }
        ("POST", "/api/models/offload") => {
            handle_model_offload(stream, shared, &req.body)?;
        }
        ("POST", "/api/models/download") => {
            handle_model_download(stream, shared, &req.body)?;
        }
        ("POST", "/api/models/download/cancel") => {
            handle_model_download_cancel(stream, shared)?;
        }
        ("DELETE", "/api/delete") => {
            handle_ollama_delete(stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/memory") | ("GET", "/v1/memory") => {
            handle_studio_memory_list(stream, shared, &req.path)?;
        }
        ("POST", "/api/studio/memory") => {
            handle_studio_memory_add(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/memory/consolidate") | ("POST", "/v1/memory/generate") => {
            handle_studio_memory_consolidate(stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/memory/jobs") | ("GET", "/v1/memory/jobs") => {
            handle_studio_memory_jobs(stream, shared, &req.path)?;
        }
        ("POST", "/api/studio/memory/recall") | ("POST", "/v1/memory/retrieve") => {
            handle_studio_memory_recall(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/memory/sleep") | ("POST", "/v1/memory/sleep") => {
            handle_studio_memory_sleep(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/memory/delete") => {
            handle_studio_memory_delete(stream, shared, &req.body)?;
        }
        ("DELETE", p) if p.starts_with("/v1/memory/") => {
            handle_v1_memory_delete(stream, shared, p)?;
        }
        ("GET", "/api/studio/projects") => {
            handle_studio_projects_list(stream, shared)?;
        }
        ("POST", "/api/studio/projects") => {
            handle_studio_projects_create(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/projects/update") => {
            handle_studio_projects_update(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/projects/delete") => {
            handle_studio_projects_delete(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/projects/sync") => {
            handle_studio_projects_sync(stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/rag/docs") => {
            handle_studio_rag_docs(stream, shared, &req.path)?;
        }
        ("POST", "/api/studio/rag/ingest") => {
            handle_studio_rag_ingest(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/extract-document") => {
            handle_studio_extract_document(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/rag/ingest-url") => {
            handle_studio_rag_ingest_url(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/rag/resync-urls") => {
            handle_studio_rag_resync_urls(stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/rag/neural/status") => {
            handle_studio_rag_neural_status(stream, shared, &req.path)?;
        }
        ("POST", "/api/studio/rag/neural/index") => {
            handle_studio_rag_neural_index(stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/rag/graph/status") => {
            handle_studio_rag_graph_status(stream, shared, &req.path)?;
        }
        ("POST", "/api/studio/rag/graph/build") => {
            handle_studio_rag_graph_build(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/rag/delete") => {
            handle_studio_rag_delete(stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/rag/query") => {
            handle_studio_rag_query(stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/rag/clusters") => {
            handle_studio_rag_clusters(stream, shared, &req.path)?;
        }
        ("GET", "/api/studio/rag/progress") => {
            handle_studio_rag_progress(stream, shared, &req.path)?;
        }
        ("POST", "/api/studio/web-search") => {
            handle_studio_web_search(stream, &req.body)?;
        }
        ("POST", "/api/cache/clear") => {
            let _ = shared.with_runtime_mut(|rt| {
                rt.clear_kv_cache();
                let fresh_status = format_status_inner(rt);
                let fresh_metrics = format_prometheus_metrics(rt, false);
                if let Ok(mut slot) = shared.cached_status_inner.lock() {
                    *slot = fresh_status;
                }
                if let Ok(mut slot) = shared.cached_metrics.lock() {
                    *slot = fresh_metrics;
                }
            })?;
            write_json_response(stream, 200, "OK", r#"{"ok":true,"cached_tokens":0}"#)?;
        }
        ("POST", "/api/cache/save") => {
            handle_kv_cache_save(stream, shared, &req.body)?;
        }
        ("POST", "/api/cache/load") => {
            handle_kv_cache_load(stream, shared, &req.body)?;
        }
        ("GET", "/v1/models") => {
            handle_openai_models(stream, shared)?;
        }
        ("POST", "/v1/completions") => {
            if let Err(err) = handle_completions(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        ("POST", "/v1/chat/completions") => {
            if let Err(err) = handle_chat_completions(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        ("POST", "/v1/embeddings") => {
            if let Err(err) = handle_embeddings(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        ("POST", "/v1/responses") => {
            if let Err(err) = handle_openai_responses(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        ("GET", "/api/audio/status") => {
            handle_audio_status(stream, shared)?;
        }
        ("POST", "/v1/audio/transcriptions") | ("POST", "/api/audio/transcribe") => {
            handle_audio_transcriptions(stream, shared, &req)?;
        }
        ("POST", "/mcp") => {
            match handle_mcp_jsonrpc(shared.as_ref(), &req.body) {
                Some(resp) => {
                    write_json_response(stream, 200, "OK", &resp)?;
                }
                None => {
                    write_json_response(stream, 202, "Accepted", r#"{"ok":true}"#)?;
                }
            }
        }
        ("GET", "/api/mcp/servers") => {
            let list = shared.mcp_registry.list();
            let body = format!(
                r#"{{"servers":[{}]}}"#,
                list.iter()
                    .map(McpServerEntry::to_json_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("POST", "/api/mcp/servers") => {
            handle_mcp_servers_mutate(stream, shared, &req.body)?;
        }
        ("POST", "/api/mcp/call") => {
            handle_mcp_client_call(stream, shared, &req.body)?;
        }
        // Anthropic Messages API (Claude Code & Anthropic SDK plug-and-play)
        ("POST", "/v1/messages") => {
            if let Err(err) = handle_anthropic_messages(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"type":"error","error":{{"type":"api_error","message":{}}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        ("POST", "/v1/messages/count_tokens") => {
            if let Err(err) = handle_anthropic_count_tokens(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"type":"error","error":{{"type":"api_error","message":{}}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        // Ollama Native API (VS Code, OpenCode, Open WebUI, Continue, Cline, n8n, Dify)
        ("GET", "/api/version") => {
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"version":"{}-cipanion"}}"#, env!("CARGO_PKG_VERSION")),
            )?;
        }
        ("GET", "/api/tags") => {
            handle_ollama_tags(stream, shared)?;
        }
        ("GET", "/api/ps") => {
            handle_ollama_ps(stream, shared)?;
        }
        ("POST", "/api/show") => {
            handle_ollama_show(stream, shared, &req.body)?;
        }
        ("POST", "/api/chat") => {
            if let Err(err) = handle_ollama_chat(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        ("POST", "/api/generate") => {
            if let Err(err) = handle_ollama_generate(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        ("POST", "/api/embed") => {
            if let Err(err) = handle_ollama_embed(stream, shared, &req.body, false) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        ("POST", "/api/embeddings") => {
            if let Err(err) = handle_ollama_embed(stream, shared, &req.body, true) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        ("POST", "/api/pull") => {
            if let Err(err) = handle_ollama_pull(stream, shared, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        ("POST", "/api/create") => {
            if let Err(err) = handle_ollama_create(stream, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        ("POST", "/api/copy") => {
            if let Err(err) = handle_ollama_copy(stream, &req.body) {
                let _ = write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{}}}"#, json_string(&err.to_string())),
                );
            }
        }
        // TAP System-1 Decision API (JEV & Laya wire-compatible + Dual-System Router)
        ("POST", "/v1/systemone") | ("POST", "/systemone") | ("POST", "/api/systemone") => {
            handle_system_one(stream, shared, &req.body)?;
        }
        ("POST", "/v1/tap/route") | ("POST", "/api/tap/route") => {
            handle_tap_dual_route(stream, shared, &req.body)?;
        }
        ("GET", "/api/tap/status") | ("GET", "/v1/systemone/status") => {
            let body = shared.tap_engine.telemetry().to_json_string();
            write_json_response(stream, 200, "OK", &body)?;
        }
        ("POST", "/api/tap/load") => {
            handle_tap_load(stream, shared, &req.body)?;
        }
        _ => {
            write_json_response(
                stream,
                404,
                "Not Found",
                r#"{"error":{"message":"endpoint not found","type":"invalid_request_error"}}"#,
            )?;
        }
    }

    let tel = take_request_telemetry();
    let total_tokens = tel.prompt_tokens.saturating_add(tel.completion_tokens) as u64;
    if total_tokens > 0 {
        shared
            .rbac
            .record_token_usage(&principal.key_id, total_tokens);
    }

    // Apply Ollama/OpenAI `keep_alive` TTL if provided on any inference endpoint.
    if req.method == "POST"
        && matches!(
            path,
            "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/api/embeddings"
                | "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/embeddings"
                | "/v1/messages"
                | "/v1/responses"
        )
        && let Ok(val) = parse_json(&req.body)
        && let Some(ka_val) = val.get("keep_alive")
        && let Some(ka_ms) = parse_keep_alive_ms(ka_val)
    {
        let ka_target = tel
            .model
            .as_deref()
            .or(requested_model_hint.as_deref());
        shared.apply_keep_alive(ka_target, ka_ms);
    }

    if let Some(ref audit) = shared.audit
        && (path.starts_with("/v1/") || path.starts_with("/api/"))
    {
        let _ = audit.record(&AuditEvent {
            key_id: principal.key_id,
            role: principal.role.as_str().to_owned(),
            client_ip,
            method: req.method,
            path: path.to_owned(),
            model: tel.model.or(requested_model_hint).unwrap_or_default(),
            prompt_tokens: tel.prompt_tokens,
            completion_tokens: tel.completion_tokens,
            latency_ms: req_started.elapsed().as_millis() as u64,
            status: tel.status,
        });
    }

    Ok(())
}

/// Applies default `SYSTEM` prompt and `PARAMETER` values from a resolved `Modelfile` alias
/// when the caller did not supply explicit overrides.
fn apply_modelfile_defaults(
    mf: &Modelfile,
    messages: &mut Vec<MultimodalMessage>,
    params: &mut GenerationParams,
) {
    if let Some(ref sys) = mf.system {
        let trimmed = sys.trim();
        if !trimmed.is_empty() && !messages.iter().any(|m| m.role == ChatRole::System) {
            messages.insert(
                0,
                MultimodalMessage {
                    role: ChatRole::System,
                    content: trimmed.to_owned(),
                    images: Vec::new(),
                },
            );
        }
    }
    if let Some(t) = mf.temperature {
        params.sampling.temperature = t.clamp(0.0, 2.0);
    }
    if let Some(tp) = mf.top_p {
        params.sampling.top_p = tp.clamp(0.05, 1.0);
    }
    if let Some(tk) = mf.top_k {
        params.sampling.top_k = tk;
    }
    if let Some(rp) = mf.repeat_penalty {
        params.sampling.repeat_penalty = rp.clamp(1.0, 2.0);
    }
    if let Some(mp) = mf.num_predict {
        params.max_tokens = mp.clamp(1, 32_768);
    }
    if let Some(seed) = mf.seed {
        params.sampling.seed = seed;
    }
    if params.stop_sequences.is_empty() && !mf.stop.is_empty() {
        params.stop_sequences = mf.stop.clone();
    }
}

/// Resolves any `Modelfile` alias, checks whether `requested` is already resident in either
/// the primary slot or [`MultiModelPool`], and otherwise auto-loads the matching local `.gguf`
/// (preserving co-resident models in [`MultiModelPool`] up to `max_loaded_models`).
fn ensure_model_loaded_for_request(
    shared: &Arc<ServerShared>,
    requested: Option<&str>,
) -> Result<Option<Modelfile>> {
    let raw_req = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.strip_suffix(":latest").unwrap_or(s));

    // Resolve saved `Modelfile` alias first (`cipanion create` / `POST /api/create`).
    let (req_owned, alias_mf): (Option<String>, Option<Modelfile>) = match raw_req {
        Some(r) => {
            if let Some(alias) = load_model_alias(r) {
                (Some(alias.modelfile.from.clone()), Some(alias.modelfile))
            } else {
                (Some(r.to_owned()), None)
            }
        }
        None => (None, None),
    };
    let req = req_owned.as_deref();

    let is_generic = req.is_none_or(|r| {
        r.eq_ignore_ascii_case("cipanion")
            || r.eq_ignore_ascii_case("default")
            || r.eq_ignore_ascii_case("local")
            || r.eq_ignore_ascii_case("auto")
    });

    // Fast path 1: already co-resident in MultiModelPool!
    if let Some(r) = req.filter(|_| !is_generic)
        && shared.pool.acquire(Some(r)).is_some()
    {
        return Ok(alias_mf);
    }

    let active_info: Option<(String, String, PathBuf)> = shared.with_runtime_mut(|rt| {
        let stem = rt
            .model_path()
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        (rt.model_id().to_owned(), stem, rt.model_path().to_path_buf())
    })?;

    if let (Some((active_id, active_stem, active_path)), Some(r)) = (&active_info, req) {
        let r_lower = r.to_ascii_lowercase();
        let active_stem_lower = active_stem.to_ascii_lowercase();
        let active_matches = is_generic
            || active_path == Path::new(r)
            || active_id.eq_ignore_ascii_case(r)
            || active_stem.eq_ignore_ascii_case(r)
            || (!r_lower.is_empty()
                && (active_id.to_ascii_lowercase().contains(&r_lower)
                    || active_stem_lower.contains(&r_lower)
                    || (!active_stem_lower.is_empty() && r_lower.contains(&active_stem_lower))));
        if active_matches {
            return Ok(alias_mf);
        }
    }
    if active_info.is_some() && is_generic {
        return Ok(alias_mf);
    }

    // Only attempt auto-load when running with a hot-swappable Optional slot.
    if matches!(shared.slot, RuntimeSlot::Fixed(_)) {
        return Ok(alias_mf);
    }

    // Resolve either via `resolve_local_model_spec` (supports direct paths & aliases) or local hub scan.
    let target_path = if let Some(r) = req.filter(|_| !is_generic) {
        if let Some((p, _)) = resolve_local_model_spec(r) {
            Some(p.to_string_lossy().into_owned())
        } else {
            let locals = scan_local_models(&shared.host_hw);
            let r_lower = r.to_ascii_lowercase();
            let catalog_filename = CURATED_MODELS
                .iter()
                .find(|c| c.id.eq_ignore_ascii_case(r) || c.name.eq_ignore_ascii_case(r))
                .map(|c| c.filename);

            locals
                .iter()
                .find(|m| {
                    let stem = Path::new(&m.filename)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&m.filename);
                    m.filename.eq_ignore_ascii_case(r)
                        || stem.eq_ignore_ascii_case(r)
                        || m.name.eq_ignore_ascii_case(r)
                        || catalog_filename.is_some_and(|cf| m.filename.eq_ignore_ascii_case(cf))
                        || stem.to_ascii_lowercase().contains(&r_lower)
                })
                .map(|m| m.path.clone())
        }
    } else if active_info.is_none() {
        let locals = scan_local_models(&shared.host_hw);
        locals
            .iter()
            .find(|m| !m.is_auxiliary_draft && !m.is_embedding_only)
            .or_else(|| locals.iter().find(|m| !m.is_auxiliary_draft))
            .map(|m| m.path.clone())
    } else {
        None
    };

    if let Some(path) = target_path {
        let mut cfg = RuntimeConfig::for_profile(shared.current_profile());
        if let Some(ref mf) = alias_mf
            && let Some(nc) = mf.num_ctx
        {
            cfg.context_len = Some(nc.max(128));
        }
        let mut new_rt = CipanionRuntime::open(&path, cfg)?;
        if let Some(ref mf) = alias_mf {
            for adapter_path in &mf.adapters {
                let _ = new_rt.attach_lora_adapter(adapter_path, 1.0);
            }
        }
        if active_info.is_none() {
            shared.install_runtime(new_rt)?;
        } else if shared.pool.max_loaded_models() > 1 {
            // True Multi-Model Co-Residency: keep primary model warm & insert new model into pool!
            shared.pool.insert(new_rt, Some(PathBuf::from(&path)), false);
            shared
                .pool
                .evict_lru_if_over(shared.pool.max_loaded_models().saturating_sub(1));
        } else {
            let _ = shared.unload_runtime();
            shared.install_runtime(new_rt)?;
        }
    }

    Ok(alias_mf)
}

fn handle_openai_models(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let active_opt = shared.with_runtime_mut(|rt| rt.model_id().to_owned())?;
    let created = unix_timestamp();
    let mut ids: Vec<String> = Vec::new();
    if let Some(id) = active_opt {
        ids.push(id);
    }
    for local in scan_local_models(&shared.host_hw) {
        if local.is_auxiliary_draft {
            continue;
        }
        let stem = Path::new(&local.filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&local.filename)
            .to_owned();
        if !ids.iter().any(|x| x.eq_ignore_ascii_case(&stem)) {
            ids.push(stem);
        }
    }
    let data = ids
        .iter()
        .map(|id| {
            format!(
                r#"{{"id":{},"object":"model","created":{created},"owned_by":"cipanion"}}"#,
                json_string(id)
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let body = format!(r#"{{"object":"list","data":[{data}]}}"#);
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn handle_completions(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let Some(prompt) = json.get("prompt").and_then(JsonValue::as_str) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `prompt`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    let suffix = json
        .get("suffix")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty());
    let req_model = json.get("model").and_then(JsonValue::as_str);
    let alias_mf = ensure_model_loaded_for_request(shared, req_model).ok().flatten();

    let effective_prompt: String = if let Some(suf) = suffix {
        shared
            .with_target_model_mut(req_model, |rt| {
                format_fim_prompt(&rt.arch().architecture, prompt, suf)
            })?
            .unwrap_or_else(|| format_fim_prompt("qwen2", prompt, suf))
    } else {
        prompt.to_owned()
    };

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let mut gen_params = parse_generation_params(&json);
    if let Some(ref mf) = alias_mf {
        let mut dummy = Vec::new();
        apply_modelfile_defaults(mf, &mut dummy, &mut gen_params);
    }

    let req_id = format!("cmpl-cipanion-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp();

    let _busy = BusyGuard::enter(shared);

    if !is_stream {
        match shared.run_text_completion_batched(
            req_model,
            Some(effective_prompt.clone()),
            None,
            gen_params,
        ) {
            Ok(Some((model_id, stats, fresh_meta))) => {
                record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
                let resp_body = format!(
                    r#"{{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{"text":{},"index":0,"finish_reason":{}}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                    json_string(&req_id),
                    created,
                    json_string(&model_id),
                    json_string(&stats.text),
                    json_string(stats.stop_reason.as_openai_reason()),
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                );
                write_json_response(stream, 200, "OK", &resp_body)?;
                if let Some((fresh_st, fresh_m)) = fresh_meta {
                    if let Ok(mut slot) = shared.cached_status_inner.lock() {
                        *slot = fresh_st;
                    }
                    if let Ok(mut slot) = shared.cached_metrics.lock() {
                        *slot = fresh_m;
                    }
                }
            }
            Ok(None) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first","type":"invalid_request_error"}}"#,
                )?;
            }
            Err(RuntimeError::Overloaded(msg)) => {
                write_overloaded_response(stream, &msg)?;
            }
            Err(RuntimeError::Http(msg)) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&msg)
                    ),
                )?;
            }
            Err(e) => return Err(e),
        }
        return Ok(());
    }

    if is_stream && shared.should_use_continuous_batch(req_model) {
        let slot_cancel = Arc::new(AtomicBool::new(false));
        match shared.submit_continuous_batch(
            req_model,
            Some(effective_prompt.clone()),
            None,
            gen_params.clone(),
            Arc::clone(&slot_cancel),
        ) {
            Ok(Some((model_id, rx))) => {
                write_sse_headers(stream)?;
                let model_json = json_string(&model_id);
                let id_json = json_string(&req_id);
                while let Ok(ev) = rx.recv() {
                    match ev {
                        BatchStreamEvent::Token { text, .. } => {
                            let chunk = format!(
                                "data: {{\"id\":{id_json},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":null}}]}}\n\n",
                                json_string(&text)
                            );
                            if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                                slot_cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        BatchStreamEvent::Done(stats) => {
                            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
                            let done_chunk = format!(
                                "data: {{\"id\":{id_json},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
                                json_string(stats.stop_reason.as_openai_reason())
                            );
                            let _ = stream.write_all(done_chunk.as_bytes());
                            let _ = stream.flush();
                            break;
                        }
                        BatchStreamEvent::Error(msg) => {
                            let err_chunk = format!(
                                "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                                json_string(&msg)
                            );
                            let _ = stream.write_all(err_chunk.as_bytes());
                            let _ = stream.flush();
                            break;
                        }
                    }
                }
            }
            Ok(None) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first","type":"invalid_request_error"}}"#,
                )?;
            }
            Err(RuntimeError::Overloaded(msg)) => {
                write_overloaded_response(stream, &msg)?;
            }
            Err(RuntimeError::Http(msg)) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&msg)
                    ),
                )?;
            }
            Err(e) => return Err(e),
        }
        return Ok(());
    }

    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<(String, String)> {
        let model_id = guard.model_id().to_owned();
        if is_stream {
            write_sse_headers(stream)?;
            let model_json = json_string(&model_id);
            let id_json = json_string(&req_id);

            let stats = match guard.generate(&effective_prompt, &gen_params, |tok| {
                let chunk = format!(
                    "data: {{\"id\":{id_json},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":null}}]}}\n\n",
                    json_string(&tok.text)
                );
                stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
            }) {
                Ok(s) => s,
                Err(err) => {
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                        json_string(&err.to_string())
                    );
                    let _ = stream.write_all(err_chunk.as_bytes());
                    let _ = stream.flush();
                    return Ok((
                        format_status_inner(guard),
                        format_prometheus_metrics(guard, false),
                    ));
                }
            };
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);

            let done_chunk = format!(
                "data: {{\"id\":{id_json},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
                json_string(stats.stop_reason.as_openai_reason())
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = guard.generate(&effective_prompt, &gen_params, |_| true)?;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let resp_body = format!(
                r#"{{"id":{},"object":"text_completion","created":{},"model":{},"choices":[{{"text":{},"index":0,"finish_reason":{}}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                json_string(&req_id),
                created,
                json_string(&model_id),
                json_string(&stats.text),
                json_string(stats.stop_reason.as_openai_reason()),
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
            );
            write_json_response(stream, 200, "OK", &resp_body)?;
        }
        Ok((
            format_status_inner(guard),
            format_prometheus_metrics(guard, false),
        ))
    })?;

    match ran {
        Some(Ok((fresh_st, fresh_m))) => {
            if let Ok(mut slot) = shared.cached_status_inner.lock() {
                *slot = fresh_st;
            }
            if let Ok(mut slot) = shared.cached_metrics.lock() {
                *slot = fresh_m;
            }
        }
        Some(Err(RuntimeError::Http(msg))) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":{"message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first","type":"invalid_request_error"}}"#,
            )?;
        }
    }

    Ok(())
}

fn format_openai_tool_calls_json(calls: &[ParsedToolCall]) -> String {
    calls
        .iter()
        .map(|tc| {
            format!(
                r#"{{"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
                json_string(&tc.id),
                json_string(&tc.name),
                json_string(&tc.arguments_json),
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn parse_openai_messages(msg_arr: &[JsonValue]) -> Vec<MultimodalMessage> {
    let mut messages = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role_str = item.get("role").and_then(JsonValue::as_str).unwrap_or("user");
        let (mut content, mut images) = parse_message_content(item.get("content"));

        // Support Ollama-style top-level `images: ["<base64>"]` array on messages too.
        if let Some(img_arr) = item.get("images").and_then(JsonValue::as_array) {
            for img in img_arr {
                if let Some(s) = img.as_str()
                    && !s.is_empty()
                {
                    images.push(s.to_owned());
                }
            }
        }

        if role_str.eq_ignore_ascii_case("tool") {
            let tool_name = item
                .get("name")
                .and_then(JsonValue::as_str)
                .or_else(|| item.get("tool_call_id").and_then(JsonValue::as_str))
                .unwrap_or("tool");
            let wrapped = format!(
                "<tool_response name=\"{tool_name}\">\n{content}\n</tool_response>"
            );
            messages.push(MultimodalMessage {
                role: ChatRole::User,
                content: wrapped,
                images,
            });
            continue;
        }

        if role_str.eq_ignore_ascii_case("assistant")
            && let Some(tc_arr) = item.get("tool_calls").and_then(JsonValue::as_array)
            && !tc_arr.is_empty()
        {
            let tc_text = format_assistant_tool_calls_for_prompt(tc_arr);
            if !tc_text.is_empty() {
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&tc_text);
            }
        }

        messages.push(MultimodalMessage {
            role: ChatRole::parse(role_str),
            content,
            images,
        });
    }
    messages
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let Some(msg_arr) = json.get("messages").and_then(JsonValue::as_array) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing array field `messages`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    let mut messages = parse_openai_messages(msg_arr);
    if messages.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"`messages` array cannot be empty","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }

    let tool_choice_none = json
        .get("tool_choice")
        .and_then(JsonValue::as_str)
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let tools: Vec<ToolDef> = if tool_choice_none {
        Vec::new()
    } else {
        parse_openai_tools(json.get("tools"))
    };
    if !tools.is_empty() {
        inject_tools_into_messages(&mut messages, &tools);
    }

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let alias_mf = ensure_model_loaded_for_request(shared, req_model).ok().flatten();

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let mut gen_params = parse_generation_params(&json);
    if let Some(ref mf) = alias_mf {
        apply_modelfile_defaults(mf, &mut messages, &mut gen_params);
    }

    let req_id = format!(
        "chatcmpl-cipanion-{}",
        REQUEST_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();

    let _busy = BusyGuard::enter(shared);

    let vision_bridge_model = auto_vision_bridge_messages(shared, req_model, &mut messages);
    let has_images = messages.iter().any(|m| !m.images.is_empty());
    if !is_stream && !has_images && vision_bridge_model.is_none() {
        let text_msgs: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                role: m.role,
                content: m.content.clone(),
            })
            .collect();
        match shared.run_text_completion_batched(req_model, None, Some(text_msgs), gen_params) {
            Ok(Some((model_id, stats, fresh_meta))) => {
                record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
                let (reasoning_text, visible_text) = split_reasoning_text(&stats.text);
                let (plain_text, calls) =
                    extract_tool_calls(&visible_text, &tools, "call_cipanion");
                let reasoning_field = if reasoning_text.is_empty() {
                    String::new()
                } else {
                    format!(",\"reasoning_content\":{}", json_string(&reasoning_text))
                };
                let resp_body = if !calls.is_empty() {
                    let content_json = if plain_text.is_empty() {
                        "null".to_owned()
                    } else {
                        json_string(&plain_text)
                    };
                    format!(
                        r#"{{"id":{},"object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{content_json}{reasoning_field},"tool_calls":[{}]}},"finish_reason":"tool_calls"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                        json_string(&req_id),
                        created,
                        json_string(&model_id),
                        format_openai_tool_calls_json(&calls),
                        stats.prompt_tokens,
                        stats.generated_tokens,
                        stats.prompt_tokens + stats.generated_tokens,
                    )
                } else {
                    format!(
                        r#"{{"id":{},"object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}{reasoning_field}}},"finish_reason":{}}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
                        json_string(&req_id),
                        created,
                        json_string(&model_id),
                        json_string(&plain_text),
                        json_string(stats.stop_reason.as_openai_reason()),
                        stats.prompt_tokens,
                        stats.generated_tokens,
                        stats.prompt_tokens + stats.generated_tokens,
                    )
                };
                write_json_response(stream, 200, "OK", &resp_body)?;
                if let Some((fresh_st, fresh_m)) = fresh_meta {
                    if let Ok(mut slot) = shared.cached_status_inner.lock() {
                        *slot = fresh_st;
                    }
                    if let Ok(mut slot) = shared.cached_metrics.lock() {
                        *slot = fresh_m;
                    }
                }
            }
            Ok(None) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first","type":"invalid_request_error"}}"#,
                )?;
            }
            Err(RuntimeError::Overloaded(msg)) => {
                write_overloaded_response(stream, &msg)?;
            }
            Err(RuntimeError::Http(msg)) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&msg)
                    ),
                )?;
            }
            Err(e) => return Err(e),
        }
        return Ok(());
    }

    if is_stream && !has_images && shared.should_use_continuous_batch(req_model) {
        let text_msgs: Vec<ChatMessage> = messages
            .iter()
            .map(|m| ChatMessage {
                role: m.role,
                content: m.content.clone(),
            })
            .collect();
        let slot_cancel = Arc::new(AtomicBool::new(false));
        match shared.submit_continuous_batch(
            req_model,
            None,
            Some(text_msgs),
            gen_params.clone(),
            Arc::clone(&slot_cancel),
        ) {
            Ok(Some((model_id, rx))) => {
                write_sse_headers(stream)?;
                let model_json = json_string(&model_id);
                let id_json = json_string(&req_id);
                let role_chunk = format!(
                    "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
                );
                if stream.write_all(role_chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    slot_cancel.store(true, Ordering::Relaxed);
                    return Ok(());
                }

                let mut reason_splitter = ReasoningStreamSplitter::new();
                let mut tool_parser = StreamingToolCallParser::new(&tools, "call_cipanion");

                let emit_openai_events = |stream: &mut TcpStream,
                                          reasoning: &str,
                                          events: Vec<StreamToolEvent>|
                 -> bool {
                    if !reasoning.is_empty() {
                        let chunk = format!(
                            "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_string(reasoning)
                        );
                        if stream.write_all(chunk.as_bytes()).is_err() {
                            return false;
                        }
                    }
                    for ev in events {
                        let chunk = match ev {
                            StreamToolEvent::TextDelta(t) if !t.is_empty() => format!(
                                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                json_string(&t)
                            ),
                            StreamToolEvent::ToolCallStart { index, id, name } => format!(
                                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":\"\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                                json_string(&id),
                                json_string(&name),
                            ),
                            StreamToolEvent::ToolCallArgsDelta { index, delta } if !delta.is_empty() => format!(
                                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}\n\n",
                                json_string(&delta),
                            ),
                            _ => continue,
                        };
                        if stream.write_all(chunk.as_bytes()).is_err() {
                            return false;
                        }
                    }
                    stream.flush().is_ok()
                };

                while let Ok(ev) = rx.recv() {
                    match ev {
                        BatchStreamEvent::Token { text, .. } => {
                            let rc = reason_splitter.push(&text);
                            let events = tool_parser.push(&rc.content);
                            if (!rc.reasoning.is_empty() || !events.is_empty())
                                && !emit_openai_events(stream, &rc.reasoning, events)
                            {
                                slot_cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        BatchStreamEvent::Done(stats) => {
                            let tail_rc = reason_splitter.finish();
                            let mut tail_events = tool_parser.push(&tail_rc.content);
                            tail_events.extend(tool_parser.finish());
                            let _ = emit_openai_events(stream, &tail_rc.reasoning, tail_events);
                            let finish_reason = if tool_parser.has_tool_calls() {
                                "tool_calls".to_owned()
                            } else {
                                stats.stop_reason.as_openai_reason().to_owned()
                            };
                            let prefill_tps = safe_f64(stats.prefill_tok_per_sec());
                            let decode_tps = safe_f64(stats.decode_tok_per_sec());
                            let ttft_ms = safe_f64(stats.prefill_duration.as_secs_f64() * 1000.0);
                            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
                            let done_chunk = format!(
                                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"cipanion\":{{\"prompt_tokens\":{},\"prefix_cache_tokens\":{},\"generated_tokens\":{},\"prefill_tok_per_sec\":{prefill_tps:.2},\"decode_tok_per_sec\":{decode_tps:.2},\"ttft_ms\":{ttft_ms:.2},\"nvme_bytes_read\":{},\"moe_cache_hits\":{},\"moe_cache_misses\":{}}}}}\n\ndata: [DONE]\n\n",
                                json_string(&finish_reason),
                                stats.prompt_tokens,
                                stats.generated_tokens,
                                stats.prompt_tokens + stats.generated_tokens,
                                stats.prompt_tokens,
                                stats.prefix_cache_tokens,
                                stats.generated_tokens,
                                stats.nvme_bytes_read,
                                stats.moe_cache_hits,
                                stats.moe_cache_misses,
                            );
                            let _ = stream.write_all(done_chunk.as_bytes());
                            let _ = stream.flush();
                            break;
                        }
                        BatchStreamEvent::Error(msg) => {
                            let err_chunk = format!(
                                "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                                json_string(&msg)
                            );
                            let _ = stream.write_all(err_chunk.as_bytes());
                            let _ = stream.flush();
                            break;
                        }
                    }
                }
            }
            Ok(None) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    r#"{"error":{"message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first","type":"invalid_request_error"}}"#,
                )?;
            }
            Err(RuntimeError::Overloaded(msg)) => {
                write_overloaded_response(stream, &msg)?;
            }
            Err(RuntimeError::Http(msg)) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&msg)
                    ),
                )?;
            }
            Err(e) => return Err(e),
        }
        return Ok(());
    }

    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<(String, String)> {
        if guard.is_embedding_only() {
            return Err(RuntimeError::Http(format!(
                "Active model `{}` is an Embedding-Only model (for vector search / RAG via POST /v1/embeddings), not a Chat/Instruct LLM. Please switch to a Chat/Instruct model (e.g., Qwen2.5, Qwen3, Gemma 3/4, Llama 3) in Model Hub.",
                guard.model_id()
            )));
        }
        if has_images && !guard.has_vision() {
            return Err(RuntimeError::Http(
                "Active model is text-only (no mmproj vision projector). Switch to a Vision model (SmolVLM 256M/500M or Gemma 3 4B Vision) in Model Hub to analyze images."
                    .to_owned(),
            ));
        }
        let model_id = guard.model_id().to_owned();

        if is_stream {
            write_sse_headers(stream)?;
            let model_json = json_string(&model_id);
            let id_json = json_string(&req_id);

            let role_chunk = format!(
                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
            );
            stream.write_all(role_chunk.as_bytes())?;
            stream.flush()?;

            let mut reason_splitter = ReasoningStreamSplitter::new();
            let mut tool_parser = StreamingToolCallParser::new(&tools, "call_cipanion");
            let mut write_failed = false;

            let emit_openai_events = |stream: &mut TcpStream,
                                      reasoning: &str,
                                      events: Vec<StreamToolEvent>|
             -> bool {
                if !reasoning.is_empty() {
                    let chunk = format!(
                        "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                        json_string(reasoning)
                    );
                    if stream.write_all(chunk.as_bytes()).is_err() {
                        return false;
                    }
                }
                for ev in events {
                    let chunk = match ev {
                        StreamToolEvent::TextDelta(t) if !t.is_empty() => format!(
                            "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_string(&t)
                        ),
                        StreamToolEvent::ToolCallStart { index, id, name } => format!(
                            "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":\"\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                            json_string(&id),
                            json_string(&name),
                        ),
                        StreamToolEvent::ToolCallArgsDelta { index, delta } if !delta.is_empty() => format!(
                            "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}\n\n",
                            json_string(&delta),
                        ),
                        _ => continue,
                    };
                    if stream.write_all(chunk.as_bytes()).is_err() {
                        return false;
                    }
                }
                stream.flush().is_ok()
            };

            let stats = match guard.generate_multimodal_chat(&messages, &gen_params, |tok| {
                let rc = reason_splitter.push(&tok.text);
                let events = tool_parser.push(&rc.content);
                if (!rc.reasoning.is_empty() || !events.is_empty())
                    && !emit_openai_events(stream, &rc.reasoning, events)
                {
                    write_failed = true;
                    return false;
                }
                true
            }) {
                Ok(s) => s,
                Err(err) => {
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                        json_string(&err.to_string())
                    );
                    let _ = stream.write_all(err_chunk.as_bytes());
                    let _ = stream.flush();
                    return Ok((
                        format_status_inner(guard),
                        format_prometheus_metrics(guard, false),
                    ));
                }
            };

            if !write_failed {
                let tail_rc = reason_splitter.finish();
                let mut tail_events = tool_parser.push(&tail_rc.content);
                tail_events.extend(tool_parser.finish());
                let _ = emit_openai_events(stream, &tail_rc.reasoning, tail_events);
            }

            let finish_reason = if tool_parser.has_tool_calls() {
                "tool_calls".to_owned()
            } else {
                stats.stop_reason.as_openai_reason().to_owned()
            };

            let prefill_tps = safe_f64(stats.prefill_tok_per_sec());
            let decode_tps = safe_f64(stats.decode_tok_per_sec());
            let ttft_ms = safe_f64(stats.prefill_duration.as_secs_f64() * 1000.0);
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let bridge_json = vision_bridge_model
                .as_deref()
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            let done_chunk = format!(
                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"cipanion\":{{\"prompt_tokens\":{},\"prefix_cache_tokens\":{},\"generated_tokens\":{},\"prefill_tok_per_sec\":{prefill_tps:.2},\"decode_tok_per_sec\":{decode_tps:.2},\"ttft_ms\":{ttft_ms:.2},\"nvme_bytes_read\":{},\"moe_cache_hits\":{},\"moe_cache_misses\":{},\"vision_bridge_model\":{bridge_json}}}}}\n\ndata: [DONE]\n\n",
                json_string(&finish_reason),
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
                stats.prompt_tokens,
                stats.prefix_cache_tokens,
                stats.generated_tokens,
                stats.nvme_bytes_read,
                stats.moe_cache_hits,
                stats.moe_cache_misses,
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = guard.generate_multimodal_chat(&messages, &gen_params, |_| true)?;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let (reasoning_text, visible_text) = split_reasoning_text(&stats.text);
            let (plain_text, calls) = extract_tool_calls(&visible_text, &tools, "call_cipanion");
            let reasoning_field = if reasoning_text.is_empty() {
                String::new()
            } else {
                format!(",\"reasoning_content\":{}", json_string(&reasoning_text))
            };
            let bridge_field = vision_bridge_model
                .as_deref()
                .map(|m| format!(r#","cipanion":{{"vision_bridge_model":{}}}"#, json_string(m)))
                .unwrap_or_default();
            let resp_body = if !calls.is_empty() {
                let content_json = if plain_text.is_empty() {
                    "null".to_owned()
                } else {
                    json_string(&plain_text)
                };
                format!(
                    r#"{{"id":{},"object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{content_json}{reasoning_field},"tool_calls":[{}]}},"finish_reason":"tool_calls"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}{bridge_field}}}"#,
                    json_string(&req_id),
                    created,
                    json_string(&model_id),
                    format_openai_tool_calls_json(&calls),
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                )
            } else {
                format!(
                    r#"{{"id":{},"object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}{reasoning_field}}},"finish_reason":{}}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}{bridge_field}}}"#,
                    json_string(&req_id),
                    created,
                    json_string(&model_id),
                    json_string(&plain_text),
                    json_string(stats.stop_reason.as_openai_reason()),
                    stats.prompt_tokens,
                    stats.generated_tokens,
                    stats.prompt_tokens + stats.generated_tokens,
                )
            };
            write_json_response(stream, 200, "OK", &resp_body)?;
        }
        Ok((
            format_status_inner(guard),
            format_prometheus_metrics(guard, false),
        ))
    })?;

    match ran {
        Some(Ok((fresh_st, fresh_m))) => {
            if let Ok(mut slot) = shared.cached_status_inner.lock() {
                *slot = fresh_st;
            }
            if let Ok(mut slot) = shared.cached_metrics.lock() {
                *slot = fresh_m;
            }
        }
        Some(Err(RuntimeError::Http(msg))) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":{"message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first","type":"invalid_request_error"}}"#,
            )?;
        }
    }

    Ok(())
}

/// Parses OpenAI chat message `content` whether given as a plain string or as a multimodal
/// array of `{ "type": "text", "text": "..." }` and `{ "type": "image_url", "image_url": { "url": "..." } }` parts.
fn parse_message_content(val: Option<&JsonValue>) -> (String, Vec<String>) {
    match val {
        Some(JsonValue::String(s)) => (s.clone(), Vec::new()),
        Some(JsonValue::Array(parts)) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for part in parts {
                let kind = part.get("type").and_then(JsonValue::as_str).unwrap_or("");
                match kind {
                    "text" | "input_text" => {
                        if let Some(t) = part.get("text").and_then(JsonValue::as_str) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(t);
                        }
                    }
                    "image_url" | "input_image" => {
                        let url = part
                            .get("image_url")
                            .and_then(|iu| {
                                iu.as_str()
                                    .or_else(|| iu.get("url").and_then(JsonValue::as_str))
                            })
                            .or_else(|| part.get("url").and_then(JsonValue::as_str));
                        if let Some(u) = url
                            && !u.is_empty()
                        {
                            images.push(u.to_owned());
                        }
                    }
                    _ => {}
                }
            }
            (text, images)
        }
        _ => (String::new(), Vec::new()),
    }
}

fn handle_embeddings(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let mut inputs: Vec<String> = Vec::new();
    match json.get("input") {
        Some(JsonValue::String(s)) => inputs.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    inputs.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    if inputs.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string or string[] field `input`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let _ = ensure_model_loaded_for_request(shared, req_model);

    let _busy = BusyGuard::enter(shared);

    type EmbeddingBatch = (String, Vec<(Vec<f32>, usize)>);
    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<EmbeddingBatch> {
        let model_id = guard.model_id().to_owned();
        let input_refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let results = guard.embed_batch(&input_refs)?;
        let total_toks: usize = results.iter().map(|(_, t)| *t).sum();
        record_request_usage(&model_id, total_toks, 0);
        Ok((model_id, results))
    })?;

    match ran {
        Some(Ok((model_id, results))) => {
            let mut total_tokens = 0usize;
            let mut data_items = Vec::with_capacity(results.len());
            for (idx, (vec, toks)) in results.iter().enumerate() {
                total_tokens += *toks;
                let floats = vec
                    .iter()
                    .map(|v| {
                        if v.is_finite() {
                            format!("{v:.6}")
                        } else {
                            "0.0".to_owned()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                data_items.push(format!(
                    r#"{{"object":"embedding","index":{idx},"embedding":[{floats}]}}"#
                ));
            }
            let body = format!(
                r#"{{"object":"list","data":[{}],"model":{},"usage":{{"prompt_tokens":{total_tokens},"total_tokens":{total_tokens}}}}}"#,
                data_items.join(","),
                json_string(&model_id),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Some(Err(e)) => return Err(e),
        None => {
    write_json_response(
        stream,
        400,
        "Bad Request",
        r#"{"error":{"message":"no model loaded yet; load an embedding or GGUF model first","type":"invalid_request_error"}}"#,
    )?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`)
// Enables plug-and-play usage with Claude Code & Anthropic SDKs.
// ---------------------------------------------------------------------------

fn parse_anthropic_messages(json: &JsonValue) -> Vec<MultimodalMessage> {
    let mut messages = Vec::new();

    if let Some(sys_val) = json.get("system") {
        let mut sys_text = String::new();
        match sys_val {
            JsonValue::String(s) => sys_text.push_str(s),
            JsonValue::Array(blocks) => {
                for blk in blocks {
                    if let Some(t) = blk.get("text").and_then(JsonValue::as_str) {
                        if !sys_text.is_empty() {
                            sys_text.push('\n');
                        }
                        sys_text.push_str(t);
                    }
                }
            }
            _ => {}
        }
        if !sys_text.trim().is_empty() {
            messages.push(MultimodalMessage {
                role: ChatRole::System,
                content: sys_text,
                images: Vec::new(),
            });
        }
    }

    if let Some(msg_arr) = json.get("messages").and_then(JsonValue::as_array) {
        for item in msg_arr {
            let role_str = item.get("role").and_then(JsonValue::as_str).unwrap_or("user");
            let mut text = String::new();
            let mut images = Vec::new();

            match item.get("content") {
                Some(JsonValue::String(s)) => text.push_str(s),
                Some(JsonValue::Array(blocks)) => {
                    for blk in blocks {
                        let btype = blk.get("type").and_then(JsonValue::as_str).unwrap_or("");
                        match btype {
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(JsonValue::as_str) {
                                    if !text.is_empty() {
                                        text.push('\n');
                                    }
                                    text.push_str(t);
                                }
                            }
                            "image" => {
                                if let Some(src) = blk.get("source")
                                    && let Some(data) = src.get("data").and_then(JsonValue::as_str)
                                {
                                    let media = src
                                        .get("media_type")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("image/png");
                                    images.push(format!("data:{media};base64,{data}"));
                                }
                            }
                            "tool_use" => {
                                let name = blk
                                    .get("name")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("tool");
                                let input_json = blk
                                    .get("input")
                                    .map(JsonValue::to_json_string)
                                    .unwrap_or_else(|| "{}".to_owned());
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(&format!(
                                    "<tool_call>\n{{\"name\":{},\"arguments\":{input_json}}}\n</tool_call>",
                                    json_string(name)
                                ));
                            }
                            "tool_result" => {
                                let tid = blk
                                    .get("tool_use_id")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("tool");
                                let result_str = match blk.get("content") {
                                    Some(JsonValue::String(s)) => s.clone(),
                                    Some(JsonValue::Array(arr)) => arr
                                        .iter()
                                        .filter_map(|p| p.get("text").and_then(JsonValue::as_str))
                                        .collect::<Vec<_>>()
                                        .join("\n"),
                                    Some(other) => other.to_json_string(),
                                    None => String::new(),
                                };
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(&format!(
                                    "<tool_response name=\"{tid}\">\n{result_str}\n</tool_response>"
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }

            messages.push(MultimodalMessage {
                role: ChatRole::parse(role_str),
                content: text,
                images,
            });
        }
    }

    messages
}

fn anthropic_stop_reason(stop: StopReason, has_tool_calls: bool) -> &'static str {
    if has_tool_calls {
        "tool_use"
    } else {
        match stop {
            StopReason::MaxTokens => "max_tokens",
            StopReason::StopSequence => "stop_sequence",
            _ => "end_turn",
        }
    }
}

fn handle_anthropic_messages(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"type":"error","error":{{"type":"invalid_request_error","message":{}}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let mut messages = parse_anthropic_messages(&json);
    if messages.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"missing or empty `messages` array"}}"#,
        )?;
        return Ok(());
    }

    let tools = parse_anthropic_tools(json.get("tools"));
    if !tools.is_empty() {
        inject_tools_into_messages(&mut messages, &tools);
    }

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let alias_mf = ensure_model_loaded_for_request(shared, req_model).ok().flatten();

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let mut gen_params = parse_generation_params(&json);
    if let Some(ref mf) = alias_mf {
        apply_modelfile_defaults(mf, &mut messages, &mut gen_params);
    }
    let msg_id = format!("msg_cipanion_{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));

    let _busy = BusyGuard::enter(shared);

    let _vision_bridge = auto_vision_bridge_messages(shared, req_model, &mut messages);
    let has_images = messages.iter().any(|m| !m.images.is_empty());
    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<(String, String)> {
        if guard.is_embedding_only() {
            return Err(RuntimeError::Http(format!(
                "Active model `{}` is an Embedding-Only model (for vector search / RAG via POST /v1/embeddings), not a Chat/Instruct LLM. Please switch to a Chat/Instruct model (e.g., Qwen2.5, Qwen3, Gemma 3/4, Llama 3) in Model Hub.",
                guard.model_id()
            )));
        }
        if has_images && !guard.has_vision() {
            return Err(RuntimeError::Http(
                "Active model is text-only (no mmproj vision projector). Load a Vision model in Cipanion Studio."
                    .to_owned(),
            ));
        }
        let model_id = guard.model_id().to_owned();

        if is_stream {
            write_sse_headers(stream)?;
            let id_json = json_string(&msg_id);
            let model_json = json_string(&model_id);

            let start_ev = format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{id_json},\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":{model_json},\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n"
            );
            stream.write_all(start_ev.as_bytes())?;
            stream.flush()?;

            #[derive(PartialEq, Eq)]
            enum AnthBlockKind {
                None,
                Thinking,
                Text,
                Tool,
            }
            let mut active_kind = AnthBlockKind::None;
            let mut active_idx = 0usize;
            let mut next_idx = 0usize;
            let mut reason_splitter = ReasoningStreamSplitter::new();
            let mut tool_parser = StreamingToolCallParser::new(&tools, "toolu_cipanion");
            let mut write_failed = false;

            let close_block = |stream: &mut TcpStream, kind: &mut AnthBlockKind, idx: usize| -> bool {
                if *kind != AnthBlockKind::None {
                    let ev = format!(
                        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n"
                    );
                    *kind = AnthBlockKind::None;
                    return stream.write_all(ev.as_bytes()).is_ok();
                }
                true
            };

            let mut flush_anth = |stream: &mut TcpStream,
                                  reasoning: &str,
                                  events: Vec<StreamToolEvent>|
             -> bool {
                if !reasoning.is_empty() {
                    if active_kind != AnthBlockKind::Thinking {
                        if !close_block(stream, &mut active_kind, active_idx) {
                            return false;
                        }
                        active_idx = next_idx;
                        next_idx += 1;
                        active_kind = AnthBlockKind::Thinking;
                        let ev = format!(
                            "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{active_idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n"
                        );
                        if stream.write_all(ev.as_bytes()).is_err() {
                            return false;
                        }
                    }
                    let ev = format!(
                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{active_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}\n\n",
                        json_string(reasoning)
                    );
                    if stream.write_all(ev.as_bytes()).is_err() {
                        return false;
                    }
                }
                for ev_item in events {
                    match ev_item {
                        StreamToolEvent::TextDelta(t) if !t.is_empty() => {
                            if active_kind != AnthBlockKind::Text {
                                if !close_block(stream, &mut active_kind, active_idx) {
                                    return false;
                                }
                                active_idx = next_idx;
                                next_idx += 1;
                                active_kind = AnthBlockKind::Text;
                                let ev = format!(
                                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{active_idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
                                );
                                if stream.write_all(ev.as_bytes()).is_err() {
                                    return false;
                                }
                            }
                            let ev = format!(
                                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{active_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                                json_string(&t)
                            );
                            if stream.write_all(ev.as_bytes()).is_err() {
                                return false;
                            }
                        }
                        StreamToolEvent::ToolCallStart { id, name, .. } => {
                            if !close_block(stream, &mut active_kind, active_idx) {
                                return false;
                            }
                            active_idx = next_idx;
                            next_idx += 1;
                            active_kind = AnthBlockKind::Tool;
                            let ev = format!(
                                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{active_idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\n",
                                json_string(&id),
                                json_string(&name),
                            );
                            if stream.write_all(ev.as_bytes()).is_err() {
                                return false;
                            }
                        }
                        StreamToolEvent::ToolCallArgsDelta { delta, .. } if !delta.is_empty() => {
                            if active_kind == AnthBlockKind::Tool {
                                let ev = format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{active_idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n",
                                    json_string(&delta),
                                );
                                if stream.write_all(ev.as_bytes()).is_err() {
                                    return false;
                                }
                            }
                        }
                        StreamToolEvent::ToolCallComplete { .. }
                            if active_kind == AnthBlockKind::Tool
                                && !close_block(stream, &mut active_kind, active_idx) =>
                        {
                            return false;
                        }
                        _ => {}
                    }
                }
                stream.flush().is_ok()
            };

            let stats = guard.generate_multimodal_chat(&messages, &gen_params, |tok| {
                let rc = reason_splitter.push(&tok.text);
                let events = tool_parser.push(&rc.content);
                if (!rc.reasoning.is_empty() || !events.is_empty())
                    && !flush_anth(stream, &rc.reasoning, events)
                {
                    write_failed = true;
                    return false;
                }
                true
            })?;

            if !write_failed {
                let tail_rc = reason_splitter.finish();
                let mut tail_events = tool_parser.push(&tail_rc.content);
                tail_events.extend(tool_parser.finish());
                let _ = flush_anth(stream, &tail_rc.reasoning, tail_events);
                let _ = close_block(stream, &mut active_kind, active_idx);
                let _ = stream.flush();
            }
            let stop_reason = anthropic_stop_reason(stats.stop_reason, tool_parser.has_tool_calls());
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);

            let msg_delta = format!(
                "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                json_string(stop_reason),
                stats.generated_tokens,
            );
            let _ = stream.write_all(msg_delta.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = guard.generate_multimodal_chat(&messages, &gen_params, |_| true)?;
            let (reasoning_text, visible_text) = split_reasoning_text(&stats.text);
            let (plain_text, calls) = extract_tool_calls(&visible_text, &tools, "toolu_cipanion");
            let mut blocks = Vec::new();
            if !reasoning_text.is_empty() {
                blocks.push(format!(
                    r#"{{"type":"thinking","thinking":{}}}"#,
                    json_string(&reasoning_text)
                ));
            }
            if !plain_text.is_empty() || (calls.is_empty() && reasoning_text.is_empty()) {
                blocks.push(format!(
                    r#"{{"type":"text","text":{}}}"#,
                    json_string(&plain_text)
                ));
            }
            for tc in &calls {
                blocks.push(format!(
                    r#"{{"type":"tool_use","id":{},"name":{},"input":{}}}"#,
                    json_string(&tc.id),
                    json_string(&tc.name),
                    tc.arguments_json,
                ));
            }
            let stop_reason = anthropic_stop_reason(stats.stop_reason, !calls.is_empty());
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let resp_body = format!(
                r#"{{"id":{},"type":"message","role":"assistant","model":{},"content":[{}],"stop_reason":{},"stop_sequence":null,"usage":{{"input_tokens":{},"output_tokens":{}}}}}"#,
                json_string(&msg_id),
                json_string(&model_id),
                blocks.join(","),
                json_string(stop_reason),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            write_json_response(stream, 200, "OK", &resp_body)?;
        }

        Ok((
            format_status_inner(guard),
            format_prometheus_metrics(guard, false),
        ))
    })?;

    match ran {
        Some(Ok((fresh_st, fresh_m))) => {
            if let Ok(mut slot) = shared.cached_status_inner.lock() {
                *slot = fresh_st;
            }
            if let Ok(mut slot) = shared.cached_metrics.lock() {
                *slot = fresh_m;
            }
        }
        Some(Err(RuntimeError::Http(msg))) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"type":"error","error":{{"type":"invalid_request_error","message":{}}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"no model loaded yet; load or download a GGUF model in Cipanion Studio first"}}"#,
            )?;
        }
    }

    Ok(())
}

fn handle_anthropic_count_tokens(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"type":"error","error":{{"type":"invalid_request_error","message":{}}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let mut messages = parse_anthropic_messages(&json);
    let tools = parse_anthropic_tools(json.get("tools"));
    if !tools.is_empty() {
        inject_tools_into_messages(&mut messages, &tools);
    }

    let _ = ensure_model_loaded_for_request(shared, json.get("model").and_then(JsonValue::as_str));

    let count_opt = shared.with_runtime_mut(|guard| {
        let (prompt, _) = guard
            .tokenizer()
            .format_multimodal_prompt(&guard.arch().architecture, &messages);
        guard.tokenizer().encode(&prompt, Some(true)).len()
    })?;

    match count_opt {
        Some(n) => {
            write_json_response(stream, 200, "OK", &format!(r#"{{"input_tokens":{n}}}"#))?;
        }
        None => {
            // Rough fallback estimate when in standby mode.
            let chars: usize = messages.iter().map(|m| m.content.len()).sum();
            let approx = (chars / 4).max(1);
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"input_tokens":{approx}}}"#),
            )?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Ollama Native API (`/api/tags`, `/api/ps`, `/api/show`, `/api/chat`,
// `/api/generate`, `/api/embed`, `/api/embeddings`)
// ---------------------------------------------------------------------------

fn handle_ollama_tags(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let now_iso = format_iso_utc_timestamp();
    let mut entries = Vec::new();
    let mut seen_names: Vec<String> = Vec::new();

    if let Some((active_id, active_arch, active_size)) = shared.with_runtime_mut(|rt| {
        let sz = std::fs::metadata(rt.model_path()).map_or(0, |m| m.len());
        (
            rt.model_id().to_owned(),
            rt.arch().architecture.clone(),
            sz,
        )
    })? {
        seen_names.push(active_id.to_ascii_lowercase());
        entries.push(format!(
            r#"{{"name":{},"model":{},"modified_at":{},"size":{active_size},"digest":"cipanion-local","details":{{"parent_model":"","format":"gguf","family":{},"families":[{}],"parameter_size":"local","quantization_level":"GGUF"}}}}"#,
            json_string(&active_id),
            json_string(&active_id),
            json_string(&now_iso),
            json_string(&active_arch),
            json_string(&active_arch),
        ));
    }

    for m in scan_local_models(&shared.host_hw) {
        if m.is_auxiliary_draft {
            continue;
        }
        let tag_name = if m.source == "ollama" {
            m.name.clone()
        } else {
            Path::new(&m.filename)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&m.filename)
                .to_owned()
        };
        if seen_names.iter().any(|s| s == &tag_name.to_ascii_lowercase()) {
            continue;
        }
        seen_names.push(tag_name.to_ascii_lowercase());
        entries.push(format!(
            r#"{{"name":{},"model":{},"modified_at":{},"size":{},"digest":"cipanion-{}","details":{{"parent_model":"","format":"gguf","family":{},"families":[{}],"parameter_size":"local","quantization_level":"GGUF"}}}}"#,
            json_string(&tag_name),
            json_string(&tag_name),
            json_string(&now_iso),
            m.size_bytes,
            m.source,
            json_string(&m.architecture),
            json_string(&m.architecture),
        ));
    }

    for alias in list_model_aliases() {
        if seen_names
            .iter()
            .any(|s| s == &alias.name.to_ascii_lowercase())
        {
            continue;
        }
        seen_names.push(alias.name.to_ascii_lowercase());
        entries.push(format!(
            r#"{{"name":{},"model":{},"modified_at":{},"size":0,"digest":"cipanion-alias","details":{{"parent_model":{},"format":"gguf","family":"alias","families":["alias"],"parameter_size":"custom","quantization_level":"Modelfile"}}}}"#,
            json_string(&alias.name),
            json_string(&alias.name),
            json_string(&now_iso),
            json_string(&alias.modelfile.from),
        ));
    }

    let body = format!(r#"{{"models":[{}]}}"#, entries.join(","));
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

/// Ollama-compatible `POST /api/pull` resolving catalog IDs, filenames, or `hf://org/repo/file.gguf`.
fn handle_ollama_pull(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let raw_name = json
        .get("name")
        .or_else(|| json.get("model"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if raw_name.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing `name` or `model` field"}"#,
        )?;
        return Ok(());
    }
    let clean = raw_name.strip_suffix(":latest").unwrap_or(raw_name);
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    // Resolve curated catalog entry or `hf://owner/repo/filename.gguf`
    let (model_id, filename, url, size_bytes, companion) = if let Some(cat) = CURATED_MODELS
        .iter()
        .find(|c| {
            c.id.eq_ignore_ascii_case(clean)
                || c.name.eq_ignore_ascii_case(clean)
                || c.filename.eq_ignore_ascii_case(clean)
        }) {
        let comp = match (cat.mmproj_filename, cat.mmproj_url) {
            (Some(mf), Some(mu)) => Some((mf, mu, cat.mmproj_size_bytes)),
            _ => None,
        };
        (
            cat.id.to_owned(),
            cat.filename.to_owned(),
            cat.url.to_owned(),
            cat.size_bytes,
            comp,
        )
    } else if let Some(hf_rest) = clean.strip_prefix("hf://").or_else(|| clean.strip_prefix("hf.co/"))
    {
        let parts: Vec<&str> = hf_rest.split('/').collect();
        if parts.len() < 3 || !parts.last().is_some_and(|f| f.ends_with(".gguf")) {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"hf:// spec must be hf://<owner>/<repo>/<file.gguf>"}"#,
            )?;
            return Ok(());
        }
        let repo = format!("{}/{}", parts[0], parts[1]);
        let file = parts[2..].join("/");
        let fname = parts
            .last()
            .copied()
            .unwrap_or("model.gguf")
            .to_string();
        let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
        (clean.to_owned(), fname, url, 0, None)
    } else {
        write_json_response(
            stream,
            404,
            "Not Found",
            &format!(
                r#"{{"error":"model {} not found in Cipanion catalog; use a catalog ID (e.g. qwen3.5-4b, gemma4-e4b) or hf://<owner>/<repo>/<file.gguf>"}}"#,
                json_string(clean)
            ),
        )?;
        return Ok(());
    };

    if let Err(err) = shared
        .downloader
        .start_download_pair(&model_id, &filename, &url, size_bytes, companion)
    {
        write_json_response(
            stream,
            409,
            "Conflict",
            &format!(r#"{{"error":{}}}"#, json_string(&err)),
        )?;
        return Ok(());
    }

    if is_stream {
        write_ndjson_headers(stream)?;
        let line1 = format!(
            "{{\"status\":\"pulling {}\",\"digest\":{}}}\n",
            filename,
            json_string(&model_id)
        );
        let _ = stream.write_all(line1.as_bytes());
        let _ = stream.flush();

        let mut last_done = u64::MAX;
        loop {
            let snap = shared.downloader.snapshot();
            if snap.downloaded_bytes != last_done {
                last_done = snap.downloaded_bytes;
                let tot = snap.total_bytes.max(size_bytes);
                let prog = format!(
                    "{{\"status\":\"downloading\",\"digest\":{},\"total\":{tot},\"completed\":{}}}\n",
                    json_string(&model_id),
                    snap.downloaded_bytes
                );
                if stream.write_all(prog.as_bytes()).is_err() {
                    break;
                }
                let _ = stream.flush();
            }
            if !snap.active {
                if let Some(err) = snap.error {
                    let err_line = format!("{{\"error\":{}}}\n", json_string(&err));
                    let _ = stream.write_all(err_line.as_bytes());
                } else {
                    let _ = stream.write_all(b"{\"status\":\"success\"}\n");
                }
                let _ = stream.flush();
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    } else {
        loop {
            let snap = shared.downloader.snapshot();
            if !snap.active {
                if let Some(err) = snap.error {
                    write_json_response(
                        stream,
                        500,
                        "Internal Server Error",
                        &format!(r#"{{"error":{}}}"#, json_string(&err)),
                    )?;
                } else {
                    write_json_response(stream, 200, "OK", r#"{"status":"success"}"#)?;
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    Ok(())
}

/// Ollama-compatible `POST /api/create` compiling a `Modelfile` or structured payload into a named alias.
fn handle_ollama_create(stream: &mut TcpStream, body_str: &str) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let name = json
        .get("name")
        .or_else(|| json.get("model"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing `name` or `model` field"}"#,
        )?;
        return Ok(());
    }

    let mf = if let Some(mf_text) = json.get("modelfile").and_then(JsonValue::as_str) {
        match Modelfile::parse(mf_text) {
            Ok(m) => m,
            Err(e) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
                )?;
                return Ok(());
            }
        }
    } else {
        let from = json
            .get("from")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if from.is_empty() {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"provide either `modelfile` or `from` field"}"#,
            )?;
            return Ok(());
        }
        Modelfile {
            from,
            system: json.get("system").and_then(JsonValue::as_str).map(str::to_owned),
            template: json
                .get("template")
                .and_then(JsonValue::as_str)
                .map(str::to_owned),
            license: json
                .get("license")
                .and_then(JsonValue::as_str)
                .map(str::to_owned),
            ..Modelfile::default()
        }
    };

    if let Err(e) = save_model_alias(name, &mf) {
        write_json_response(
            stream,
            500,
            "Internal Server Error",
            &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
        )?;
        return Ok(());
    }
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    if is_stream {
        write_ndjson_headers(stream)?;
        let _ = stream.write_all(b"{\"status\":\"creating model alias\"}\n{\"status\":\"success\"}\n");
        let _ = stream.flush();
    } else {
        write_json_response(stream, 200, "OK", r#"{"status":"success"}"#)?;
    }
    Ok(())
}

/// Ollama-compatible `POST /api/copy` duplicating a model alias.
fn handle_ollama_copy(stream: &mut TcpStream, body_str: &str) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let src = json.get("source").and_then(JsonValue::as_str).unwrap_or("").trim();
    let dst = json
        .get("destination")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if src.is_empty() || dst.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing `source` or `destination` field"}"#,
        )?;
        return Ok(());
    }
    copy_model_alias(src, dst)?;
    write_json_response(stream, 200, "OK", r#"{"status":"success"}"#)?;
    Ok(())
}

/// JEV & Laya wire-compatible `POST /v1/systemone` / `POST /api/systemone` handler
/// powered by TapirusLab's native pure-Rust TAP System-1 cognitive decision engine.
fn handle_system_one(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let req = match shared.tap_engine.parse_request_json(body_str) {
        Ok(r) => r,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let eval_res = match req.engine_mode {
        crate::system_one::SystemOneEngineMode::TapFast => {
            shared.tap_engine.evaluate(&req, shared.memory.as_ref())
        }
        crate::system_one::SystemOneEngineMode::Neural => {
            let target = Some(req.model.as_str());
            match shared.with_target_model_mut(target, |rt| {
                shared
                    .tap_engine
                    .evaluate_with_neural(&req, rt, shared.memory.as_ref())
            }) {
                Ok(Some(res)) => res,
                Ok(None) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        r#"{"error":{"message":"neural System-1 mode requires a loaded GGUF model; load a model first or omit `engine\":\"neural\"` for standby TAP fast mode","type":"no_model_loaded"}}"#,
                    )?;
                    return Ok(());
                }
                Err(e) => Err(e),
            }
        }
        crate::system_one::SystemOneEngineMode::Hybrid => {
            let target = Some(req.model.as_str());
            match shared.with_target_model_mut(target, |rt| {
                shared
                    .tap_engine
                    .evaluate_with_neural(&req, rt, shared.memory.as_ref())
            }) {
                Ok(Some(res)) => res,
                Ok(None) => shared.tap_engine.evaluate(&req, shared.memory.as_ref()),
                Err(e) => Err(e),
            }
        }
    };
    match eval_res {
        Ok(resp) => {
            record_request_usage(&resp.model, resp.usage.input_tokens, resp.usage.output_tokens);
            write_json_response(stream, 200, "OK", &resp.to_json_string())?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

/// Dual-System fast-path router (`POST /v1/tap/route` / `POST /api/tap/route`) that decides in <1ms
/// whether a prompt should run on System-1 TAP, Memory Lookup, or System-2 GGUF LLM.
fn handle_tap_dual_route(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let prompt = json
        .get("prompt")
        .or_else(|| json.get("state"))
        .or_else(|| json.get("text"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if prompt.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing non-empty `prompt` (or `state`) field"}"#,
        )?;
        return Ok(());
    }
    let engine_mode = json
        .get("engine")
        .or_else(|| json.get("mode"))
        .and_then(JsonValue::as_str)
        .map(crate::system_one::SystemOneEngineMode::parse_lossy)
        .unwrap_or(crate::system_one::SystemOneEngineMode::TapFast);
    let model_override = json.get("model").and_then(JsonValue::as_str);
    let req = shared
        .tap_engine
        .build_dual_system_request(prompt, engine_mode, model_override);
    let resp = match engine_mode {
        crate::system_one::SystemOneEngineMode::TapFast => shared.tap_engine.evaluate(&req, None)?,
        crate::system_one::SystemOneEngineMode::Neural => {
            match shared.with_target_model_mut(model_override, |rt| {
                shared.tap_engine.evaluate_with_neural(&req, rt, None)
            })? {
                Some(res) => res?,
                None => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        r#"{"error":{"message":"neural routing mode requires a loaded GGUF model","type":"no_model_loaded"}}"#,
                    )?;
                    return Ok(());
                }
            }
        }
        crate::system_one::SystemOneEngineMode::Hybrid => {
            match shared.with_target_model_mut(model_override, |rt| {
                shared.tap_engine.evaluate_with_neural(&req, rt, None)
            })? {
                Some(res) => res?,
                None => shared.tap_engine.evaluate(&req, None)?,
            }
        }
    };
    record_request_usage(&resp.model, resp.usage.input_tokens, resp.usage.output_tokens);
    write_json_response(stream, 200, "OK", &resp.to_json_string())?;
    Ok(())
}

/// Hot-loads a trained `.tapmodel` (`TAP1`) adapter file into the live TAP System-1 engine.
fn handle_tap_load(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let path = json
        .get("path")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if path.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing `path` to .tapmodel file"}"#,
        )?;
        return Ok(());
    }
    match shared.tap_engine.load_tapmodel(path) {
        Ok(tel) => {
            write_json_response(stream, 200, "OK", &tel.to_json_string())?;
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
        }
    }
    Ok(())
}

fn handle_ollama_ps(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let mut entries = Vec::new();
    let mut seen_paths = Vec::new();
    if let Some((id, path_str, arch, total_sz, vram_sz)) = shared.with_runtime_mut(|rt| {
        let plan = rt.execution_plan();
        (
            rt.model_id().to_owned(),
            rt.model_path().to_string_lossy().to_ascii_lowercase(),
            rt.arch().architecture.clone(),
            plan.vram_used_bytes + plan.ram_used_bytes,
            plan.vram_used_bytes,
        )
    })? {
        let p_ttl = shared.primary_keep_alive_ms.load(Ordering::Relaxed);
        let p_exp = if p_ttl >= 0 {
            shared
                .primary_last_used_ms
                .load(Ordering::Relaxed)
                .saturating_add(p_ttl as u64)
        } else {
            0
        };
        seen_paths.push(path_str);
        entries.push(format!(
            r#"{{"name":{},"model":{},"size":{total_sz},"digest":"cipanion-local","details":{{"format":"gguf","family":{},"families":[{}]}},"size_vram":{vram_sz},"keep_alive_ms":{p_ttl},"expires_at_ms":{p_exp}}}"#,
            json_string(&id),
            json_string(&id),
            json_string(&arch),
            json_string(&arch),
        ));
    }
    for m in shared.pool.list_loaded() {
        let p_low = m
            .path
            .as_deref()
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if !p_low.is_empty() && seen_paths.iter().any(|s| s == &p_low) {
            continue;
        }
        if !p_low.is_empty() {
            seen_paths.push(p_low);
        }
        let display_name = m
            .path
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&m.model_id);
        let exp_ms = m.expires_at_ms.unwrap_or(0);
        entries.push(format!(
            r#"{{"name":{},"model":{},"size":0,"digest":"cipanion-pool","details":{{"format":"gguf","family":"gguf","families":["gguf"]}},"size_vram":0,"keep_alive_ms":{},"expires_at_ms":{exp_ms}}}"#,
            json_string(display_name),
            json_string(&m.model_id),
            m.keep_alive_ms,
        ));
    }
    let body = format!(r#"{{"models":[{}]}}"#, entries.join(","));
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn handle_ollama_show(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let req_model = parse_json(body_str)
        .ok()
        .and_then(|v| {
            v.get("model")
                .or_else(|| v.get("name"))
                .and_then(JsonValue::as_str)
                .map(str::to_owned)
        });
    let info = shared.with_runtime_mut(|rt| {
        (
            rt.model_id().to_owned(),
            rt.arch().architecture.clone(),
            rt.max_seq_len(),
            rt.has_vision(),
        )
    })?;
    let (name, family, ctx_len, has_vision) = info.unwrap_or_else(|| {
        (
            req_model.unwrap_or_else(|| "cipanion".to_owned()),
            "gguf".to_owned(),
            4096,
            false,
        )
    });
    let caps = if has_vision {
        r#"["completion","tools","vision"]"#
    } else {
        r#"["completion","tools"]"#
    };
    let body = format!(
        r##"{{"modelfile":"# Cipanion GGUF","parameters":"num_ctx {ctx_len}","template":"","capabilities":{caps},"details":{{"format":"gguf","family":{},"families":[{}],"parameter_size":"local","quantization_level":"GGUF"}},"model_info":{{"general.architecture":{},"general.name":{},"context_length":{ctx_len}}}}}"##,
        json_string(&family),
        json_string(&family),
        json_string(&family),
        json_string(&name),
    );
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn parse_ollama_generation_params(json: &JsonValue) -> GenerationParams {
    let mut params = parse_generation_params(json);
    if let Some(opts) = json.get("options") {
        if let Some(t) = opts.get("temperature").and_then(JsonValue::as_f64) {
            params.sampling.temperature = t as f32;
        }
        if let Some(p) = opts.get("top_p").and_then(JsonValue::as_f64) {
            params.sampling.top_p = p as f32;
        }
        if let Some(k) = opts.get("top_k").and_then(JsonValue::as_u64) {
            params.sampling.top_k = k as usize;
        }
        if let Some(rp) = opts.get("repeat_penalty").and_then(JsonValue::as_f64) {
            params.sampling.repeat_penalty = rp as f32;
        }
        if let Some(seed) = opts.get("seed").and_then(JsonValue::as_u64) {
            params.sampling.seed = seed;
        }
        if let Some(n) = opts.get("num_predict").and_then(JsonValue::as_u64) {
            params.max_tokens = (n as usize).clamp(1, 32_768);
        }
        if let Some(stop_val) = opts.get("stop") {
            if let Some(s) = stop_val.as_str() {
                params.stop_sequences.push(s.to_owned());
            } else if let Some(arr) = stop_val.as_array() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        params.stop_sequences.push(s.to_owned());
                    }
                }
            }
        }
    }
    if let Some(fmt) = json.get("format") {
        if fmt
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("json"))
        {
            params.json_mode = true;
        } else if fmt.as_object().is_some() {
            params.json_schema = Some(fmt.clone());
        }
    }
    if let Some(think) = json.get("think").and_then(JsonValue::as_bool) {
        params.allow_thinking_in_schema = think;
        params.enable_thinking = Some(think);
    }
    params
}

fn format_ollama_tool_calls_json(calls: &[ParsedToolCall]) -> String {
    calls
        .iter()
        .map(|tc| {
            format!(
                r#"{{"function":{{"name":{},"arguments":{}}}}}"#,
                json_string(&tc.name),
                tc.arguments_json,
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn handle_ollama_chat(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };

    let Some(msg_arr) = json.get("messages").and_then(JsonValue::as_array) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing array field `messages`"}"#,
        )?;
        return Ok(());
    };

    let mut messages = parse_openai_messages(msg_arr);
    let tools = parse_openai_tools(json.get("tools"));
    if !tools.is_empty() {
        inject_tools_into_messages(&mut messages, &tools);
    }

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let alias_mf = ensure_model_loaded_for_request(shared, req_model).ok().flatten();

    // Per Ollama spec, `stream` defaults to `true`.
    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let mut gen_params = parse_ollama_generation_params(&json);
    if let Some(ref mf) = alias_mf {
        apply_modelfile_defaults(mf, &mut messages, &mut gen_params);
    }

    let _busy = BusyGuard::enter(shared);

    let _vision_bridge = auto_vision_bridge_messages(shared, req_model, &mut messages);
    let has_images = messages.iter().any(|m| !m.images.is_empty());
    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<(String, String)> {
        if guard.is_embedding_only() {
            return Err(RuntimeError::Http(format!(
                "Active model `{}` is an Embedding-Only model (for vector search / RAG via POST /v1/embeddings), not a Chat/Instruct LLM. Please switch to a Chat/Instruct model (e.g., Qwen2.5, Qwen3, Gemma 3/4, Llama 3) in Model Hub.",
                guard.model_id()
            )));
        }
        if has_images && !guard.has_vision() {
            return Err(RuntimeError::Http(
                "Active model is text-only (no mmproj vision projector).".to_owned(),
            ));
        }
        let model_id = guard.model_id().to_owned();
        let created_at = format_iso_utc_timestamp();

        if is_stream {
            write_ndjson_headers(stream)?;
            let model_json = json_string(&model_id);
            let ts_json = json_string(&created_at);

            let mut reason_splitter = ReasoningStreamSplitter::new();
            let mut tool_parser = StreamingToolCallParser::new(&tools, "call_cipanion");
            let mut write_failed = false;

            let emit_ollama_events = |stream: &mut TcpStream,
                                      reasoning: &str,
                                      events: Vec<StreamToolEvent>|
             -> bool {
                if !reasoning.is_empty() {
                    let line = format!(
                        "{{\"model\":{model_json},\"created_at\":{ts_json},\"message\":{{\"role\":\"assistant\",\"content\":\"\",\"thinking\":{}}},\"done\":false}}\n",
                        json_string(reasoning)
                    );
                    if stream.write_all(line.as_bytes()).is_err() {
                        return false;
                    }
                }
                for ev in events {
                    let line = match ev {
                        StreamToolEvent::TextDelta(t) if !t.is_empty() => format!(
                            "{{\"model\":{model_json},\"created_at\":{ts_json},\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"done\":false}}\n",
                            json_string(&t)
                        ),
                        StreamToolEvent::ToolCallComplete { call, .. } => format!(
                            "{{\"model\":{model_json},\"created_at\":{ts_json},\"message\":{{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{}]}},\"done\":false}}\n",
                            format_ollama_tool_calls_json(&[call])
                        ),
                        _ => continue,
                    };
                    if stream.write_all(line.as_bytes()).is_err() {
                        return false;
                    }
                }
                stream.flush().is_ok()
            };

            let stats = guard.generate_multimodal_chat(&messages, &gen_params, |tok| {
                let rc = reason_splitter.push(&tok.text);
                let events = tool_parser.push(&rc.content);
                if (!rc.reasoning.is_empty() || !events.is_empty())
                    && !emit_ollama_events(stream, &rc.reasoning, events)
                {
                    write_failed = true;
                    return false;
                }
                true
            })?;

            if !write_failed {
                let tail_rc = reason_splitter.finish();
                let mut tail_events = tool_parser.push(&tail_rc.content);
                tail_events.extend(tool_parser.finish());
                let _ = emit_ollama_events(stream, &tail_rc.reasoning, tail_events);
            }

            let done_reason = if tool_parser.has_tool_calls() {
                "stop"
            } else {
                stats.stop_reason.as_openai_reason()
            };
            let total_ns = (stats.prefill_duration + stats.decode_duration).as_nanos() as u64;
            let eval_ns = stats.decode_duration.as_nanos() as u64;
            let prompt_ns = stats.prefill_duration.as_nanos() as u64;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let done_line = format!(
                "{{\"model\":{model_json},\"created_at\":{ts_json},\"message\":{{\"role\":\"assistant\",\"content\":\"\"}},\"done\":true,\"done_reason\":{},\"total_duration\":{total_ns},\"prompt_eval_count\":{},\"prompt_eval_duration\":{prompt_ns},\"eval_count\":{},\"eval_duration\":{eval_ns}}}\n",
                json_string(done_reason),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            let _ = stream.write_all(done_line.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = guard.generate_multimodal_chat(&messages, &gen_params, |_| true)?;
            let (reasoning_text, visible_text) = split_reasoning_text(&stats.text);
            let (plain_text, calls) = extract_tool_calls(&visible_text, &tools, "call_cipanion");
            let thinking_field = if reasoning_text.is_empty() {
                String::new()
            } else {
                format!(",\"thinking\":{}", json_string(&reasoning_text))
            };
            let msg_json = if calls.is_empty() {
                format!(
                    r#"{{"role":"assistant","content":{}{thinking_field}}}"#,
                    json_string(&plain_text)
                )
            } else {
                format!(
                    r#"{{"role":"assistant","content":{}{thinking_field},"tool_calls":[{}]}}"#,
                    json_string(&plain_text),
                    format_ollama_tool_calls_json(&calls),
                )
            };
            let total_ns = (stats.prefill_duration + stats.decode_duration).as_nanos() as u64;
            let eval_ns = stats.decode_duration.as_nanos() as u64;
            let prompt_ns = stats.prefill_duration.as_nanos() as u64;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let body = format!(
                r#"{{"model":{},"created_at":{},"message":{msg_json},"done":true,"done_reason":{},"total_duration":{total_ns},"prompt_eval_count":{},"prompt_eval_duration":{prompt_ns},"eval_count":{},"eval_duration":{eval_ns}}}"#,
                json_string(&model_id),
                json_string(&created_at),
                json_string(stats.stop_reason.as_openai_reason()),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            write_json_response(stream, 200, "OK", &body)?;
        }

        Ok((
            format_status_inner(guard),
            format_prometheus_metrics(guard, false),
        ))
    })?;

    match ran {
        Some(Ok((fresh_st, fresh_m))) => {
            if let Ok(mut slot) = shared.cached_status_inner.lock() {
                *slot = fresh_st;
            }
            if let Ok(mut slot) = shared.cached_metrics.lock() {
                *slot = fresh_m;
            }
        }
        Some(Err(RuntimeError::Http(msg))) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&msg)),
            )?;
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"no model loaded yet; load or download a GGUF model in Cipanion Studio first"}"#,
            )?;
        }
    }

    Ok(())
}

fn handle_ollama_generate(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };

    let prompt = json.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
    let suffix = json
        .get("suffix")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty());
    let system = json
        .get("system")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty());
    let mut images = Vec::new();
    if let Some(arr) = json.get("images").and_then(JsonValue::as_array) {
        for img in arr {
            if let Some(s) = img.as_str()
                && !s.is_empty()
            {
                images.push(s.to_owned());
            }
        }
    }
    let raw_mode = json
        .get("raw")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let alias_mf = ensure_model_loaded_for_request(shared, req_model).ok().flatten();

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let mut gen_params = parse_ollama_generation_params(&json);
    let effective_system = system.or_else(|| alias_mf.as_ref().and_then(|mf| mf.system.as_deref()));
    if let Some(ref mf) = alias_mf {
        let mut dummy = Vec::new();
        apply_modelfile_defaults(mf, &mut dummy, &mut gen_params);
    }

    let _busy = BusyGuard::enter(shared);

    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<(String, String)> {
        let model_id = guard.model_id().to_owned();
        let created_at = format_iso_utc_timestamp();

        let use_chat_wrap =
            !raw_mode && suffix.is_none() && (effective_system.is_some() || !images.is_empty());
        let effective_prompt: String = if let Some(suf) = suffix {
            format_fim_prompt(&guard.arch().architecture, prompt, suf)
        } else {
            prompt.to_owned()
        };
        let mut wrapped_msgs = Vec::new();
        if use_chat_wrap {
            if let Some(sys) = effective_system {
                wrapped_msgs.push(MultimodalMessage {
                    role: ChatRole::System,
                    content: sys.to_owned(),
                    images: Vec::new(),
                });
            }
            wrapped_msgs.push(MultimodalMessage {
                role: ChatRole::User,
                content: prompt.to_owned(),
                images: images.clone(),
            });
        }

        if is_stream {
            write_ndjson_headers(stream)?;
            let model_json = json_string(&model_id);
            let ts_json = json_string(&created_at);

            let stats = if use_chat_wrap {
                guard.generate_multimodal_chat(&wrapped_msgs, &gen_params, |tok| {
                    let line = format!(
                        "{{\"model\":{model_json},\"created_at\":{ts_json},\"response\":{},\"done\":false}}\n",
                        json_string(&tok.text)
                    );
                    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
                })?
            } else {
                guard.generate(&effective_prompt, &gen_params, |tok| {
                    let line = format!(
                        "{{\"model\":{model_json},\"created_at\":{ts_json},\"response\":{},\"done\":false}}\n",
                        json_string(&tok.text)
                    );
                    stream.write_all(line.as_bytes()).is_ok() && stream.flush().is_ok()
                })?
            };

            let total_ns = (stats.prefill_duration + stats.decode_duration).as_nanos() as u64;
            let eval_ns = stats.decode_duration.as_nanos() as u64;
            let prompt_ns = stats.prefill_duration.as_nanos() as u64;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let done_line = format!(
                "{{\"model\":{model_json},\"created_at\":{ts_json},\"response\":\"\",\"done\":true,\"done_reason\":{},\"total_duration\":{total_ns},\"prompt_eval_count\":{},\"prompt_eval_duration\":{prompt_ns},\"eval_count\":{},\"eval_duration\":{eval_ns}}}\n",
                json_string(stats.stop_reason.as_openai_reason()),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            let _ = stream.write_all(done_line.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = if use_chat_wrap {
                guard.generate_multimodal_chat(&wrapped_msgs, &gen_params, |_| true)?
            } else {
                guard.generate(&effective_prompt, &gen_params, |_| true)?
            };
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let total_ns = (stats.prefill_duration + stats.decode_duration).as_nanos() as u64;
            let eval_ns = stats.decode_duration.as_nanos() as u64;
            let prompt_ns = stats.prefill_duration.as_nanos() as u64;
            let body = format!(
                r#"{{"model":{},"created_at":{},"response":{},"done":true,"done_reason":{},"total_duration":{total_ns},"prompt_eval_count":{},"prompt_eval_duration":{prompt_ns},"eval_count":{},"eval_duration":{eval_ns}}}"#,
                json_string(&model_id),
                json_string(&created_at),
                json_string(&stats.text),
                json_string(stats.stop_reason.as_openai_reason()),
                stats.prompt_tokens,
                stats.generated_tokens,
            );
            write_json_response(stream, 200, "OK", &body)?;
        }

        Ok((
            format_status_inner(guard),
            format_prometheus_metrics(guard, false),
        ))
    })?;

    match ran {
        Some(Ok((fresh_st, fresh_m))) => {
            if let Ok(mut slot) = shared.cached_status_inner.lock() {
                *slot = fresh_st;
            }
            if let Ok(mut slot) = shared.cached_metrics.lock() {
                *slot = fresh_m;
            }
        }
        Some(Err(RuntimeError::Http(msg))) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&msg)),
            )?;
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"no model loaded yet; load or download a GGUF model in Cipanion Studio first"}"#,
            )?;
        }
    }

    Ok(())
}

fn handle_ollama_embed(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
    legacy_single: bool,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };

    let mut inputs = Vec::new();
    let field = if legacy_single {
        json.get("prompt").or_else(|| json.get("input"))
    } else {
        json.get("input").or_else(|| json.get("prompt"))
    };
    match field {
        Some(JsonValue::String(s)) => inputs.push(s.clone()),
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    inputs.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    if inputs.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing string or string[] field `input`/`prompt`"}"#,
        )?;
        return Ok(());
    }

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let _ = ensure_model_loaded_for_request(shared, req_model);

    let _busy = BusyGuard::enter(shared);

    type EmbedOut = (String, Vec<(Vec<f32>, usize)>);
    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<EmbedOut> {
        let model_id = guard.model_id().to_owned();
        let mut results = Vec::with_capacity(inputs.len());
        for text in &inputs {
            results.push(guard.embed(text)?);
        }
        let total_toks: usize = results.iter().map(|(_, t)| *t).sum();
        record_request_usage(&model_id, total_toks, 0);
        Ok((model_id, results))
    })?;

    match ran {
        Some(Ok((model_id, results))) => {
            let format_vec = |v: &[f32]| -> String {
                v.iter()
                    .map(|x| {
                        if x.is_finite() {
                            format!("{x:.6}")
                        } else {
                            "0.0".to_owned()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            };
            if legacy_single {
                let first = results
                    .first()
                    .map(|(v, _)| format_vec(v))
                    .unwrap_or_default();
                write_json_response(stream, 200, "OK", &format!(r#"{{"embedding":[{first}]}}"#))?;
            } else {
                let total_tokens: usize = results.iter().map(|(_, t)| *t).sum();
                let vecs = results
                    .iter()
                    .map(|(v, _)| format!("[{}]", format_vec(v)))
                    .collect::<Vec<_>>()
                    .join(",");
                let body = format!(
                    r#"{{"model":{},"embeddings":[{vecs}],"prompt_eval_count":{total_tokens}}}"#,
                    json_string(&model_id),
                );
                write_json_response(stream, 200, "OK", &body)?;
            }
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"no model loaded yet"}"#,
            )?;
        }
    }

    Ok(())
}

fn handle_model_load(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let profile = json
        .get("profile")
        .and_then(JsonValue::as_str)
        .and_then(RuntimeProfile::parse)
        .unwrap_or_else(|| shared.current_profile());

    let Some(path_str) = json.get("path").and_then(JsonValue::as_str) else {
        if let Ok(mut p) = shared.active_profile.lock() {
            *p = profile;
        }
        let body = format!(
            r#"{{"ok":true,"profile":{}}}"#,
            json_string(profile.as_str())
        );
        write_json_response(stream, 200, "OK", &body)?;
        return Ok(());
    };

    let mut cfg = RuntimeConfig::for_profile(profile);
    if let Some(ctx) = json.get("context_len").and_then(JsonValue::as_u64) {
        cfg.context_len = Some((ctx as usize).max(128));
    }
    if let Some(mm) = json
        .get("mmproj_path")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cfg.mmproj_path = Some(std::path::PathBuf::from(mm.trim()));
    }
    if let Some(draft) = json
        .get("draft_path")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cfg.draft_model_path = Some(std::path::PathBuf::from(draft.trim()));
    }
    if let Some(dt) = json.get("draft_tokens").and_then(JsonValue::as_u64) {
        cfg.draft_tokens = (dt as usize).clamp(1, 16);
    }
    if let Some(ng) = json.get("ngram_speculative").and_then(JsonValue::as_bool) {
        cfg.ngram_speculative = ng;
    }
    if let Some(sinks) = json.get("kv_shift_sinks").and_then(JsonValue::as_u64) {
        cfg.kv_shift_sinks = (sinks as usize).min(256);
    }
    if let Some(dth) = json.get("decode_threads").and_then(JsonValue::as_u64) {
        cfg.decode_threads = dth as usize;
    }
    if let Some(kvp) = json.get("kv_precision").and_then(JsonValue::as_str) {
        match kvp.trim().to_ascii_lowercase().as_str() {
            "f32" => cfg.kv_precision = KvCachePrecision::F32,
            "f16" => cfg.kv_precision = KvCachePrecision::F16,
            "fp8" | "e4m3" => cfg.kv_precision = KvCachePrecision::Fp8,
            "q8" | "q8_0" => cfg.kv_precision = KvCachePrecision::Q8_0,
            "q4" | "q4_0" => cfg.kv_precision = KvCachePrecision::Q4_0,
            "turboquant" | "turbo" | "tq" | "tq4" => cfg.kv_precision = KvCachePrecision::TurboQuant,
            _ => {}
        }
    }
    if let Some(pds) = json.get("prefix_disk_swap").and_then(JsonValue::as_bool) {
        cfg.prefix_disk_swap = pds;
    }

    if shared.generating.load(Ordering::Relaxed) {
        write_json_response(
            stream,
            409,
            "Conflict",
            r#"{"error":{"message":"cannot load or switch models while token generation is in progress","type":"busy_error"}}"#,
        )?;
        return Ok(());
    }

    if !Path::new(path_str).is_file() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            &format!(
                r#"{{"error":{{"message":{},"type":"model_load_error"}}}}"#,
                json_string(&format!("model file not found: {path_str}"))
            ),
        )?;
        return Ok(());
    }
    if DFlashDraftEngine::is_auxiliary_draft_file(Path::new(path_str)) {
        write_json_response(
            stream,
            400,
            "Bad Request",
            &format!(
                r#"{{"error":{{"message":{},"type":"auxiliary_draft_not_standalone"}}}}"#,
                json_string("This file is a DFlash/EAGLE auxiliary speculative draft adapter, not a standalone LLM. Load your base model first and attach it as Draft Adapter.")
            ),
        )?;
        return Ok(());
    }

    if let Err(e) = crate::session::preflight_validate_gguf(path_str) {
        write_json_response(
            stream,
            400,
            "Bad Request",
            &format!(
                r#"{{"error":{{"message":{},"type":"model_load_error"}}}}"#,
                json_string(&e.to_string())
            ),
        )?;
        return Ok(());
    }

    // Eagerly unload the outgoing primary model when single-model mode is requested
    // (`max_loaded_models <= 1` or `"keep_existing": false`) OR when reloading the exact same
    // GGUF file (e.g., switching Eco / Balanced / HPC profiles), so VRAM and RAM are released
    // before `CipanionRuntime::open` runs hardware detection and KV-cache allocation.
    let keep_existing = json
        .get("keep_existing")
        .and_then(JsonValue::as_bool)
        .unwrap_or(shared.pool.max_loaded_models() > 1);
    let same_primary_path = match &shared.slot {
        RuntimeSlot::Optional(m) => ServerShared::lock_optional_recover(m)
            .as_ref()
            .is_some_and(|rt| rt.model_path() == Path::new(path_str)),
        RuntimeSlot::Fixed(_) => false,
    };
    if matches!(shared.slot, RuntimeSlot::Optional(_)) && (!keep_existing || same_primary_path) {
        let _ = shared.unload_runtime();
    }

    match CipanionRuntime::open(path_str, cfg) {
        Ok(new_rt) => {
            let model_id = new_rt.model_id().to_owned();
            let strategy = new_rt.execution_plan().strategy.to_string();
            let vision_ready = new_rt.has_vision();
            let shard_count = new_rt.shard_count();
            let draft_id = new_rt.draft_model_id().unwrap_or("").to_owned();
            shared.install_runtime(new_rt)?;
            let resp = format!(
                r#"{{"ok":true,"loaded":true,"model_id":{},"profile":{},"strategy":{},"vision_ready":{vision_ready},"shard_count":{shard_count},"draft_model":{}}}"#,
                json_string(&model_id),
                json_string(profile.as_str()),
                json_string(&strategy),
                json_string(&draft_id),
            );
            write_json_response(stream, 200, "OK", &resp)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"model_load_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_model_lora_attach(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let path_str = json
        .get("path")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .unwrap_or("");
    if path_str.is_empty() || !Path::new(path_str).is_file() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            &format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_string(&format!("LoRA adapter GGUF file not found: {path_str}"))
            ),
        )?;
        return Ok(());
    }
    let scale = json
        .get("scale")
        .and_then(JsonValue::as_f64)
        .map(|v| (v as f32).clamp(0.0, 4.0))
        .unwrap_or(1.0);
    let target_model = json.get("model").and_then(JsonValue::as_str);

    match shared.with_target_model_mut(target_model, |rt| {
        let adapted = rt.attach_lora_adapter(path_str, scale)?;
        let total = rt.lora_adapters().adapters().len();
        Ok::<(usize, usize, String), RuntimeError>((adapted, total, rt.model_id().to_owned()))
    })? {
        Some(Ok((adapted, total, mid))) => {
            write_json_response(
                stream,
                200,
                "OK",
                &format!(
                    r#"{{"ok":true,"model":{},"adapted_tensors":{adapted},"total_adapters":{total},"scale":{scale:.4}}}"#,
                    json_string(&mid)
                ),
            )?;
        }
        Some(Err(e)) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"lora_load_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":{"message":"no model loaded; load a base GGUF model before attaching a LoRA adapter","type":"invalid_request_error"}}"#,
            )?;
        }
    }
    Ok(())
}

fn advisor_hardware_profile(shared: &ServerShared) -> HardwareProfile {
    let mut live_hw = HardwareProfile::detect();
    if shared.total_loaded_models() > 0 {
        // When another model is currently resident in VRAM/RAM, switching/loading a discovered
        // model unloads the previous model first — restore standby headroom so the Hardware Fit
        // Advisor never reports bogus "0.8 GiB VRAM" starvation while browsing Model Hub.
        for (idx, gpu) in live_hw.gpus.iter_mut().enumerate() {
            if let Some(baseline) = shared
                .host_hw
                .gpus
                .get(idx)
                .filter(|b| b.name == gpu.name)
                .or_else(|| shared.host_hw.gpus.iter().find(|b| b.name == gpu.name))
            {
                let max_usable = (gpu.vram_total_bytes as f64 * 0.92) as u64;
                gpu.vram_free_bytes = gpu
                    .vram_free_bytes
                    .max(baseline.vram_free_bytes)
                    .min(max_usable);
            }
        }
        live_hw.ram_available_bytes = live_hw
            .ram_available_bytes
            .max(shared.host_hw.ram_available_bytes);
    }
    live_hw
}

fn handle_models_discover(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let query = query_param_from_path(raw_path, "q").unwrap_or_default();
    let sort = query_param_from_path(raw_path, "sort").unwrap_or_else(|| "trending".to_owned());
    let trusted_only = query_param_from_path(raw_path, "trusted")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
        .unwrap_or(true);
    let only_supported = query_param_from_path(raw_path, "supported")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let force_refresh = query_param_from_path(raw_path, "refresh")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let advisor_hw = advisor_hardware_profile(shared);

    match discover_live_models_json(
        &shared.discovery_cache,
        &query,
        &sort,
        trusted_only,
        only_supported,
        force_refresh,
        &advisor_hw,
    ) {
        Ok(body) => write_json_response(stream, 200, "OK", &body)?,
        Err(msg) => write_json_response(
            stream,
            502,
            "Bad Gateway",
            &format!(
                r#"{{"error":{{"message":{},"type":"upstream_error"}}}}"#,
                json_string(&msg)
            ),
        )?,
    }
    Ok(())
}

fn handle_models_hf_repo(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let Some(repo) = query_param_from_path(raw_path, "repo").filter(|s| !s.trim().is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing query param `repo` (e.g. unsloth/Qwen3.5-4B-GGUF)","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let force_refresh = query_param_from_path(raw_path, "refresh")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let live_hw = advisor_hardware_profile(shared);

    match inspect_live_repo_json(&shared.discovery_cache, &repo, force_refresh, &live_hw) {
        Ok(body) => write_json_response(stream, 200, "OK", &body)?,
        Err(msg) => {
            let (code, status) = if msg.starts_with("invalid HuggingFace repository") {
                (400, "Bad Request")
            } else {
                (502, "Bad Gateway")
            };
            write_json_response(
                stream,
                code,
                status,
                &format!(
                    r#"{{"error":{{"message":{},"type":"upstream_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_model_download(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let (model_id, filename, url, size_bytes, expected_sha256, companion) = if let Some(id) = json
        .get("id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    {
        let Some(cat) = CURATED_MODELS.iter().find(|c| c.id == id) else {
            write_json_response(
                stream,
                404,
                "Not Found",
                r#"{"error":{"message":"unknown catalog model id","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        };
        let comp = match (cat.mmproj_filename, cat.mmproj_url) {
            (Some(mm_file), Some(mm_url)) => Some((mm_file, mm_url, cat.mmproj_size_bytes, None)),
            _ => None,
        };
        (cat.id, cat.filename, cat.url, cat.size_bytes, None, comp)
    } else if let (Some(url), Some(filename)) = (
        json.get("url").and_then(JsonValue::as_str),
        json.get("filename").and_then(JsonValue::as_str),
    ) {
        if !is_safe_model_download_url(url) {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":{"message":"download URL must be HTTPS on huggingface.co or an official mirror","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
        let custom_id = json
            .get("model_id")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("hf-custom");
        let size_bytes = json
            .get("size_bytes")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let expected_sha256 = json
            .get("sha256")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| crate::rag::is_valid_sha256_hex(s));
        let comp = match (
            json.get("mmproj_filename")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty()),
            json.get("mmproj_url")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty()),
        ) {
            (Some(mm_file), Some(mm_url)) => {
                if !is_safe_model_download_url(mm_url) {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        r#"{"error":{"message":"companion mmproj URL must be HTTPS on huggingface.co","type":"invalid_request_error"}}"#,
                    )?;
                    return Ok(());
                }
                let mm_bytes = json
                    .get("mmproj_size_bytes")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0);
                let mm_sha = json
                    .get("mmproj_sha256")
                    .and_then(JsonValue::as_str)
                    .map(str::trim)
                    .filter(|s| crate::rag::is_valid_sha256_hex(s));
                Some((mm_file, mm_url, mm_bytes, mm_sha))
            }
            _ => None,
        };
        (custom_id, filename, url, size_bytes, expected_sha256, comp)
    } else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"provide either catalog `id` or (`url` and `filename`)","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    match shared.downloader.start_download_pair_verified(
        model_id,
        filename,
        url,
        size_bytes,
        expected_sha256,
        companion,
    ) {
        Ok(dest) => {
            let resp = format!(
                r#"{{"ok":true,"model_id":{},"filename":{},"dest_path":{}}}"#,
                json_string(model_id),
                json_string(filename),
                json_string(&dest.to_string_lossy()),
            );
            write_json_response(stream, 200, "OK", &resp)?;
        }
        Err(msg) => {
            write_json_response(
                stream,
                409,
                "Conflict",
                &format!(
                    r#"{{"error":{{"message":{},"type":"download_conflict"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
    }

    Ok(())
}

fn handle_model_download_cancel(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let cancelled = shared.downloader.cancel_download();
    let dl_json = shared.downloader.snapshot_json();
    let body = format!(r#"{{"ok":true,"cancelled":{cancelled},"download":{dl_json}}}"#);
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn execute_model_offload(
    shared: &Arc<ServerShared>,
    target: &str,
) -> std::result::Result<(crate::model_hub::OffloadReport, bool), (u16, &'static str, String)> {
    if shared.generating.load(Ordering::Relaxed) {
        return Err((
            409,
            "Conflict",
            "cannot offload a model while token generation is in progress; stop generation first"
                .to_owned(),
        ));
    }

    let (primary_path, files_to_remove, _catalog_id) =
        resolve_managed_model_files(target).map_err(|msg| {
            let status = if msg.contains("not found") {
                (404, "Not Found")
            } else {
                (400, "Bad Request")
            };
            (status.0, status.1, msg)
        })?;

    if files_to_remove
        .iter()
        .any(|f| shared.downloader.is_downloading_path(f))
    {
        return Err((
            409,
            "Conflict",
            "model is currently being downloaded; cancel the download first".to_owned(),
        ));
    }

    // Check if the currently loaded target or speculative draft runtime holds a handle to any
    // of the files being offloaded; if so, unload first so OS file locks are cleanly released.
    let active_paths: Option<(std::path::PathBuf, Option<std::path::PathBuf>)> = shared
        .with_runtime_mut(|rt| {
            (
                rt.model_path().to_path_buf(),
                rt.draft_model_path().map(Path::to_path_buf),
            )
        })
        .map_err(|e| (500, "Internal Server Error", e.to_string()))?;

    let mut unloaded_active = false;
    if let Some((active_main, active_draft)) = active_paths {
        let matches_target = |p: &Path| {
            let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            canon == primary_path || files_to_remove.iter().any(|f| f == &canon)
        };
        let is_in_use = matches_target(&active_main)
            || active_draft.as_deref().is_some_and(matches_target);
        if is_in_use {
            let dropped = shared
                .unload_runtime()
                .map_err(|e| (500, "Internal Server Error", e.to_string()))?;
            if !dropped {
                return Err((
                    409,
                    "Conflict",
                    "cannot offload the active model while running in fixed-model server mode"
                        .to_owned(),
                ));
            }
            unloaded_active = true;
        }
    }

    let report = offload_local_model(target)
        .map_err(|msg| (500, "Internal Server Error", msg))?;
    Ok((report, unloaded_active))
}

fn handle_model_offload(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let Some(target) = json
        .get("path")
        .and_then(JsonValue::as_str)
        .or_else(|| json.get("filename").and_then(JsonValue::as_str))
        .or_else(|| json.get("model").and_then(JsonValue::as_str))
        .or_else(|| json.get("name").and_then(JsonValue::as_str))
        .or_else(|| json.get("id").and_then(JsonValue::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing `path`, `filename`, `model`, or `id` to offload","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    match execute_model_offload(shared, target) {
        Ok((report, unloaded_active)) => {
            let files_json = report
                .removed_files
                .iter()
                .map(|f| json_string(f))
                .collect::<Vec<_>>()
                .join(",");
            let cat_json = report
                .catalog_id
                .map(json_string)
                .unwrap_or_else(|| "null".to_owned());
            let body = format!(
                r#"{{"ok":true,"unloaded_active":{unloaded_active},"freed_bytes":{},"removed_files":[{files_json}],"catalog_id":{cat_json}}}"#,
                report.freed_bytes,
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err((code, reason, msg)) => {
            write_json_response(
                stream,
                code,
                reason,
                &format!(
                    r#"{{"error":{{"message":{},"type":"offload_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
    }
    Ok(())
}

/// Ollama-compatible `DELETE /api/delete` (`{"model": "..."}` or `{"name": "..."}`) to offload
/// a managed local GGUF model from `~/.cipanion/models` and reclaim SSD space.
fn handle_ollama_delete(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };

    let Some(target) = json
        .get("model")
        .and_then(JsonValue::as_str)
        .or_else(|| json.get("name").and_then(JsonValue::as_str))
        .or_else(|| json.get("path").and_then(JsonValue::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":"missing string field `model` or `name`"}"#,
        )?;
        return Ok(());
    };

    match execute_model_offload(shared, target) {
        Ok((report, unloaded_active)) => {
            let body = format!(
                r#"{{"status":"success","unloaded_active":{unloaded_active},"freed_bytes":{}}}"#,
                report.freed_bytes
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err((code, reason, msg)) => {
            write_json_response(
                stream,
                code,
                reason,
                &format!(r#"{{"error":{}}}"#, json_string(&msg)),
            )?;
        }
    }
    Ok(())
}

fn parse_query_param(path: &str, key: &str) -> Option<String> {
    let (_, q) = path.split_once('?')?;
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.replace("%3A", ":").replace("%3a", ":"));
            }
        }
    }
    None
}

fn format_memory_items_json(items: &[StudioMemoryItem]) -> String {
    items
        .iter()
        .map(|m| {
            let tags_json = m
                .tags
                .iter()
                .map(|t| json_string(t))
                .collect::<Vec<_>>()
                .join(",");
            let score_json = match m.score {
                Some(s) if s.is_finite() => format!("{s:.4}"),
                _ => "null".to_owned(),
            };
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
                r#"{{"id":{},"content":{},"importance":{:.2},"score":{score_json},"tags":[{tags_json}],"created_at":{},"updated_at":{},"scope":{},"topic":{},"entity":{entity_json},"attribute":{attr_json},"revision":{},"active":{},"superseded_by":{sup_json},"previous_content":{prev_json}}}"#,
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
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn format_consolidation_job_json(j: &ConsolidationJobSnapshot) -> String {
    let fin_j = j
        .finished_at
        .map(|v| v.to_string())
        .unwrap_or_else(|| "null".to_owned());
    let rep_j = j
        .report
        .as_ref()
        .map(format_consolidation_report_json)
        .unwrap_or_else(|| "null".to_owned());
    let err_j = j
        .error
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    format!(
        r#"{{"job_id":{},"scope":{},"status":{},"created_at":{},"finished_at":{fin_j},"report":{rep_j},"error":{err_j}}}"#,
        json_string(&j.job_id),
        json_string(&j.scope),
        json_string(&j.status),
        j.created_at,
    )
}

fn handle_studio_memory_list(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"available":false,"backend":"","path":"","count":0,"stats":{"active_count":0,"superseded_count":0,"conflicts_resolved":0,"scopes":[]},"memories":[],"recent_jobs":[]}"#,
        )?;
        return Ok(());
    };
    let scope_param = parse_query_param(raw_path, "scope").filter(|s| !s.eq_ignore_ascii_case("all"));
    let include_history = parse_query_param(raw_path, "history")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    match mem.list_scoped(scope_param.as_deref(), include_history) {
        Ok(items) => {
            let stats = mem.stats().unwrap_or_default();
            let scopes_json = stats
                .scopes
                .iter()
                .map(|s| json_string(s))
                .collect::<Vec<_>>()
                .join(",");
            let jobs_json = shared
                .memory_worker
                .recent_jobs(8)
                .iter()
                .map(format_consolidation_job_json)
                .collect::<Vec<_>>()
                .join(",");
            let body = format!(
                r#"{{"available":true,"backend":{},"path":{},"count":{},"stats":{{"active_count":{},"superseded_count":{},"conflicts_resolved":{},"scopes":[{scopes_json}]}},"memories":[{}],"recent_jobs":[{jobs_json}]}}"#,
                json_string(mem.backend_name()),
                json_string(mem.storage_path()),
                items.len(),
                stats.active_count,
                stats.superseded_count,
                stats.conflicts_resolved,
                format_memory_items_json(&items),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_memory_add(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Memory Bank backend is unavailable","type":"memory_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(content) = json
        .get("content")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing non-empty `content`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let importance = json
        .get("importance")
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.80);
    let tags: Vec<String> = json
        .get("tags")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let scope = json
        .get("scope")
        .and_then(JsonValue::as_str)
        .map(normalize_scope)
        .unwrap_or_else(|| DEFAULT_MEMORY_SCOPE.to_owned());
    let (inferred_topic, inferred_ent, inferred_attr) = classify_fact_structure(content, &scope);
    let topic = json
        .get("topic")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| inferred_topic.to_owned());
    let entity = json
        .get("entity")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(inferred_ent);
    let attribute = json
        .get("attribute")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(inferred_attr);
    let run_consolidate = json
        .get("consolidate")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    if run_consolidate {
        let fact = CandidateFact {
            content: content.to_owned(),
            scope: scope.clone(),
            topic,
            entity,
            attribute,
            importance,
            tags,
        };
        match consolidate_facts(mem.as_ref(), &[fact], &scope) {
            Ok(rep) => {
                let first_id = rep.actions.first().and_then(|a| a.memory_id).unwrap_or(0);
                let body = format!(
                    r#"{{"ok":true,"id":{first_id},"consolidation":{}}}"#,
                    format_consolidation_report_json(&rep)
                );
                write_json_response(stream, 200, "OK", &body)?;
            }
            Err(e) => {
                write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                        json_string(&e.to_string())
                    ),
                )?;
            }
        }
    } else {
        match mem.remember(content, importance, &tags) {
            Ok(id) => {
                write_json_response(stream, 200, "OK", &format!(r#"{{"ok":true,"id":{id}}}"#))?;
            }
            Err(e) => {
                write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                        json_string(&e.to_string())
                    ),
                )?;
            }
        }
    }
    Ok(())
}

fn handle_studio_memory_consolidate(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Memory Bank backend is unavailable","type":"memory_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let scope = json
        .get("scope")
        .and_then(JsonValue::as_str)
        .map(normalize_scope)
        .unwrap_or_else(|| DEFAULT_MEMORY_SCOPE.to_owned());
    let run_async = json
        .get("async")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    // Collect candidate facts from:
    // 1. Pre-extracted `facts` array (Vertex AI Memory Bank pre-extracted ingestion),
    // 2. `user_text` / `assistant_text` turn payload,
    // 3. `messages` / `conversation` array (`[{role, content}, ...]`).
    let mut facts: Vec<CandidateFact> = Vec::new();
    if json.get("facts").is_some() {
        facts.extend(parse_candidate_facts_json(body_str, &scope));
    }
    if let Some(user_text) = json.get("user_text").and_then(JsonValue::as_str) {
        let asst_text = json.get("assistant_text").and_then(JsonValue::as_str);
        facts.extend(extract_candidate_facts(user_text, asst_text, &scope));
    }
    if let Some(msgs) = json
        .get("messages")
        .or_else(|| json.get("conversation"))
        .and_then(JsonValue::as_array)
    {
        for msg in msgs {
            let role = msg
                .get("role")
                .and_then(JsonValue::as_str)
                .unwrap_or("user");
            if !role.eq_ignore_ascii_case("user") {
                continue;
            }
            if let Some(txt) = msg.get("content").and_then(JsonValue::as_str) {
                facts.extend(extract_candidate_facts(txt, None, &scope));
            }
        }
    }

    if run_async {
        let extracted = facts.len();
        let preview = facts
            .first()
            .map(|f| f.content.as_str())
            .unwrap_or("")
            .to_owned();
        let job_id = shared
            .memory_worker
            .enqueue(Arc::clone(mem), &scope, facts);
        let body = format!(
            r#"{{"ok":true,"status":"queued","job_id":{},"scope":{},"extracted":{extracted},"preview":{}}}"#,
            json_string(&job_id),
            json_string(&scope),
            json_string(&preview),
        );
        write_json_response(stream, 202, "Accepted", &body)?;
        return Ok(());
    }

    match consolidate_facts(mem.as_ref(), &facts, &scope) {
        Ok(rep) => {
            let body = format!(
                r#"{{"ok":true,"status":"done","report":{}}}"#,
                format_consolidation_report_json(&rep)
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_memory_jobs(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    if let Some(job_id) = parse_query_param(raw_path, "id") {
        if let Some(snap) = shared.memory_worker.job_status(&job_id) {
            write_json_response(stream, 200, "OK", &format_consolidation_job_json(&snap))?;
        } else {
            write_json_response(
                stream,
                404,
                "Not Found",
                r#"{"error":{"message":"consolidation job not found","type":"not_found"}}"#,
            )?;
        }
        return Ok(());
    }
    let jobs_json = shared
        .memory_worker
        .recent_jobs(16)
        .iter()
        .map(format_consolidation_job_json)
        .collect::<Vec<_>>()
        .join(",");
    write_json_response(stream, 200, "OK", &format!(r#"{{"jobs":[{jobs_json}]}}"#))?;
    Ok(())
}

fn handle_studio_memory_recall(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(stream, 200, "OK", r#"{"available":false,"results":[]}"#)?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let query = json.get("query").and_then(JsonValue::as_str).unwrap_or("");
    let scope = json
        .get("scope")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("all"));
    let include_global = json
        .get("include_global")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let limit = json
        .get("limit")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(5);

    match mem.recall_scoped(query, scope, include_global, limit) {
        Ok(hits) => {
            let body = format!(
                r#"{{"available":true,"results":[{}]}}"#,
                format_memory_items_json(&hits)
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_memory_sleep(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Memory Bank backend unavailable","type":"memory_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = if body.trim().is_empty() {
        JsonValue::Null
    } else {
        parse_json(body).unwrap_or(JsonValue::Null)
    };
    let mut cfg = crate::memory_bank::SleepConsolidationConfig::default();
    if let Some(s) = json
        .get("scope")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("all"))
    {
        cfg.scope = Some(normalize_scope(s));
    }
    if let Some(d) = json.get("half_life_days").and_then(JsonValue::as_f64) {
        cfg.half_life_days = (d as f32).clamp(1.0, 3650.0);
    }
    if let Some(r) = json.get("min_retention_score").and_then(JsonValue::as_f64) {
        cfg.min_retention_score = (r as f32).clamp(0.01, 0.90);
    }
    let use_llm = json
        .get("use_llm")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let now = crate::rag::unix_timestamp_secs();

    // If `use_llm: true`, opportunistically acquire the runtime via non-blocking `try_lock` so
    // sleep-time distillation NEVER stalls an active user chat request!
    let res = if use_llm && !shared.generating.load(Ordering::Relaxed) {
        match &shared.slot {
            RuntimeSlot::Fixed(m) => {
                if let Ok(mut rt) = m.try_lock() {
                    let mut llm_fn = |prompt: &str| -> Option<String> {
                        let params = GenerationParams {
                            max_tokens: 48,
                            sampling: SamplingParams::greedy(),
                            stop_sequences: vec!["\n".to_owned()],
                            ..GenerationParams::default()
                        };
                        rt.generate(prompt, &params, |_| true).ok().map(|s| s.text)
                    };
                    crate::memory_bank::run_sleep_time_consolidation(
                        mem.as_ref(),
                        &cfg,
                        now,
                        Some(&mut llm_fn),
                    )
                } else {
                    crate::memory_bank::run_sleep_time_consolidation(mem.as_ref(), &cfg, now, None)
                }
            }
            RuntimeSlot::Optional(m) => {
                if let Ok(mut guard) = m.try_lock()
                    && let Some(rt) = guard.as_mut()
                {
                    let mut llm_fn = |prompt: &str| -> Option<String> {
                        let params = GenerationParams {
                            max_tokens: 48,
                            sampling: SamplingParams::greedy(),
                            stop_sequences: vec!["\n".to_owned()],
                            ..GenerationParams::default()
                        };
                        rt.generate(prompt, &params, |_| true).ok().map(|s| s.text)
                    };
                    crate::memory_bank::run_sleep_time_consolidation(
                        mem.as_ref(),
                        &cfg,
                        now,
                        Some(&mut llm_fn),
                    )
                } else {
                    crate::memory_bank::run_sleep_time_consolidation(mem.as_ref(), &cfg, now, None)
                }
            }
        }
    } else {
        crate::memory_bank::run_sleep_time_consolidation(mem.as_ref(), &cfg, now, None)
    };

    match res {
        Ok(report) => {
            let body = format!(
                r#"{{"ok":true,"report":{}}}"#,
                crate::memory_bank::format_sleep_report_json(&report)
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_v1_memory_delete(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    path: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Memory Bank backend unavailable","type":"memory_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let id_str = path.trim_start_matches("/v1/memory/").split('?').next().unwrap_or("");
    let Ok(id) = id_str.parse::<u64>() else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"invalid numeric memory id","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    match mem.forget(id) {
        Ok(deleted) => {
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"ok":true,"id":{id},"deleted":{deleted}}}"#),
            )?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_memory_delete(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio TapirusDB memory unavailable","type":"memory_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(id) = json.get("id").and_then(JsonValue::as_u64) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing integer field `id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    match mem.forget(id) {
        Ok(deleted) => {
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"ok":true,"deleted":{deleted}}}"#),
            )?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"memory_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Studio-Only Project Folder Manager & Local RAG Endpoints (`/api/studio/*`)
// ---------------------------------------------------------------------------

fn query_param_from_path(full_path: &str, key: &str) -> Option<String> {
    let query = full_path.split_once('?')?.1;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(percent_decode_simple(v));
        }
    }
    None
}

fn percent_decode_simple(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_base64_simple(input: &str) -> std::result::Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err("invalid base64 character".to_owned()),
        };
        vals.push(v);
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut i = 0usize;
    while i + 1 < vals.len() {
        let a = vals[i];
        let b = vals[i + 1];
        out.push((a << 2) | (b >> 4));
        if i + 2 < vals.len() {
            let c = vals[i + 2];
            out.push((b << 4) | (c >> 2));
            if i + 3 < vals.len() {
                let d = vals[i + 3];
                out.push((c << 6) | d);
            }
        }
        i += 4;
    }
    Ok(out)
}

fn format_project_json(p: &StudioProject) -> String {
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
}

fn format_doc_json(d: &StudioDocument) -> String {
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
}

fn format_rag_hits_json(hits: &[RagHit]) -> String {
    hits.iter()
        .map(|h| {
            let score = if h.score.is_finite() { h.score } else { 0.0 };
            let lex = if h.lexical_score.is_finite() {
                h.lexical_score
            } else {
                0.0
            };
            let sem = if h.semantic_score.is_finite() {
                h.semantic_score
            } else {
                0.0
            };
            format!(
                r#"{{"doc_id":{},"project_id":{},"filename":{},"rel_path":{},"section_title":{},"chunk_index":{},"content":{},"score":{score:.4},"lexical_score":{lex:.4},"semantic_score":{sem:.4}}}"#,
                json_string(&h.doc_id),
                json_string(&h.project_id),
                json_string(&h.filename),
                json_string(&h.rel_path),
                json_string(&h.section_title),
                h.chunk_index,
                json_string(&h.content),
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn format_sync_report_json(rep: &FolderSyncReport) -> String {
    let errs = rep
        .errors
        .iter()
        .map(|e| json_string(e))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"ok":true,"project_id":{},"folder_path":{},"scanned_files":{},"ingested_files":{},"skipped_unchanged":{},"removed_missing":{},"skipped_unsupported":{},"errors":[{errs}]}}"#,
        json_string(&rep.project_id),
        json_string(&rep.folder_path),
        rep.scanned_files,
        rep.ingested_files,
        rep.skipped_unchanged,
        rep.removed_missing,
        rep.skipped_unsupported,
    )
}

fn handle_studio_projects_list(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"available":false,"backend":"","path":"","count":0,"projects":[]}"#,
        )?;
        return Ok(());
    };
    match rag.list_projects() {
        Ok(projects) => {
            let items = projects
                .iter()
                .map(format_project_json)
                .collect::<Vec<_>>()
                .join(",");
            let body = format!(
                r#"{{"available":true,"backend":{},"path":{},"count":{},"projects":[{items}]}}"#,
                json_string(rag.backend_name()),
                json_string(rag.storage_path()),
                projects.len(),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_projects_create(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let name = json.get("name").and_then(JsonValue::as_str).unwrap_or("");
    let description = json
        .get("description")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let system_prompt = json
        .get("system_prompt")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let folder_path = json.get("folder_path").and_then(JsonValue::as_str);

    match rag.create_project(name, description, system_prompt, folder_path) {
        Ok(proj) => {
            let body = format!(r#"{{"ok":true,"project":{}}}"#, format_project_json(&proj));
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_projects_update(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(id) = json
        .get("id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let name = json.get("name").and_then(JsonValue::as_str).unwrap_or("");
    let description = json
        .get("description")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let system_prompt = json
        .get("system_prompt")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let folder_path = json.get("folder_path").and_then(JsonValue::as_str);

    match rag.update_project(id, name, description, system_prompt, folder_path) {
        Ok(proj) => {
            let body = format!(r#"{{"ok":true,"project":{}}}"#, format_project_json(&proj));
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_projects_delete(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(id) = json
        .get("id")
        .and_then(JsonValue::as_str)
        .or_else(|| json.get("project_id").and_then(JsonValue::as_str))
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    match rag.delete_project(id) {
        Ok(deleted) => {
            if deleted {
                shared.neural_rag.delete_project(id);
                shared.knowledge_graph.delete_project(id);
            }
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"ok":true,"deleted":{deleted}}}"#),
            )?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_projects_sync(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(project_id) = json
        .get("project_id")
        .and_then(JsonValue::as_str)
        .or_else(|| json.get("id").and_then(JsonValue::as_str))
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let job_id = json
        .get("job_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty());
    shared.update_rag_job(job_id, "scanning", "Scanning linked folder...", 0, 1, 5);
    let reporter = |phase: &str, detail: &str, cur: usize, tot: usize, pct: u8| {
        shared.update_rag_job(job_id, phase, detail, cur, tot, pct);
    };
    match rag.sync_project_folder_with_progress(project_id, &reporter) {
        Ok(rep) => {
            if rep.ingested_files > 0 || rep.removed_missing > 0 {
                maybe_auto_embed_project_chunks(shared, rag.as_ref(), project_id);
            }
            shared.update_rag_job(
                job_id,
                "done",
                &format!(
                    "Synced {} files ({} indexed, {} unchanged)",
                    rep.scanned_files, rep.ingested_files, rep.skipped_unchanged
                ),
                rep.scanned_files,
                rep.scanned_files.max(1),
                100,
            );
            write_json_response(stream, 200, "OK", &format_sync_report_json(&rep))?;
        }
        Err(e) => {
            let msg = e.to_string();
            shared.fail_rag_job(job_id, &msg);
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_rag_docs(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    full_path: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(stream, 200, "OK", r#"{"available":false,"documents":[]}"#)?;
        return Ok(());
    };
    let Some(project_id) = query_param_from_path(full_path, "project_id")
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing query param `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    match rag.list_documents(&project_id) {
        Ok(docs) => {
            let items = docs
                .iter()
                .map(format_doc_json)
                .collect::<Vec<_>>()
                .join(",");
            let body = format!(
                r#"{{"available":true,"project_id":{},"count":{},"documents":[{items}]}}"#,
                json_string(&project_id),
                docs.len(),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_rag_clusters(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"available":false,"clusters":[]}"#,
        )?;
        return Ok(());
    };
    let Some(project_id) = query_param_from_path(raw_path, "project_id")
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing query param `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let max_k = query_param_from_path(raw_path, "k").and_then(|v| v.parse::<usize>().ok());
    match rag.cluster_project(&project_id, max_k) {
        Ok(summary) => {
            let clusters_json = summary
                .clusters
                .iter()
                .map(|c| {
                    let kw_json = c
                        .keywords
                        .iter()
                        .map(|w| json_string(w))
                        .collect::<Vec<_>>()
                        .join(",");
                    format!(
                        r#"{{"cluster_id":{},"size":{},"keywords":[{kw_json}],"representative_doc":{},"representative_section":{},"representative_excerpt":{}}}"#,
                        c.cluster_id,
                        c.size,
                        json_string(&c.representative_doc),
                        json_string(&c.representative_section),
                        json_string(&c.representative_excerpt),
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let body = format!(
                r#"{{"available":true,"project_id":{},"algorithm":{},"total_chunks":{},"cluster_count":{},"epochs":{:.2},"fit_ms":{},"revived_clusters":{},"ivf_active":{},"clusters":[{clusters_json}]}}"#,
                json_string(&summary.project_id),
                json_string(&summary.algorithm),
                summary.total_chunks,
                summary.cluster_count,
                summary.epochs,
                summary.fit_ms,
                summary.revived_clusters,
                summary.ivf_active,
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_rag_progress(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let Some(job_id) = query_param_from_path(raw_path, "job_id").filter(|s| !s.is_empty()) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing query param `job_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let snap = shared
        .rag_jobs
        .lock()
        .ok()
        .and_then(|jobs| jobs.get(&job_id).cloned());
    let Some(j) = snap else {
        let body = format!(
            r#"{{"found":false,"job_id":{},"phase":"pending","detail":"","current":0,"total":0,"percent":0,"done":false,"elapsed_ms":0}}"#,
            json_string(&job_id)
        );
        write_json_response(stream, 200, "OK", &body)?;
        return Ok(());
    };
    let elapsed_ms = unix_timestamp_ms().saturating_sub(j.started_ms);
    let err_json = j
        .error
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let body = format!(
        r#"{{"found":true,"job_id":{},"phase":{},"detail":{},"current":{},"total":{},"percent":{},"done":{},"error":{err_json},"elapsed_ms":{elapsed_ms}}}"#,
        json_string(&j.job_id),
        json_string(&j.phase),
        json_string(&j.detail),
        j.current,
        j.total,
        j.percent,
        j.done,
    );
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn handle_studio_rag_ingest(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(project_id) = json
        .get("project_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let filename = json
        .get("filename")
        .and_then(JsonValue::as_str)
        .unwrap_or("note.md");
    let rel_path = json
        .get("rel_path")
        .and_then(JsonValue::as_str)
        .unwrap_or(filename);
    let source_path = json.get("source_path").and_then(JsonValue::as_str);
    let job_id = json
        .get("job_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty());
    let office_b64 = json
        .get("office_base64")
        .or_else(|| {
            if crate::office::is_office_extension(filename) {
                json.get("file_base64")
            } else {
                None
            }
        })
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty());
    let pdf_b64_opt = json
        .get("pdf_base64")
        .or_else(|| {
            if filename.to_ascii_lowercase().ends_with(".pdf") {
                json.get("file_base64")
            } else {
                None
            }
        })
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty());

    let content_owned: String;
    let content: &str = if let Some(b64) = office_b64 {
        let approx_mb = (b64.len() as f64 * 0.75) / (1024.0 * 1024.0);
        shared.update_rag_job(
            job_id,
            "decoding",
            &format!("Decoding Office document ({approx_mb:.1} MB)..."),
            0,
            1,
            15,
        );
        let raw_bytes = match decode_base64_simple(b64) {
            Ok(b) => b,
            Err(e) => {
                shared.fail_rag_job(job_id, &e);
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&e)
                    ),
                )?;
                return Ok(());
            }
        };
        shared.update_rag_job(
            job_id,
            "extracting",
            &format!("Extracting Office document {filename}..."),
            0,
            1,
            20,
        );
        let office_progress = |cur: usize, tot: usize| {
            let pct = 20 + ((cur * 48) / tot.max(1)).min(48) as u8;
            shared.update_rag_job(
                job_id,
                "extracting",
                &format!("Extracting {filename} ({cur} / {tot})..."),
                cur,
                tot,
                pct,
            );
        };
        match rag.extract_office_bytes_with_progress(filename, &raw_bytes, &office_progress) {
            Ok(extracted) => {
                content_owned = extracted;
                &content_owned
            }
            Err(e) => {
                let msg = e.to_string();
                shared.fail_rag_job(job_id, &msg);
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                        json_string(&msg)
                    ),
                )?;
                return Ok(());
            }
        }
    } else if let Some(pdf_b64) = pdf_b64_opt {
        let approx_mb = (pdf_b64.len() as f64 * 0.75) / (1024.0 * 1024.0);
        shared.update_rag_job(
            job_id,
            "decoding",
            &format!("Decoding PDF ({approx_mb:.1} MB)..."),
            0,
            1,
            15,
        );
        let raw_bytes = match decode_base64_simple(pdf_b64) {
            Ok(b) => b,
            Err(e) => {
                shared.fail_rag_job(job_id, &e);
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&e)
                    ),
                )?;
                return Ok(());
            }
        };
        shared.update_rag_job(
            job_id,
            "extracting",
            &format!("Extracting text from {filename}..."),
            0,
            1,
            20,
        );
        let pdf_progress = |cur: usize, tot: usize| {
            let pct = 20 + ((cur * 48) / tot.max(1)).min(48) as u8;
            shared.update_rag_job(
                job_id,
                "extracting",
                &format!("Extracting PDF ({cur} / {tot})..."),
                cur,
                tot,
                pct,
            );
        };
        match rag.extract_pdf_bytes_with_progress(&raw_bytes, &pdf_progress) {
            Ok(extracted) => {
                content_owned = extracted;
                &content_owned
            }
            Err(e) => {
                let msg = e.to_string();
                shared.fail_rag_job(job_id, &msg);
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                        json_string(&msg)
                    ),
                )?;
                return Ok(());
            }
        }
    } else {
        let raw_content = json
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let lower_name = filename.to_ascii_lowercase();
        let lower_head = raw_content
            .chars()
            .take(512)
            .collect::<String>()
            .to_ascii_lowercase();
        let looks_like_html = (lower_name.ends_with(".html") || lower_name.ends_with(".htm"))
            && (lower_head.contains("<!doctype")
                || lower_head.contains("<html")
                || lower_head.contains("<body")
                || lower_head.contains("<div"));
        if looks_like_html {
            let (title, md) = crate::web_crawler::html_to_clean_markdown(raw_content);
            content_owned = if !title.is_empty() && !md.trim_start().starts_with('#') {
                format!("# {title}\n\n{md}")
            } else {
                md
            };
            &content_owned
        } else {
            raw_content
        }
    };

    let ingest_progress = |phase: &str, detail: &str, cur: usize, tot: usize, pct: u8| {
        shared.update_rag_job(job_id, phase, detail, cur, tot, pct);
    };
    match rag.ingest_document_with_progress(
        project_id,
        filename,
        rel_path,
        source_path,
        content,
        &ingest_progress,
    ) {
        Ok(rep) => {
            if !rep.deduplicated {
                maybe_auto_embed_project_chunks(shared, rag.as_ref(), project_id);
            }
            shared.update_rag_job(
                job_id,
                "done",
                &format!("Indexed {} chunks", rep.document.chunk_count),
                rep.document.chunk_count,
                rep.document.chunk_count.max(1),
                100,
            );
            let body = format!(
                r#"{{"ok":true,"deduplicated":{},"document":{}}}"#,
                rep.deduplicated,
                format_doc_json(&rep.document),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            let msg = e.to_string();
            shared.fail_rag_job(job_id, &msg);
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
    }
    Ok(())
}

/// Extracts plain/Markdown text from an uploaded `.pdf`, `.docx`, `.pptx`, or `.xlsx` attachment
/// for instant ad-hoc chat context without requiring a persisted Studio RAG project.
fn handle_studio_extract_document(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let filename = json
        .get("filename")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("document.docx");
    let Some(b64) = json
        .get("file_base64")
        .or_else(|| json.get("pdf_base64"))
        .or_else(|| json.get("office_base64"))
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `file_base64`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let raw_bytes = match decode_base64_simple(b64) {
        Ok(b) => b,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e)
                ),
            )?;
            return Ok(());
        }
    };
    let extracted_res = if crate::office::is_office_extension(filename) {
        if let Some(ref rag) = shared.rag {
            rag.extract_office_bytes(filename, &raw_bytes)
        } else {
            crate::office::extract_office_text(filename, &raw_bytes)
        }
    } else if filename.to_ascii_lowercase().ends_with(".pdf") {
        if let Some(ref rag) = shared.rag {
            rag.extract_pdf_bytes(&raw_bytes)
        } else {
            crate::pdf::extract_pdf_text(&raw_bytes)
        }
    } else {
        Ok(String::from_utf8_lossy(&raw_bytes).into_owned())
    };
    match extracted_res {
        Ok(text) => {
            const MAX_CHAT_ATTACH_CHARS: usize = 250_000;
            let (final_text, truncated) = if text.len() > MAX_CHAT_ATTACH_CHARS {
                let mut end = MAX_CHAT_ATTACH_CHARS;
                while end > 0 && !text.is_char_boundary(end) {
                    end -= 1;
                }
                (&text[..end], true)
            } else {
                (text.as_str(), false)
            };
            let body = format!(
                r#"{{"ok":true,"filename":{},"chars":{},"truncated":{},"text":{}}}"#,
                json_string(filename),
                final_text.chars().count(),
                truncated,
                json_string(final_text),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"extract_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

struct MultipartField {
    name: String,
    #[allow(dead_code)]
    filename: Option<String>,
    data: Vec<u8>,
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let trimmed = part.trim();
        if let Some(rest) = trimmed
            .strip_prefix("boundary=")
            .or_else(|| trimmed.strip_prefix("BOUNDARY="))
        {
            let b = rest.trim().trim_matches('"');
            if !b.is_empty() {
                return Some(b.to_owned());
            }
        }
    }
    None
}

fn parse_multipart_form_data(
    content_type: &str,
    raw_body: &[u8],
) -> std::result::Result<Vec<MultipartField>, String> {
    let boundary = extract_multipart_boundary(content_type)
        .ok_or_else(|| "missing multipart boundary in Content-Type header".to_owned())?;
    let delim = format!("--{boundary}").into_bytes();
    let mut fields = Vec::new();

    let find_sub = |haystack: &[u8], needle: &[u8]| -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    };

    let mut pos = match find_sub(raw_body, &delim) {
        Some(p) => p + delim.len(),
        None => return Err("multipart boundary not found in request body".to_owned()),
    };

    while pos < raw_body.len() {
        if raw_body[pos..].starts_with(b"--") {
            break;
        }
        if raw_body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if raw_body[pos..].starts_with(b"\n") {
            pos += 1;
        }
        let next_delim_rel = match find_sub(&raw_body[pos..], &delim) {
            Some(p) => p,
            None => break,
        };
        let part_end = pos + next_delim_rel;
        let part = &raw_body[pos..part_end];
        pos = part_end + delim.len();

        let (hdr_end, sep_len) = if let Some(p) = find_sub(part, b"\r\n\r\n") {
            (p, 4usize)
        } else if let Some(p) = find_sub(part, b"\n\n") {
            (p, 2usize)
        } else {
            continue;
        };
        let hdr_str = String::from_utf8_lossy(&part[..hdr_end]);
        let mut payload = &part[hdr_end + sep_len..];
        if let Some(stripped) = payload.strip_suffix(b"\r\n") {
            payload = stripped;
        } else if let Some(stripped) = payload.strip_suffix(b"\n") {
            payload = stripped;
        }

        let mut field_name = String::new();
        let mut filename: Option<String> = None;
        for line in hdr_str.lines() {
            if let Some((k, v)) = line.split_once(':')
                && k.trim().eq_ignore_ascii_case("content-disposition")
            {
                for param in v.split(';') {
                    let pt = param.trim();
                    if let Some(val) = pt.strip_prefix("name=") {
                        field_name = val.trim().trim_matches('"').to_owned();
                    } else if let Some(val) = pt.strip_prefix("filename=") {
                        filename = Some(val.trim().trim_matches('"').to_owned());
                    }
                }
            }
        }
        if !field_name.is_empty() {
            fields.push(MultipartField {
                name: field_name,
                filename,
                data: payload.to_vec(),
            });
        }
    }
    Ok(fields)
}

fn resolve_voice_model_path(requested: Option<&str>) -> Option<(PathBuf, Option<PathBuf>)> {
    let local = crate::audio::discover_local_whisper_models(&crate::model_hub::models_dir());
    if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        let p = Path::new(req);
        if p.is_file() {
            let mm = if crate::audio::is_qwen3_asr_filename(req) {
                crate::model_hub::find_companion_audio_mmproj(p)
            } else {
                None
            };
            return Some((p.to_path_buf(), mm));
        }
        let low = req.to_ascii_lowercase();
        if let Some(found) = local.iter().find(|m| {
            m.id.eq_ignore_ascii_case(&low)
                || m.filename.eq_ignore_ascii_case(&low)
                || m.variant.eq_ignore_ascii_case(&low)
                || m.filename.to_ascii_lowercase().contains(&low)
        }) {
            return Some((
                PathBuf::from(&found.path),
                found.mmproj_path.as_ref().map(PathBuf::from),
            ));
        }
    }
    // Auto-prefer newest 2026 Qwen3-ASR models when installed, falling back to Whisper.
    for pref in ["qwen3-asr-1.7b", "qwen3-asr-0.6b", "whisper-large-v3-turbo", "whisper-small"] {
        if let Some(m) = local.iter().find(|m| m.id == pref) {
            return Some((
                PathBuf::from(&m.path),
                m.mmproj_path.as_ref().map(PathBuf::from),
            ));
        }
    }
    local.last().map(|m| {
        (
            PathBuf::from(&m.path),
            m.mmproj_path.as_ref().map(PathBuf::from),
        )
    })
}

fn handle_audio_status(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let dir = crate::model_hub::models_dir();
    let local = crate::audio::discover_local_whisper_models(&dir);
    let loaded_model = shared
        .whisper_cache
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|(_, m)| m.model_name().to_owned()));

    let local_json = local
        .iter()
        .map(|m| {
            format!(
                r#"{{"id":{},"name":{},"filename":{},"path":{},"size_bytes":{},"variant":{},"kind":{}}}"#,
                json_string(&m.id),
                json_string(&m.name),
                json_string(&m.filename),
                json_string(&m.path),
                m.size_bytes,
                json_string(m.variant),
                json_string(m.kind),
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let loaded_json = loaded_model
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());

    let body = format!(
        r#"{{"available":{},"loaded_model":{loaded_json},"local_models":[{local_json}],"recommended_download":{{"id":"qwen3-asr-0.6b","name":"Qwen3-ASR 0.6B STT (2026 Recommended)","filename":"Qwen3-ASR-0.6B-Q8_0.gguf","size_bytes":1019142080,"repo":"ggml-org/Qwen3-ASR-0.6B-GGUF"}}}}"#,
        !local.is_empty()
    );
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn handle_audio_transcriptions(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    req: &HttpRequest,
) -> Result<()> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut requested_model: Option<String> = None;
    let mut language_hint: Option<String> = None;
    let mut response_format = "json".to_owned();

    let is_multipart = req
        .content_type
        .as_deref()
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"));

    if is_multipart {
        let ct = req.content_type.as_deref().unwrap_or("");
        let fields = match parse_multipart_form_data(ct, &req.raw_body) {
            Ok(f) => f,
            Err(e) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&e)
                    ),
                )?;
                return Ok(());
            }
        };
        for field in fields {
            match field.name.as_str() {
                "file" | "audio" => audio_bytes = Some(field.data),
                "model" => requested_model = Some(String::from_utf8_lossy(&field.data).trim().to_owned()),
                "language" => {
                    language_hint = Some(String::from_utf8_lossy(&field.data).trim().to_owned())
                }
                "response_format" => {
                    response_format = String::from_utf8_lossy(&field.data).trim().to_owned()
                }
                _ => {}
            }
        }
    } else if req
        .content_type
        .as_deref()
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("audio/"))
    {
        audio_bytes = Some(req.raw_body.clone());
    } else {
        let json = match parse_json(&req.body) {
            Ok(v) => v,
            Err(e) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                        json_string(&e.to_string())
                    ),
                )?;
                return Ok(());
            }
        };
        requested_model = json
            .get("model")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .map(str::to_owned);
        language_hint = json
            .get("language")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .map(str::to_owned);
        if let Some(rf) = json.get("response_format").and_then(JsonValue::as_str) {
            response_format = rf.trim().to_owned();
        }
        if let Some(b64) = json
            .get("audio_base64")
            .or_else(|| json.get("file_base64"))
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            match decode_base64_simple(b64) {
                Ok(b) => audio_bytes = Some(b),
                Err(e) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        &format!(
                            r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                            json_string(&e)
                        ),
                    )?;
                    return Ok(());
                }
            }
        }
    }

    let Some(wav_bytes) = audio_bytes.filter(|b| !b.is_empty()) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing audio `file` or `audio_base64` WAV payload","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    let Some((voice_path, audio_mmproj)) = resolve_voice_model_path(requested_model.as_deref()) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"No offline STT voice model installed yet. Download `qwen3-asr-0.6b` or `whisper-small` from Model Hub.","type":"model_not_found","code":"whisper_model_missing"}}"#,
        )?;
        return Ok(());
    };

    let model_entry = {
        let cached = shared
            .whisper_cache
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .filter(|(p, _)| *p == voice_path)
                    .map(|(_, m)| m.clone())
            });
        if let Some(m) = cached {
            m
        } else {
            let loaded = if let Some(mm_path) = audio_mmproj.as_ref() {
                match crate::qwen3_asr::Qwen3AsrModel::from_files(&voice_path, mm_path) {
                    Ok(m) => {
                        let nm = m.model_name.clone();
                        CachedSttModel::Qwen3Asr(Arc::new(Mutex::new(m)), nm)
                    }
                    Err(e) => {
                        write_json_response(
                            stream,
                            400,
                            "Bad Request",
                            &format!(
                                r#"{{"error":{{"message":{},"type":"audio_model_error"}}}}"#,
                                json_string(&e.to_string())
                            ),
                        )?;
                        return Ok(());
                    }
                }
            } else {
                match crate::audio::WhisperModel::from_file(&voice_path) {
                    Ok(m) => CachedSttModel::Whisper(Arc::new(m)),
                    Err(e) => {
                        write_json_response(
                            stream,
                            400,
                            "Bad Request",
                            &format!(
                                r#"{{"error":{{"message":{},"type":"audio_model_error"}}}}"#,
                                json_string(&e.to_string())
                            ),
                        )?;
                        return Ok(());
                    }
                }
            };
            if let Ok(mut guard) = shared.whisper_cache.lock() {
                *guard = Some((voice_path.clone(), loaded.clone()));
            }
            loaded
        }
    };

    let pcm16k = match crate::audio::decode_wav_to_16k_mono(&wav_bytes) {
        Ok(s) => s,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"audio_decode_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let transcribe_res = match &model_entry {
        CachedSttModel::Whisper(m) => m.transcribe_pcm16k(&pcm16k, language_hint.as_deref(), None),
        CachedSttModel::Qwen3Asr(m_arc, _) => match m_arc.lock() {
            Ok(mut guard) => guard.transcribe_pcm16k(&pcm16k, language_hint.as_deref()),
            Err(_) => Err(RuntimeError::Http("audio model lock poisoned".to_owned())),
        },
    };
    match transcribe_res {
        Ok(res) => {
            if response_format.eq_ignore_ascii_case("text") {
                write_text_response(stream, 200, "OK", "text/plain; charset=utf-8", &res.text)?;
            } else {
                let segs_json = res
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        format!(
                            r#"{{"id":{i},"start":{:.2},"end":{:.2},"text":{}}}"#,
                            s.start_secs,
                            s.end_secs,
                            json_string(&s.text)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                let body = format!(
                    r#"{{"text":{},"language":{},"duration":{:.2},"transcribe_ms":{},"rtf":{:.3},"model":{},"segments":[{segs_json}]}}"#,
                    json_string(&res.text),
                    json_string(&res.language),
                    res.duration_secs,
                    res.transcribe_ms,
                    res.rtf,
                    json_string(&res.model_name),
                );
                write_json_response(stream, 200, "OK", &body)?;
            }
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"transcription_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn synthesize_web_doc_filename(url: &str, title: &str) -> String {
    let host_part = url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split('/')
        .next()
        .unwrap_or("webpage");
    let safe_host: String = host_part
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' })
        .collect();
    let path_tail: String = url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split_once('/')
        .map(|(_, p)| p.split('?').next().unwrap_or("").trim_matches('/'))
        .unwrap_or("")
        .chars()
        .take(36)
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_owned();

    if !title.is_empty() {
        let safe_title: String = title
            .chars()
            .take(56)
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ' ' { c } else { '_' })
            .collect();
        let slug = safe_title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join("-");
        if !slug.is_empty() {
            return if path_tail.is_empty() {
                format!("{slug}.md")
            } else {
                format!("{slug}-{path_tail}.md")
            };
        }
    }
    if path_tail.is_empty() {
        format!("{safe_host}.md")
    } else {
        format!("{safe_host}-{path_tail}.md")
    }
}

fn fnv1a_hash64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn strip_think_tags_for_bridge(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    loop {
        if let Some(start) = rest.find("<think>") {
            out.push_str(&rest[..start]);
            let after_open = &rest[start + 7..];
            if let Some(end) = after_open.find("</think>") {
                rest = &after_open[end + 8..];
            } else {
                break;
            }
        } else {
            out.push_str(rest);
            break;
        }
    }
    out.trim().to_owned()
}

fn find_best_local_vision_model(hw: &HardwareProfile) -> Option<LocalModelInfo> {
    let mut candidates: Vec<LocalModelInfo> = scan_local_models(hw)
        .into_iter()
        .filter(|m| !m.is_auxiliary_draft && !m.is_embedding_only && m.has_vision)
        .collect();
    candidates.sort_by_key(|m| m.size_bytes);
    candidates.into_iter().next()
}

fn describe_image_with_vision_rt(rt: &mut CipanionRuntime, image_url: &str) -> Result<String> {
    rt.clear_kv_cache();
    let msg = MultimodalMessage {
        role: ChatRole::User,
        content: "Describe everything visible in this image accurately and concisely, including any visible text, numbers, labels, objects, colors, and layout.".to_owned(),
        images: vec![image_url.to_owned()],
    };
    let mut params = GenerationParams {
        max_tokens: 192,
        enable_thinking: Some(false),
        ..GenerationParams::default()
    };
    params.sampling.temperature = 0.1;
    params.sampling.top_p = 0.9;
    params.sampling.top_k = 40;
    params.sampling.repeat_penalty = 1.1;

    let mut out = String::new();
    let _ = rt.generate_multimodal_chat(&[msg], &params, |tok| {
        out.push_str(&tok.text);
        true
    })?;
    Ok(strip_think_tags_for_bridge(&out))
}

fn auto_vision_bridge_messages(
    shared: &Arc<ServerShared>,
    req_model: Option<&str>,
    messages: &mut [MultimodalMessage],
) -> Option<String> {
    if !messages.iter().any(|m| !m.images.is_empty()) {
        return None;
    }
    let target_has_vision = shared
        .with_target_model_mut(req_model, |rt| rt.has_vision())
        .ok()
        .flatten()
        .unwrap_or(false);
    if target_has_vision {
        return None;
    }
    let target_is_emb = shared
        .with_target_model_mut(req_model, |rt| rt.is_embedding_only())
        .ok()
        .flatten()
        .unwrap_or(false);
    if target_is_emb {
        return None;
    }

    let mut uncached: Vec<(u64, String)> = Vec::new();
    if let Ok(cache) = shared.vision_bridge_cache.lock() {
        for m in messages.iter() {
            for img in &m.images {
                let h = fnv1a_hash64(img.as_bytes());
                if !cache.contains_key(&h) && !uncached.iter().any(|(uh, _)| *uh == h) {
                    uncached.push((h, img.clone()));
                }
            }
        }
    }

    if !uncached.is_empty() {
        let mut acquired = shared.pool.acquire_vision_model();
        let mut ephemeral_rt: Option<CipanionRuntime> = None;

        if acquired.is_none() {
            let target = find_best_local_vision_model(&shared.host_hw)?;
            let mut cfg = RuntimeConfig::for_profile(RuntimeProfile::Eco);
            cfg.ngram_speculative = false;
            let vis_rt = CipanionRuntime::open(&target.path, cfg).ok()?;
            if !vis_rt.has_vision() || vis_rt.is_embedding_only() {
                return None;
            }
            if shared.pool.max_loaded_models() > 1 {
                let _inserted = shared
                    .pool
                    .insert(vis_rt, Some(PathBuf::from(&target.path)), false);
                shared
                    .pool
                    .evict_lru_if_over(shared.pool.max_loaded_models().saturating_sub(1));
                acquired = shared.pool.acquire_vision_model();
            } else {
                ephemeral_rt = Some(vis_rt);
            }
        }

        let mut fresh_entries: Vec<(u64, (String, String))> = Vec::with_capacity(uncached.len());
        if let Some((vis_id, vis_arc)) = acquired {
            let Ok(mut vis_rt) = vis_arc.lock() else {
                return None;
            };
            for (h, img) in &uncached {
                let desc = describe_image_with_vision_rt(&mut vis_rt, img).ok()?;
                fresh_entries.push((*h, (vis_id.clone(), desc)));
            }
        } else {
            let vis_rt = ephemeral_rt.as_mut()?;
            let vis_id = vis_rt.model_id().to_owned();
            for (h, img) in &uncached {
                let desc = describe_image_with_vision_rt(vis_rt, img).ok()?;
                fresh_entries.push((*h, (vis_id.clone(), desc)));
            }
        }

        if let Ok(mut cache) = shared.vision_bridge_cache.lock() {
            if cache.len() + fresh_entries.len() > 64 {
                cache.clear();
            }
            for (h, val) in fresh_entries {
                cache.insert(h, val);
            }
        }
    }

    let mut used_vision_model_id: Option<String> = None;
    let Ok(cache) = shared.vision_bridge_cache.lock() else {
        return None;
    };
    for m in messages.iter_mut() {
        if m.images.is_empty() {
            continue;
        }
        let mut blocks: Vec<String> = Vec::with_capacity(m.images.len());
        for (idx, img) in m.images.iter().enumerate() {
            let h = fnv1a_hash64(img.as_bytes());
            let (vis_id, desc) = cache.get(&h)?;
            if used_vision_model_id.is_none() {
                used_vision_model_id = Some(vis_id.clone());
            }
            blocks.push(format!(
                "<attached_image index=\"{}\" analyzer=\"{}\">\n{}\n</attached_image>",
                idx + 1,
                vis_id,
                desc
            ));
        }
        m.images.clear();
        let joined = blocks.join("\n\n");
        let user_text = m.content.trim();
        if user_text.is_empty() {
            m.content = format!(
                "{joined}\n\nExplain the attached image clearly in the user's language."
            );
        } else {
            m.content = format!("{joined}\n\n{user_text}");
        }
    }

    used_vision_model_id
}

fn find_resident_embedding_runtime(
    shared: &Arc<ServerShared>,
    preferred_model: Option<&str>,
) -> Option<(String, Arc<Mutex<CipanionRuntime>>)> {
    if let Some((id, arc_rt)) = shared.pool.acquire_embedding_model() {
        if preferred_model.is_none_or(|req| {
            let r = req.trim().to_ascii_lowercase();
            r.is_empty() || id.to_ascii_lowercase().contains(&r)
        }) {
            return Some((id, arc_rt));
        }
    }
    None
}

fn embed_project_chunks_with_runtime(
    shared: &Arc<ServerShared>,
    rag: &dyn StudioProjectRagBackend,
    project_id: &str,
    emb_model_id: &str,
    emb_rt_arc: &Arc<Mutex<CipanionRuntime>>,
    job_id: Option<&str>,
) -> std::result::Result<(usize, usize, usize, usize), String> {
    let chunks = rag
        .list_project_chunks(project_id)
        .map_err(|e| e.to_string())?;
    let total_chunks = chunks.len();
    if total_chunks == 0 {
        return Ok((0, 0, 0, 0));
    }
    let valid_keys: HashSet<(String, usize, String)> = chunks
        .iter()
        .map(|c| (c.doc_id.clone(), c.chunk_index, c.content_hash.clone()))
        .collect();
    shared.neural_rag.prune_project_chunks(project_id, &valid_keys);

    let existing = shared.neural_rag.existing_hashes(project_id, emb_model_id);
    let mut to_embed: Vec<RagChunkRecord> = Vec::new();
    let mut skipped_cached = 0usize;
    for c in chunks {
        let key = (c.doc_id.clone(), c.chunk_index);
        if existing.get(&key).is_some_and(|h| h == &c.content_hash) {
            skipped_cached += 1;
        } else {
            to_embed.push(c);
        }
    }

    if to_embed.is_empty() {
        let status = shared.neural_rag.project_status(project_id, total_chunks);
        return Ok((status.dims, 0, skipped_cached, total_chunks));
    }

    const EMBED_BATCH_SIZE: usize = 16;
    let started = std::time::Instant::now();
    let mut dims = shared.neural_rag.project_status(project_id, total_chunks).dims;
    let mut embedded_new = 0usize;
    let total_new = to_embed.len();
    let mut start = 0usize;
    while start < total_new {
        let end = (start + EMBED_BATCH_SIZE).min(total_new);
        let batch_chunks = &to_embed[start..end];
        let batch_inputs: Vec<String> = batch_chunks
            .iter()
            .map(|c| {
                if c.section_title.is_empty() {
                    format!("{}\n{}", c.rel_path, c.content)
                } else {
                    format!("{} — {}\n{}", c.rel_path, c.section_title, c.content)
                }
            })
            .collect();

        let batch_embs: Vec<Option<Vec<f32>>> = {
            let mut rt = ServerShared::lock_fixed_recover(emb_rt_arc);
            let refs: Vec<&str> = batch_inputs.iter().map(String::as_str).collect();
            match rt.embed_batch(&refs) {
                Ok(vs) if vs.len() == batch_inputs.len() => {
                    vs.into_iter().map(|(v, _)| Some(v)).collect()
                }
                _ => batch_inputs
                    .iter()
                    .map(|inp| rt.embed(inp).ok().map(|(v, _)| v))
                    .collect(),
            }
        };

        let mut batch_vectors: Vec<NeuralChunkVector> = Vec::with_capacity(batch_chunks.len());
        for (c, vec_opt) in batch_chunks.iter().zip(batch_embs) {
            if let Some(vec) = vec_opt
                && !vec.is_empty()
            {
                if dims == 0 {
                    dims = vec.len();
                }
                if vec.len() == dims {
                    batch_vectors.push(NeuralChunkVector {
                        doc_id: c.doc_id.clone(),
                        chunk_index: c.chunk_index,
                        content_hash: c.content_hash.clone(),
                        vector: vec,
                    });
                }
            }
        }

        if dims > 0 && !batch_vectors.is_empty() {
            embedded_new += shared
                .neural_rag
                .upsert_vectors(project_id, emb_model_id, dims, batch_vectors)
                .map_err(|e| e.to_string())?;
        }

        let done = end;
        let elapsed_s = started.elapsed().as_secs_f64().max(0.001);
        let rate = (done as f64) / elapsed_s;
        let remaining = total_new.saturating_sub(done);
        let eta_s = if rate > 0.05 {
            (remaining as f64 / rate).ceil() as u64
        } else {
            0
        };
        let pct = 15 + ((done * 80) / total_new.max(1)).min(80) as u8;
        shared.update_rag_job(
            job_id,
            "embedding",
            &format!(
                "Smart Search indexing ({done}/{total_new} • {rate:.1} chunks/s • ~{eta_s}s left) with {emb_model_id}..."
            ),
            done,
            total_new,
            pct,
        );
        start = end;
    }

    let final_status = shared.neural_rag.project_status(project_id, total_chunks);
    Ok((
        final_status.dims.max(dims),
        embedded_new,
        skipped_cached,
        total_chunks,
    ))
}

fn maybe_auto_embed_project_chunks(
    shared: &Arc<ServerShared>,
    rag: &dyn StudioProjectRagBackend,
    project_id: &str,
) {
    let status = shared.neural_rag.project_status(project_id, 0);
    if status.embedded_chunks == 0 {
        return;
    }
    if let Some((emb_id, emb_rt_arc)) = find_resident_embedding_runtime(shared, status.model_id.as_deref()) {
        let _ = embed_project_chunks_with_runtime(shared, rag, project_id, &emb_id, &emb_rt_arc, None);
    }
}

fn handle_studio_rag_ingest_url(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(project_id) = json
        .get("project_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let Some(url) = json
        .get("url")
        .and_then(JsonValue::as_str)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `url`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    if !url.starts_with("http://") && !url.starts_with("https://") {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"URL must start with http:// or https://","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }

    let job_id = json
        .get("job_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let max_depth = json
        .get("max_depth")
        .and_then(JsonValue::as_u64)
        .map(|v| (v as usize).min(crate::web_crawler::MAX_WEB_CRAWL_DEPTH))
        .unwrap_or(0);
    let max_pages = json
        .get("max_pages")
        .and_then(JsonValue::as_u64)
        .map(|v| (v as usize).clamp(1, crate::web_crawler::MAX_WEB_CRAWL_PAGES))
        .unwrap_or(if max_depth == 0 { 1 } else { 15 });
    let path_prefix = json
        .get("path_prefix")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let same_path_prefix = json
        .get("same_path_prefix")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let use_sitemap = json
        .get("use_sitemap")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    shared.update_rag_job(
        job_id,
        "crawling",
        &format!("Fetching {url}..."),
        0,
        max_pages.max(1),
        10,
    );

    let cfg = WebCrawlConfig {
        seed_url: url.to_owned(),
        max_depth,
        max_pages,
        path_prefix,
        same_path_prefix,
        use_sitemap,
        timeout_secs: 20,
    };

    let crawl_report = match crawl_website_with_progress(&cfg, |done, total, cur_url| {
        let pct = 10 + (((done + 1) * 45) / total.max(1)).min(45) as u8;
        shared.update_rag_job(
            job_id,
            "crawling",
            &format!("Crawling ({}/{total}) {cur_url}", done + 1),
            done + 1,
            total.max(1),
            pct,
        );
    }) {
        Ok(rep) => rep,
        Err(err) => {
            shared.fail_rag_job(job_id, &err);
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"fetch_error"}}}}"#,
                    json_string(&err)
                ),
            )?;
            return Ok(());
        }
    };

    let first_title = crawl_report
        .pages
        .first()
        .map(|p| p.title.clone())
        .unwrap_or_default();
    let batch: Vec<BatchDocumentInput> = crawl_report
        .pages
        .iter()
        .map(|page| {
            let filename = synthesize_web_doc_filename(&page.url, &page.title);
            let content = if !page.title.is_empty() {
                format!("# {}\n\nSource URL: {}\n\n{}", page.title, page.url, page.markdown)
            } else {
                format!("Source URL: {}\n\n{}", page.url, page.markdown)
            };
            BatchDocumentInput {
                filename,
                rel_path: page.url.clone(),
                source_path: Some(page.url.clone()),
                content,
            }
        })
        .collect();

    let ingest_progress = |phase: &str, detail: &str, cur: usize, tot: usize, pct: u8| {
        let mapped_pct = 55 + ((u16::from(pct) * 42) / 100).min(42) as u8;
        shared.update_rag_job(job_id, phase, detail, cur, tot, mapped_pct);
    };

    match rag.ingest_documents_batch(project_id, &batch, &ingest_progress) {
        Ok(reports) => {
            maybe_auto_embed_project_chunks(shared, rag.as_ref(), project_id);

            let first_doc = reports.first().map(|r| r.document.clone());
            let first_dedup = reports.first().is_some_and(|r| r.deduplicated);
            let pages_indexed = reports.iter().filter(|r| !r.deduplicated).count();
            let pages_dedup = reports.iter().filter(|r| r.deduplicated).count();
            let total_chunks: usize = reports.iter().map(|r| r.document.chunk_count).sum();

            shared.update_rag_job(
                job_id,
                "done",
                &format!(
                    "Indexed {} web page{} ({total_chunks} chunks)",
                    reports.len(),
                    if reports.len() == 1 { "" } else { "s" }
                ),
                reports.len(),
                reports.len().max(1),
                100,
            );

            let doc_json = first_doc
                .as_ref()
                .map(format_doc_json)
                .unwrap_or_else(|| "null".to_owned());
            let docs_json = reports
                .iter()
                .map(|r| format_doc_json(&r.document))
                .collect::<Vec<_>>()
                .join(",");
            let errs_json = crawl_report
                .errors
                .iter()
                .take(8)
                .map(|e| json_string(e))
                .collect::<Vec<_>>()
                .join(",");

            let body = format!(
                r#"{{"ok":true,"url":{},"title":{},"deduplicated":{first_dedup},"document":{doc_json},"crawl":{{"seed_url":{},"effective_prefix":{},"github_mode":{},"sitemap_urls_found":{},"pages_fetched":{},"pages_indexed":{pages_indexed},"pages_deduplicated":{pages_dedup},"pages_failed":{},"total_chunks":{total_chunks},"errors":[{errs_json}],"documents":[{docs_json}]}}}}"#,
                json_string(url),
                json_string(&first_title),
                json_string(&crawl_report.seed_url),
                json_string(&crawl_report.effective_prefix),
                crawl_report.github_mode,
                crawl_report.sitemap_urls_found,
                crawl_report.pages.len(),
                crawl_report.errors.len(),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            let msg = e.to_string();
            shared.fail_rag_job(job_id, &msg);
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&msg)
                ),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_rag_resync_urls(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(project_id) = json
        .get("project_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let job_id = json
        .get("job_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let docs = match rag.list_documents(project_id) {
        Ok(d) => d,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let web_urls: Vec<(String, String)> = docs
        .into_iter()
        .filter_map(|d| {
            let url = d
                .source_path
                .as_deref()
                .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
                .or_else(|| {
                    (d.rel_path.starts_with("http://") || d.rel_path.starts_with("https://"))
                        .then_some(d.rel_path.as_str())
                })?
                .to_owned();
            Some((url, d.rel_path))
        })
        .collect();

    if web_urls.is_empty() {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"ok":true,"checked":0,"updated":0,"unchanged":0,"failed":0,"errors":[]}"#,
        )?;
        return Ok(());
    }

    let checked = web_urls.len();
    let mut batch: Vec<BatchDocumentInput> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    for (idx, (url, existing_rel)) in web_urls.iter().enumerate() {
        let pct = 10 + (((idx + 1) * 55) / checked.max(1)).min(55) as u8;
        shared.update_rag_job(
            job_id,
            "crawling",
            &format!("Re-syncing ({}/{checked}) {url}", idx + 1),
            idx + 1,
            checked,
            pct,
        );
        if url.contains("raw.githubusercontent.com") {
            match fetch_url_resource(url, 20) {
                Ok(res) if !res.body.trim().is_empty() => {
                    batch.push(BatchDocumentInput {
                        filename: synthesize_web_doc_filename(url, ""),
                        rel_path: existing_rel.clone(),
                        source_path: Some(url.clone()),
                        content: format!("Source URL: {url}\n\n{}", res.body.trim()),
                    });
                }
                Ok(_) => errors.push(format!("{url}: empty response")),
                Err(e) => errors.push(format!("{url}: {e}")),
            }
            continue;
        }

        let cfg = WebCrawlConfig {
            seed_url: url.clone(),
            max_depth: 0,
            max_pages: 1,
            path_prefix: None,
            same_path_prefix: true,
            use_sitemap: false,
            timeout_secs: 20,
        };
        match crawl_website_with_progress(&cfg, |_, _, _| {}) {
            Ok(rep) => {
                if let Some(page) = rep.pages.into_iter().next() {
                    let content = if !page.title.is_empty() {
                        format!("# {}\n\nSource URL: {url}\n\n{}", page.title, page.markdown)
                    } else {
                        format!("Source URL: {url}\n\n{}", page.markdown)
                    };
                    batch.push(BatchDocumentInput {
                        filename: synthesize_web_doc_filename(url, &page.title),
                        rel_path: existing_rel.clone(),
                        source_path: Some(url.clone()),
                        content,
                    });
                }
            }
            Err(e) => errors.push(format!("{url}: {e}")),
        }
    }

    let failed = errors.len();
    let reports = if batch.is_empty() {
        Vec::new()
    } else {
        let progress = |phase: &str, detail: &str, cur: usize, tot: usize, pct: u8| {
            let mapped = 68 + ((u16::from(pct) * 30) / 100).min(30) as u8;
            shared.update_rag_job(job_id, phase, detail, cur, tot, mapped);
        };
        match rag.ingest_documents_batch(project_id, &batch, &progress) {
            Ok(r) => r,
            Err(e) => {
                let msg = e.to_string();
                shared.fail_rag_job(job_id, &msg);
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#, json_string(&msg)),
                )?;
                return Ok(());
            }
        }
    };

    if reports.iter().any(|r| !r.deduplicated) {
        maybe_auto_embed_project_chunks(shared, rag.as_ref(), project_id);
    }

    let updated = reports.iter().filter(|r| !r.deduplicated).count();
    let unchanged = reports.iter().filter(|r| r.deduplicated).count();
    shared.update_rag_job(
        job_id,
        "done",
        &format!("Checked {checked} URLs ({updated} updated, {unchanged} unchanged)"),
        checked,
        checked,
        100,
    );

    let errs_json = errors
        .iter()
        .take(8)
        .map(|e| json_string(e))
        .collect::<Vec<_>>()
        .join(",");
    write_json_response(
        stream,
        200,
        "OK",
        &format!(
            r#"{{"ok":true,"checked":{checked},"updated":{updated},"unchanged":{unchanged},"failed":{failed},"errors":[{errs_json}]}}"#
        ),
    )?;
    Ok(())
}

fn knowledge_graph_status_json(
    shared: &Arc<ServerShared>,
    project_id: &str,
    total_chunks: usize,
) -> String {
    match shared.knowledge_graph.get(project_id) {
        Some(g) => {
            let st = g.status(total_chunks);
            let top = st
                .top_entities
                .iter()
                .map(|(n, w)| format!(r#"{{"name":{},"weight":{w}}}"#, json_string(n)))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"available":true,"project_id":{},"built":true,"entities":{},"relations":{},"chunks":{},"total_chunks":{total_chunks},"stale":{},"built_at":{},"top_entities":[{top}]}}"#,
                json_string(project_id),
                st.entities,
                st.relations,
                st.chunks,
                st.stale,
                st.built_at
            )
        }
        None => format!(
            r#"{{"available":true,"project_id":{},"built":false,"entities":0,"relations":0,"chunks":0,"total_chunks":{total_chunks},"stale":{},"built_at":0,"top_entities":[]}}"#,
            json_string(project_id),
            total_chunks > 0
        ),
    }
}

fn handle_studio_rag_graph_status(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"available":false,"built":false,"entities":0,"relations":0,"chunks":0,"total_chunks":0,"stale":false,"built_at":0,"top_entities":[]}"#,
        )?;
        return Ok(());
    };
    let Some(project_id) = query_param_from_path(raw_path, "project_id").filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing query param `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let total_chunks = rag
        .list_project_chunks(&project_id)
        .map(|c| c.len())
        .unwrap_or(0);
    write_json_response(
        stream,
        200,
        "OK",
        &knowledge_graph_status_json(shared, &project_id, total_chunks),
    )?;
    Ok(())
}

fn handle_studio_rag_graph_build(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let project_id = match parse_json(body_str) {
        Ok(v) => v
            .get("project_id")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        Err(_) => None,
    };
    let Some(project_id) = project_id else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let chunks = match rag.list_project_chunks(&project_id) {
        Ok(c) => c,
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    if chunks.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Add at least one grounding document before building the knowledge graph.","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }
    match shared.knowledge_graph.rebuild(&project_id, &chunks) {
        Ok(_) => {
            write_json_response(
                stream,
                200,
                "OK",
                &knowledge_graph_status_json(shared, &project_id, chunks.len()),
            )?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}
fn handle_studio_rag_neural_status(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    raw_path: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"available":false,"loaded_embedding_model":null,"local_embedding_models":[],"project_model":null,"dims":0,"embedded_chunks":0,"total_chunks":0,"ready":false}"#,
        )?;
        return Ok(());
    };
    let Some(project_id) = query_param_from_path(raw_path, "project_id").filter(|s| !s.is_empty()) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing query param `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    let total_chunks = rag.list_project_chunks(&project_id).map(|c| c.len()).unwrap_or(0);
    let status = shared.neural_rag.project_status(&project_id, total_chunks);
    let loaded_emb = find_resident_embedding_runtime(shared, None).map(|(id, _)| id);

    let local_emb_json = scan_local_models(&shared.host_hw)
        .into_iter()
        .filter(|m| {
            !m.is_auxiliary_draft
                && (m.is_embedding_only || is_embedding_only_model(&m.filename, &m.architecture))
        })
        .map(|m| {
            format!(
                r#"{{"name":{},"filename":{},"path":{},"size_bytes":{}}}"#,
                json_string(&m.name),
                json_string(&m.filename),
                json_string(&m.path),
                m.size_bytes
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    let loaded_json = loaded_emb
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());
    let proj_model_json = status
        .model_id
        .as_deref()
        .map(json_string)
        .unwrap_or_else(|| "null".to_owned());

    write_json_response(
        stream,
        200,
        "OK",
        &format!(
            r#"{{"available":true,"project_id":{},"loaded_embedding_model":{loaded_json},"local_embedding_models":[{local_emb_json}],"project_model":{proj_model_json},"dims":{},"embedded_chunks":{},"total_chunks":{total_chunks},"ready":{}}}"#,
            json_string(&project_id),
            status.dims,
            status.embedded_chunks,
            status.ready
        ),
    )?;
    Ok(())
}

fn handle_studio_rag_neural_index(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(project_id) = json
        .get("project_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let req_model = json
        .get("model")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let job_id = json
        .get("job_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    shared.update_rag_job(job_id, "loading", "Preparing local embedding model...", 0, 1, 8);

    // 1. Reuse resident embedding model in pool, or auto-load a downloaded embedding GGUF into pool.
    let (emb_id, emb_rt_arc) = if let Some(pair) = find_resident_embedding_runtime(shared, req_model) {
        pair
    } else {
        let local_models = scan_local_models(&shared.host_hw);
        let chosen = if let Some(req) = req_model {
            let rl = req.to_ascii_lowercase();
            local_models
                .into_iter()
                .find(|m| {
                    m.filename.eq_ignore_ascii_case(req)
                        || m.path == req
                        || m.name.to_ascii_lowercase().contains(&rl)
                })
        } else {
            local_models.into_iter().find(|m| {
                !m.is_auxiliary_draft
                    && (m.is_embedding_only || is_embedding_only_model(&m.filename, &m.architecture))
            })
        };

        let Some(target) = chosen else {
            let msg = "No local embedding GGUF model found. Download an embedding model (e.g. bge-m3, nomic-embed-text, qwen3-embedding) in Model Hub first.";
            shared.fail_rag_job(job_id, msg);
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{{"message":{},"type":"embedding_model_missing"}}}}"#, json_string(msg)),
            )?;
            return Ok(());
        };

        let cfg = RuntimeConfig::for_profile(shared.current_profile());
        let rt = match CipanionRuntime::open(&target.path, cfg) {
            Ok(r) => r,
            Err(e) => {
                let msg = format!("Failed to load embedding model {}: {e}", target.filename);
                shared.fail_rag_job(job_id, &msg);
                write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{{"message":{},"type":"load_error"}}}}"#, json_string(&msg)),
                )?;
                return Ok(());
            }
        };
        let inserted_id = shared
            .pool
            .insert(rt, Some(PathBuf::from(&target.path)), false);
        match find_resident_embedding_runtime(shared, Some(&inserted_id))
            .or_else(|| find_resident_embedding_runtime(shared, None))
        {
            Some(pair) => pair,
            None => {
                let msg = "Loaded embedding model could not be acquired from pool";
                shared.fail_rag_job(job_id, msg);
                write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!(r#"{{"error":{{"message":{},"type":"pool_error"}}}}"#, json_string(msg)),
                )?;
                return Ok(());
            }
        }
    };

    match embed_project_chunks_with_runtime(
        shared,
        rag.as_ref(),
        project_id,
        &emb_id,
        &emb_rt_arc,
        job_id,
    ) {
        Ok((dims, embedded_new, skipped_cached, total_chunks)) => {
            shared.update_rag_job(
                job_id,
                "done",
                &format!(
                    "Neural index ready ({total_chunks} chunks • {dims}d • {emb_id})"
                ),
                total_chunks,
                total_chunks.max(1),
                100,
            );
            write_json_response(
                stream,
                200,
                "OK",
                &format!(
                    r#"{{"ok":true,"project_id":{},"model_id":{},"dims":{dims},"embedded_new":{embedded_new},"skipped_cached":{skipped_cached},"total_chunks":{total_chunks}}}"#,
                    json_string(project_id),
                    json_string(&emb_id),
                ),
            )?;
        }
        Err(msg) => {
            shared.fail_rag_job(job_id, &msg);
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(r#"{{"error":{{"message":{},"type":"embedding_error"}}}}"#, json_string(&msg)),
            )?;
        }
    }
    Ok(())
}

fn handle_studio_rag_delete(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"Studio Project RAG backend unavailable","type":"rag_unavailable"}}"#,
        )?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let (Some(project_id), Some(doc_id)) = (
        json.get("project_id")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty()),
        json.get("doc_id")
            .and_then(JsonValue::as_str)
            .or_else(|| json.get("id").and_then(JsonValue::as_str))
            .filter(|s| !s.is_empty()),
    ) else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing `project_id` or `doc_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    match rag.delete_document(project_id, doc_id) {
        Ok(deleted) => {
            if deleted {
                shared.neural_rag.delete_document(project_id, doc_id);
                shared.knowledge_graph.delete_project(project_id);
            }
            write_json_response(
                stream,
                200,
                "OK",
                &format!(r#"{{"ok":true,"deleted":{deleted}}}"#),
            )?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

/// Extracts content subject terms (`>= 4` chars, excluding pure grammatical particles and
/// generic interrogative framing words across major global languages).
fn extract_rag_subject_terms(query: &str) -> Vec<String> {
    const GRAMMAR_GLUE: &[&str] = &[
        "explain", "check", "find", "describe", "tell", "show", "give", "using", "used",
        "comment", "pourquoi", "quand", "quel", "quelle", "welche", "warum", "wieso",
        "como", "donde", "cual", "porque", "apa", "siapa", "mengapa", "kenapa", "bagaimana",
        "berapa", "macam", "boleh", "dapat", "tidak", "bukan", "jangan", "akan", "telah",
        "sudah", "sedang", "masih", "lagi", "juga", "sahaja", "hanya", "sangat", "lebih",
        "kurang", "sila", "mahu", "hendak", "cara", "buat", "tahu", "mengetahui",
    ];
    let folded = normalize_unicode_term(query);
    let mut terms: Vec<String> = Vec::new();
    for raw in folded.split(|c: char| !c.is_alphanumeric()) {
        if raw.chars().count() < 4 {
            continue;
        }
        let stem = raw.strip_suffix("kah").unwrap_or(raw);
        if crate::rag::is_rag_stopword(raw)
            || crate::rag::is_rag_stopword(stem)
            || GRAMMAR_GLUE.contains(&raw)
            || GRAMMAR_GLUE.contains(&stem)
        {
            continue;
        }
        if !terms.iter().any(|t| t == raw) {
            terms.push(raw.to_owned());
        }
    }
    terms
}

fn term_matches_hay(hay: &str, term: &str) -> bool {
    if hay.contains(term) {
        return true;
    }
    let stem = stem_term_multilingual(term);
    stem.chars().count() >= 4 && hay.contains(&stem)
}

fn has_corpus_identity_anchor(
    query_terms: &[String],
    project_name: Option<&str>,
    hits: &[RagHit],
) -> bool {
    const WEB_NOISE: &[&str] = &[
        "http", "https", "www", "com", "org", "net", "io", "html", "htm", "index",
    ];
    if query_terms.is_empty() {
        return false;
    }

    let mut anchors: Vec<String> = Vec::new();
    let mut push_anchor = |tok: &str| {
        if tok.chars().count() >= 4
            && !WEB_NOISE.contains(&tok)
            && !anchors.iter().any(|existing| existing == tok)
        {
            anchors.push(tok.to_owned());
        }
    };

    if let Some(pname) = project_name {
        let norm = normalize_unicode_term(pname);
        for tok in norm.split(|c: char| !c.is_alphanumeric()) {
            push_anchor(tok);
        }
    }

    let mut meta_docs: std::collections::HashMap<String, std::collections::HashSet<String>> =
        std::collections::HashMap::new();
    for h in hits {
        let rel_low = h.rel_path.trim().to_ascii_lowercase();
        if rel_low.starts_with("http://") || rel_low.starts_with("https://") {
            let norm_url = normalize_unicode_term(&h.rel_path);
            for tok in norm_url.split(|c: char| !c.is_alphanumeric()) {
                push_anchor(tok);
            }
        }
        let doc_key = if !h.doc_id.is_empty() {
            h.doc_id.clone()
        } else if !h.rel_path.is_empty() {
            h.rel_path.clone()
        } else {
            h.filename.clone()
        };
        let meta_norm =
            normalize_unicode_term(&format!("{} {} {}", h.filename, h.rel_path, h.section_title));
        for tok in meta_norm.split(|c: char| !c.is_alphanumeric()) {
            if tok.chars().count() >= 4 && !WEB_NOISE.contains(&tok) {
                meta_docs
                    .entry(tok.to_owned())
                    .or_default()
                    .insert(doc_key.clone());
            }
        }
    }
    for (tok, doc_set) in meta_docs {
        if doc_set.len() >= 2 {
            push_anchor(&tok);
        }
    }

    query_terms
        .iter()
        .any(|qt| anchors.iter().any(|a| a == qt || term_matches_hay(a, qt)))
}

/// Verifies that retrieved RAG hits genuinely cover the user's subject terms (stem-aware and
/// cross-lingual across expanded query variants) rather than accidentally colliding on a generic
/// word when the queried entity is absent from the corpus, and prunes trailing low-signal hits.
fn verify_and_prune_rag_hits(
    raw_query: &str,
    rewritten_query: Option<&str>,
    expanded_queries: &[String],
    neural_active: bool,
    project_name: Option<&str>,
    hits: &mut Vec<RagHit>,
) -> bool {
    if hits.is_empty() {
        return false;
    }

    let raw_terms = extract_rag_subject_terms(raw_query);
    let mut variant_term_lists: Vec<Vec<String>> = Vec::new();
    for eq in expanded_queries {
        let vt = extract_rag_subject_terms(eq);
        if !vt.is_empty() {
            variant_term_lists.push(vt);
        }
    }
    if variant_term_lists.is_empty()
        && let Some(rw) = rewritten_query
    {
        let vt = extract_rag_subject_terms(rw);
        if !vt.is_empty() {
            variant_term_lists.push(vt);
        }
    }
    if variant_term_lists.is_empty() && !raw_terms.is_empty() {
        variant_term_lists.push(raw_terms.clone());
    }
    if variant_term_lists.is_empty() {
        return true;
    }

    let hays: Vec<String> = hits
        .iter()
        .map(|h| {
            normalize_unicode_term(&format!(
                "{} {} {} {}",
                h.filename, h.rel_path, h.section_title, h.content
            ))
        })
        .collect();

    let best_lex = hits
        .iter()
        .map(|h| h.lexical_score)
        .fold(0.0f32, f32::max);
    let best_sem = hits
        .iter()
        .map(|h| h.semantic_score)
        .fold(0.0f32, f32::max);

    // If neural dense vector retrieval produced a strong semantic hit across languages, keep hits.
    if neural_active && best_sem >= 0.52 {
        return true;
    }

    // Evaluate per-hit max coverage across expanded/rewritten query variants.
    let coverages: Vec<f32> = hays
        .iter()
        .map(|hay| {
            variant_term_lists
                .iter()
                .map(|terms| {
                    let matched = terms.iter().filter(|t| term_matches_hay(hay, t)).count();
                    matched as f32 / terms.len() as f32
                })
                .fold(0.0f32, f32::max)
        })
        .collect();

    let best_cov = coverages.iter().copied().fold(0.0f32, f32::max);
    let primary_terms = &variant_term_lists[0];
    let has_cross_lingual_expansion = variant_term_lists.len() > 1;

    let anchor_source = if !has_cross_lingual_expansion && raw_terms.len() >= 2 {
        &raw_terms
    } else {
        // When cross-lingual expansion exists, check whichever variant matches the corpus best.
        variant_term_lists
            .iter()
            .max_by(|a, b| {
                let ca = hays
                    .iter()
                    .map(|hay| a.iter().filter(|t| term_matches_hay(hay, t)).count() as f32 / a.len() as f32)
                    .fold(0.0f32, f32::max);
                let cb = hays
                    .iter()
                    .map(|hay| b.iter().filter(|t| term_matches_hay(hay, t)).count() as f32 / b.len() as f32)
                    .fold(0.0f32, f32::max);
                ca.total_cmp(&cb)
            })
            .unwrap_or(primary_terms)
    };

    let has_unmatched_long_subject = anchor_source
        .iter()
        .any(|t| t.chars().count() >= 5 && !hays.iter().any(|hay| term_matches_hay(hay, t)));

    let raw_best_cov = if raw_terms.is_empty() || has_cross_lingual_expansion {
        best_cov
    } else {
        hays.iter()
            .map(|hay| {
                let matched = raw_terms.iter().filter(|t| term_matches_hay(hay, t)).count();
                matched as f32 / raw_terms.len() as f32
            })
            .fold(0.0f32, f32::max)
    };

    let matched_distinct_raw = raw_terms
        .iter()
        .filter(|t| hays.iter().any(|hay| term_matches_hay(hay, t)))
        .count();
    let has_identity_anchor = has_corpus_identity_anchor(&raw_terms, project_name, hits);
    let preserve_corpus_anchored_hits =
        best_lex > 0.0 && (has_identity_anchor || matched_distinct_raw >= 2);

    let raw_missing_long = !has_cross_lingual_expansion
        && !preserve_corpus_anchored_hits
        && raw_terms.len() >= 2
        && raw_terms
            .iter()
            .any(|t| t.chars().count() >= 5 && !hays.iter().any(|hay| term_matches_hay(hay, t)));

    let is_author_or_overview = is_overview_or_author_query(raw_query);
    let has_author_or_cover_hit = hits.iter().any(|h| {
        h.chunk_index == 0 || is_attribution_metadata_chunk(&h.filename, &h.section_title, &h.content)
    });
    let preserve_cross_lingual_author_hits =
        is_author_or_overview && has_author_or_cover_hit && (best_cov > 0.0 || best_lex > 0.0);

    if !preserve_cross_lingual_author_hits
        && !preserve_corpus_anchored_hits
        && best_sem < 0.48
        && ((anchor_source.len() == 1 && best_lex <= 0.0 && best_cov <= 0.0)
            || (anchor_source.len() >= 2
                && ((raw_missing_long && raw_best_cov < 0.55)
                    || (has_unmatched_long_subject && best_lex < 18.0 && best_cov <= 0.67)
                    || (!has_unmatched_long_subject && best_lex < 6.0 && best_cov < 0.50))))
    {
        hits.clear();
        return false;
    }

    let has_strong = hits.iter().zip(coverages.iter()).any(|(h, &cov)| {
        cov >= 0.65
            || h.lexical_score >= 14.0
            || (best_lex > 0.0 && h.lexical_score >= best_lex * 0.70)
            || h.semantic_score >= 0.45
    });
    if has_strong && hits.len() > 1 {
        let mut idx = 0usize;
        hits.retain(|h| {
            let cov = coverages[idx];
            idx += 1;
            let keep_attr = is_author_or_overview
                && (h.chunk_index == 0
                    || is_attribution_metadata_chunk(&h.filename, &h.section_title, &h.content));
            let keep_rel_lex = best_lex > 0.0 && h.lexical_score >= best_lex * 0.45;
            keep_attr || keep_rel_lex || cov >= 0.40 || h.lexical_score >= 8.0 || h.semantic_score >= 0.40
        });
    }

    !hits.is_empty()
}

fn fuse_neural_rag_overlay(
    shared: &Arc<ServerShared>,
    rag: &dyn StudioProjectRagBackend,
    project_id: &str,
    query_for_embed: &str,
    limit: usize,
    doc_ids: Option<&[String]>,
    hits: &mut Vec<RagHit>,
) -> Option<String> {
    let (emb_model_id, emb_rt_arc) = find_resident_embedding_runtime(shared, None)?;
    let status = shared.neural_rag.project_status(project_id, 0);
    if status.embedded_chunks == 0 || status.model_id.as_deref() != Some(emb_model_id.as_str()) {
        return None;
    }

    let q_vec = {
        let mut rt = ServerShared::lock_fixed_recover(&emb_rt_arc);
        rt.embed(query_for_embed).ok().map(|(v, _)| v)
    }?;
    let allowed_docs: Option<HashSet<&str>> =
        doc_ids.map(|ids| ids.iter().map(String::as_str).collect());
    let neural_hits = shared.neural_rag.search(
        project_id,
        Some(&emb_model_id),
        &q_vec,
        (limit * 4).clamp(16, 48),
        allowed_docs.as_ref(),
    );
    if neural_hits.is_empty() {
        return None;
    }

    let chunks = rag.list_project_chunks(project_id).ok()?;
    let chunk_map: HashMap<(String, usize), RagChunkRecord> = chunks
        .into_iter()
        .map(|c| ((c.doc_id.clone(), c.chunk_index), c))
        .collect();

    let mut fused: Vec<RagHit> = std::mem::take(hits);
    let mut index_by_key: HashMap<(String, usize), usize> = fused
        .iter()
        .enumerate()
        .map(|(i, h)| ((h.doc_id.clone(), h.chunk_index), i))
        .collect();

    for (rank, (doc_id, chunk_index, sim)) in neural_hits.into_iter().enumerate() {
        let neural_rrf = 0.50 / (20.0 + rank as f32 + 1.0) + (sim * 0.25);
        if let Some(&slot) = index_by_key.get(&(doc_id.clone(), chunk_index)) {
            fused[slot].score += neural_rrf;
            if sim > fused[slot].semantic_score {
                fused[slot].semantic_score = sim;
            }
        } else if let Some(ch) = chunk_map.get(&(doc_id.clone(), chunk_index)) {
            let slot = fused.len();
            index_by_key.insert((doc_id, chunk_index), slot);
            fused.push(RagHit {
                doc_id: ch.doc_id.clone(),
                project_id: project_id.to_owned(),
                filename: ch.filename.clone(),
                rel_path: ch.rel_path.clone(),
                section_title: ch.section_title.clone(),
                chunk_index: ch.chunk_index,
                content: ch.content.clone(),
                score: neural_rrf,
                lexical_score: 0.0,
                semantic_score: sim,
            });
        }
    }

    fused.sort_by(|a, b| b.score.total_cmp(&a.score));
    *hits = rerank_rag_hits_mmr(fused, limit.clamp(1, 20), 0.72);
    Some(emb_model_id)
}

fn handle_studio_web_search(stream: &mut TcpStream, body_str: &str) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"ok":false,"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let query = json
        .get("query")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if query.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"ok":false,"error":{"message":"missing `query` field","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }
    let provider = json
        .get("provider")
        .and_then(JsonValue::as_str)
        .unwrap_or("auto")
        .to_owned();
    let max_results = json
        .get("max_results")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(4);
    let fetch_pages = json
        .get("fetch_pages")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let searxng_url = json
        .get("searxng_url")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let api_key = json
        .get("api_key")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let req = crate::web_search::WebSearchRequest {
        query,
        provider,
        max_results,
        fetch_pages,
        searxng_url,
        api_key,
    };
    let resp = crate::web_search::execute_web_search(&req);
    let body = crate::web_search::format_web_search_response_json(&resp);
    write_json_response(stream, 200, "OK", &body)?;
    Ok(())
}

fn handle_studio_rag_query(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let Some(ref rag) = shared.rag else {
        write_json_response(stream, 200, "OK", r#"{"available":false,"hits":[]}"#)?;
        return Ok(());
    };
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };
    let Some(project_id) = json
        .get("project_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
    else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"missing string field `project_id`","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };
    let query = json.get("query").and_then(JsonValue::as_str).unwrap_or("");
    let limit = json
        .get("limit")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(5);
    let smart_rewrite = json
        .get("smart_rewrite")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let recent_context = json
        .get("recent_context")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let doc_ids: Option<Vec<String>> = json
        .get("doc_ids")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty());

    match rag.query_project(project_id, query, limit, doc_ids.as_deref()) {
        Ok(mut hits) => {
            let best_lex = hits
                .iter()
                .map(|h| h.lexical_score)
                .fold(0.0f32, f32::max);
            let q_terms: Vec<String> = normalize_unicode_term(query)
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.chars().count() >= 2)
                .map(str::to_owned)
                .collect();
            let has_question_mark = query.contains('?') || query.contains('؟');

            // Stage 1 Fast Corpus Gate (0 ms): short 1-2 word non-question banter with zero overlap.
            if !has_question_mark
                && best_lex <= 0.0
                && (q_terms.len() <= 1
                    || (q_terms.len() == 2 && q_terms.iter().all(|t| t.chars().count() <= 5)))
            {
                let body = format!(
                    r#"{{"available":true,"project_id":{},"rewritten_query":null,"expanded_queries":[],"neural_active":false,"embedding_model":null,"skipped_chitchat":true,"out_of_scope":false,"rewrite_ms":0,"count":0,"hits":[]}}"#,
                    json_string(project_id),
                );
                write_json_response(stream, 200, "OK", &body)?;
                return Ok(());
            }

            let proj_meta = rag
                .list_projects()
                .ok()
                .and_then(|list| list.into_iter().find(|p| p.id == project_id));
            let proj_name = proj_meta.as_ref().map(|p| p.name.clone());
            let proj_scope = proj_meta.as_ref().and_then(|p| {
                let desc = p.description.trim();
                let sys = p.system_prompt.trim();
                let combined = match (desc.is_empty(), sys.is_empty()) {
                    (false, false) => format!("{desc} — {sys}"),
                    (false, true) => desc.to_owned(),
                    (true, false) => sys.to_owned(),
                    (true, true) => String::new(),
                };
                if combined.is_empty() { None } else { Some(combined) }
            });

            let raw_subject_terms = extract_rag_subject_terms(query);
            let has_identity_anchor =
                has_corpus_identity_anchor(&raw_subject_terms, proj_name.as_deref(), &hits);
            let matched_distinct_raw = raw_subject_terms
                .iter()
                .filter(|t| {
                    hits.iter().any(|h| {
                        let hay = normalize_unicode_term(&format!(
                            "{} {} {} {}",
                            h.filename, h.rel_path, h.section_title, h.content
                        ));
                        term_matches_hay(&hay, t)
                    })
                })
                .count();

            let (top_coverage, has_long_match) = if let Some(top) = hits.first()
                && !q_terms.is_empty()
            {
                let hay = normalize_unicode_term(&format!(
                    "{} {} {} {}",
                    top.filename, top.rel_path, top.section_title, top.content
                ));
                let matched = q_terms.iter().filter(|t| term_matches_hay(&hay, t)).count();
                let long_hit = q_terms
                    .iter()
                    .any(|t| t.chars().count() >= 5 && term_matches_hay(&hay, t));
                (matched as f32 / q_terms.len() as f32, long_hit)
            } else {
                (0.0, false)
            };
            let is_strong_direct_match = !hits.is_empty()
                && best_lex > 0.0
                && (has_identity_anchor
                    || matched_distinct_raw >= 2
                    || (has_long_match
                        && ((has_question_mark && top_coverage >= 0.65) || top_coverage >= 0.75)));
            let needs_rewrite = smart_rewrite
                && !query.trim().is_empty()
                && !shared.generating.load(Ordering::Relaxed)
                && !is_strong_direct_match;

            let mut raw_hits_backup = hits.clone();
            let mut rewritten_query: Option<String> = None;
            let mut expanded_queries: Vec<String> = Vec::new();
            let mut skipped_chitchat = false;
            let mut out_of_scope = false;
            let mut rewrite_ms: u64 = 0;

            if needs_rewrite {
                let rw_t0 = std::time::Instant::now();
                let rw_out = shared.with_runtime_mut(|rt| {
                    rt.rewrite_rag_query_with_scope_preserving_kv(
                        query,
                        proj_name.as_deref(),
                        proj_scope.as_deref(),
                        recent_context,
                    )
                });
                rewrite_ms = rw_t0.elapsed().as_millis().min(u64::MAX as u128) as u64;
                match rw_out {
                    Ok(Some(Ok(crate::session::RagRewriteOutcome::SkipRag))) => {
                        if !has_identity_anchor && matched_distinct_raw < 2 && best_lex <= 0.0 {
                            hits.clear();
                            raw_hits_backup.clear();
                            skipped_chitchat = true;
                        }
                    }
                    Ok(Some(Ok(crate::session::RagRewriteOutcome::Rewritten(rewritten)))) => {
                        let variants = split_expanded_rag_queries(&rewritten);
                        let active_variants = if variants.is_empty() {
                            vec![rewritten.clone()]
                        } else {
                            variants
                        };

                        // Multi-Query RRF across primary rewritten query + optional cross-lingual variant.
                        let mut fused: Vec<RagHit> = Vec::new();
                        let mut pos_map: HashMap<(String, usize), usize> = HashMap::new();
                        for var_q in &active_variants {
                            if let Ok(var_hits) =
                                rag.query_project(project_id, var_q, limit.max(5), doc_ids.as_deref())
                            {
                                for (rank, h) in var_hits.into_iter().enumerate() {
                                    let rrf = 0.55 / (20.0 + rank as f32 + 1.0);
                                    let key = (h.doc_id.clone(), h.chunk_index);
                                    if let Some(&slot) = pos_map.get(&key) {
                                        fused[slot].score += rrf;
                                        if h.lexical_score > fused[slot].lexical_score {
                                            fused[slot].lexical_score = h.lexical_score;
                                        }
                                        if h.semantic_score > fused[slot].semantic_score {
                                            fused[slot].semantic_score = h.semantic_score;
                                        }
                                    } else {
                                        let mut pushed = h;
                                        pushed.score = rrf + (pushed.lexical_score.min(10.0) * 0.01);
                                        pos_map.insert(key, fused.len());
                                        fused.push(pushed);
                                    }
                                }
                            }
                        }

                        if !fused.is_empty() {
                            for h in hits {
                                if h.lexical_score >= 12.0 {
                                    let key = (h.doc_id.clone(), h.chunk_index);
                                    if let std::collections::hash_map::Entry::Vacant(e) = pos_map.entry(key) {
                                        e.insert(fused.len());
                                        fused.push(h);
                                    }
                                }
                            }
                            fused.sort_by(|a, b| {
                                let a_lex = a.lexical_score > 0.0;
                                let b_lex = b.lexical_score > 0.0;
                                b_lex.cmp(&a_lex).then_with(|| b.score.total_cmp(&a.score))
                            });
                            hits = rerank_rag_hits_mmr(fused, limit.clamp(1, 20), 0.72);
                        }
                        expanded_queries = active_variants;
                        rewritten_query = Some(rewritten);
                    }
                    _ => {
                        if best_lex <= 0.0 {
                            hits.retain(|h| h.lexical_score > 0.0);
                        }
                    }
                }
            }

            // Parallel Dense Neural Vector Overlay (when an embedding GGUF model & neural vectors exist).
            let mut active_emb_model: Option<String> = None;
            if !skipped_chitchat {
                let embed_q = expanded_queries
                    .last()
                    .map(String::as_str)
                    .or(rewritten_query.as_deref())
                    .unwrap_or(query);
                active_emb_model = fuse_neural_rag_overlay(
                    shared,
                    rag.as_ref(),
                    project_id,
                    embed_q,
                    limit,
                    doc_ids.as_deref(),
                    &mut hits,
                );
            }
            let neural_active = active_emb_model.is_some();

            if !hits.is_empty()
                && !verify_and_prune_rag_hits(
                    query,
                    rewritten_query.as_deref(),
                    &expanded_queries,
                    neural_active,
                    proj_name.as_deref(),
                    &mut hits,
                )
            {
                if rewritten_query.is_some()
                    && best_lex > 0.0
                    && verify_and_prune_rag_hits(
                        query,
                        None,
                        &[],
                        neural_active,
                        proj_name.as_deref(),
                        &mut raw_hits_backup,
                    )
                {
                    hits = raw_hits_backup;
                } else if rewritten_query.is_none()
                    && best_lex <= 0.0
                    && !has_question_mark
                    && q_terms.len() <= 2
                    && q_terms.iter().all(|t| t.chars().count() <= 5)
                {
                    skipped_chitchat = true;
                } else {
                    out_of_scope = true;
                }
            }

            if !skipped_chitchat
                && hits.is_empty()
                && best_lex <= 0.0
                && !has_question_mark
                && q_terms.len() <= 2
                && q_terms.iter().all(|t| t.chars().count() <= 5)
            {
                skipped_chitchat = true;
                out_of_scope = false;
            }

            // Knowledge Graph overlay: follow entity links to supporting passages the first pass missed.
            let mut graph_active = false;
            let mut graph_entities: Vec<String> = Vec::new();
            if !skipped_chitchat
                && !out_of_scope
                && !hits.is_empty()
                && let Some(graph) = shared.knowledge_graph.get(project_id)
            {
                let seeds: Vec<(String, usize, f32)> = hits
                    .iter()
                    .map(|h| (h.doc_id.clone(), h.chunk_index, h.score))
                    .collect();
                let room = 20usize.saturating_sub(hits.len()).min(3);
                let ex = graph.expand(query, &seeds, room);
                graph_entities = ex.linked_entities.clone();
                if !ex.chunks.is_empty()
                    && let Ok(all_chunks) = rag.list_project_chunks(project_id)
                {
                    let chunk_map: HashMap<(String, usize), RagChunkRecord> = all_chunks
                        .into_iter()
                        .map(|c| ((c.doc_id.clone(), c.chunk_index), c))
                        .collect();
                    let allowed: Option<HashSet<&str>> = doc_ids
                        .as_deref()
                        .map(|ids| ids.iter().map(String::as_str).collect());
                    let floor = hits.iter().map(|h| h.score).fold(f32::INFINITY, f32::min);
                    let floor = if floor.is_finite() { floor } else { 0.0 };
                    for (doc_id, chunk_index, rel) in ex.chunks {
                        if allowed.as_ref().is_some_and(|a| !a.contains(doc_id.as_str())) {
                            continue;
                        }
                        if let Some(ch) = chunk_map.get(&(doc_id, chunk_index)) {
                            hits.push(RagHit {
                                doc_id: ch.doc_id.clone(),
                                project_id: project_id.to_owned(),
                                filename: ch.filename.clone(),
                                rel_path: ch.rel_path.clone(),
                                section_title: ch.section_title.clone(),
                                chunk_index: ch.chunk_index,
                                content: ch.content.clone(),
                                score: floor * (0.6 + 0.3 * rel),
                                lexical_score: 0.0,
                                semantic_score: 0.0,
                            });
                            graph_active = true;
                        }
                    }
                }
            }
            let graph_json = graph_entities
                .iter()
                .map(|n| json_string(n))
                .collect::<Vec<_>>()
                .join(",");
            let rw_json = match rewritten_query.as_deref() {
                Some(rq) => json_string(rq),
                None => "null".to_owned(),
            };
            let emb_json = match active_emb_model.as_deref() {
                Some(em) => json_string(em),
                None => "null".to_owned(),
            };
            let exp_json = expanded_queries
                .iter()
                .map(|q| json_string(q))
                .collect::<Vec<_>>()
                .join(",");
            let body = format!(
                r#"{{"available":true,"project_id":{},"rewritten_query":{rw_json},"expanded_queries":[{exp_json}],"neural_active":{neural_active},"graph_active":{graph_active},"graph_entities":[{graph_json}],"embedding_model":{emb_json},"skipped_chitchat":{skipped_chitchat},"out_of_scope":{out_of_scope},"rewrite_ms":{rewrite_ms},"count":{},"hits":[{}]}}"#,
                json_string(project_id),
                hits.len(),
                format_rag_hits_json(&hits),
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &format!(
                    r#"{{"error":{{"message":{},"type":"rag_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
        }
    }
    Ok(())
}

fn parse_generation_params(json: &JsonValue) -> GenerationParams {
    let mut sampling = SamplingParams::default();
    if let Some(t) = json.get("temperature").and_then(JsonValue::as_f64) {
        sampling.temperature = t as f32;
    }
    if let Some(p) = json.get("top_p").and_then(JsonValue::as_f64) {
        sampling.top_p = p as f32;
    }
    if let Some(k) = json.get("top_k").and_then(JsonValue::as_u64) {
        sampling.top_k = k as usize;
    }
    if let Some(m) = json.get("min_p").and_then(JsonValue::as_f64) {
        sampling.min_p = m as f32;
    }
    if let Some(rp) = json.get("repeat_penalty").and_then(JsonValue::as_f64) {
        sampling.repeat_penalty = rp as f32;
    }
    if let Some(dm) = json.get("dry_multiplier").and_then(JsonValue::as_f64) {
        sampling.dry_multiplier = (dm as f32).clamp(0.0, 5.0);
    }
    if let Some(seed) = json.get("seed").and_then(JsonValue::as_u64) {
        sampling.seed = seed;
    }

    let max_tokens = json
        .get("max_tokens")
        .or_else(|| json.get("max_completion_tokens"))
        .and_then(JsonValue::as_u64)
        .map(|n| n as usize)
        .unwrap_or(512)
        .clamp(1, 32_768);

    let mut stop_sequences = Vec::new();
    if let Some(stop_val) = json.get("stop").or_else(|| json.get("stop_sequences")) {
        if let Some(s) = stop_val.as_str() {
            stop_sequences.push(s.to_owned());
        } else if let Some(arr) = stop_val.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    stop_sequences.push(s.to_owned());
                }
            }
        }
    }

    let mut json_mode = false;
    let mut json_schema = None;
    if let Some(rf) = json.get("response_format") {
        let rf_type = rf.get("type").and_then(JsonValue::as_str);
        if rf_type == Some("json_object") {
            json_mode = true;
        } else if rf_type == Some("json_schema") {
            if let Some(schema) = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .or_else(|| rf.get("schema"))
            {
                json_schema = Some(schema.clone());
            } else {
                json_mode = true;
            }
        }
    }
    let enable_thinking = json
        .get("enable_thinking")
        .or_else(|| {
            json.get("chat_template_kwargs")
                .and_then(|obj| obj.get("enable_thinking"))
        })
        .or_else(|| json.get("think"))
        .and_then(JsonValue::as_bool);
    let allow_thinking_in_schema = json
        .get("allow_thinking")
        .or_else(|| json.get("think"))
        .or_else(|| json.get("enable_thinking"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    GenerationParams {
        max_tokens,
        sampling,
        stop_sequences,
        add_bos: None,
        json_mode,
        json_schema,
        allow_thinking_in_schema,
        enable_thinking,
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = vec![0u8; 65536];
    let header_end;

    loop {
        if let Some(pos) = find_header_end(&buf) {
            header_end = pos;
            break;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(RuntimeError::Http("HTTP headers exceed 64 KiB limit".to_owned()));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(RuntimeError::Http("connection closed before headers".to_owned()));
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let header_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| RuntimeError::Http("non-UTF8 HTTP headers".to_owned()))?;
    let mut lines = header_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| RuntimeError::Http("missing HTTP request line".to_owned()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| RuntimeError::Http("missing HTTP method".to_owned()))?
        .to_owned();
    let path = parts
        .next()
        .ok_or_else(|| RuntimeError::Http("missing HTTP path".to_owned()))?
        .to_owned();

    let mut content_length = 0usize;
    let mut content_type: Option<String> = None;
    let mut auth_token: Option<String> = None;
    for line in lines {
        if let Some((name, val)) = line.split_once(':') {
            let hdr = name.trim();
            let v = val.trim();
            if hdr.eq_ignore_ascii_case("content-length") {
                content_length = v
                    .parse::<usize>()
                    .map_err(|_| RuntimeError::Http("invalid Content-Length header".to_owned()))?;
            } else if hdr.eq_ignore_ascii_case("content-type") && !v.is_empty() {
                content_type = Some(v.to_owned());
            } else if hdr.eq_ignore_ascii_case("authorization") {
                if let Some(tok) = v
                    .strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    auth_token = Some(tok.to_owned());
                }
            } else if hdr.eq_ignore_ascii_case("x-api-key") && !v.is_empty() && auth_token.is_none()
            {
                auth_token = Some(v.to_owned());
            }
        }
    }
    if content_length > MAX_BODY_BYTES {
        return Err(RuntimeError::Http("request body exceeds 72 MiB limit".to_owned()));
    }

    let body_start = header_end + 4;
    let mut body_bytes = Vec::with_capacity(content_length);
    if buf.len() > body_start {
        let already = (buf.len() - body_start).min(content_length);
        body_bytes.extend_from_slice(&buf[body_start..body_start + already]);
    }
    while body_bytes.len() < content_length {
        let need = (content_length - body_bytes.len()).min(tmp.len());
        let n = stream.read(&mut tmp[..need])?;
        if n == 0 {
            return Err(RuntimeError::Http("unexpected EOF while reading body".to_owned()));
        }
        body_bytes.extend_from_slice(&tmp[..n]);
    }

    let is_binary_body = content_type.as_deref().is_some_and(|ct| {
        let low = ct.to_ascii_lowercase();
        low.starts_with("multipart/form-data")
            || low.starts_with("audio/")
            || low.starts_with("application/octet-stream")
    });

    let (body, raw_body) = if is_binary_body {
        (String::new(), body_bytes)
    } else {
        let s = String::from_utf8(body_bytes)
            .map_err(|_| RuntimeError::Http("request body is not valid UTF-8".to_owned()))?;
        (s, Vec::new())
    };

    Ok(HttpRequest {
        method,
        path,
        body,
        raw_body,
        content_type,
        auth_token,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn format_status_inner(rt: &CipanionRuntime) -> String {
    let plan = rt.execution_plan();
    let hw = rt.hardware();
    let engine = rt.compute_engine();
    let ct = engine.telemetry();
    let st = rt.stream_telemetry();

    let mut vram_layers = 0usize;
    let mut ram_layers = 0usize;
    let mut nvme_layers = 0usize;
    for lp in &plan.layers {
        match lp.non_expert_tier {
            MemoryTier::VramResident => vram_layers += 1,
            MemoryTier::RamResident => ram_layers += 1,
            MemoryTier::NvmeStream => nvme_layers += 1,
        }
    }

    let gflops = if ct.total_matvec_duration.as_secs_f64() > 0.0 {
        safe_f64((ct.total_flops as f64 / 1e9) / ct.total_matvec_duration.as_secs_f64())
    } else {
        0.0
    };

    let cuda_json = if let Some(cuda) = engine.cuda_accelerator() {
        let (hits, misses, cache_bytes) = cuda.vram_cache_stats();
        let gpu_res = rt.is_gpu_resident();
        let gpu_kv = cuda.gpu_resident_kv_bytes();
        let dcfg = cuda.dispatch_config();
        let (packed_moe_experts, packed_moe_bytes) = cuda.packed_moe_vram_stats();
        let hpc = engine.cuda_hpc_stats().unwrap_or_else(|| cuda.hpc_stats());
        format!(
            r#"{{"active":true,"device_name":{},"vram_total_bytes":{},"vram_cache_hits":{},"vram_cache_misses":{},"vram_cache_bytes":{},"gpu_resident":{gpu_res},"gpu_resident_kv_bytes":{gpu_kv},"warps_per_cta":{},"prefer_dp4a":{},"packed_moe_experts":{packed_moe_experts},"packed_moe_bytes":{packed_moe_bytes},"gpu_kv_mode":{},"graph_captures":{},"graph_launches":{},"argmax_graph_launches":{},"fused_norm_q8":{},"pinned_staging":{},"packed_moe_direct_hits":{},"gpu_count":{},"total_cluster_vram_bytes":{},"nccl_available":{},"cublaslt_available":{},"cublaslt_gemm_launches":{},"tp_size":{},"nccl_comm_active":{},"pinned_host_bank_experts":{},"pinned_host_bank_bytes":{},"zero_copy_dma_hits":{},"zero_copy_dma_bytes":{}}}"#,
            json_string(cuda.device_name()),
            cuda.vram_total_bytes(),
            hits,
            misses,
            cache_bytes,
            dcfg.matvec_warps_per_cta,
            dcfg.prefer_dp4a,
            json_string(hpc.kv_mode),
            hpc.graph_captures,
            hpc.graph_launches,
            hpc.argmax_graph_launches,
            hpc.fused_norm_q8_active,
            hpc.pinned_staging_active,
            hpc.packed_moe_direct_hits,
            hpc.gpu_count,
            hpc.total_cluster_vram_bytes,
            hpc.nccl_available,
            hpc.cublaslt_available,
            hpc.cublaslt_gemm_launches,
            hpc.tp_size,
            hpc.nccl_comm_active,
            hpc.pinned_host_bank_experts,
            hpc.pinned_host_bank_bytes,
            hpc.zero_copy_dma_hits,
            hpc.zero_copy_dma_bytes
        )
    } else {
        r#"{"active":false,"device_name":"","vram_total_bytes":0,"vram_cache_hits":0,"vram_cache_misses":0,"vram_cache_bytes":0,"gpu_resident":false,"gpu_resident_kv_bytes":0,"warps_per_cta":0,"prefer_dp4a":false,"packed_moe_experts":0,"packed_moe_bytes":0,"gpu_kv_mode":"none","graph_captures":0,"graph_launches":0,"argmax_graph_launches":0,"fused_norm_q8":false,"pinned_staging":false,"packed_moe_direct_hits":0,"gpu_count":0,"total_cluster_vram_bytes":0,"nccl_available":false,"cublaslt_available":false,"cublaslt_gemm_launches":0,"tp_size":1,"nccl_comm_active":false,"pinned_host_bank_experts":0,"pinned_host_bank_bytes":0,"zero_copy_dma_hits":0,"zero_copy_dma_bytes":0}"#.to_owned()
    };

    let vulkan_json = if let Some(vk) = engine.vulkan_accelerator() {
        if let Some(dev) = vk.primary_device() {
            format!(
                r#"{{"active":true,"device_name":{},"vendor":{},"vram_bytes":{},"compute_queue_family":{}}}"#,
                json_string(&dev.device_name),
                json_string(dev.vendor_name()),
                dev.device_local_vram_bytes,
                dev.compute_queue_family
            )
        } else {
            r#"{"active":false,"device_name":"","vendor":"","vram_bytes":0,"compute_queue_family":0}"#.to_owned()
        }
    } else {
        r#"{"active":false,"device_name":"","vendor":"","vram_bytes":0,"compute_queue_family":0}"#.to_owned()
    };

    let rocm_json = if let Some(rocm) = engine.rocm_accelerator() {
        let info = rocm.device_info();
        let (ct, cb) = rocm.weight_cache_stats();
        format!(
            r#"{{"active":true,"device_name":{},"vram_total_bytes":{},"cached_tensors":{ct},"cached_bytes":{cb}}}"#,
            json_string(&info.device_name),
            info.total_vram_bytes
        )
    } else {
        r#"{"active":false,"device_name":"","vram_total_bytes":0,"cached_tensors":0,"cached_bytes":0}"#.to_owned()
    };

    let metal_json = if let Some(metal) = engine.metal_accelerator() {
        let info = metal.device_info();
        let (ct, cb) = metal.weight_cache_stats();
        format!(
            r#"{{"active":true,"device_name":{},"working_set_bytes":{},"unified_memory":{},"cached_tensors":{ct},"cached_bytes":{cb}}}"#,
            json_string(&info.device_name),
            info.recommended_max_working_set_bytes,
            info.has_unified_memory
        )
    } else {
        r#"{"active":false,"device_name":"","working_set_bytes":0,"unified_memory":false,"cached_tensors":0,"cached_bytes":0}"#.to_owned()
    };
    let (gpu_cache_tensors, gpu_cache_bytes) = engine.gpu_weight_cache_stats();

    let warnings_json = plan
        .warnings
        .iter()
        .map(|w| json_string(w))
        .collect::<Vec<_>>()
        .join(",");

    let vision_ready = rt.has_vision();
    let embedding_only = rt.is_embedding_only();
    let model_size_bytes = std::fs::metadata(rt.model_path())
        .map(|m| m.len())
        .unwrap_or(0);
    let is_moe = rt.arch().is_moe();
    let vision_proj = rt
        .vision_meta()
        .map(|v| format!("{} ({} • {}px)", v.name, v.kind.as_str(), v.image_size))
        .unwrap_or_default();
    let shard_count = rt.shard_count();
    let draft_active = rt.has_draft_model();
    let native_mtp = rt.has_native_mtp();
    let mtp_blocks = rt.mtp_block_count();
    let looped_arch = rt.is_looped_arch();
    let logical_layers = rt.logical_layer_count();
    let moe_io = rt.moe_io_stats().unwrap_or_default();
    let draft_id = rt.draft_model_id().unwrap_or("");
    let draft_tokens = rt.draft_tokens();
    let ngram_spec = rt.ngram_speculative();
    let kv_shift_sinks = rt.kv_shift_sinks();
    let kv_prec_str = rt.kv_precision().as_str();
    let rkv = rt.radix_kv_stats();

    format!(
        r#""loaded":true,"engine":"cipanion","version":{},"profile":{},"models_dir":{},"model":{{"id":{},"path":{},"architecture":{},"layers":{},"logical_layers":{logical_layers},"looped_arch":{looped_arch},"shards":{shard_count},"max_seq_len":{},"cached_tokens":{},"kv_cache_bytes":{},"kv_precision":{},"keep_layers_warm":{},"tied_embeddings":{},"vision_ready":{vision_ready},"embedding_only":{embedding_only},"size_bytes":{model_size_bytes},"is_moe":{is_moe},"vision_projector":{},"speculative_active":{draft_active},"native_mtp":{native_mtp},"mtp_blocks":{mtp_blocks},"draft_model":{},"draft_tokens":{draft_tokens},"ngram_speculative":{ngram_spec},"kv_shift_sinks":{kv_shift_sinks}}},"plan":{{"strategy":{},"vram_layers":{},"ram_layers":{},"nvme_layers":{},"vram_used_bytes":{},"ram_used_bytes":{},"usable_vram_bytes":{},"usable_ram_bytes":{},"nvme_stream_bytes_per_token":{},"vram_ring_slots":{},"moe_cache_budget_bytes":{},"warnings":[{}]}},"hardware":{{"cpu_cores":{},"physical_cpu_cores":{},"num_threads":{},"decode_threads":{},"simd_isa":{},"ram_total_bytes":{},"ram_available_bytes":{},"cuda":{},"vulkan":{},"rocm":{},"metal":{}}},"telemetry":{{"gpu_weight_cache_tensors":{gpu_cache_tensors},"gpu_weight_cache_bytes":{gpu_cache_bytes},"matvec_calls":{},"flash_attn_calls":{},"gflops":{gflops:.2},"nvme_bytes_read":{},"layers_loaded":{},"warm_hits":{},"moe_prefetch_hits":{},"moe_pinned_profile":{},"radix_disk_swapped_pages":{},"radix_disk_swapped_bytes":{},"radix_disk_swap_reads":{},"radix_disk_swap_writes":{},"moe_direct_io_active":{},"moe_direct_io_reads":{},"moe_direct_io_bytes":{},"moe_pinned_host_ram_experts":{},"moe_pinned_host_ram_bytes":{},"moe_route_predictions_total":{},"moe_route_predictions_hit":{}}}"#,
        json_string(env!("CARGO_PKG_VERSION")),
        json_string(rt.profile().as_str()),
        json_string(&models_dir().to_string_lossy()),
        json_string(rt.model_id()),
        json_string(&rt.model_path().to_string_lossy()),
        json_string(&rt.arch().architecture),
        plan.layers.len(),
        rt.max_seq_len(),
        rt.cached_token_count(),
        rt.kv_cache_bytes(),
        json_string(kv_prec_str),
        rt.keep_layers_warm(),
        rt.tied_embeddings(),
        json_string(&vision_proj),
        json_string(draft_id),
        json_string(&plan.strategy.to_string()),
        vram_layers,
        ram_layers,
        nvme_layers,
        plan.vram_used_bytes,
        plan.ram_used_bytes,
        plan.usable_vram_bytes,
        plan.usable_ram_bytes,
        plan.nvme_stream_bytes_per_token,
        plan.vram_ring_slots,
        plan.moe_cache_budget_bytes,
        warnings_json,
        hw.cpu_cores,
        hw.physical_cpu_cores,
        engine.num_threads(),
        engine.decode_threads(),
        json_string(&engine.simd_isa().to_string()),
        hw.ram_total_bytes,
        hw.ram_available_bytes,
        cuda_json,
        vulkan_json,
        rocm_json,
        metal_json,
        ct.matvec_calls,
        ct.flash_attn_calls,
        st.total_bytes_read,
        st.layers_loaded,
        st.warm_hits,
        moe_io.prefetch_hits,
        moe_io.pinned_from_profile,
        rkv.disk_swapped_pages,
        rkv.disk_swapped_bytes,
        rkv.disk_swap_reads,
        rkv.disk_swap_writes,
        moe_io.direct_io_active,
        moe_io.direct_io_reads,
        moe_io.direct_io_bytes,
        moe_io.pinned_host_ram_experts,
        moe_io.pinned_host_ram_bytes,
        moe_io.route_predictions_total,
        moe_io.route_predictions_hit,
    )
}

fn format_standby_status_inner(hw: &HardwareProfile, profile: RuntimeProfile) -> String {
    let gpu_opt = hw.gpus.first();
    let cuda_json = if let Some(g) = gpu_opt {
        format!(
            r#"{{"active":true,"device_name":{},"vram_total_bytes":{},"vram_cache_hits":0,"vram_cache_misses":0,"vram_cache_bytes":0}}"#,
            json_string(&g.name),
            g.vram_total_bytes
        )
    } else {
        r#"{"active":false,"device_name":"","vram_total_bytes":0,"vram_cache_hits":0,"vram_cache_misses":0,"vram_cache_bytes":0}"#.to_owned()
    };

    format!(
        r#""loaded":false,"engine":"cipanion","version":{},"profile":{},"models_dir":{},"model":null,"plan":{{"strategy":"Standby","vram_layers":0,"ram_layers":0,"nvme_layers":0,"vram_used_bytes":0,"ram_used_bytes":0,"usable_vram_bytes":0,"usable_ram_bytes":{},"nvme_stream_bytes_per_token":0,"vram_ring_slots":0,"moe_cache_budget_bytes":0,"warnings":[]}},"hardware":{{"cpu_cores":{},"num_threads":{},"simd_isa":{},"ram_total_bytes":{},"ram_available_bytes":{},"cuda":{},"vulkan":{{"active":false,"device_name":"","vendor":"","vram_bytes":0,"compute_queue_family":0}}}},"telemetry":{{"matvec_calls":0,"gflops":0.0,"nvme_bytes_read":0,"layers_loaded":0,"warm_hits":0}}"#,
        json_string(env!("CARGO_PKG_VERSION")),
        json_string(profile.as_str()),
        json_string(&models_dir().to_string_lossy()),
        hw.ram_available_bytes,
        hw.cpu_cores,
        hw.cpu_cores,
        json_string(&SimdIsa::detect().to_string()),
        hw.ram_total_bytes,
        hw.ram_available_bytes,
        cuda_json,
    )
}

fn format_prometheus_metrics(rt: &CipanionRuntime, generating: bool) -> String {
    let engine = rt.compute_engine();
    let ct = engine.telemetry();
    let st = rt.stream_telemetry();
    let gflops = if ct.total_matvec_duration.as_secs_f64() > 0.0 {
        safe_f64((ct.total_flops as f64 / 1e9) / ct.total_matvec_duration.as_secs_f64())
    } else {
        0.0
    };
    let (vram_hits, vram_misses, vram_bytes) = engine
        .cuda_accelerator()
        .map_or((0, 0, 0), |c| c.vram_cache_stats());
    let (
        cublaslt_launches,
        tp_size,
        nccl_active,
        pinned_host_experts,
        pinned_host_bytes,
        zero_copy_hits,
        zero_copy_bytes,
    ) = engine.cuda_hpc_stats().map_or(
        (0, engine.tensor_parallel_size(), 0u8, 0, 0, 0, 0),
        |h| {
            (
                h.cublaslt_gemm_launches,
                h.tp_size,
                u8::from(h.nccl_comm_active),
                h.pinned_host_bank_experts,
                h.pinned_host_bank_bytes,
                h.zero_copy_dma_hits,
                h.zero_copy_dma_bytes,
            )
        },
    );
    let moe_io = rt.moe_io_stats().unwrap_or_default();
    let direct_io_active = u8::from(moe_io.direct_io_active);
    let moe_direct_reads = moe_io.direct_io_reads;
    let moe_direct_bytes = moe_io.direct_io_bytes;
    let moe_pred_total = moe_io.route_predictions_total;
    let moe_pred_hit = moe_io.route_predictions_hit;

    format!(
        "# HELP cipanion_up Engine readiness status (1 = ready).\n\
         # TYPE cipanion_up gauge\n\
         cipanion_up 1\n\
         # HELP cipanion_generating Whether the engine is actively generating tokens.\n\
         # TYPE cipanion_generating gauge\n\
         cipanion_generating {}\n\
         # HELP cipanion_matvec_calls_total Total matrix-vector / GEMM kernel invocations.\n\
         # TYPE cipanion_matvec_calls_total counter\n\
         cipanion_matvec_calls_total {}\n\
         # HELP cipanion_flash_attn_calls_total Total Online-Softmax FlashAttention invocations.\n\
         # TYPE cipanion_flash_attn_calls_total counter\n\
         cipanion_flash_attn_calls_total {}\n\
         # HELP cipanion_compute_gflops Cumulative effective compute throughput in GFLOP/s.\n\
         # TYPE cipanion_compute_gflops gauge\n\
         cipanion_compute_gflops {gflops:.2}\n\
         # HELP cipanion_kv_cache_tokens Currently cached prefix tokens in KV-cache.\n\
         # TYPE cipanion_kv_cache_tokens gauge\n\
         cipanion_kv_cache_tokens {}\n\
         # HELP cipanion_kv_cache_max_tokens Maximum configured context sequence length.\n\
         # TYPE cipanion_kv_cache_max_tokens gauge\n\
         cipanion_kv_cache_max_tokens {}\n\
         # HELP cipanion_kv_cache_bytes Allocated KV-cache memory in bytes.\n\
         # TYPE cipanion_kv_cache_bytes gauge\n\
         cipanion_kv_cache_bytes {}\n\
         # HELP cipanion_nvme_bytes_read_total Total weight bytes streamed from storage.\n\
         # TYPE cipanion_nvme_bytes_read_total counter\n\
         cipanion_nvme_bytes_read_total {}\n\
         # HELP cipanion_layers_loaded_total Total Transformer layers served by prefetcher.\n\
         # TYPE cipanion_layers_loaded_total counter\n\
         cipanion_layers_loaded_total {}\n\
         # HELP cipanion_layer_warm_hits_total Layer requests served directly from warm ring slots.\n\
         # TYPE cipanion_layer_warm_hits_total counter\n\
         cipanion_layer_warm_hits_total {}\n\
         # HELP cipanion_vram_cache_hits_total Resident CUDA VRAM weight cache hits.\n\
         # TYPE cipanion_vram_cache_hits_total counter\n\
         cipanion_vram_cache_hits_total {vram_hits}\n\
         # HELP cipanion_vram_cache_misses_total Resident CUDA VRAM weight cache misses.\n\
         # TYPE cipanion_vram_cache_misses_total counter\n\
         cipanion_vram_cache_misses_total {vram_misses}\n\
         # HELP cipanion_vram_cache_bytes Bytes pinned in CUDA resident VRAM weight cache.\n\
         # TYPE cipanion_vram_cache_bytes gauge\n\
         cipanion_vram_cache_bytes {vram_bytes}\n\
         # HELP cipanion_cuda_cublaslt_gemm_launches_total Batched cublasLt Tensor Core GEMM launches.\n\
         # TYPE cipanion_cuda_cublaslt_gemm_launches_total counter\n\
         cipanion_cuda_cublaslt_gemm_launches_total {cublaslt_launches}\n\
         # HELP cipanion_tensor_parallel_size Active multi-GPU Tensor Parallelism degree.\n\
         # TYPE cipanion_tensor_parallel_size gauge\n\
         cipanion_tensor_parallel_size {tp_size}\n\
         # HELP cipanion_nccl_comm_active Whether NCCL P2P AllReduce clique is active (1/0).\n\
         # TYPE cipanion_nccl_comm_active gauge\n\
         cipanion_nccl_comm_active {nccl_active}\n\
         # HELP cipanion_cuda_pinned_host_bank_experts Number of page-locked DDR5 MoE expert buffers registered with CUDA.\n\
         # TYPE cipanion_cuda_pinned_host_bank_experts gauge\n\
         cipanion_cuda_pinned_host_bank_experts {pinned_host_experts}\n\
         # HELP cipanion_cuda_pinned_host_bank_bytes Total bytes page-locked in CUDA PinnedHostBank for zero-copy PCIe DMA.\n\
         # TYPE cipanion_cuda_pinned_host_bank_bytes gauge\n\
         cipanion_cuda_pinned_host_bank_bytes {pinned_host_bytes}\n\
         # HELP cipanion_cuda_zero_copy_dma_hits_total Zero-copy PCIe DMA transfers bypassing CPU staging.\n\
         # TYPE cipanion_cuda_zero_copy_dma_hits_total counter\n\
         cipanion_cuda_zero_copy_dma_hits_total {zero_copy_hits}\n\
         # HELP cipanion_cuda_zero_copy_dma_bytes_total Total weight bytes transferred via zero-copy PCIe DMA.\n\
         # TYPE cipanion_cuda_zero_copy_dma_bytes_total counter\n\
         cipanion_cuda_zero_copy_dma_bytes_total {zero_copy_bytes}\n\
         # HELP cipanion_moe_direct_io_active Whether unbuffered direct NVMe I/O is active for MoE streaming (1/0).\n\
         # TYPE cipanion_moe_direct_io_active gauge\n\
         cipanion_moe_direct_io_active {direct_io_active}\n\
         # HELP cipanion_moe_direct_io_reads_total Unbuffered direct NVMe read operations executed.\n\
         # TYPE cipanion_moe_direct_io_reads_total counter\n\
         cipanion_moe_direct_io_reads_total {moe_direct_reads}\n\
         # HELP cipanion_moe_direct_io_bytes_total Total unaligned-trimmed logical bytes satisfied via direct NVMe reads.\n\
         # TYPE cipanion_moe_direct_io_bytes_total counter\n\
         cipanion_moe_direct_io_bytes_total {moe_direct_bytes}\n\
         # HELP cipanion_moe_route_predictions_total Total 2-hop CACHE_ROUTE expert prefetch predictions issued.\n\
         # TYPE cipanion_moe_route_predictions_total counter\n\
         cipanion_moe_route_predictions_total {moe_pred_total}\n\
         # HELP cipanion_moe_route_predictions_hit_total CACHE_ROUTE predictions confirmed by subsequent MoE router selection.\n\
         # TYPE cipanion_moe_route_predictions_hit_total counter\n\
         cipanion_moe_route_predictions_hit_total {moe_pred_hit}\n",
        u8::from(generating),
        ct.matvec_calls,
        ct.flash_attn_calls,
        rt.cached_token_count(),
        rt.max_seq_len(),
        rt.kv_cache_bytes(),
        st.total_bytes_read,
        st.layers_loaded,
        st.warm_hits,
    )
}

#[inline]
fn safe_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn write_text_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> io::Result<()> {
    record_http_status(status_code);
    let header = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Private-Network: true\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_service_worker_response(stream: &mut TcpStream, body: &str) -> io::Result<()> {
    record_http_status(200);
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: application/javascript; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Service-Worker-Allowed: /\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_binary_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    record_http_status(status_code);
    let header = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Cache-Control: public, max-age=86400\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_html_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    body: &str,
) -> io::Result<()> {
    record_http_status(status_code);
    let header = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_json_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    body: &str,
) -> io::Result<()> {
    record_http_status(status_code);
    let resp = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Private-Network: true\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_overloaded_response(stream: &mut TcpStream, message: &str) -> io::Result<()> {
    record_http_status(503);
    let body = format!(
        r#"{{"error":{{"message":{},"type":"server_overloaded","code":"service_unavailable"}}}}"#,
        json_string(message)
    );
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\n\
         Retry-After: 1\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Private-Network: true\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    record_http_status(200);
    let headers = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream\r\n\
        Cache-Control: no-cache\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Access-Control-Allow-Private-Network: true\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()
}

fn write_ndjson_headers(stream: &mut TcpStream) -> io::Result<()> {
    record_http_status(200);
    let headers = "HTTP/1.1 200 OK\r\n\
        Content-Type: application/x-ndjson\r\n\
        Cache-Control: no-cache\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Access-Control-Allow-Private-Network: true\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()
}

fn format_iso_utc_timestamp() -> String {
    let secs = unix_timestamp();
    // Minimal Gregorian UTC timestamp (YYYY-MM-DDTHH:MM:SSZ) with zero external dependencies.
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let h = rem / 3_600;
    let m = (rem % 3_600) / 60;
    let s = rem % 60;

    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if mo <= 2 { y + 1 } else { y };

    format!("{yr:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Formats a Fill-In-The-Middle (FIM) code completion prompt using architecture-native
/// special tokens (`Qwen`/`StarCoder`, `DeepSeek`, `Codestral`/`Mistral`, `CodeLlama`).
pub(crate) fn format_fim_prompt(architecture: &str, prefix: &str, suffix: &str) -> String {
    let arch = architecture.trim().to_ascii_lowercase();
    if arch.contains("deepseek") {
        format!("<｜fim▁begin｜>{prefix}<｜fim▁hole｜>{suffix}<｜fim▁end｜>")
    } else if arch.contains("mistral") || arch.contains("codestral") {
        format!("[SUFFIX]{suffix}[PREFIX]{prefix}")
    } else if arch == "llama" || arch.contains("codellama") {
        format!("<PRE> {prefix} <SUF>{suffix} <MID>")
    } else {
        // Qwen2.5-Coder, Qwen3, StarCoder2, Gemma, universal FIM standard
        format!("<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>")
    }
}

/// Handles OpenAI Responses API (`POST /v1/responses`), supporting both JSON and SSE
/// (`response.created`, `response.output_text.delta`, `response.output_text.done`, `response.completed`).
fn handle_openai_responses(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_string(&e.to_string())
                ),
            )?;
            return Ok(());
        }
    };

    let req_model = json.get("model").and_then(JsonValue::as_str);
    let alias_mf = ensure_model_loaded_for_request(shared, req_model).ok().flatten();
    let instructions = json
        .get("instructions")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(inst) = instructions {
        messages.push(ChatMessage {
            role: ChatRole::System,
            content: inst.to_owned(),
        });
    }

    match json.get("input") {
        Some(JsonValue::String(s)) => {
            messages.push(ChatMessage {
                role: ChatRole::User,
                content: s.clone(),
            });
        }
        Some(JsonValue::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    messages.push(ChatMessage {
                        role: ChatRole::User,
                        content: s.to_owned(),
                    });
                    continue;
                }
                let role = match item
                    .get("role")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("user")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "system" | "developer" => ChatRole::System,
                    "assistant" => ChatRole::Assistant,
                    _ => ChatRole::User,
                };
                let content = match item.get("content") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(JsonValue::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| {
                            p.get("text")
                                .and_then(JsonValue::as_str)
                                .or_else(|| p.as_str())
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => String::new(),
                };
                if !content.is_empty() {
                    messages.push(ChatMessage { role, content });
                }
            }
        }
        _ => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":{"message":"missing `input` string or message array","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
    }

    if messages.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"empty `input` in /v1/responses request","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let mut gen_params = parse_generation_params(&json);
    if let Some(max_out) = json.get("max_output_tokens").and_then(JsonValue::as_u64) {
        gen_params.max_tokens = (max_out as usize).clamp(1, 32_768);
    }
    if let Some(fmt) = json.get("text").and_then(|t| t.get("format")) {
        let ftype = fmt.get("type").and_then(JsonValue::as_str).unwrap_or("");
        if ftype == "json_object" {
            gen_params.json_mode = true;
        } else if ftype == "json_schema"
            && let Some(schema) = fmt.get("schema")
        {
            gen_params.json_schema = Some(schema.clone());
        }
    }
    if let Some(ref mf) = alias_mf {
        if let Some(ref sys) = mf.system
            && !messages.iter().any(|m| m.role == ChatRole::System)
        {
            messages.insert(
                0,
                ChatMessage {
                    role: ChatRole::System,
                    content: sys.clone(),
                },
            );
        }
        let mut dummy = Vec::new();
        apply_modelfile_defaults(mf, &mut dummy, &mut gen_params);
    }

    let resp_id = format!("resp_cipanion_{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
    let item_id = format!("msg_cipanion_{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp();

    let _busy = BusyGuard::enter(shared);

    let ran = shared.with_target_model_mut(req_model, |guard| -> Result<(String, String)> {
        let model_id = guard.model_id().to_owned();
        if is_stream {
            write_sse_headers(stream)?;
            let ev_created = format!(
                "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":{},\"object\":\"response\",\"created_at\":{created},\"status\":\"in_progress\",\"model\":{}}}}}\n\n",
                json_string(&resp_id),
                json_string(&model_id),
            );
            let _ = stream.write_all(ev_created.as_bytes());
            let _ = stream.flush();

            let mut full_text = String::new();
            let stats = guard.generate_chat(&messages, &gen_params, |tok| {
                full_text.push_str(&tok.text);
                let ev_delta = format!(
                    "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":{},\"output_index\":0,\"content_index\":0,\"delta\":{}}}\n\n",
                    json_string(&item_id),
                    json_string(&tok.text),
                );
                stream.write_all(ev_delta.as_bytes()).is_ok() && stream.flush().is_ok()
            })?;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);

            let ev_done = format!(
                "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"item_id\":{},\"output_index\":0,\"content_index\":0,\"text\":{}}}\n\n",
                json_string(&item_id),
                json_string(&full_text),
            );
            let ev_completed = format!(
                "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":{},\"object\":\"response\",\"created_at\":{created},\"status\":\"completed\",\"model\":{},\"output\":[{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":{},\"annotations\":[]}}]}}],\"output_text\":{},\"usage\":{{\"input_tokens\":{},\"output_tokens\":{},\"total_tokens\":{}}}}}}}\n\n",
                json_string(&resp_id),
                json_string(&model_id),
                json_string(&item_id),
                json_string(&full_text),
                json_string(&full_text),
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
            );
            let _ = stream.write_all(ev_done.as_bytes());
            let _ = stream.write_all(ev_completed.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = guard.generate_chat(&messages, &gen_params, |_| true)?;
            record_request_usage(&model_id, stats.prompt_tokens, stats.generated_tokens);
            let body = format!(
                r#"{{"id":{},"object":"response","created_at":{created},"status":"completed","model":{},"output":[{{"id":{},"type":"message","role":"assistant","status":"completed","content":[{{"type":"output_text","text":{},"annotations":[]}}]}}],"output_text":{},"usage":{{"input_tokens":{},"output_tokens":{},"total_tokens":{}}}}}"#,
                json_string(&resp_id),
                json_string(&model_id),
                json_string(&item_id),
                json_string(&stats.text),
                json_string(&stats.text),
                stats.prompt_tokens,
                stats.generated_tokens,
                stats.prompt_tokens + stats.generated_tokens,
            );
            write_json_response(stream, 200, "OK", &body)?;
        }
        Ok((
            format_status_inner(guard),
            format_prometheus_metrics(guard, false),
        ))
    })?;

    match ran {
        Some(Ok((fresh_st, fresh_m))) => {
            if let Ok(mut slot) = shared.cached_status_inner.lock() {
                *slot = fresh_st;
            }
            if let Ok(mut slot) = shared.cached_metrics.lock() {
                *slot = fresh_m;
            }
        }
        Some(Err(e)) => return Err(e),
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":{"message":"no model loaded yet; pass a local model name or load one in Cipanion Studio","type":"invalid_request_error"}}"#,
            )?;
        }
    }
    Ok(())
}

fn handle_mcp_servers_mutate(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    if json.get("action").and_then(JsonValue::as_str) == Some("delete") {
        let name = json.get("name").and_then(JsonValue::as_str).unwrap_or("");
        match shared.mcp_registry.remove(name) {
            Ok(removed) => {
                write_json_response(
                    stream,
                    200,
                    "OK",
                    &format!(r#"{{"ok":true,"removed":{removed}}}"#),
                )?;
            }
            Err(e) => {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &format!(r#"{{"error":{}}}"#, json_string(&e)),
                )?;
            }
        }
        return Ok(());
    }
    match McpServerEntry::from_json_value(&json) {
        Ok(entry) => {
            let entry_json = entry.to_json_string();
            match shared.mcp_registry.upsert(entry) {
                Ok(()) => {
                    write_json_response(
                        stream,
                        200,
                        "OK",
                        &format!(r#"{{"ok":true,"server":{entry_json}}}"#),
                    )?;
                }
                Err(e) => {
                    write_json_response(
                        stream,
                        500,
                        "Internal Server Error",
                        &format!(r#"{{"error":{}}}"#, json_string(&e)),
                    )?;
                }
            }
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e)),
            )?;
        }
    }
    Ok(())
}

fn handle_mcp_client_call(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let server = json
        .get("server")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let method = json
        .get("method")
        .and_then(JsonValue::as_str)
        .unwrap_or("tools/list");
    let params_json = json
        .get("params")
        .map(JsonValue::to_json_string)
        .unwrap_or_else(|| "{}".to_owned());
    match shared.mcp_registry.call_server(server, method, &params_json) {
        Ok(resp) => {
            write_json_response(stream, 200, "OK", &resp)?;
        }
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e)),
            )?;
        }
    }
    Ok(())
}

impl McpHostBridge for ServerShared {
    fn tool_list_models(&self) -> std::result::Result<String, String> {
        let local = scan_local_models(&self.host_hw);
        let items = local
            .iter()
            .map(|m| {
                format!(
                    r#"{{"name":{},"source":{},"architecture":{},"size_bytes":{},"path":{}}}"#,
                    json_string(&m.name),
                    json_string(m.source),
                    json_string(&m.architecture),
                    m.size_bytes,
                    json_string(&m.path),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!(r#"{{"models":[{items}]}}"#))
    }

    fn tool_generate(
        &self,
        prompt: &str,
        model: Option<&str>,
        max_tokens: usize,
        temperature: f32,
    ) -> std::result::Result<String, String> {
        let params = GenerationParams {
            max_tokens,
            sampling: SamplingParams {
                temperature,
                ..SamplingParams::default()
            },
            ..GenerationParams::default()
        };
        let res = self
            .with_target_model_mut(model, |rt| rt.generate(prompt, &params, |_| true))
            .map_err(|e| e.to_string())?;
        match res {
            Some(Ok(stats)) => Ok(stats.text),
            Some(Err(e)) => Err(e.to_string()),
            None => Err("no model loaded; pass `model` or load a GGUF model first".to_owned()),
        }
    }

    fn tool_memory_recall(
        &self,
        query: &str,
        scope: Option<&str>,
        top_k: usize,
    ) -> std::result::Result<String, String> {
        let Some(ref mem) = self.memory else {
            return Err("Memory Bank backend is not initialized".to_owned());
        };
        let norm_scope = scope.map(normalize_scope);
        let items = mem
            .recall_scoped(query, norm_scope.as_deref(), true, top_k)
            .map_err(|e| e.to_string())?;
        let rows = items
            .iter()
            .map(|m| {
                format!(
                    r#"{{"id":{},"topic":{},"scope":{},"content":{}}}"#,
                    m.id,
                    json_string(&m.topic),
                    json_string(&m.scope),
                    json_string(&m.content),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!(r#"{{"memories":[{rows}]}}"#))
    }

    fn tool_memory_store(
        &self,
        fact: &str,
        category: &str,
        scope: Option<&str>,
    ) -> std::result::Result<String, String> {
        let Some(ref mem) = self.memory else {
            return Err("Memory Bank backend is not initialized".to_owned());
        };
        let sc = normalize_scope(scope.unwrap_or(DEFAULT_MEMORY_SCOPE));
        let tags = vec![
            format!("scope:{sc}"),
            format!("topic:{category}"),
            "source:mcp".to_owned(),
        ];
        let id = mem.remember(fact, 0.8, &tags).map_err(|e| e.to_string())?;
        Ok(format!(
            r#"{{"stored":true,"id":{id},"scope":{},"content":{}}}"#,
            json_string(&sc),
            json_string(fact),
        ))
    }

    fn tool_rag_query(
        &self,
        project_id: &str,
        query: &str,
        top_k: usize,
    ) -> std::result::Result<String, String> {
        let Some(ref rag) = self.rag else {
            return Err("Project RAG backend is not initialized".to_owned());
        };
        let hits = rag
            .query_project(project_id, query, top_k, None)
            .map_err(|e| e.to_string())?;
        let rows = hits
            .iter()
            .map(|h| {
                format!(
                    r#"{{"filename":{},"section_title":{},"score":{:.4},"content":{}}}"#,
                    json_string(&h.filename),
                    json_string(&h.section_title),
                    h.score,
                    json_string(&h.content),
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!(r#"{{"hits":[{rows}]}}"#))
    }

    fn tool_systemone_decide(&self, raw_args: &JsonValue) -> std::result::Result<String, String> {
        let body = raw_args.to_json_string();
        let req = self
            .tap_engine
            .parse_request_json(&body)
            .map_err(|e| e.to_string())?;
        let resp = self
            .tap_engine
            .evaluate(&req, self.memory.as_ref())
            .map_err(|e| e.to_string())?;
        Ok(resp.to_json_string())
    }
}

fn kv_snapshot_path(name: &str) -> std::result::Result<PathBuf, String> {
    let safe: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        return Err("missing non-empty snapshot `name`".to_owned());
    }
    let dir = std::env::var("CIPANION_KV_CACHE_DIR")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("USERPROFILE")
                .or_else(|_| std::env::var("HOME"))
                .map(PathBuf::from)
                .unwrap_or_else(|_| std::env::temp_dir());
            home.join(".cipanion").join("kv_cache")
        });
    Ok(dir.join(format!("{safe}.ckv")))
}

fn handle_kv_cache_save(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let name = json.get("name").and_then(JsonValue::as_str).unwrap_or("");
    let path = match kv_snapshot_path(name) {
        Ok(p) => p,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e)),
            )?;
            return Ok(());
        }
    };
    let req_model = json.get("model").and_then(JsonValue::as_str);
    match shared.with_target_model_mut(req_model, |rt| {
        let tokens = rt.cached_token_count();
        let bytes = rt.save_kv_snapshot(&path)?;
        Ok::<(usize, usize), RuntimeError>((tokens, bytes))
    })? {
        Some(Ok((tokens, bytes))) => {
            write_json_response(
                stream,
                200,
                "OK",
                &format!(
                    r#"{{"ok":true,"name":{},"path":{},"cached_tokens":{tokens},"bytes":{bytes}}}"#,
                    json_string(name.trim()),
                    json_string(&path.to_string_lossy()),
                ),
            )?;
        }
        Some(Err(e)) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
        }
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"no model loaded to save KV snapshot"}"#,
            )?;
        }
    }
    Ok(())
}

fn handle_kv_cache_load(
    stream: &mut TcpStream,
    shared: &Arc<ServerShared>,
    body_str: &str,
) -> Result<()> {
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
            return Ok(());
        }
    };
    let name = json.get("name").and_then(JsonValue::as_str).unwrap_or("");
    let path = match kv_snapshot_path(name) {
        Ok(p) => p,
        Err(e) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e)),
            )?;
            return Ok(());
        }
    };
    let req_model = json.get("model").and_then(JsonValue::as_str);
    match shared.with_target_model_mut(req_model, |rt| rt.load_kv_snapshot(&path))? {
        Some(Ok(tokens)) => {
            write_json_response(
                stream,
                200,
                "OK",
                &format!(
                    r#"{{"ok":true,"name":{},"path":{},"restored_tokens":{tokens}}}"#,
                    json_string(name.trim()),
                    json_string(&path.to_string_lossy()),
                ),
            )?;
        }
        Some(Err(e)) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{}}}"#, json_string(&e.to_string())),
            )?;
        }
        None => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                r#"{"error":"no model loaded to restore KV snapshot"}"#,
            )?;
        }
    }
    Ok(())
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_slot_recovers_after_panic_poison() {
        let arc: Arc<Mutex<Option<CipanionRuntime>>> = Arc::new(Mutex::new(None));
        let clone = Arc::clone(&arc);
        let _ = std::thread::spawn(move || {
            let _guard = clone.lock().unwrap();
            panic!("simulated request handler panic");
        })
        .join();
        assert!(arc.lock().is_err(), "mutex must initially be poisoned");

        // `lock_optional_recover` must recover, clear poison, and allow normal subsequent access.
        {
            let _recovered = ServerShared::lock_optional_recover(&arc);
        }
        assert!(arc.lock().is_ok(), "poison flag must be cleared cleanly");
    }

    #[test]
    fn http_systemone_jev_laya_tap_endpoints_work_in_standby() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(Duration::from_secs(5)),
            api_key: None,
            rbac_file: None,
            audit_log: None,
            max_loaded_models: 2,
            num_parallel: 4,
            ..ServerConfig::default()
        };
        let handle = std::thread::spawn(move || {
            let _ = serve_on_listener_optional(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                cfg,
                shutdown_srv,
            );
        });

        let send = |method: &str, path: &str, body: &str| -> String {
            let mut s = TcpStream::connect(addr).expect("connect");
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        };

        let body = r#"{"state":"Server database crashed during backup, urgent help!","questions":{"urgent":{"type":"noul","instructions":"Does this need urgent escalation?"},"team":{"type":"choice","instructions":"Assign team","criteria":{"infra":"server database crash","billing":"invoice charge"}}}}"#;
        let r1 = send("POST", "/v1/systemone", body);
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "unexpected r1: {r1}");
        assert!(r1.contains("\"choice\":\"infra\""), "r1={r1}");
        assert!(r1.contains("\"verified\":true"), "r1={r1}");

        let r2 = send("POST", "/v1/tap/route", r#"{"prompt":"Classify this ticket into billing or infra"}"#);
        assert!(r2.starts_with("HTTP/1.1 200 OK"), "unexpected r2: {r2}");
        assert!(r2.contains("\"selected_route\":\"system1_decision\""), "r2={r2}");

        let r3 = send("GET", "/api/tap/status", "");
        assert!(r3.starts_with("HTTP/1.1 200 OK"), "unexpected r3: {r3}");
        assert!(r3.contains("\"total_requests\":2"), "r3={r3}");
        assert!(r3.contains("\"jev-v1\""), "r3={r3}");

        let r4 = send("GET", "/metrics", "");
        assert!(r4.contains("cipanion_tap_requests_total 2"), "r4={r4}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn http_pwa_assets_and_pna_cors_headers_served() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(Duration::from_secs(5)),
            api_key: None,
            rbac_file: None,
            audit_log: None,
            max_loaded_models: 2,
            num_parallel: 4,
            ..ServerConfig::default()
        };
        let handle = std::thread::spawn(move || {
            let _ = serve_on_listener_optional(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                cfg,
                shutdown_srv,
            );
        });

        let send_bytes = |method: &str, path: &str| -> Vec<u8> {
            let mut s = TcpStream::connect(addr).expect("connect");
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nOrigin: https://tapirusdb.com\r\nAccess-Control-Request-Private-Network: true\r\nConnection: close\r\n\r\n"
            );
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = Vec::new();
            s.read_to_end(&mut resp).unwrap();
            resp
        };

        let opt = String::from_utf8(send_bytes("OPTIONS", "/api/status")).unwrap();
        assert!(opt.starts_with("HTTP/1.1 204 No Content"), "opt={opt}");
        assert!(
            opt.contains("Access-Control-Allow-Private-Network: true"),
            "missing PNA header: {opt}"
        );
        assert!(opt.contains("Access-Control-Allow-Origin: *"), "opt={opt}");

        let manifest = String::from_utf8(send_bytes("GET", "/manifest.webmanifest")).unwrap();
        assert!(manifest.starts_with("HTTP/1.1 200 OK"), "manifest={manifest}");
        assert!(
            manifest.contains("application/manifest+json"),
            "manifest={manifest}"
        );
        assert!(manifest.contains("\"display\": \"standalone\""), "manifest={manifest}");

        let sw = String::from_utf8(send_bytes("GET", "/sw.js")).unwrap();
        assert!(sw.starts_with("HTTP/1.1 200 OK"), "sw={sw}");
        assert!(sw.contains("Service-Worker-Allowed: /"), "sw={sw}");
        assert!(sw.contains("cipanion-studio-shell-v22"), "sw={sw}");

        let net_info = String::from_utf8(send_bytes("GET", "/api/system/network")).unwrap();
        assert!(net_info.starts_with("HTTP/1.1 200 OK"), "net_info={net_info}");
        assert!(net_info.contains("\"bind_host\":\"127.0.0.1\""), "net_info={net_info}");
        assert!(net_info.contains("\"lan_accessible\":false"), "net_info={net_info}");
        assert!(net_info.contains("\"lan_dynamic\":false"), "net_info={net_info}");
        assert!(net_info.contains("\"lan_toggle_supported\":true"), "net_info={net_info}");
        assert!(net_info.contains("\"lan_ips\":["), "net_info={net_info}");
        assert!(net_info.contains("\"lan_urls\":["), "net_info={net_info}");
        assert!(net_info.contains("\"firewall_allowed\":"), "net_info={net_info}");
        assert!(net_info.contains("\"firewall_fix_supported\":"), "net_info={net_info}");

        // Verify detect_all_lan_ipv4s() returns unique, valid non-loopback/non-link-local IPs.
        let discovered_ips = detect_all_lan_ipv4s();
        let unique_ips: std::collections::HashSet<&String> = discovered_ips.iter().collect();
        assert_eq!(unique_ips.len(), discovered_ips.len(), "duplicate IPs: {discovered_ips:?}");
        for ip in &discovered_ips {
            let v4: std::net::Ipv4Addr = ip.parse().expect("valid IPv4");
            assert!(!v4.is_loopback() && !v4.is_unspecified() && !v4.is_link_local(), "unexpected ip {v4}");
        }

        // Verify live dynamic LAN toggle via POST /api/system/network/lan (when a LAN IP exists)
        if let Some(lan_ip) = detect_primary_lan_ipv4() {
            let mut s_on = TcpStream::connect(addr).expect("connect");
            let on_body = r#"{"enabled":true}"#;
            let on_req = format!(
                "POST /api/system/network/lan HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{on_body}",
                on_body.len()
            );
            s_on.write_all(on_req.as_bytes()).unwrap();
            let mut on_resp = String::new();
            s_on.read_to_string(&mut on_resp).unwrap();
            assert!(on_resp.starts_with("HTTP/1.1 200 OK"), "on_resp={on_resp}");
            assert!(on_resp.contains("\"lan_accessible\":true"), "on_resp={on_resp}");
            assert!(on_resp.contains("\"lan_dynamic\":true"), "on_resp={on_resp}");

            // Confirm the newly opened LAN IP actually serves /health!
            if let Ok(mut lan_sock) = TcpStream::connect(format!("{lan_ip}:{}", addr.port())) {
                let _ = lan_sock.set_read_timeout(Some(Duration::from_secs(2)));
                lan_sock
                    .write_all(b"GET /health HTTP/1.1\r\nHost: lan\r\nConnection: close\r\n\r\n")
                    .unwrap();
                let mut lan_resp = String::new();
                lan_sock.read_to_string(&mut lan_resp).unwrap();
                assert!(lan_resp.starts_with("HTTP/1.1 200 OK"), "lan_resp={lan_resp}");
            }

            // Toggle back OFF and verify lan_accessible returns false
            let mut s_off = TcpStream::connect(addr).expect("connect");
            let off_body = r#"{"enabled":false}"#;
            let off_req = format!(
                "POST /api/system/network/lan HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{off_body}",
                off_body.len()
            );
            s_off.write_all(off_req.as_bytes()).unwrap();
            let mut off_resp = String::new();
            s_off.read_to_string(&mut off_resp).unwrap();
            assert!(off_resp.starts_with("HTTP/1.1 200 OK"), "off_resp={off_resp}");
            assert!(off_resp.contains("\"lan_accessible\":false"), "off_resp={off_resp}");
            assert!(off_resp.contains("\"lan_dynamic\":false"), "off_resp={off_resp}");
        }

        let icon192 = send_bytes("GET", "/icons/icon-192.png");
        let split192 = icon192
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("header separator");
        let head192 = std::str::from_utf8(&icon192[..split192]).unwrap();
        let body192 = &icon192[split192 + 4..];
        assert!(head192.starts_with("HTTP/1.1 200 OK"), "head192={head192}");
        assert!(head192.contains("Content-Type: image/png"), "head192={head192}");
        assert_eq!(&body192[..8], b"\x89PNG\r\n\x1a\n");

        let icon512 = send_bytes("GET", "/icons/icon-512.png");
        let split512 = icon512
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("header separator");
        let body512 = &icon512[split512 + 4..];
        assert_eq!(&body512[..8], b"\x89PNG\r\n\x1a\n");

        // Verify /api/system/update-check & strict version validation on POST /api/system/update
        let adv_resp = String::from_utf8(send_bytes("GET", "/api/system/advisor")).unwrap();
        assert!(adv_resp.starts_with("HTTP/1.1 200 OK"), "adv_resp={adv_resp}");
        assert!(adv_resp.contains(r#""hardware_tier":"#), "adv_resp={adv_resp}");
        assert!(adv_resp.contains(r#""recommendations":["#), "adv_resp={adv_resp}");

        let upd_check = String::from_utf8(send_bytes("GET", "/api/system/update-check")).unwrap();
        assert!(upd_check.starts_with("HTTP/1.1 200 OK"), "upd_check={upd_check}");
        assert!(
            upd_check.contains("\"self_update_supported\":true"),
            "upd_check={upd_check}"
        );
        let mut s_bad = TcpStream::connect(addr).expect("connect");
        let bad_body = r#"{"version":"0.3.5; calc.exe","force":true}"#;
        let bad_req = format!(
            "POST /api/system/update HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_body}",
            bad_body.len()
        );
        s_bad.write_all(bad_req.as_bytes()).unwrap();
        let mut bad_resp = String::new();
        s_bad.read_to_string(&mut bad_resp).unwrap();
        assert!(
            bad_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "bad_resp={bad_resp}"
        );

        let stop_resp = String::from_utf8(send_bytes("POST", "/api/generation/stop")).unwrap();
        assert!(stop_resp.starts_with("HTTP/1.1 200 OK"), "stop_resp={stop_resp}");
        assert!(stop_resp.contains("\"ok\":true"), "stop_resp={stop_resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn http_studio_openai_anthropic_ollama_and_error_handling_e2e() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(Duration::from_secs(5)),
            api_key: Some("test-secret-key".to_owned()),
            rbac_file: None,
            audit_log: None,
            max_loaded_models: 2,
            num_parallel: 4,
            ..ServerConfig::default()
        };
        let handle = std::thread::spawn(move || {
            let _ = serve_on_listener_optional(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                cfg,
                shutdown_srv,
            );
        });

        let send = |method: &str, path: &str, auth: Option<&str>, body: &str| -> String {
            let mut s = TcpStream::connect(addr).expect("connect");
            let auth_hdr = auth
                .map(|k| format!("Authorization: Bearer {k}\r\n"))
                .unwrap_or_default();
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        };

        // 1. Auth enforcement: protected API without key must return 401 (never panic!)
        let unauth = send("GET", "/v1/models", None, "");
        assert!(
            unauth.starts_with("HTTP/1.1 401"),
            "expected 401 without API key: {unauth}"
        );

        // 2. Public health & Studio HTML shell accessible cleanly
        let health = send("GET", "/health", None, "");
        assert!(health.starts_with("HTTP/1.1 200 OK"), "health={health}");
        let html = send("GET", "/", None, "");
        assert!(html.starts_with("HTTP/1.1 200 OK"), "html={html}");
        assert!(html.contains("Cipanion"), "missing Studio title in HTML");

        // 3. Authenticated OpenAI / Ollama / Studio discovery & status endpoints
        let models = send("GET", "/v1/models", Some("test-secret-key"), "");
        assert!(models.starts_with("HTTP/1.1 200 OK"), "models={models}");
        assert!(models.contains("\"object\":\"list\""), "models={models}");

        let tags = send("GET", "/api/tags", Some("test-secret-key"), "");
        assert!(tags.starts_with("HTTP/1.1 200 OK"), "tags={tags}");
        assert!(tags.contains("\"models\""), "tags={tags}");

        let ps = send("GET", "/api/ps", Some("test-secret-key"), "");
        assert!(ps.starts_with("HTTP/1.1 200 OK"), "ps={ps}");

        let status = send("GET", "/api/status", Some("test-secret-key"), "");
        assert!(status.starts_with("HTTP/1.1 200 OK"), "status={status}");
        assert!(status.contains("\"loaded\":false"), "status={status}");
        assert!(status.contains("\"strategy\":\"Standby\""), "status={status}");

        let local_models = send("GET", "/api/models/local", Some("test-secret-key"), "");
        assert!(local_models.starts_with("HTTP/1.1 200 OK"), "local_models={local_models}");
        assert!(local_models.contains("\"local_models\""), "local_models={local_models}");
        assert!(local_models.contains("\"catalog\""), "local_models={local_models}");

        let ver = send("GET", "/api/version", Some("test-secret-key"), "");
        assert!(ver.starts_with("HTTP/1.1 200 OK"), "ver={ver}");

        // 4. Malformed JSON & missing-model handling across OpenAI + Anthropic (must return clean 4xx/503 JSON, zero panics!)
        let bad_oai = send("POST", "/v1/chat/completions", Some("test-secret-key"), "{not-valid-json");
        assert!(
            bad_oai.starts_with("HTTP/1.1 400") || bad_oai.starts_with("HTTP/1.1 503"),
            "bad_oai={bad_oai}"
        );
        let bad_anth = send("POST", "/v1/messages", Some("test-secret-key"), "{broken");
        assert!(
            bad_anth.starts_with("HTTP/1.1 400") || bad_anth.starts_with("HTTP/1.1 503"),
            "bad_anth={bad_anth}"
        );
        let bad_dl = send("POST", "/api/models/download", Some("test-secret-key"), r#"{"id":"nonexistent-model-id"}"#);
        assert!(
            bad_dl.starts_with("HTTP/1.1 404"),
            "expected 404 on unknown catalog id: {bad_dl}"
        );
        let bad_pull = send("POST", "/api/pull", Some("test-secret-key"), r#"{"name":"hf://bad-spec"}"#);
        assert!(
            bad_pull.starts_with("HTTP/1.1 400"),
            "expected 400 on invalid hf:// spec: {bad_pull}"
        );

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn vision_bridge_helpers_strip_think_and_hash_deterministically() {
        assert_eq!(
            strip_think_tags_for_bridge("<think>internal reasoning</think>\n\nA white cat."),
            "A white cat."
        );
        assert_eq!(
            strip_think_tags_for_bridge("Visible prefix<think>unclosed reasoning"),
            "Visible prefix"
        );
        assert_eq!(strip_think_tags_for_bridge("Clean caption"), "Clean caption");

        let h1 = fnv1a_hash64(b"data:image/png;base64,AAA");
        let h2 = fnv1a_hash64(b"data:image/png;base64,AAA");
        let h3 = fnv1a_hash64(b"data:image/png;base64,AAB");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn stress_test_1000_concurrent_http_bounded_pool_and_backpressure() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local_addr");
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(Duration::from_secs(10)),
            api_key: None,
            rbac_file: None,
            audit_log: None,
            max_loaded_models: 2,
            num_parallel: 256,
            max_http_workers: 64,
            max_pending_connections: 1024,
            max_queue_depth: 512,
        };
        let srv_handle = std::thread::spawn(move || {
            let _ = serve_on_listener_optional(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                cfg,
                shutdown_srv,
            );
        });

        // Wait until listener responds on /health before launching 1,000 concurrent connections.
        for _ in 0..40 {
            if let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(50)) {
                let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                let mut buf = String::new();
                let _ = s.read_to_string(&mut buf);
                if buf.starts_with("HTTP/1.1 200") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        const TOTAL: usize = 1000;
        let barrier = Arc::new(std::sync::Barrier::new(TOTAL));
        let ok_200 = Arc::new(AtomicUsize::new(0));
        let backpressure_503 = Arc::new(AtomicUsize::new(0));
        let transport_err = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..TOTAL {
                let b = Arc::clone(&barrier);
                let ok_c = Arc::clone(&ok_200);
                let rj_c = Arc::clone(&backpressure_503);
                let er_c = Arc::clone(&transport_err);
                scope.spawn(move || {
                    b.wait();
                    let mut resp = String::new();
                    let mut connected = false;
                    for attempt in 0..6 {
                        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
                            if stream
                                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                                .is_ok()
                                && stream.read_to_string(&mut resp).is_ok()
                                && !resp.is_empty()
                            {
                                connected = true;
                                break;
                            }
                        }
                        if attempt < 5 {
                            std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
                        }
                    }
                    if !connected {
                        er_c.fetch_add(1, Ordering::Relaxed);
                    } else if resp.starts_with("HTTP/1.1 200") {
                        ok_c.fetch_add(1, Ordering::Relaxed);
                    } else if resp.starts_with("HTTP/1.1 503") {
                        rj_c.fetch_add(1, Ordering::Relaxed);
                    } else {
                        er_c.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });

        let c_ok = ok_200.load(Ordering::Relaxed);
        let c_503 = backpressure_503.load(Ordering::Relaxed);
        let c_err = transport_err.load(Ordering::Relaxed);
        assert_eq!(c_err, 0, "unexpected transport errors during 1000-conn burst");
        assert_eq!(c_ok + c_503, TOTAL, "ok={c_ok} 503={c_503} err={c_err}");

        // Verify post-burst health and bounded HTTP pool metrics (peak <= max_http_workers = 64, active == 0).
        std::thread::sleep(Duration::from_millis(50));
        let mut s = TcpStream::connect(addr).expect("post-burst /v1/admin/governance");
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        s.write_all(b"GET /v1/admin/governance HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut gov = String::new();
        s.read_to_string(&mut gov).unwrap();
        assert!(gov.starts_with("HTTP/1.1 200"), "gov={gov}");
        let json_part = gov.split("\r\n\r\n").nth(1).unwrap_or("");
        let parsed = parse_json(json_part).expect("valid governance JSON");
        let peak_workers = parsed
            .get("http_pool")
            .and_then(|hp| hp.get("peak_active_workers"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(999);
        let active_workers = parsed
            .get("http_pool")
            .and_then(|hp| hp.get("active_workers"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(999);
        let num_parallel = parsed
            .get("pool")
            .and_then(|p| p.get("num_parallel"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        assert!(
            (1..=64).contains(&peak_workers),
            "bounded worker pool exceeded 64 threads: peak={peak_workers}"
        );
        assert!(active_workers <= 1, "expected <= 1 active worker (this governance request), got {active_workers}");
        assert_eq!(num_parallel, 256);
        eprintln!(
            "[1000-conn HTTP bounded pool] ok_200={c_ok}, backpressure_503={c_503}, peak_workers={peak_workers}/64, num_parallel={num_parallel}"
        );

        shutdown.store(true, Ordering::Relaxed);
        let _ = srv_handle.join();
    }

    #[test]
    fn parses_multipart_form_data_binary_audio_field_cleanly() {
        let ct = "multipart/form-data; boundary=----CipanionBoundary123";
        let mut raw = Vec::new();
        raw.extend_from_slice(b"------CipanionBoundary123\r\n");
        raw.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"mic.wav\"\r\n",
        );
        raw.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        raw.extend_from_slice(b"RIFF\x24\x00\x00\x00WAVE\xFF\x00\xFE");
        raw.extend_from_slice(b"\r\n------CipanionBoundary123\r\n");
        raw.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\r\n\r\n");
        raw.extend_from_slice(b"ms\r\n------CipanionBoundary123--\r\n");

        let fields = parse_multipart_form_data(ct, &raw).unwrap();
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "file");
        assert_eq!(fields[0].filename.as_deref(), Some("mic.wav"));
        assert_eq!(fields[0].data, b"RIFF\x24\x00\x00\x00WAVE\xFF\x00\xFE");
        assert_eq!(fields[1].name, "language");
        assert_eq!(fields[1].data, b"ms");
    }

    #[test]
    fn rag_corpus_identity_anchor_handles_cross_lingual_and_rejects_unrelated_noise() {
        let web_hits = || {
            vec![
                crate::rag::RagHit {
                    doc_id: "doc_1".to_owned(),
                    project_id: "proj_1".to_owned(),
                    filename: "TapirusDB.md".to_owned(),
                    rel_path: "https://tapirusdb.com".to_owned(),
                    section_title: "TapirusDB Overview".to_owned(),
                    chunk_index: 0,
                    content: "TapirusDB is an embedded Rust database engine.".to_owned(),
                    score: 0.077,
                    lexical_score: 0.37,
                    semantic_score: 0.0,
                },
                crate::rag::RagHit {
                    doc_id: "doc_2".to_owned(),
                    project_id: "proj_1".to_owned(),
                    filename: "GitHub-TapirusDB.md".to_owned(),
                    rel_path: "https://github.com/tapiruslab/TapirusDB".to_owned(),
                    section_title: "About".to_owned(),
                    chunk_index: 0,
                    content: "Open-source Rust repository on GitHub.".to_owned(),
                    score: 0.070,
                    lexical_score: 0.36,
                    semantic_score: 0.0,
                },
            ]
        };

        let mut malay_hits = web_hits();
        assert!(verify_and_prune_rag_hits(
            "sila baca laman web tapirusdb dan github yg sy bg as grounding tu",
            None,
            &[],
            false,
            Some("Pasal cipanion"),
            &mut malay_hits,
        ));
        assert_eq!(malay_hits.len(), 2);

        let mut arabic_hits = web_hits();
        assert!(verify_and_prune_rag_hits(
            "اقرأ موقع tapirusdb الذي أرسلته",
            None,
            &[],
            false,
            Some("Pasal cipanion"),
            &mut arabic_hits,
        ));
        assert!(!arabic_hits.is_empty());

        let mut oos_hits = vec![crate::rag::RagHit {
            doc_id: "doc_policy".to_owned(),
            project_id: "proj_test".to_owned(),
            filename: "polisi_cuti.md".to_owned(),
            rel_path: "docs/polisi_cuti.md".to_owned(),
            section_title: "Polisi Cuti".to_owned(),
            chunk_index: 0,
            content: "Polisi cuti tahunan pekerja membenarkan 14 hari setahun.".to_owned(),
            score: 0.04,
            lexical_score: 1.8,
            semantic_score: 0.0,
        }];
        assert!(!verify_and_prune_rag_hits(
            "polisi makan zirafah",
            None,
            &[],
            false,
            Some("Test"),
            &mut oos_hits,
        ));
        assert!(oos_hits.is_empty());
    }
}
