//! Zero-dependency OpenAI-compatible HTTP/1.1 inference server (`GET /`, `GET /api/status`,
//! `POST /api/cache/clear`, `GET /api/models/local`, `POST /api/models/load`,
//! `POST /api/models/unload`, `POST /api/models/download`, `GET /metrics`, `GET /v1/models`,
//! `POST /v1/completions`, `POST /v1/chat/completions`, with SSE `stream: true`) and embedded
//! Cipanion Studio Web UI.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cipanion_compute::SimdIsa;
use cipanion_scheduler::{HardwareProfile, MemoryTier};

use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::model_hub::{
    CURATED_MODELS, DownloadManager, format_models_hub_json, models_dir,
};
use crate::sampler::SamplingParams;
use crate::session::{CipanionRuntime, GenerationParams, RuntimeConfig, RuntimeProfile};
use crate::tokenizer::{ChatRole, MultimodalMessage};
use crate::webui::INDEX_HTML;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 24 * 1024 * 1024;

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

/// Single persisted memory entry managed by a Studio-only memory backend (e.g., TapirusDB).
#[derive(Debug, Clone)]
pub struct StudioMemoryItem {
    pub id: u64,
    pub content: String,
    pub importance: f32,
    pub score: Option<f32>,
    pub tags: Vec<String>,
    pub created_at: u64,
}

/// Optional Studio-only persistent long-term memory backend (leaves `/v1/*` OpenAI APIs stateless).
pub trait StudioMemoryBackend: Send + Sync {
    fn backend_name(&self) -> &str;
    fn storage_path(&self) -> &str;
    fn list(&self) -> Result<Vec<StudioMemoryItem>>;
    fn remember(&self, content: &str, importance: f32, tags: &[String]) -> Result<u64>;
    fn recall(&self, query: &str, limit: usize) -> Result<Vec<StudioMemoryItem>>;
    fn forget(&self, id: u64) -> Result<bool>;
}

/// Configuration for the local OpenAI-compatible HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub read_timeout: Option<Duration>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 11434,
            read_timeout: Some(Duration::from_secs(30)),
        }
    }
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
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    serve_on_listener_optional(
        listener,
        Arc::new(Mutex::new(runtime)),
        default_profile,
        config,
        shutdown,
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
            let st = format_standby_status_inner(&hw, RuntimeProfile::Balanced);
            (hw, RuntimeProfile::Balanced, st, "cipanion_up 1\n".to_owned())
        });

    let shared = Arc::new(ServerShared {
        slot: RuntimeSlot::Fixed(runtime),
        host_hw,
        active_profile: Mutex::new(profile),
        downloader: DownloadManager::new(),
        memory: None,
        generating: AtomicBool::new(false),
        cached_status_inner: Mutex::new(initial_status),
        cached_metrics: Mutex::new(initial_metrics),
    });

    run_accept_loop(listener, shared, config, shutdown)
}

/// Runs the HTTP accept loop with a hot-swappable / optional [`CipanionRuntime`] slot.
pub fn serve_on_listener_optional(
    listener: TcpListener,
    runtime: Arc<Mutex<Option<CipanionRuntime>>>,
    default_profile: RuntimeProfile,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    serve_on_listener_optional_with_memory(
        listener,
        runtime,
        default_profile,
        config,
        shutdown,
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

    let shared = Arc::new(ServerShared {
        slot: RuntimeSlot::Optional(runtime),
        host_hw,
        active_profile: Mutex::new(profile),
        downloader: DownloadManager::new(),
        memory,
        generating: AtomicBool::new(false),
        cached_status_inner: Mutex::new(initial_status),
        cached_metrics: Mutex::new(initial_metrics),
    });

    run_accept_loop(listener, shared, config, shutdown)
}

fn run_accept_loop(
    listener: TcpListener,
    shared: Arc<ServerShared>,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    listener.set_nonblocking(true)?;

    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(config.read_timeout);
                let shared_clone = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let _ = handle_connection(stream, &shared_clone);
                });
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(RuntimeError::Io(e)),
        }
    }

    Ok(())
}

enum RuntimeSlot {
    Fixed(Arc<Mutex<CipanionRuntime>>),
    Optional(Arc<Mutex<Option<CipanionRuntime>>>),
}

struct ServerShared {
    slot: RuntimeSlot,
    host_hw: HardwareProfile,
    active_profile: Mutex<RuntimeProfile>,
    downloader: DownloadManager,
    memory: Option<Arc<dyn StudioMemoryBackend>>,
    generating: AtomicBool,
    cached_status_inner: Mutex<String>,
    cached_metrics: Mutex<String>,
}

impl ServerShared {
    fn current_profile(&self) -> RuntimeProfile {
        self.active_profile
            .lock()
            .map(|p| *p)
            .unwrap_or(RuntimeProfile::Balanced)
    }

    /// Attempts a non-blocking read of the active runtime.
    /// Returns `Err(())` if the lock is currently held by generation, `Ok(None)` if no model is loaded.
    fn try_with_runtime<F, R>(&self, f: F) -> std::result::Result<Option<R>, ()>
    where
        F: FnOnce(&CipanionRuntime) -> R,
    {
        match &self.slot {
            RuntimeSlot::Fixed(m) => m.try_lock().map(|g| Some(f(&g))).map_err(|_| ()),
            RuntimeSlot::Optional(m) => m
                .try_lock()
                .map(|g| g.as_ref().map(f))
                .map_err(|_| ()),
        }
    }

    /// Acquires a blocking mutable lock on the active runtime.
    /// Returns `Ok(None)` if in standby mode with no model loaded.
    fn with_runtime_mut<F, R>(&self, f: F) -> Result<Option<R>>
    where
        F: FnOnce(&mut CipanionRuntime) -> R,
    {
        match &self.slot {
            RuntimeSlot::Fixed(m) => {
                let mut g = m
                    .lock()
                    .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
                Ok(Some(f(&mut g)))
            }
            RuntimeSlot::Optional(m) => {
                let mut g = m
                    .lock()
                    .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
                Ok(g.as_mut().map(f))
            }
        }
    }

    fn install_runtime(&self, new_rt: CipanionRuntime) -> Result<()> {
        let profile = new_rt.profile();
        let fresh_status = format_status_inner(&new_rt);
        let fresh_metrics = format_prometheus_metrics(&new_rt, false);
        match &self.slot {
            RuntimeSlot::Fixed(m) => {
                let mut g = m
                    .lock()
                    .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
                *g = new_rt;
            }
            RuntimeSlot::Optional(m) => {
                let mut g = m
                    .lock()
                    .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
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
        Ok(())
    }

    fn unload_runtime(&self) -> Result<bool> {
        let prof = self.current_profile();
        let unloaded = match &self.slot {
            RuntimeSlot::Fixed(m) => {
                let mut g = m
                    .lock()
                    .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
                g.clear_kv_cache();
                if let Ok(mut slot) = self.cached_status_inner.lock() {
                    *slot = format_status_inner(&g);
                }
                false
            }
            RuntimeSlot::Optional(m) => {
                let mut g = m
                    .lock()
                    .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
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

struct BusyGuard<'a>(&'a AtomicBool);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

fn handle_connection(mut stream: TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(RuntimeError::Http(msg)) => {
            write_json_response(
                &mut stream,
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
            Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
            Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
            Content-Length: 0\r\n\
            Connection: close\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        let _ = stream.flush();
        return Ok(());
    }

    match (req.method.as_str(), path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_html_response(&mut stream, 200, "OK", INDEX_HTML)?;
        }
        ("GET", "/health") => {
            write_json_response(
                &mut stream,
                200,
                "OK",
                r#"{"status":"ok","engine":"cipanion"}"#,
            )?;
        }
        ("GET", "/metrics") => {
            let is_gen = shared.generating.load(Ordering::Relaxed);
            let body = match shared.try_with_runtime(|rt| format_prometheus_metrics(rt, is_gen)) {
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
            write_text_response(
                &mut stream,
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
            write_json_response(&mut stream, 200, "OK", &body)?;
        }
        ("GET", "/api/models/local") => {
            let body = format_models_hub_json(&shared.host_hw, &shared.downloader);
            write_json_response(&mut stream, 200, "OK", &body)?;
        }
        ("POST", "/api/models/load") => {
            handle_model_load(&mut stream, shared, &req.body)?;
        }
        ("POST", "/api/models/unload") => {
            let _ = shared.unload_runtime()?;
            write_json_response(&mut stream, 200, "OK", r#"{"ok":true,"loaded":false}"#)?;
        }
        ("POST", "/api/models/download") => {
            handle_model_download(&mut stream, shared, &req.body)?;
        }
        ("GET", "/api/studio/memory") => {
            handle_studio_memory_list(&mut stream, shared)?;
        }
        ("POST", "/api/studio/memory") => {
            handle_studio_memory_add(&mut stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/memory/recall") => {
            handle_studio_memory_recall(&mut stream, shared, &req.body)?;
        }
        ("POST", "/api/studio/memory/delete") => {
            handle_studio_memory_delete(&mut stream, shared, &req.body)?;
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
            write_json_response(&mut stream, 200, "OK", r#"{"ok":true,"cached_tokens":0}"#)?;
        }
        ("GET", "/v1/models") => {
            let model_opt = shared.with_runtime_mut(|rt| rt.model_id().to_owned())?;
            let created = unix_timestamp();
            let body = if let Some(model_id) = model_opt {
                format!(
                    r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"cipanion"}}]}}"#,
                    json_string(&model_id),
                    created
                )
            } else {
                r#"{"object":"list","data":[]}"#.to_owned()
            };
            write_json_response(&mut stream, 200, "OK", &body)?;
        }
        ("POST", "/v1/completions") => {
            if let Err(err) = handle_completions(&mut stream, shared, &req.body) {
                let _ = write_json_response(
                    &mut stream,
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
            if let Err(err) = handle_chat_completions(&mut stream, shared, &req.body) {
                let _ = write_json_response(
                    &mut stream,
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
            if let Err(err) = handle_embeddings(&mut stream, shared, &req.body) {
                let _ = write_json_response(
                    &mut stream,
                    500,
                    "Internal Server Error",
                    &format!(
                        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
                        json_string(&err.to_string())
                    ),
                );
            }
        }
        _ => {
            write_json_response(
                &mut stream,
                404,
                "Not Found",
                r#"{"error":{"message":"endpoint not found","type":"invalid_request_error"}}"#,
            )?;
        }
    }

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

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let gen_params = parse_generation_params(&json);

    let req_id = format!("cmpl-cipanion-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
    let created = unix_timestamp();

    shared.generating.store(true, Ordering::Relaxed);
    let _busy = BusyGuard(&shared.generating);

    let ran = shared.with_runtime_mut(|guard| -> Result<(String, String)> {
        let model_id = guard.model_id().to_owned();
        if is_stream {
            write_sse_headers(stream)?;
            let model_json = json_string(&model_id);
            let id_json = json_string(&req_id);

            let stats = guard.generate(prompt, &gen_params, |tok| {
                let chunk = format!(
                    "data: {{\"id\":{id_json},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"text\":{},\"index\":0,\"finish_reason\":null}}]}}\n\n",
                    json_string(&tok.text)
                );
                stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
            })?;

            let done_chunk = format!(
                "data: {{\"id\":{id_json},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
                json_string(stats.stop_reason.as_openai_reason())
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        } else {
            let stats = guard.generate(prompt, &gen_params, |_| true)?;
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

    let mut messages = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role_str = item.get("role").and_then(JsonValue::as_str).unwrap_or("user");
        let (content, images) = parse_message_content(item.get("content"));
        messages.push(MultimodalMessage {
            role: ChatRole::parse(role_str),
            content,
            images,
        });
    }
    if messages.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"`messages` array cannot be empty","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }

    let is_stream = json
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let gen_params = parse_generation_params(&json);

    let req_id = format!(
        "chatcmpl-cipanion-{}",
        REQUEST_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();

    shared.generating.store(true, Ordering::Relaxed);
    let _busy = BusyGuard(&shared.generating);

    let has_images = messages.iter().any(|m| !m.images.is_empty());
    let ran = shared.with_runtime_mut(|guard| -> Result<(String, String)> {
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

            let stats = guard.generate_multimodal_chat(&messages, &gen_params, |tok| {
                let chunk = format!(
                    "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                    json_string(&tok.text)
                );
                stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
            })?;

            let prefill_tps = safe_f64(stats.prefill_tok_per_sec());
            let decode_tps = safe_f64(stats.decode_tok_per_sec());
            let ttft_ms = safe_f64(stats.prefill_duration.as_secs_f64() * 1000.0);
            let done_chunk = format!(
                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"cipanion\":{{\"prompt_tokens\":{},\"prefix_cache_tokens\":{},\"generated_tokens\":{},\"prefill_tok_per_sec\":{prefill_tps:.2},\"decode_tok_per_sec\":{decode_tps:.2},\"ttft_ms\":{ttft_ms:.2},\"nvme_bytes_read\":{},\"moe_cache_hits\":{},\"moe_cache_misses\":{}}}}}\n\ndata: [DONE]\n\n",
                json_string(stats.stop_reason.as_openai_reason()),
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
            let resp_body = format!(
                r#"{{"id":{},"object":"chat.completion","created":{},"model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}}},"finish_reason":{}}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}"#,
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

    shared.generating.store(true, Ordering::Relaxed);
    let _busy = BusyGuard(&shared.generating);

    type EmbeddingBatch = (String, Vec<(Vec<f32>, usize)>);
    let ran = shared.with_runtime_mut(|guard| -> Result<EmbeddingBatch> {
        let model_id = guard.model_id().to_owned();
        let mut results = Vec::with_capacity(inputs.len());
        for text in &inputs {
            results.push(guard.embed(text)?);
        }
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

    match CipanionRuntime::open(path_str, cfg) {
        Ok(new_rt) => {
            let model_id = new_rt.model_id().to_owned();
            let strategy = new_rt.execution_plan().strategy.to_string();
            let vision_ready = new_rt.has_vision();
            shared.install_runtime(new_rt)?;
            let resp = format!(
                r#"{{"ok":true,"loaded":true,"model_id":{},"profile":{},"strategy":{},"vision_ready":{vision_ready}}}"#,
                json_string(&model_id),
                json_string(profile.as_str()),
                json_string(&strategy),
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

    let (model_id, filename, url, size_bytes, companion) = if let Some(id) = json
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
            (Some(mm_file), Some(mm_url)) => Some((mm_file, mm_url, cat.mmproj_size_bytes)),
            _ => None,
        };
        (cat.id, cat.filename, cat.url, cat.size_bytes, comp)
    } else if let (Some(url), Some(filename)) = (
        json.get("url").and_then(JsonValue::as_str),
        json.get("filename").and_then(JsonValue::as_str),
    ) {
        ("custom", filename, url, 0, None)
    } else {
        write_json_response(
            stream,
            400,
            "Bad Request",
            r#"{"error":{"message":"provide either catalog `id` or (`url` and `filename`)","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    };

    match shared
        .downloader
        .start_download_pair(model_id, filename, url, size_bytes, companion)
    {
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
            format!(
                r#"{{"id":{},"content":{},"importance":{:.2},"score":{score_json},"tags":[{tags_json}],"created_at":{}}}"#,
                m.id,
                json_string(&m.content),
                m.importance,
                m.created_at,
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn handle_studio_memory_list(stream: &mut TcpStream, shared: &Arc<ServerShared>) -> Result<()> {
    let Some(ref mem) = shared.memory else {
        write_json_response(
            stream,
            200,
            "OK",
            r#"{"available":false,"backend":"","path":"","count":0,"memories":[]}"#,
        )?;
        return Ok(());
    };
    match mem.list() {
        Ok(items) => {
            let body = format!(
                r#"{{"available":true,"backend":{},"path":{},"count":{},"memories":[{}]}}"#,
                json_string(mem.backend_name()),
                json_string(mem.storage_path()),
                items.len(),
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
            r#"{"error":{"message":"Studio TapirusDB memory is only active in Cipanion Studio Desktop","type":"memory_unavailable"}}"#,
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
        .unwrap_or(0.75);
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
    let limit = json
        .get("limit")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(5);

    match mem.recall(query, limit) {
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
    if let Some(seed) = json.get("seed").and_then(JsonValue::as_u64) {
        sampling.seed = seed;
    }

    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonValue::as_u64)
        .map(|n| n as usize)
        .unwrap_or(128)
        .clamp(1, 32_768);

    let mut stop_sequences = Vec::new();
    if let Some(stop_val) = json.get("stop") {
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

    let json_mode = json
        .get("response_format")
        .and_then(|rf| rf.get("type"))
        .and_then(JsonValue::as_str)
        .is_some_and(|t| t == "json_object");

    GenerationParams {
        max_tokens,
        sampling,
        stop_sequences,
        add_bos: None,
        json_mode,
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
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
    for line in lines {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = val
                .trim()
                .parse::<usize>()
                .map_err(|_| RuntimeError::Http("invalid Content-Length header".to_owned()))?;
        }
    }
    if content_length > MAX_BODY_BYTES {
        return Err(RuntimeError::Http("request body exceeds 24 MiB limit".to_owned()));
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

    let body = String::from_utf8(body_bytes)
        .map_err(|_| RuntimeError::Http("request body is not valid UTF-8".to_owned()))?;

    Ok(HttpRequest { method, path, body })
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
        format!(
            r#"{{"active":true,"device_name":{},"vram_total_bytes":{},"vram_cache_hits":{},"vram_cache_misses":{},"vram_cache_bytes":{}}}"#,
            json_string(cuda.device_name()),
            cuda.vram_total_bytes(),
            hits,
            misses,
            cache_bytes
        )
    } else {
        r#"{"active":false,"device_name":"","vram_total_bytes":0,"vram_cache_hits":0,"vram_cache_misses":0,"vram_cache_bytes":0}"#.to_owned()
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

    let warnings_json = plan
        .warnings
        .iter()
        .map(|w| json_string(w))
        .collect::<Vec<_>>()
        .join(",");

    let vision_ready = rt.has_vision();
    let vision_proj = rt
        .vision_meta()
        .map(|v| format!("{} ({} • {}px)", v.name, v.kind.as_str(), v.image_size))
        .unwrap_or_default();

    format!(
        r#""loaded":true,"engine":"cipanion","version":{},"profile":{},"models_dir":{},"model":{{"id":{},"path":{},"architecture":{},"layers":{},"max_seq_len":{},"cached_tokens":{},"kv_cache_bytes":{},"keep_layers_warm":{},"tied_embeddings":{},"vision_ready":{vision_ready},"vision_projector":{}}},"plan":{{"strategy":{},"vram_layers":{},"ram_layers":{},"nvme_layers":{},"vram_used_bytes":{},"ram_used_bytes":{},"usable_vram_bytes":{},"usable_ram_bytes":{},"nvme_stream_bytes_per_token":{},"vram_ring_slots":{},"moe_cache_budget_bytes":{},"warnings":[{}]}},"hardware":{{"cpu_cores":{},"num_threads":{},"simd_isa":{},"ram_total_bytes":{},"ram_available_bytes":{},"cuda":{},"vulkan":{}}},"telemetry":{{"matvec_calls":{},"gflops":{gflops:.2},"nvme_bytes_read":{},"layers_loaded":{},"warm_hits":{}}}"#,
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
        rt.keep_layers_warm(),
        rt.tied_embeddings(),
        json_string(&vision_proj),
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
        engine.num_threads(),
        json_string(&engine.simd_isa().to_string()),
        hw.ram_total_bytes,
        hw.ram_available_bytes,
        cuda_json,
        vulkan_json,
        ct.matvec_calls,
        st.total_bytes_read,
        st.layers_loaded,
        st.warm_hits,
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
         cipanion_vram_cache_bytes {vram_bytes}\n",
        u8::from(generating),
        ct.matvec_calls,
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
    let header = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_html_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    body: &str,
) -> io::Result<()> {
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
    let resp = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let headers = "HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream\r\n\
        Cache-Control: no-cache\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
