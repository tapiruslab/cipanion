//! Multi-GPU Cluster Router (Prefix-Aware Least-Connections Streaming Proxy),
//! Multi-Replica GPU Supervisor (`cipanion cluster`), and 1,000+ Concurrent HTTP/LLM
//! Stress Benchmark (`cipanion stress`).

use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{Result, RuntimeError};
use crate::json::json_string;

/// Configuration for [`ClusterRouter`].
#[derive(Debug, Clone)]
pub struct ClusterRouterConfig {
    pub host: String,
    pub port: u16,
    /// Replica endpoints in `host:port` or `http://host:port` form.
    pub backends: Vec<String>,
    /// Bounded HTTP worker threads for incoming proxy connections.
    pub max_http_workers: usize,
    /// Maximum queued accepted connections before returning `503 Service Unavailable`.
    pub max_pending_connections: usize,
    /// Interval between background `/health` probes per replica.
    pub health_interval_ms: u64,
    /// Per-backend TCP read timeout (long enough for SSE streaming generations).
    pub backend_timeout_ms: u64,
    /// Slack above minimum active load allowed to keep prefix KV-cache affinity on the same GPU replica.
    pub prefix_affinity_slack: usize,
}

impl Default for ClusterRouterConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 11434,
            backends: Vec::new(),
            max_http_workers: 256,
            max_pending_connections: 2048,
            health_interval_ms: 2000,
            backend_timeout_ms: 120_000,
            prefix_affinity_slack: 2,
        }
    }
}

/// Live per-replica routing and latency metrics.
pub struct ReplicaBackend {
    pub url: String,
    pub addr_str: String,
    pub healthy: AtomicBool,
    pub active_requests: AtomicUsize,
    pub total_requests: AtomicU64,
    pub failed_requests: AtomicU64,
    pub total_latency_us: AtomicU64,
}

impl ReplicaBackend {
    fn new(raw: &str) -> Self {
        let trimmed = raw.trim().trim_end_matches('/');
        let addr_str = trimmed
            .strip_prefix("http://")
            .or_else(|| trimmed.strip_prefix("https://"))
            .unwrap_or(trimmed)
            .split('/')
            .next()
            .unwrap_or(trimmed)
            .to_owned();
        let url = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            trimmed.to_owned()
        } else {
            format!("http://{addr_str}")
        };
        Self {
            url,
            addr_str,
            healthy: AtomicBool::new(true),
            active_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            failed_requests: AtomicU64::new(0),
            total_latency_us: AtomicU64::new(0),
        }
    }
}

struct ActiveReplicaGuard<'a> {
    backend: &'a ReplicaBackend,
    started: Instant,
}

impl Drop for ActiveReplicaGuard<'_> {
    fn drop(&mut self) {
        self.backend.active_requests.fetch_sub(1, Ordering::Relaxed);
        let us = self.started.elapsed().as_micros() as u64;
        self.backend
            .total_latency_us
            .fetch_add(us, Ordering::Relaxed);
    }
}

/// Shared router telemetry exposed via `GET /v1/cluster/status`.
#[derive(Default)]
pub struct ClusterTelemetry {
    pub spawned_workers: AtomicUsize,
    pub active_workers: AtomicUsize,
    pub peak_active_workers: AtomicUsize,
    pub queued_connections: AtomicUsize,
    pub total_proxied: AtomicU64,
    pub prefix_affinity_hits: AtomicU64,
    pub rejected_503: AtomicU64,
}

impl ClusterTelemetry {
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

/// Zero-dependency Prefix-Aware Least-Connections streaming HTTP cluster router.
pub struct ClusterRouter {
    backends: Vec<Arc<ReplicaBackend>>,
    prefix_map: Mutex<HashMap<u64, usize>>,
    rr_cursor: AtomicUsize,
    prefix_affinity_slack: usize,
    backend_timeout: Duration,
    pub telemetry: Arc<ClusterTelemetry>,
}

impl ClusterRouter {
    pub fn new(config: &ClusterRouterConfig) -> Result<Arc<Self>> {
        if config.backends.is_empty() {
            return Err(RuntimeError::InvalidConfig(
                "ClusterRouter requires at least 1 backend endpoint",
            ));
        }
        let backends: Vec<Arc<ReplicaBackend>> = config
            .backends
            .iter()
            .map(|b| Arc::new(ReplicaBackend::new(b)))
            .collect();
        Ok(Arc::new(Self {
            backends,
            prefix_map: Mutex::new(HashMap::new()),
            rr_cursor: AtomicUsize::new(0),
            prefix_affinity_slack: config.prefix_affinity_slack,
            backend_timeout: Duration::from_millis(config.backend_timeout_ms.max(1000)),
            telemetry: Arc::new(ClusterTelemetry::default()),
        }))
    }

    pub fn backends(&self) -> &[Arc<ReplicaBackend>] {
        &self.backends
    }

    /// Computes a deterministic prefix hash over the prompt/messages region of a JSON request body
    /// so repeated multi-turn sessions or shared system prompts stick to the replica holding their KV prefix.
    pub fn extract_prefix_hash(body: &[u8]) -> Option<u64> {
        if body.is_empty() {
            return None;
        }
        let s = std::str::from_utf8(body).ok()?;
        let start = s
            .find("\"messages\"")
            .or_else(|| s.find("\"prompt\""))
            .or_else(|| s.find("\"system\""))
            .unwrap_or(0);
        let slice = &s.as_bytes()[start..body.len().min(start + 256)];
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in slice {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Some(hash)
    }

    /// Selects a healthy backend index using Prefix-Aware Least-Connections + round-robin tie-breaking.
    pub fn select_backend(&self, prefix_hash: Option<u64>, exclude_idx: Option<usize>) -> Option<usize> {
        let n = self.backends.len();
        if n == 0 {
            return None;
        }
        let mut min_active = usize::MAX;
        for (i, b) in self.backends.iter().enumerate() {
            if Some(i) == exclude_idx {
                continue;
            }
            if b.healthy.load(Ordering::Relaxed) {
                let act = b.active_requests.load(Ordering::Relaxed);
                if act < min_active {
                    min_active = act;
                }
            }
        }
        if min_active == usize::MAX {
            // If all backends are marked unhealthy, try any non-excluded replica as last-resort probe.
            if n == 1 && exclude_idx.is_none() {
                return Some(0);
            }
            return None;
        }

        if let Some(ph) = prefix_hash {
            if let Ok(pm) = self.prefix_map.lock()
                && let Some(&aff_idx) = pm.get(&ph)
                && Some(aff_idx) != exclude_idx
                && aff_idx < n
                && self.backends[aff_idx].healthy.load(Ordering::Relaxed)
                && self.backends[aff_idx].active_requests.load(Ordering::Relaxed)
                    <= min_active.saturating_add(self.prefix_affinity_slack)
            {
                self.telemetry
                    .prefix_affinity_hits
                    .fetch_add(1, Ordering::Relaxed);
                return Some(aff_idx);
            }
        }

        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % n;
        let mut chosen = None;
        let mut chosen_load = usize::MAX;
        for step in 0..n {
            let idx = (start + step) % n;
            if Some(idx) == exclude_idx {
                continue;
            }
            let b = &self.backends[idx];
            if !b.healthy.load(Ordering::Relaxed) {
                continue;
            }
            let load = b.active_requests.load(Ordering::Relaxed);
            if load < chosen_load {
                chosen_load = load;
                chosen = Some(idx);
                if load == min_active {
                    break;
                }
            }
        }
        if let (Some(ph), Some(idx)) = (prefix_hash, chosen)
            && let Ok(mut pm) = self.prefix_map.lock()
        {
            if pm.len() >= 4096 {
                pm.clear();
            }
            pm.insert(ph, idx);
        }
        chosen
    }

    pub fn format_status_json(&self) -> String {
        let mut replicas_json = String::from("[");
        let mut healthy_count = 0usize;
        for (i, b) in self.backends.iter().enumerate() {
            let h = b.healthy.load(Ordering::Relaxed);
            if h {
                healthy_count += 1;
            }
            let act = b.active_requests.load(Ordering::Relaxed);
            let tot = b.total_requests.load(Ordering::Relaxed);
            let fail = b.failed_requests.load(Ordering::Relaxed);
            let avg_ms = if tot > 0 {
                (b.total_latency_us.load(Ordering::Relaxed) as f64 / tot as f64) / 1000.0
            } else {
                0.0
            };
            if i > 0 {
                replicas_json.push(',');
            }
            replicas_json.push_str(&format!(
                r#"{{"url":{},"addr":{},"healthy":{h},"active_requests":{act},"total_requests":{tot},"failed_requests":{fail},"avg_latency_ms":{avg_ms:.2}}}"#,
                json_string(&b.url),
                json_string(&b.addr_str),
            ));
        }
        replicas_json.push(']');
        format!(
            r#"{{"status":"ok","engine":"cipanion-cluster","total_replicas":{},"healthy_replicas":{healthy_count},"total_proxied":{},"prefix_affinity_hits":{},"rejected_503":{},"http_workers":{{"active":{},"peak":{},"queued":{}}},"replicas":{replicas_json}}}"#,
            self.backends.len(),
            self.telemetry.total_proxied.load(Ordering::Relaxed),
            self.telemetry.prefix_affinity_hits.load(Ordering::Relaxed),
            self.telemetry.rejected_503.load(Ordering::Relaxed),
            self.telemetry.active_workers.load(Ordering::Relaxed),
            self.telemetry.peak_active_workers.load(Ordering::Relaxed),
            self.telemetry.queued_connections.load(Ordering::Relaxed),
        )
    }
}

struct RouterWorkerPool {
    queue: Mutex<VecDeque<TcpStream>>,
    cv: Condvar,
    shutdown: AtomicBool,
    max_workers: usize,
    max_pending: usize,
    router: Arc<ClusterRouter>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl RouterWorkerPool {
    fn new(
        max_workers: usize,
        max_pending: usize,
        router: Arc<ClusterRouter>,
    ) -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(VecDeque::with_capacity(max_pending.min(1024))),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            max_workers: max_workers.clamp(8, 1024),
            max_pending: max_pending.clamp(16, 8192),
            router,
            handles: Mutex::new(Vec::new()),
        })
    }

    fn spawn_worker(self: &Arc<Self>, id: usize) {
        let pool_ref = Arc::clone(self);
        let builder = std::thread::Builder::new()
            .name(format!("cipanion-cluster-{id}"))
            .stack_size(1024 * 1024);
        match builder.spawn(move || {
            loop {
                let stream_opt = {
                    let mut q = pool_ref.queue.lock().unwrap_or_else(|e| e.into_inner());
                    while q.is_empty() && !pool_ref.shutdown.load(Ordering::Relaxed) {
                        q = pool_ref.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                    let popped = q.pop_front();
                    pool_ref
                        .router
                        .telemetry
                        .queued_connections
                        .store(q.len(), Ordering::Relaxed);
                    popped
                };
                let Some(mut stream) = stream_opt else {
                    if pool_ref.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    continue;
                };
                let active_now = pool_ref
                    .router
                    .telemetry
                    .active_workers
                    .fetch_add(1, Ordering::Relaxed)
                    + 1;
                pool_ref.router.telemetry.record_peak(active_now);
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = proxy_http_connection(&mut stream, &pool_ref.router);
                }));
                pool_ref
                    .router
                    .telemetry
                    .active_workers
                    .fetch_sub(1, Ordering::Relaxed);
            }
        }) {
            Ok(h) => {
                if let Ok(mut hs) = self.handles.lock() {
                    hs.push(h);
                }
            }
            Err(_) => {
                self.router
                    .telemetry
                    .spawned_workers
                    .fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    fn submit(self: &Arc<Self>, mut stream: TcpStream) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_nodelay(true);
        let need_spawn = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= self.max_pending {
                drop(q);
                self.router
                    .telemetry
                    .rejected_503
                    .fetch_add(1, Ordering::Relaxed);
                let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));
                let _ = write_cluster_503(&mut stream, "Cluster router queue full; retry shortly");
                return;
            }
            q.push_back(stream);
            let qlen = q.len();
            self.router
                .telemetry
                .queued_connections
                .store(qlen, Ordering::Relaxed);
            let active = self.router.telemetry.active_workers.load(Ordering::Relaxed);
            let spawned = self.router.telemetry.spawned_workers.load(Ordering::Relaxed);
            if spawned < self.max_workers && active.saturating_add(qlen) > spawned {
                let prev = self
                    .router
                    .telemetry
                    .spawned_workers
                    .fetch_add(1, Ordering::Relaxed);
                if prev < self.max_workers {
                    Some(prev)
                } else {
                    self.router
                        .telemetry
                        .spawned_workers
                        .fetch_sub(1, Ordering::Relaxed);
                    None
                }
            } else {
                None
            }
        };
        if let Some(id) = need_spawn {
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

fn write_cluster_json(stream: &mut TcpStream, status: u16, reason: &str, body: &str) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Private-Network: true\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_cluster_503(stream: &mut TcpStream, msg: &str) -> io::Result<()> {
    let body = format!(
        r#"{{"error":{{"message":{},"type":"server_overloaded","code":"service_unavailable"}}}}"#,
        json_string(msg)
    );
    let header = format!(
        "HTTP/1.1 503 Service Unavailable\r\n\
         Retry-After: 1\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

struct ParsedRawRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_raw_http_request(stream: &mut TcpStream) -> io::Result<ParsedRawRequest> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 65_536 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "HTTP headers too large"));
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "client closed before headers"));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 headers"))?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_owned();
    let path = parts.next().unwrap_or("/").to_owned();

    let mut content_length = 0usize;
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim();
            let vt = v.trim();
            if kt.eq_ignore_ascii_case("content-length") {
                content_length = vt.parse::<usize>().unwrap_or(0).min(64 * 1024 * 1024);
            } else if !kt.eq_ignore_ascii_case("connection") {
                headers.push((kt.to_owned(), vt.to_owned()));
            }
        }
    }

    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        let need = (content_length - body.len()).min(chunk.len());
        let n = stream.read(&mut chunk[..need])?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    if body.len() > content_length {
        body.truncate(content_length);
    }

    Ok(ParsedRawRequest {
        method,
        path,
        headers,
        body,
    })
}

fn proxy_http_connection(stream: &mut TcpStream, router: &Arc<ClusterRouter>) -> io::Result<()> {
    let req = match read_raw_http_request(stream) {
        Ok(r) => r,
        Err(_) => return Ok(()),
    };
    let clean_path = req.path.split('?').next().unwrap_or(&req.path);
    if req.method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, HEAD, OPTIONS\r\n\
            Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n\
            Access-Control-Allow-Private-Network: true\r\n\
            Content-Length: 0\r\n\
            Connection: close\r\n\r\n";
        stream.write_all(resp.as_bytes())?;
        return stream.flush();
    }
    if req.method == "GET" && clean_path == "/health" {
        return write_cluster_json(stream, 200, "OK", &router.format_status_json());
    }
    if req.method == "GET" && clean_path == "/v1/cluster/status" {
        return write_cluster_json(stream, 200, "OK", &router.format_status_json());
    }

    let prefix_hash = ClusterRouter::extract_prefix_hash(&req.body);
    let mut attempted_idx: Option<usize> = None;

    for attempt in 0..2 {
        let Some(idx) = router.select_backend(prefix_hash, attempted_idx) else {
            router.telemetry.rejected_503.fetch_add(1, Ordering::Relaxed);
            return write_cluster_503(stream, "No healthy GPU replicas available; retry shortly");
        };
        let backend = &router.backends[idx];
        let mut upstream = match backend
            .addr_str
            .to_socket_addrs()
            .ok()
            .and_then(|mut it| it.next())
            .and_then(|sa| TcpStream::connect_timeout(&sa, Duration::from_secs(5)).ok())
        {
            Some(s) => s,
            None => {
                backend.healthy.store(false, Ordering::Relaxed);
                backend.failed_requests.fetch_add(1, Ordering::Relaxed);
                attempted_idx = Some(idx);
                let _ = attempt;
                continue;
            }
        };

        let _ = upstream.set_nodelay(true);
        let _ = upstream.set_read_timeout(Some(router.backend_timeout));
        backend.active_requests.fetch_add(1, Ordering::Relaxed);
        backend.total_requests.fetch_add(1, Ordering::Relaxed);
        let _guard = ActiveReplicaGuard {
            backend,
            started: Instant::now(),
        };

        let mut raw = format!("{} {} HTTP/1.1\r\n", req.method, req.path);
        let mut saw_host = false;
        for (k, v) in &req.headers {
            if k.eq_ignore_ascii_case("host") {
                saw_host = true;
            }
            raw.push_str(&format!("{k}: {v}\r\n"));
        }
        if !saw_host {
            raw.push_str(&format!("Host: {}\r\n", backend.addr_str));
        }
        raw.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", req.body.len()));

        if upstream.write_all(raw.as_bytes()).is_err()
            || (!req.body.is_empty() && upstream.write_all(&req.body).is_err())
            || upstream.flush().is_err()
        {
            backend.failed_requests.fetch_add(1, Ordering::Relaxed);
            attempted_idx = Some(idx);
            continue;
        }

        // Stream upstream response directly back to client so SSE tokens arrive zero-copy in real time.
        let mut io_buf = [0u8; 8192];
        let mut wrote_any = false;
        loop {
            match upstream.read(&mut io_buf) {
                Ok(0) => break,
                Ok(n) => {
                    if stream.write_all(&io_buf[..n]).is_err() || stream.flush().is_err() {
                        return Ok(());
                    }
                    wrote_any = true;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    if !wrote_any {
                        backend.failed_requests.fetch_add(1, Ordering::Relaxed);
                    }
                    break;
                }
            }
        }
        if wrote_any {
            router.telemetry.total_proxied.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        attempted_idx = Some(idx);
    }

    router.telemetry.rejected_503.fetch_add(1, Ordering::Relaxed);
    write_cluster_503(stream, "All upstream GPU replicas failed to respond")
}

/// Runs the cluster proxy accept loop on `listener` until `shutdown` becomes `true`.
pub fn serve_cluster_on_listener(
    listener: TcpListener,
    config: ClusterRouterConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    let router = ClusterRouter::new(&config)?;
    let pool = RouterWorkerPool::new(
        config.max_http_workers,
        config.max_pending_connections,
        Arc::clone(&router),
    );
    listener.set_nonblocking(true)?;

    // Background replica health checker thread.
    let hc_router = Arc::clone(&router);
    let hc_shutdown = Arc::clone(&shutdown);
    let hc_interval = Duration::from_millis(config.health_interval_ms.max(250));
    let hc_handle = std::thread::Builder::new()
        .name("cipanion-cluster-hc".to_owned())
        .spawn(move || {
            while !hc_shutdown.load(Ordering::Relaxed) {
                for b in hc_router.backends() {
                    let ok = b
                        .addr_str
                        .to_socket_addrs()
                        .ok()
                        .and_then(|mut it| it.next())
                        .and_then(|sa| TcpStream::connect_timeout(&sa, Duration::from_millis(800)).ok())
                        .and_then(|mut s| {
                            let _ = s.set_read_timeout(Some(Duration::from_millis(800)));
                            s.write_all(
                                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                            )
                            .ok()?;
                            let mut head = [0u8; 64];
                            let n = s.read(&mut head).ok()?;
                            let txt = std::str::from_utf8(&head[..n]).ok()?;
                            Some(txt.starts_with("HTTP/1.1 200") || txt.starts_with("HTTP/1.1 204"))
                        })
                        .unwrap_or(false);
                    b.healthy.store(ok, Ordering::Relaxed);
                }
                let mut slept = Duration::ZERO;
                while slept < hc_interval && !hc_shutdown.load(Ordering::Relaxed) {
                    let step = Duration::from_millis(100);
                    std::thread::sleep(step);
                    slept += step;
                }
            }
        })
        .ok();

    while !shutdown.load(Ordering::Relaxed) {
        let mut accepted = false;
        for _ in 0..128 {
            match listener.accept() {
                Ok((stream, _)) => {
                    accepted = true;
                    pool.submit(stream);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    pool.shutdown_and_join();
                    if let Some(h) = hc_handle {
                        let _ = h.join();
                    }
                    return Err(RuntimeError::Io(e));
                }
            }
        }
        if !accepted {
            std::thread::sleep(Duration::from_micros(500));
        }
    }

    pool.shutdown_and_join();
    if let Some(h) = hc_handle {
        let _ = h.join();
    }
    Ok(())
}

/// Manages local GPU-pinned `cipanion serve` replica processes behind [`ClusterRouter`].
pub struct ClusterSupervisor {
    children: Vec<Child>,
    pub backends: Vec<String>,
}

impl ClusterSupervisor {
    /// Spawns `replica_count` local `cipanion serve` processes pinned to slices of `gpu_ordinals`
    /// (`tp_size` GPUs per replica) on sequential ports starting at `first_backend_port`.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_replicas(
        exe_path: &std::path::Path,
        model_spec: Option<&str>,
        gpu_ordinals: &[i32],
        tp_size: usize,
        replica_count: usize,
        first_backend_port: u16,
        num_parallel: usize,
        max_workers: usize,
        profile: &str,
        api_key: Option<&str>,
    ) -> Result<Self> {
        let tp = tp_size.max(1);
        let replicas = replica_count.max(1);
        let mut children = Vec::with_capacity(replicas);
        let mut backends = Vec::with_capacity(replicas);

        for r in 0..replicas {
            let port = first_backend_port.saturating_add(r as u16);
            let mut cmd = Command::new(exe_path);
            cmd.arg("serve");
            if let Some(m) = model_spec {
                cmd.arg(m);
            }
            cmd.args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--parallel",
                &num_parallel.to_string(),
                "--max-workers",
                &max_workers.to_string(),
                "--profile",
                profile,
                "--tp-size",
                &tp.to_string(),
            ]);
            if let Some(k) = api_key {
                cmd.args(["--api-key", k]);
            }
            if !gpu_ordinals.is_empty() {
                let start = (r * tp) % gpu_ordinals.len();
                let mut group = Vec::with_capacity(tp);
                for j in 0..tp {
                    group.push(gpu_ordinals[(start + j) % gpu_ordinals.len()]);
                }
                let vis: Vec<String> = group.iter().map(ToString::to_string).collect();
                cmd.env("CUDA_VISIBLE_DEVICES", vis.join(","));
                if tp == 1 {
                    cmd.env("CIPANION_CUDA_DEVICE", group[0].to_string());
                } else {
                    cmd.env("CIPANION_TP_SIZE", tp.to_string());
                }
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit());
            let child = cmd.spawn().map_err(RuntimeError::Io)?;
            children.push(child);
            backends.push(format!("127.0.0.1:{port}"));
        }

        // Briefly wait for replica ports to start accepting TCP connections.
        for addr in &backends {
            if let Ok(mut addrs) = addr.to_socket_addrs()
                && let Some(sa) = addrs.next()
            {
                for _ in 0..50 {
                    if TcpStream::connect_timeout(&sa, Duration::from_millis(100)).is_ok() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }

        Ok(Self { children, backends })
    }
}

impl Drop for ClusterSupervisor {
    fn drop(&mut self) {
        for c in &mut self.children {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Configuration for [`run_http_stress_test`] (`cipanion stress`).
#[derive(Debug, Clone)]
pub struct StressConfig {
    pub base_url: String,
    pub concurrency: usize,
    pub total_requests: usize,
    pub endpoint: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub timeout_ms: u64,
    pub api_key: Option<String>,
}

impl Default for StressConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_owned(),
            concurrency: 1000,
            total_requests: 1000,
            endpoint: "/health".to_owned(),
            prompt: "Write one concise sentence about high-performance Rust inference.".to_owned(),
            max_tokens: 16,
            timeout_ms: 30_000,
            api_key: None,
        }
    }
}

/// Quantitative latency and throughput report from [`run_http_stress_test`].
#[derive(Debug, Clone, Default)]
pub struct StressReport {
    pub concurrency: usize,
    pub total_requests: usize,
    pub ok_200: usize,
    pub rejected_503: usize,
    pub other_http: usize,
    pub transport_errors: usize,
    pub total_completion_tokens: usize,
    pub total_duration_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub req_per_sec: f64,
    pub aggregate_tok_per_sec: f64,
}

fn parse_completion_tokens_from_http(resp: &str) -> usize {
    let mut tokens = 0usize;
    let key = "\"completion_tokens\":";
    let mut search_from = 0usize;
    while let Some(pos) = resp[search_from..].find(key) {
        let after = &resp[search_from + pos + key.len()..];
        let digits: String = after
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(v) = digits.parse::<usize>() {
            tokens = tokens.max(v);
        }
        search_from += pos + key.len();
    }
    if tokens == 0 && resp.contains("data: ") {
        tokens = resp.matches("\"content\":\"").count();
    }
    tokens
}

fn parse_host_port(base_url: &str) -> Result<(SocketAddr, String)> {
    let stripped = base_url
        .trim()
        .trim_end_matches('/')
        .strip_prefix("http://")
        .or_else(|| base_url.trim().trim_end_matches('/').strip_prefix("https://"))
        .unwrap_or(base_url.trim().trim_end_matches('/'));
    let host_port = stripped.split('/').next().unwrap_or(stripped);
    let addr = host_port
        .to_socket_addrs()
        .map_err(RuntimeError::Io)?
        .next()
        .ok_or_else(|| RuntimeError::Http(format!("unable to resolve `{host_port}`")))?;
    Ok((addr, host_port.to_owned()))
}

/// Executes a synchronized concurrent HTTP stress burst against `cfg.base_url`.
pub fn run_http_stress_test(cfg: &StressConfig) -> Result<StressReport> {
    let (addr, host_hdr) = parse_host_port(&cfg.base_url)?;
    let concurrency = cfg.concurrency.max(1);
    let total_requests = cfg.total_requests.max(concurrency);
    let endpoint = if cfg.endpoint.starts_with('/') {
        cfg.endpoint.clone()
    } else {
        format!("/{}", cfg.endpoint)
    };
    let is_get = endpoint == "/health" || endpoint == "/v1/models" || endpoint == "/v1/cluster/status";
    let body = if is_get {
        String::new()
    } else if endpoint.starts_with("/v1/completions") {
        format!(
            r#"{{"prompt":{},"max_tokens":{},"stream":false}}"#,
            json_string(&cfg.prompt),
            cfg.max_tokens.max(1),
        )
    } else {
        format!(
            r#"{{"model":"default","messages":[{{"role":"user","content":{}}}],"max_tokens":{},"stream":false}}"#,
            json_string(&cfg.prompt),
            cfg.max_tokens.max(1),
        )
    };
    let auth_hdr = cfg
        .api_key
        .as_deref()
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let method = if is_get { "GET" } else { "POST" };
    let raw_req = if is_get {
        format!("{method} {endpoint} HTTP/1.1\r\nHost: {host_hdr}\r\n{auth_hdr}Connection: close\r\n\r\n")
    } else {
        format!(
            "{method} {endpoint} HTTP/1.1\r\nHost: {host_hdr}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };

    let barrier = Arc::new(Barrier::new(concurrency));
    let req_bytes = Arc::new(raw_req.into_bytes());
    let next_idx = Arc::new(AtomicUsize::new(0));
    let timeout = Duration::from_millis(cfg.timeout_ms.max(1000));

    let latencies_us: Mutex<Vec<u64>> = Mutex::new(Vec::with_capacity(total_requests));
    let ok_200 = AtomicUsize::new(0);
    let rejected_503 = AtomicUsize::new(0);
    let other_http = AtomicUsize::new(0);
    let transport_errors = AtomicUsize::new(0);
    let total_tokens = AtomicUsize::new(0);

    let overall_start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..concurrency {
            let b = Arc::clone(&barrier);
            let req = Arc::clone(&req_bytes);
            let counter = Arc::clone(&next_idx);
            let ok_r = &ok_200;
            let rj_r = &rejected_503;
            let ot_r = &other_http;
            let er_r = &transport_errors;
            let tk_r = &total_tokens;
            let lat_r = &latencies_us;
            scope.spawn(move || {
                b.wait();
                loop {
                    let id = counter.fetch_add(1, Ordering::Relaxed);
                    if id >= total_requests {
                        break;
                    }
                    let req_t0 = Instant::now();
                    let mut resp = String::new();
                    let mut got_resp = false;
                    for attempt in 0..6 {
                        if let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
                            let _ = s.set_read_timeout(Some(timeout));
                            let _ = s.set_write_timeout(Some(timeout));
                            if s.write_all(&req).is_ok()
                                && s.read_to_string(&mut resp).is_ok()
                                && !resp.is_empty()
                            {
                                got_resp = true;
                                break;
                            }
                        }
                        if attempt < 5 {
                            std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
                        }
                    }
                    let us = req_t0.elapsed().as_micros() as u64;
                    if let Ok(mut lv) = lat_r.lock() {
                        lv.push(us);
                    }
                    if !got_resp {
                        er_r.fetch_add(1, Ordering::Relaxed);
                    } else if resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200") {
                        ok_r.fetch_add(1, Ordering::Relaxed);
                        tk_r.fetch_add(parse_completion_tokens_from_http(&resp), Ordering::Relaxed);
                    } else if resp.starts_with("HTTP/1.1 503") || resp.starts_with("HTTP/1.0 503") {
                        rj_r.fetch_add(1, Ordering::Relaxed);
                    } else {
                        ot_r.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });

    let total_secs = overall_start.elapsed().as_secs_f64().max(1e-6);
    let mut lats = latencies_us.into_inner().unwrap_or_else(|e| e.into_inner());
    lats.sort_unstable();
    let pct = |p: f64| -> f64 {
        if lats.is_empty() {
            return 0.0;
        }
        let idx = (((lats.len() - 1) as f64) * p).round() as usize;
        (lats[idx.min(lats.len() - 1)] as f64) / 1000.0
    };
    let ok = ok_200.load(Ordering::Relaxed);
    let toks = total_tokens.load(Ordering::Relaxed);

    Ok(StressReport {
        concurrency,
        total_requests,
        ok_200: ok,
        rejected_503: rejected_503.load(Ordering::Relaxed),
        other_http: other_http.load(Ordering::Relaxed),
        transport_errors: transport_errors.load(Ordering::Relaxed),
        total_completion_tokens: toks,
        total_duration_ms: total_secs * 1000.0,
        p50_ms: pct(0.50),
        p95_ms: pct(0.95),
        p99_ms: pct(0.99),
        max_ms: lats.last().copied().unwrap_or(0) as f64 / 1000.0,
        req_per_sec: (ok as f64) / total_secs,
        aggregate_tok_per_sec: (toks as f64) / total_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{JsonValue, parse_json};

    fn spawn_mock_gpu_replica(shutdown: Arc<AtomicBool>) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock replica");
        let addr = listener.local_addr().expect("local_addr");
        let pool_threads = 32usize;
        let sh = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            let _ = listener.set_nonblocking(true);
            let q = Arc::new((Mutex::new(VecDeque::<TcpStream>::new()), Condvar::new()));
            let mut workers = Vec::with_capacity(pool_threads);
            for _ in 0..pool_threads {
                let q_ref = Arc::clone(&q);
                let sh_w = Arc::clone(&sh);
                workers.push(std::thread::spawn(move || {
                    loop {
                        let s_opt = {
                            let (mtx, cv) = &*q_ref;
                            let mut g = mtx.lock().unwrap();
                            while g.is_empty() && !sh_w.load(Ordering::Relaxed) {
                                g = cv.wait(g).unwrap();
                            }
                            g.pop_front()
                        };
                        let Some(mut stream) = s_opt else {
                            if sh_w.load(Ordering::Relaxed) {
                                break;
                            }
                            continue;
                        };
                        if let Ok(req) = read_raw_http_request(&mut stream) {
                            let body = if req.path.starts_with("/health") {
                                r#"{"status":"ok"}"#.to_owned()
                            } else {
                                // Simulate brief inference step across batched replica.
                                std::thread::sleep(Duration::from_millis(2));
                                r#"{"id":"chatcmpl-mock","object":"chat.completion","model":"mock-70b","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":16,"total_tokens":28}}"#.to_owned()
                            };
                            let _ = write_cluster_json(&mut stream, 200, "OK", &body);
                        }
                    }
                }));
            }

            while !sh.load(Ordering::Relaxed) {
                let mut accepted = false;
                for _ in 0..64 {
                    match listener.accept() {
                        Ok((s, _)) => {
                            accepted = true;
                            let _ = s.set_nonblocking(false);
                            let (mtx, cv) = &*q;
                            mtx.lock().unwrap().push_back(s);
                            cv.notify_one();
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                        Err(_) => break,
                    }
                }
                if !accepted {
                    std::thread::sleep(Duration::from_micros(300));
                }
            }
            q.1.notify_all();
            for w in workers {
                let _ = w.join();
            }
        });
        (format!("127.0.0.1:{}", addr.port()), handle)
    }

    #[test]
    fn stress_test_1000_concurrent_cluster_router_multi_replica() {
        let rep_shutdown = Arc::new(AtomicBool::new(false));
        let mut backends = Vec::new();
        let mut rep_handles = Vec::new();
        for _ in 0..4 {
            let (addr, h) = spawn_mock_gpu_replica(Arc::clone(&rep_shutdown));
            backends.push(addr);
            rep_handles.push(h);
        }

        let router_listener = TcpListener::bind("127.0.0.1:0").expect("bind router");
        let router_addr = router_listener.local_addr().expect("router local_addr");
        let router_shutdown = Arc::new(AtomicBool::new(false));
        let router_sh_srv = Arc::clone(&router_shutdown);
        let cfg = ClusterRouterConfig {
            host: "127.0.0.1".to_owned(),
            port: router_addr.port(),
            backends,
            max_http_workers: 64,
            max_pending_connections: 1024,
            health_interval_ms: 500,
            backend_timeout_ms: 15_000,
            prefix_affinity_slack: 2,
        };
        let router_handle = std::thread::spawn(move || {
            let _ = serve_cluster_on_listener(router_listener, cfg, router_sh_srv);
        });

        // Wait until router responds on /health
        let base_url = format!("http://127.0.0.1:{}", router_addr.port());
        for _ in 0..30 {
            if let Ok(mut s) = TcpStream::connect_timeout(&router_addr, Duration::from_millis(100)) {
                let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                let mut r = String::new();
                let _ = s.read_to_string(&mut r);
                if r.starts_with("HTTP/1.1 200") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        let report = run_http_stress_test(&StressConfig {
            base_url,
            concurrency: 1000,
            total_requests: 1000,
            endpoint: "/v1/chat/completions".to_owned(),
            prompt: "Summarize university HPC cluster governance requirements cleanly.".to_owned(),
            max_tokens: 16,
            timeout_ms: 20_000,
            api_key: None,
        })
        .expect("run_http_stress_test");

        assert_eq!(
            report.transport_errors, 0,
            "unexpected transport errors in 1000-conn cluster burst: {report:?}"
        );
        assert!(
            report.ok_200 >= 950,
            "expected >= 950 successful 200 OK responses, got {} (503={}, other={})",
            report.ok_200,
            report.rejected_503,
            report.other_http
        );

        // Verify /v1/cluster/status confirms multi-replica distribution, prefix affinity, & 0 active leaks
        let mut s = TcpStream::connect(router_addr).expect("connect cluster status");
        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
        s.write_all(b"GET /v1/cluster/status HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut status_raw = String::new();
        s.read_to_string(&mut status_raw).unwrap();
        let status_json = status_raw.split("\r\n\r\n").nth(1).unwrap_or("");
        let parsed = parse_json(status_json).expect("valid cluster status JSON");
        let affinity_hits = parsed
            .get("prefix_affinity_hits")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        assert!(affinity_hits > 0, "expected prefix_affinity_hits > 0, got {affinity_hits}");
        let replicas = parsed
            .get("replicas")
            .and_then(JsonValue::as_array)
            .expect("replicas array");
        assert_eq!(replicas.len(), 4);
        let mut used_replicas = 0usize;
        for rep in replicas {
            let active = rep.get("active_requests").and_then(JsonValue::as_u64).unwrap_or(99);
            let total = rep.get("total_requests").and_then(JsonValue::as_u64).unwrap_or(0);
            assert_eq!(active, 0, "leaked active_requests on replica: {rep:?}");
            if total > 0 {
                used_replicas += 1;
            }
        }
        assert!(used_replicas >= 2, "expected traffic across multiple replicas, used={used_replicas}");

        eprintln!(
            "[1000-conn Cluster 4-Replica Stress] ok_200={}/{} 503={} p50={:.2}ms p95={:.2}ms p99={:.2}ms req/s={:.1} agg_tok/s={:.1} affinity_hits={}",
            report.ok_200,
            report.total_requests,
            report.rejected_503,
            report.p50_ms,
            report.p95_ms,
            report.p99_ms,
            report.req_per_sec,
            report.aggregate_tok_per_sec,
            affinity_hits
        );

        router_shutdown.store(true, Ordering::Relaxed);
        let _ = router_handle.join();
        rep_shutdown.store(true, Ordering::Relaxed);
        for h in rep_handles {
            let _ = h.join();
        }
    }
}
