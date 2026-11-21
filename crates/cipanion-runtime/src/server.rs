//! Zero-dependency OpenAI-compatible HTTP/1.1 inference server (`GET /v1/models`,
//! `POST /v1/completions`, `POST /v1/chat/completions`, with SSE `stream: true`).

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::sampler::SamplingParams;
use crate::session::{CipanionRuntime, GenerationParams};
use crate::tokenizer::{ChatMessage, ChatRole};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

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
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    serve_on_listener(listener, Arc::new(Mutex::new(runtime)), config, shutdown)
}

/// Runs the HTTP accept loop on an already-bound [`TcpListener`] with cooperative `shutdown`.
pub fn serve_on_listener(
    listener: TcpListener,
    runtime: Arc<Mutex<CipanionRuntime>>,
    config: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<()> {
    listener.set_nonblocking(true)?;

    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(config.read_timeout);
                let rt_clone = Arc::clone(&runtime);
                std::thread::spawn(move || {
                    let _ = handle_connection(stream, &rt_clone);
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

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

fn handle_connection(
    mut stream: TcpStream,
    runtime: &Arc<Mutex<CipanionRuntime>>,
) -> Result<()> {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(RuntimeError::Http(msg)) => {
            write_json_response(
                &mut stream,
                400,
                "Bad Request",
                &format!(r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#, json_string(&msg)),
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
        ("GET", "/health") => {
            write_json_response(
                &mut stream,
                200,
                "OK",
                r#"{"status":"ok","engine":"cipanion"}"#,
            )?;
        }
        ("GET", "/v1/models") => {
            let guard = runtime
                .lock()
                .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
            let model_id = guard.model_id().to_owned();
            let created = unix_timestamp();
            drop(guard);

            let body = format!(
                r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"cipanion"}}]}}"#,
                json_string(&model_id),
                created
            );
            write_json_response(&mut stream, 200, "OK", &body)?;
        }
        ("POST", "/v1/completions") => {
            if let Err(err) = handle_completions(&mut stream, runtime, &req.body) {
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
            if let Err(err) = handle_chat_completions(&mut stream, runtime, &req.body) {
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
    runtime: &Arc<Mutex<CipanionRuntime>>,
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

    let mut guard = runtime
        .lock()
        .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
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

    Ok(())
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    runtime: &Arc<Mutex<CipanionRuntime>>,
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
        let content = item
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        messages.push(ChatMessage {
            role: ChatRole::parse(role_str),
            content,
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

    let mut guard = runtime
        .lock()
        .map_err(|_| RuntimeError::Http("runtime lock poisoned".to_owned()))?;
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

        let stats = guard.generate_chat(&messages, &gen_params, |tok| {
            let chunk = format!(
                "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                json_string(&tok.text)
            );
            stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
        })?;

        let done_chunk = format!(
            "data: {{\"id\":{id_json},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_json},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
            json_string(stats.stop_reason.as_openai_reason())
        );
        let _ = stream.write_all(done_chunk.as_bytes());
        let _ = stream.flush();
    } else {
        let stats = guard.generate_chat(&messages, &gen_params, |_| true)?;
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
        return Err(RuntimeError::Http("request body exceeds 8 MiB limit".to_owned()));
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
