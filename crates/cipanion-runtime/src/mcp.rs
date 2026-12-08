//! Native Model Context Protocol (MCP) JSON-RPC 2.0 Server & Client Bridge (zero external crates).
//!
//! Provides two capabilities that turn Cipanion into a first-class 2026 agent hub:
//! 1. **MCP Server (`POST /mcp` and `cipanion mcp` stdio)**: exposes Cipanion's local GGUF inference,
//!    Project RAG, Memory Bank, and sub-millisecond TAP System-1 engine as standard MCP tools for
//!    Claude Desktop, Cursor, Zed, Windsurf, and coding agents.
//! 2. **MCP Client Registry (`/api/mcp/servers`, `/api/mcp/call`)**: registers external local stdio
//!    or HTTP MCP servers and bridges `tools/list` and `tools/call` invocations from Studio or agents.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use crate::json::{JsonValue, json_string, parse_json};

pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// Transport configuration for an external MCP server registered in [`McpClientRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerEntry {
    pub name: String,
    pub transport: String, // "stdio" | "http"
    pub command: Option<String>,
    pub args: Vec<String>,
    pub url: Option<String>,
    pub enabled: bool,
}

impl McpServerEntry {
    pub fn to_json_string(&self) -> String {
        let cmd = self
            .command
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        let url = self
            .url
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        let args = self
            .args
            .iter()
            .map(|a| json_string(a))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"name":{},"transport":{},"command":{cmd},"args":[{args}],"url":{url},"enabled":{}}}"#,
            json_string(&self.name),
            json_string(&self.transport),
            self.enabled,
        )
    }

    pub fn from_json_value(v: &JsonValue) -> std::result::Result<Self, String> {
        let name = v
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing string field `name`".to_owned())?
            .to_owned();
        let transport = v
            .get("transport")
            .and_then(JsonValue::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| s == "stdio" || s == "http")
            .unwrap_or_else(|| {
                if v.get("url").and_then(JsonValue::as_str).is_some() {
                    "http".to_owned()
                } else {
                    "stdio".to_owned()
                }
            });
        let command = v
            .get("command")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let args = v
            .get("args")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let url = v
            .get("url")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let enabled = v
            .get("enabled")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        if transport == "stdio" && command.is_none() {
            return Err("stdio MCP server requires `command`".to_owned());
        }
        if transport == "http" && url.is_none() {
            return Err("http MCP server requires `url`".to_owned());
        }
        Ok(Self {
            name,
            transport,
            command,
            args,
            url,
            enabled,
        })
    }
}

/// Persistent registry of external MCP servers attached to Cipanion Studio & Gateway.
pub struct McpClientRegistry {
    path: PathBuf,
    servers: Mutex<Vec<McpServerEntry>>,
}

impl McpClientRegistry {
    pub fn open_default() -> Self {
        let path = std::env::var("CIPANION_MCP_CONFIG")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let home = std::env::var("USERPROFILE")
                    .or_else(|_| std::env::var("HOME"))
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| std::env::temp_dir());
                home.join(".cipanion").join("mcp_servers.json")
            });
        Self::open(path)
    }

    pub fn open(path: PathBuf) -> Self {
        let mut servers = Vec::new();
        if let Ok(raw) = fs::read_to_string(&path)
            && let Ok(val) = parse_json(&raw)
            && let Some(arr) = val.get("servers").and_then(JsonValue::as_array)
        {
            for item in arr {
                if let Ok(entry) = McpServerEntry::from_json_value(item) {
                    servers.push(entry);
                }
            }
        }
        Self {
            path,
            servers: Mutex::new(servers),
        }
    }

    pub fn list(&self) -> Vec<McpServerEntry> {
        self.servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn upsert(&self, entry: McpServerEntry) -> std::result::Result<(), String> {
        let mut guard = self.servers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = guard
            .iter_mut()
            .find(|s| s.name.eq_ignore_ascii_case(&entry.name))
        {
            *slot = entry;
        } else {
            guard.push(entry);
        }
        self.save_locked(&guard)
    }

    pub fn remove(&self, name: &str) -> std::result::Result<bool, String> {
        let mut guard = self.servers.lock().unwrap_or_else(|e| e.into_inner());
        let before = guard.len();
        guard.retain(|s| !s.name.eq_ignore_ascii_case(name.trim()));
        let removed = guard.len() < before;
        if removed {
            self.save_locked(&guard)?;
        }
        Ok(removed)
    }

    pub fn get(&self, name: &str) -> Option<McpServerEntry> {
        self.servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name.trim()))
            .cloned()
    }

    fn save_locked(&self, servers: &[McpServerEntry]) -> std::result::Result<(), String> {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let body = format!(
            r#"{{"servers":[{}]}}"#,
            servers
                .iter()
                .map(McpServerEntry::to_json_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        fs::write(&self.path, body).map_err(|e| format!("failed to persist MCP config: {e}"))
    }

    /// Invokes a JSON-RPC 2.0 MCP method (`tools/list` or `tools/call`) on a registered external
    /// stdio or HTTP MCP server and returns the raw JSON-RPC response body.
    pub fn call_server(
        &self,
        server_name: &str,
        method: &str,
        params_json: &str,
    ) -> std::result::Result<String, String> {
        let entry = self
            .get(server_name)
            .ok_or_else(|| format!("MCP server `{server_name}` is not registered"))?;
        if !entry.enabled {
            return Err(format!("MCP server `{server_name}` is disabled"));
        }
        match entry.transport.as_str() {
            "http" => {
                let url = entry
                    .url
                    .as_deref()
                    .ok_or_else(|| "MCP http server missing `url`".to_owned())?;
                let payload = format!(
                    r#"{{"jsonrpc":"2.0","id":1,"method":{},"params":{params_json}}}"#,
                    json_string(method)
                );
                http_post_json(url, &payload)
            }
            "stdio" => {
                let cmd = entry
                    .command
                    .as_deref()
                    .ok_or_else(|| "MCP stdio server missing `command`".to_owned())?;
                call_stdio_mcp(cmd, &entry.args, method, params_json)
            }
            other => Err(format!("unsupported MCP transport `{other}`")),
        }
    }
}

fn call_stdio_mcp(
    command: &str,
    args: &[String],
    method: &str,
    params_json: &str,
) -> std::result::Result<String, String> {
    let mut cmd = Command::new(command);
    crate::configure_silent_command(&mut cmd);
    let mut child = cmd
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn MCP server `{command}`: {e}"))?;

    let init_line = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"protocolVersion\":\"{MCP_PROTOCOL_VERSION}\",\"capabilities\":{{}},\"clientInfo\":{{\"name\":\"cipanion\",\"version\":\"{}\"}}}}}}\n",
        env!("CARGO_PKG_VERSION")
    );
    let call_line = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":{},\"params\":{params_json}}}\n",
        json_string(method)
    );

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(init_line.as_bytes());
        let _ = stdin.write_all(call_line.as_bytes());
        let _ = stdin.flush();
    }

    let mut result_line: Option<String> = None;
    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(std::result::Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = parse_json(trimmed)
                && v.get("id").and_then(JsonValue::as_u64) == Some(2)
            {
                result_line = Some(trimmed.to_owned());
                break;
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    result_line.ok_or_else(|| format!("MCP stdio server `{command}` returned no response for `{method}`"))
}

fn http_post_json(url: &str, body: &str) -> std::result::Result<String, String> {
    let stripped = url
        .strip_prefix("http://")
        .ok_or_else(|| "MCP HTTP bridge supports `http://` URLs".to_owned())?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let addr = if host_port.contains(':') {
        host_port.to_owned()
    } else {
        format!("{host_port}:80")
    };
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("failed to connect to MCP HTTP server `{addr}`: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nAccept: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("failed to write MCP HTTP request: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("failed to read MCP HTTP response: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    if let Some((_, payload)) = text.split_once("\r\n\r\n") {
        Ok(payload.trim().to_owned())
    } else {
        Ok(text.trim().to_owned())
    }
}

/// Host bridge trait implemented by the HTTP server (`ServerShared`) and `cipanion mcp` CLI
/// to execute native MCP tool calls against live Cipanion subsystems.
pub trait McpHostBridge {
    fn tool_list_models(&self) -> std::result::Result<String, String>;
    fn tool_generate(
        &self,
        prompt: &str,
        model: Option<&str>,
        max_tokens: usize,
        temperature: f32,
    ) -> std::result::Result<String, String>;
    fn tool_memory_recall(
        &self,
        query: &str,
        scope: Option<&str>,
        top_k: usize,
    ) -> std::result::Result<String, String>;
    fn tool_memory_store(
        &self,
        fact: &str,
        category: &str,
        scope: Option<&str>,
    ) -> std::result::Result<String, String>;
    fn tool_rag_query(
        &self,
        project_id: &str,
        query: &str,
        top_k: usize,
    ) -> std::result::Result<String, String>;
    fn tool_systemone_decide(&self, raw_args: &JsonValue) -> std::result::Result<String, String>;
}

fn format_jsonrpc_id(id: Option<&JsonValue>) -> String {
    match id {
        Some(JsonValue::Number(n)) => {
            if n.fract() == 0.0 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Some(JsonValue::String(s)) => json_string(s),
        _ => "null".to_owned(),
    }
}

fn mcp_tools_manifest_json() -> &'static str {
    concat!(
        r#"{"tools":["#,
        r#"{"name":"cipanion_list_models","description":"List local Cipanion, Ollama, and LM Studio GGUF models with hardware fit advice.","inputSchema":{"type":"object","properties":{}}},"#,
        r#"{"name":"cipanion_generate","description":"Generate local LLM text or code completion using the active or named GGUF model.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string"},"model":{"type":"string"},"max_tokens":{"type":"integer"},"temperature":{"type":"number"}},"required":["prompt"]}},"#,
        r#"{"name":"cipanion_memory_recall","description":"Recall long-term facts stored in Cipanion Memory Bank / TapirusDB.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"scope":{"type":"string"},"top_k":{"type":"integer"}},"required":["query"]}},"#,
        r#"{"name":"cipanion_memory_store","description":"Store a persistent user or project fact in Cipanion Memory Bank.","inputSchema":{"type":"object","properties":{"fact":{"type":"string"},"category":{"type":"string"},"scope":{"type":"string"}},"required":["fact"]}},"#,
        r#"{"name":"cipanion_rag_query","description":"Search grounded documents inside a Cipanion Studio Project RAG store.","inputSchema":{"type":"object","properties":{"project_id":{"type":"string"},"query":{"type":"string"},"top_k":{"type":"integer"}},"required":["project_id","query"]}},"#,
        r#"{"name":"cipanion_systemone_decide","description":"Execute sub-millisecond TAP System-1 multi-question classification or routing.","inputSchema":{"type":"object","properties":{"state":{"type":"string"},"questions":{"type":"array"},"engine":{"type":"string"}},"required":["state","questions"]}}"#,
        r#"]}"#
    )
}

/// Processes one MCP JSON-RPC 2.0 request and returns `Some(response_json)` for requests
/// or `None` for JSON-RPC notifications (`id` absent and method starts with `notifications/`).
pub fn handle_mcp_jsonrpc<H: McpHostBridge>(host: &H, raw_body: &str) -> Option<String> {
    let parsed = match parse_json(raw_body) {
        Ok(v) => v,
        Err(e) => {
            return Some(format!(
                r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":-32700,"message":{}}}}}"#,
                json_string(&format!("JSON parse error: {e}"))
            ));
        }
    };

    let id_val = parsed.get("id");
    let id_json = format_jsonrpc_id(id_val);
    let method = parsed
        .get("method")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    if method.starts_with("notifications/") && id_val.is_none() {
        return None;
    }

    match method {
        "initialize" => Some(format!(
            r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{"protocolVersion":"{MCP_PROTOCOL_VERSION}","capabilities":{{"tools":{{"listChanged":false}}}},"serverInfo":{{"name":"cipanion","version":{}}}}}}}"#,
            json_string(env!("CARGO_PKG_VERSION"))
        )),
        "ping" => Some(format!(r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{}}}}"#)),
        "tools/list" => Some(format!(
            r#"{{"jsonrpc":"2.0","id":{id_json},"result":{}}}"#,
            mcp_tools_manifest_json()
        )),
        "tools/call" => {
            let params = parsed.get("params");
            let tool_name = params
                .and_then(|p| p.get("name"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let empty_obj = JsonValue::Object(std::collections::BTreeMap::new());
            let args = params
                .and_then(|p| p.get("arguments"))
                .unwrap_or(&empty_obj);

            let outcome = match tool_name {
                "cipanion_list_models" => host.tool_list_models(),
                "cipanion_generate" => {
                    let prompt = args
                        .get("prompt")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    if prompt.is_empty() {
                        Err("missing required argument `prompt`".to_owned())
                    } else {
                        let model = args.get("model").and_then(JsonValue::as_str);
                        let max_tokens = args
                            .get("max_tokens")
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(128)
                            .clamp(1, 4096) as usize;
                        let temperature = args
                            .get("temperature")
                            .and_then(JsonValue::as_f64)
                            .unwrap_or(0.2) as f32;
                        host.tool_generate(prompt, model, max_tokens, temperature)
                    }
                }
                "cipanion_memory_recall" => {
                    let query = args.get("query").and_then(JsonValue::as_str).unwrap_or("");
                    let scope = args.get("scope").and_then(JsonValue::as_str);
                    let top_k = args
                        .get("top_k")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(5)
                        .clamp(1, 50) as usize;
                    host.tool_memory_recall(query, scope, top_k)
                }
                "cipanion_memory_store" => {
                    let fact = args.get("fact").and_then(JsonValue::as_str).unwrap_or("");
                    if fact.trim().is_empty() {
                        Err("missing required argument `fact`".to_owned())
                    } else {
                        let category = args
                            .get("category")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("fact");
                        let scope = args.get("scope").and_then(JsonValue::as_str);
                        host.tool_memory_store(fact, category, scope)
                    }
                }
                "cipanion_rag_query" => {
                    let project_id = args
                        .get("project_id")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    let query = args.get("query").and_then(JsonValue::as_str).unwrap_or("");
                    let top_k = args
                        .get("top_k")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(5)
                        .clamp(1, 20) as usize;
                    if project_id.is_empty() || query.is_empty() {
                        Err("missing required arguments `project_id` and `query`".to_owned())
                    } else {
                        host.tool_rag_query(project_id, query, top_k)
                    }
                }
                "cipanion_systemone_decide" => host.tool_systemone_decide(args),
                other => Err(format!("unknown MCP tool `{other}`")),
            };

            match outcome {
                Ok(text) => Some(format!(
                    r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{"content":[{{"type":"text","text":{}}}],"isError":false}}}}"#,
                    json_string(&text)
                )),
                Err(err) => Some(format!(
                    r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{"content":[{{"type":"text","text":{}}}],"isError":true}}}}"#,
                    json_string(&err)
                )),
            }
        }
        other => Some(format!(
            r#"{{"jsonrpc":"2.0","id":{id_json},"error":{{"code":-32601,"message":{}}}}}"#,
            json_string(&format!("method not found: {other}"))
        )),
    }
}

/// Runs a newline-delimited JSON-RPC 2.0 MCP server loop over any `BufRead` / `Write` pair
/// (used by `cipanion mcp` on stdin/stdout).
pub fn run_mcp_stdio_loop<H: McpHostBridge, R: BufRead, W: Write>(
    host: &H,
    mut reader: R,
    mut writer: W,
) -> std::io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = handle_mcp_jsonrpc(host, trimmed) {
            writer.write_all(resp.as_bytes())?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}
