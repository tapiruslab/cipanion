//! Zero-dependency 1-Click Coding Agent Auto-Connector (`cipanion connect`).
//!
//! Safely configures Claude Code, Codex CLI, Cline (VS Code), Cursor, and OpenCode
//! to route requests through the local Cipanion universal gateway (`/v1` and `/v1/messages`)
//! while preserving existing user configuration and creating `.cipanion.bak` backups.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::json::{JsonValue, json_string, parse_json};

/// Supported local/cloud developer coding agents that can connect to Cipanion in 1 click.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodingAgentKind {
    Claude,
    Codex,
    Cline,
    Cursor,
    OpenCode,
}

impl CodingAgentKind {
    pub const ALL: [Self; 5] = [
        Self::Claude,
        Self::Codex,
        Self::Cline,
        Self::Cursor,
        Self::OpenCode,
    ];

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claudecode" => Some(Self::Claude),
            "codex" | "codex-cli" | "openai-codex" => Some(Self::Codex),
            "cline" | "vscode-cline" | "roo" | "roocode" => Some(Self::Cline),
            "cursor" | "cursor-ide" => Some(Self::Cursor),
            "opencode" | "open-code" => Some(Self::OpenCode),
            _ => None,
        }
    }

    pub const fn id(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Cline => "cline",
            Self::Cursor => "cursor",
            Self::OpenCode => "opencode",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex CLI",
            Self::Cline => "Cline (VS Code)",
            Self::Cursor => "Cursor IDE",
            Self::OpenCode => "OpenCode",
        }
    }

    pub const fn protocol(self) -> &'static str {
        match self {
            Self::Claude => "Anthropic (/v1/messages)",
            Self::Codex | Self::Cline | Self::Cursor | Self::OpenCode => "OpenAI (/v1)",
        }
    }

    pub const fn bin_name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Cline => "code",
            Self::Cursor => "cursor",
            Self::OpenCode => "opencode",
        }
    }

    pub const fn install_hint(self) -> &'static str {
        match self {
            Self::Claude => "npm install -g @anthropic-ai/claude-code",
            Self::Codex => "npm install -g @openai/codex",
            Self::Cline => "Install Cline extension in VS Code",
            Self::Cursor => "Download Cursor from cursor.com",
            Self::OpenCode => "npm install -g opencode-ai",
        }
    }
}

/// Live detection & configuration status of one coding agent on the user's machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentStatus {
    pub id: &'static str,
    pub name: &'static str,
    pub protocol: &'static str,
    pub installed: bool,
    pub configured: bool,
    pub config_path: String,
    pub install_hint: &'static str,
    pub status_note: String,
}

/// Result returned by [`connect_agent`] or [`disconnect_agent`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentConnectResult {
    pub agent: &'static str,
    pub config_path: String,
    pub backup_path: Option<String>,
    pub connected: bool,
    pub preview: String,
    pub message: String,
}

fn user_home_dir() -> PathBuf {
    env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir())
}

fn vscode_user_settings_path(app_folder: &str, home: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = env::var("APPDATA")
            && !appdata.trim().is_empty()
        {
            return PathBuf::from(appdata)
                .join(app_folder)
                .join("User")
                .join("settings.json");
        }
        home.join("AppData")
            .join("Roaming")
            .join(app_folder)
            .join("User")
            .join("settings.json")
    }
    #[cfg(target_os = "macos")]
    {
        home.join("Library")
            .join("Application Support")
            .join(app_folder)
            .join("User")
            .join("settings.json")
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg)
                .join(app_folder)
                .join("User")
                .join("settings.json");
        }
        home.join(".config")
            .join(app_folder)
            .join("User")
            .join("settings.json")
    }
}

pub fn default_config_path_for(agent: CodingAgentKind) -> PathBuf {
    let home = user_home_dir();
    default_config_path_in_home(agent, &home)
}

fn default_config_path_in_home(agent: CodingAgentKind, home: &Path) -> PathBuf {
    match agent {
        CodingAgentKind::Claude => home.join(".claude").join("settings.json"),
        CodingAgentKind::Codex => home.join(".codex").join("config.toml"),
        CodingAgentKind::Cline => vscode_user_settings_path("Code", home),
        CodingAgentKind::Cursor => vscode_user_settings_path("Cursor", home),
        CodingAgentKind::OpenCode => {
            #[cfg(not(target_os = "windows"))]
            if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
                && !xdg.trim().is_empty()
            {
                return PathBuf::from(xdg).join("opencode").join("opencode.json");
            }
            home.join(".config").join("opencode").join("opencode.json")
        }
    }
}

fn find_bin_in_path(bin: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    #[cfg(windows)]
    let exts = [".exe", ".cmd", ".bat", ""];
    #[cfg(not(windows))]
    let exts = [""];
    for dir in env::split_paths(&path_var) {
        for ext in exts {
            let candidate = dir.join(format!("{bin}{ext}"));
            if candidate.is_file() {
                return true;
            }
        }
    }
    false
}

fn is_content_pointing_to_cipanion(raw: &str, base_url: &str) -> bool {
    let norm = base_url.trim().trim_end_matches('/');
    let lower = raw.to_ascii_lowercase();
    lower.contains("cipanion")
        || (!norm.is_empty() && lower.contains(&norm.to_ascii_lowercase()))
        || lower.contains("127.0.0.1:11434")
        || lower.contains("localhost:11434")
}

/// Inspects all 5 supported coding agents and reports install/configuration status.
pub fn detect_installed_agents(base_url: &str) -> Vec<AgentStatus> {
    CodingAgentKind::ALL
        .iter()
        .map(|&agent| detect_agent_status(agent, base_url))
        .collect()
}

/// Returns status for a single [`CodingAgentKind`].
pub fn detect_agent_status(agent: CodingAgentKind, base_url: &str) -> AgentStatus {
    let path = default_config_path_for(agent);
    let bin_found = find_bin_in_path(agent.bin_name());
    let dir_found = path.parent().is_some_and(Path::exists);
    let installed = bin_found || dir_found || path.is_file();
    let raw = fs::read_to_string(&path).unwrap_or_default();
    let configured = !raw.is_empty() && is_content_pointing_to_cipanion(&raw, base_url);

    let status_note = if configured {
        format!("Connected via {}", path.display())
    } else if installed {
        "Installed — ready for 1-click setup".to_owned()
    } else {
        format!("Not detected ({})", agent.install_hint())
    };

    AgentStatus {
        id: agent.id(),
        name: agent.display_name(),
        protocol: agent.protocol(),
        installed,
        configured,
        config_path: path.to_string_lossy().into_owned(),
        install_hint: agent.install_hint(),
        status_note,
    }
}

/// Formats [`AgentStatus`] list as JSON for `/api/system/agents`.
pub fn format_agents_status_json(base_url: &str, model_id: &str) -> String {
    let agents = detect_installed_agents(base_url);
    let mut out = String::from("{");
    out.push_str(&format!("\"base_url\":{},", json_string(base_url)));
    out.push_str(&format!("\"model\":{},", json_string(model_id)));
    out.push_str("\"agents\":[");
    for (idx, a) in agents.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('{');
        out.push_str(&format!("\"id\":{},", json_string(a.id)));
        out.push_str(&format!("\"name\":{},", json_string(a.name)));
        out.push_str(&format!("\"protocol\":{},", json_string(a.protocol)));
        out.push_str(&format!("\"installed\":{},", a.installed));
        out.push_str(&format!("\"configured\":{},", a.configured));
        out.push_str(&format!("\"config_path\":{},", json_string(&a.config_path)));
        out.push_str(&format!("\"install_hint\":{},", json_string(a.install_hint)));
        out.push_str(&format!("\"status_note\":{}", json_string(&a.status_note)));
        out.push('}');
    }
    out.push_str("]}");
    out
}

/// Configures `agent` to route through `base_url` with `api_key` and `model_id`.
pub fn connect_agent(
    agent: CodingAgentKind,
    base_url: &str,
    api_key: &str,
    model_id: &str,
    dry_run: bool,
) -> std::result::Result<AgentConnectResult, String> {
    let path = default_config_path_for(agent);
    connect_agent_at_path(agent, &path, base_url, api_key, model_id, dry_run)
}

/// Disconnects `agent` from Cipanion, removing Cipanion-managed keys cleanly.
pub fn disconnect_agent(
    agent: CodingAgentKind,
    dry_run: bool,
) -> std::result::Result<AgentConnectResult, String> {
    let path = default_config_path_for(agent);
    disconnect_agent_at_path(agent, &path, dry_run)
}

pub(crate) fn connect_agent_at_path(
    agent: CodingAgentKind,
    path: &Path,
    base_url: &str,
    api_key: &str,
    model_id: &str,
    dry_run: bool,
) -> std::result::Result<AgentConnectResult, String> {
    let base = base_url.trim().trim_end_matches('/');
    let key = if api_key.trim().is_empty() {
        "cipanion"
    } else {
        api_key.trim()
    };
    let model = if model_id.trim().is_empty() {
        "cipanion"
    } else {
        model_id.trim()
    };

    let existing = if path.is_file() {
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?
    } else {
        String::new()
    };

    let updated = match agent {
        CodingAgentKind::Claude => merge_claude_json(&existing, base, key, model)?,
        CodingAgentKind::Cline => merge_cline_json(&existing, base, key, model)?,
        CodingAgentKind::Cursor => merge_cursor_json(&existing, base, key, model)?,
        CodingAgentKind::OpenCode => merge_opencode_json(&existing, base, key, model)?,
        CodingAgentKind::Codex => upsert_codex_toml(&existing, base, model),
    };

    let backup_path = if !dry_run {
        let bak = ensure_backup_if_needed(path, &existing)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        fs::write(path, &updated)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        bak.map(|p| p.to_string_lossy().into_owned())
    } else {
        None
    };

    Ok(AgentConnectResult {
        agent: agent.id(),
        config_path: path.to_string_lossy().into_owned(),
        backup_path,
        connected: true,
        preview: updated,
        message: if dry_run {
            format!("Dry-run preview generated for {}", agent.display_name())
        } else {
            format!(
                "{} connected to Cipanion at {}",
                agent.display_name(),
                path.display()
            )
        },
    })
}

pub(crate) fn disconnect_agent_at_path(
    agent: CodingAgentKind,
    path: &Path,
    dry_run: bool,
) -> std::result::Result<AgentConnectResult, String> {
    if !path.is_file() {
        return Ok(AgentConnectResult {
            agent: agent.id(),
            config_path: path.to_string_lossy().into_owned(),
            backup_path: None,
            connected: false,
            preview: String::new(),
            message: format!("{} is not configured yet", agent.display_name()),
        });
    }

    let existing =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;

    let updated = match agent {
        CodingAgentKind::Claude => unmerge_claude_json(&existing)?,
        CodingAgentKind::Cline => unmerge_cline_json(&existing)?,
        CodingAgentKind::Cursor => unmerge_cursor_json(&existing)?,
        CodingAgentKind::OpenCode => unmerge_opencode_json(&existing)?,
        CodingAgentKind::Codex => remove_codex_toml(&existing),
    };

    if !dry_run {
        fs::write(path, &updated)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }

    Ok(AgentConnectResult {
        agent: agent.id(),
        config_path: path.to_string_lossy().into_owned(),
        backup_path: None,
        connected: false,
        preview: updated,
        message: format!("{} disconnected from Cipanion", agent.display_name()),
    })
}

fn ensure_backup_if_needed(
    path: &Path,
    existing: &str,
) -> std::result::Result<Option<PathBuf>, String> {
    if existing.trim().is_empty() || !path.is_file() {
        return Ok(None);
    }
    let bak = PathBuf::from(format!("{}.cipanion.bak", path.display()));
    if !bak.exists() {
        fs::write(&bak, existing)
            .map_err(|e| format!("failed to write backup {}: {e}", bak.display()))?;
    }
    Ok(Some(bak))
}

fn parse_json_object_or_empty(raw: &str) -> std::result::Result<BTreeMap<String, JsonValue>, String> {
    if raw.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    let parsed = parse_json(raw).map_err(|e| format!("invalid JSON config: {e}"))?;
    match parsed {
        JsonValue::Object(map) => Ok(map),
        _ => Err("expected top-level JSON object in config".to_owned()),
    }
}

fn ensure_object_entry<'a>(
    root: &'a mut BTreeMap<String, JsonValue>,
    key: &str,
) -> &'a mut BTreeMap<String, JsonValue> {
    let needs_init = !matches!(root.get(key), Some(JsonValue::Object(_)));
    if needs_init {
        root.insert(key.to_owned(), JsonValue::Object(BTreeMap::new()));
    }
    match root.get_mut(key) {
        Some(JsonValue::Object(map)) => map,
        _ => unreachable!(),
    }
}

fn merge_claude_json(
    existing: &str,
    base_url: &str,
    api_key: &str,
    model_id: &str,
) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    let env_map = ensure_object_entry(&mut root, "env");
    env_map.insert(
        "ANTHROPIC_BASE_URL".to_owned(),
        JsonValue::String(base_url.to_owned()),
    );
    env_map.insert(
        "ANTHROPIC_AUTH_TOKEN".to_owned(),
        JsonValue::String(api_key.to_owned()),
    );
    env_map.insert(
        "ANTHROPIC_API_KEY".to_owned(),
        JsonValue::String(api_key.to_owned()),
    );
    root.insert("model".to_owned(), JsonValue::String(model_id.to_owned()));
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn unmerge_claude_json(existing: &str) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    if let Some(JsonValue::Object(env_map)) = root.get_mut("env") {
        env_map.remove("ANTHROPIC_BASE_URL");
        env_map.remove("ANTHROPIC_AUTH_TOKEN");
        env_map.remove("ANTHROPIC_API_KEY");
        if env_map.is_empty() {
            root.remove("env");
        }
    }
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn merge_cline_json(
    existing: &str,
    base_url: &str,
    api_key: &str,
    model_id: &str,
) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    let v1 = format!("{base_url}/v1");
    root.insert(
        "cline.apiProvider".to_owned(),
        JsonValue::String("openai".to_owned()),
    );
    root.insert("cline.openAiBaseUrl".to_owned(), JsonValue::String(v1));
    root.insert(
        "cline.openAiApiKey".to_owned(),
        JsonValue::String(api_key.to_owned()),
    );
    root.insert(
        "cline.openAiModelId".to_owned(),
        JsonValue::String(model_id.to_owned()),
    );
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn unmerge_cline_json(existing: &str) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    for k in [
        "cline.apiProvider",
        "cline.openAiBaseUrl",
        "cline.openAiApiKey",
        "cline.openAiModelId",
    ] {
        root.remove(k);
    }
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn merge_cursor_json(
    existing: &str,
    base_url: &str,
    _api_key: &str,
    model_id: &str,
) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    let v1 = format!("{base_url}/v1");
    root.insert("cursor.openAIBaseUrl".to_owned(), JsonValue::String(v1.clone()));
    root.insert("cursor.openaiBaseUrl".to_owned(), JsonValue::String(v1.clone()));
    root.insert("cipanion.baseUrl".to_owned(), JsonValue::String(v1));
    root.insert(
        "cipanion.model".to_owned(),
        JsonValue::String(model_id.to_owned()),
    );
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn unmerge_cursor_json(existing: &str) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    for k in [
        "cursor.openAIBaseUrl",
        "cursor.openaiBaseUrl",
        "cipanion.baseUrl",
        "cipanion.model",
    ] {
        root.remove(k);
    }
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn merge_opencode_json(
    existing: &str,
    base_url: &str,
    api_key: &str,
    model_id: &str,
) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    let providers = ensure_object_entry(&mut root, "provider");
    let cip = ensure_object_entry(providers, "cipanion");
    cip.insert(
        "npm".to_owned(),
        JsonValue::String("@ai-sdk/openai-compatible".to_owned()),
    );
    cip.insert(
        "name".to_owned(),
        JsonValue::String("Cipanion Local".to_owned()),
    );
    let opts = ensure_object_entry(cip, "options");
    opts.insert(
        "baseURL".to_owned(),
        JsonValue::String(format!("{base_url}/v1")),
    );
    opts.insert("apiKey".to_owned(), JsonValue::String(api_key.to_owned()));
    let models = ensure_object_entry(cip, "models");
    let mut model_meta = BTreeMap::new();
    model_meta.insert("name".to_owned(), JsonValue::String(model_id.to_owned()));
    models.insert(model_id.to_owned(), JsonValue::Object(model_meta));

    root.insert(
        "model".to_owned(),
        JsonValue::String(format!("cipanion/{model_id}")),
    );
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn unmerge_opencode_json(existing: &str) -> std::result::Result<String, String> {
    let mut root = parse_json_object_or_empty(existing)?;
    if let Some(JsonValue::Object(providers)) = root.get_mut("provider") {
        providers.remove("cipanion");
        if providers.is_empty() {
            root.remove("provider");
        }
    }
    if matches!(root.get("model"), Some(JsonValue::String(s)) if s.starts_with("cipanion/")) {
        root.remove("model");
    }
    Ok(format_json_pretty(&JsonValue::Object(root)))
}

fn toml_quote(s: &str) -> String {
    let escaped = s.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

fn strip_codex_cipanion_entries(existing: &str) -> Vec<String> {
    let mut kept = Vec::new();
    let mut in_table = false;
    let mut skip_cipanion_section = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_table = true;
            skip_cipanion_section = trimmed == "[model_providers.cipanion]";
            if !skip_cipanion_section {
                kept.push(line.to_owned());
            }
            continue;
        }
        if skip_cipanion_section {
            continue;
        }
        if !in_table
            && (trimmed.starts_with("model_provider")
                && trimmed.contains('=')
                || trimmed.starts_with("model ") && trimmed.contains('='))
        {
            continue;
        }
        if !in_table && trimmed.starts_with("model=") {
            continue;
        }
        kept.push(line.to_owned());
    }
    while kept.last().is_some_and(|l| l.trim().is_empty()) {
        kept.pop();
    }
    kept
}

fn upsert_codex_toml(existing: &str, base_url: &str, model_id: &str) -> String {
    let kept = strip_codex_cipanion_entries(existing);
    let mut out = String::new();
    out.push_str("model_provider = \"cipanion\"\n");
    out.push_str(&format!("model = {}\n", toml_quote(model_id)));
    for line in kept {
        out.push_str(&line);
        out.push('\n');
    }
    out.push('\n');
    out.push_str("[model_providers.cipanion]\n");
    out.push_str("name = \"Cipanion\"\n");
    out.push_str(&format!("base_url = {}\n", toml_quote(&format!("{base_url}/v1"))));
    out.push_str("env_key = \"OPENAI_API_KEY\"\n");
    out
}

fn remove_codex_toml(existing: &str) -> String {
    let mut out = strip_codex_cipanion_entries(existing).join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

fn format_json_pretty(val: &JsonValue) -> String {
    let mut out = String::new();
    write_pretty_json(val, 0, &mut out);
    out.push('\n');
    out
}

fn write_pretty_json(val: &JsonValue, indent: usize, out: &mut String) {
    match val {
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) | JsonValue::String(_) => {
            out.push_str(&val.to_json_string());
        }
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                push_indent(indent + 2, out);
                write_pretty_json(item, indent + 2, out);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(indent, out);
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (i, (k, v)) in map.iter().enumerate() {
                push_indent(indent + 2, out);
                out.push_str(&json_string(k));
                out.push_str(": ");
                write_pretty_json(v, indent + 2, out);
                if i + 1 < map.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(indent, out);
            out.push('}');
        }
    }
}

fn push_indent(spaces: usize, out: &mut String) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = env::temp_dir().join(format!("cipanion_agent_connect_{tag}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn claude_json_merge_preserves_existing_keys_and_creates_backup() {
        let dir = temp_test_dir("claude");
        let path = dir.join("settings.json");
        fs::write(&path, "{\"theme\":\"dark\",\"env\":{\"CUSTOM_FLAG\":\"1\"}}\n")
            .expect("seed settings");

        let res = connect_agent_at_path(
            CodingAgentKind::Claude,
            &path,
            "http://127.0.0.1:11434/",
            "cipanion",
            "Qwen3.5-4B",
            false,
        )
        .expect("connect claude");
        assert!(res.connected);
        assert!(res.backup_path.is_some());

        let saved = fs::read_to_string(&path).expect("read saved");
        let json = parse_json(&saved).expect("valid json");
        assert_eq!(json.get("theme").and_then(|v| v.as_str()), Some("dark"));
        assert_eq!(
            json.get("model").and_then(|v| v.as_str()),
            Some("Qwen3.5-4B")
        );
        let env_obj = json.get("env").expect("env object");
        assert_eq!(
            env_obj.get("CUSTOM_FLAG").and_then(|v| v.as_str()),
            Some("1")
        );
        assert_eq!(
            env_obj.get("ANTHROPIC_BASE_URL").and_then(|v| v.as_str()),
            Some("http://127.0.0.1:11434")
        );

        let dis = disconnect_agent_at_path(CodingAgentKind::Claude, &path, false)
            .expect("disconnect claude");
        assert!(!dis.connected);
        let after = parse_json(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            after
                .get("env")
                .and_then(|e| e.get("CUSTOM_FLAG"))
                .and_then(|v| v.as_str()),
            Some("1")
        );
        assert!(
            after
                .get("env")
                .and_then(|e| e.get("ANTHROPIC_BASE_URL"))
                .is_none()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn codex_toml_upsert_preserves_other_sections_and_disconnects() {
        let dir = temp_test_dir("codex");
        let path = dir.join("config.toml");
        fs::write(
            &path,
            "approval_mode = \"auto\"\n\n[projects.\"/work\"]\ntrust_level = \"trusted\"\n",
        )
        .expect("seed toml");

        let res = connect_agent_at_path(
            CodingAgentKind::Codex,
            &path,
            "http://127.0.0.1:11434",
            "cipanion",
            "Qwen3-8B",
            false,
        )
        .expect("connect codex");
        assert!(res.connected);
        let content = fs::read_to_string(&path).unwrap();
        assert!(content.contains("model_provider = \"cipanion\""));
        assert!(content.contains("[model_providers.cipanion]"));
        assert!(content.contains("base_url = \"http://127.0.0.1:11434/v1\""));
        assert!(content.contains("[projects.\"/work\"]"));

        disconnect_agent_at_path(CodingAgentKind::Codex, &path, false).expect("disconnect");
        let cleaned = fs::read_to_string(&path).unwrap();
        assert!(!cleaned.contains("[model_providers.cipanion]"));
        assert!(cleaned.contains("approval_mode = \"auto\""));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cline_cursor_and_opencode_merge_safely() {
        let dir = temp_test_dir("ide");
        let cline_p = dir.join("cline.json");
        let cursor_p = dir.join("cursor.json");
        let oc_p = dir.join("opencode.json");

        connect_agent_at_path(
            CodingAgentKind::Cline,
            &cline_p,
            "http://127.0.0.1:11434",
            "cipanion",
            "Qwen3",
            false,
        )
        .unwrap();
        connect_agent_at_path(
            CodingAgentKind::Cursor,
            &cursor_p,
            "http://127.0.0.1:11434",
            "cipanion",
            "Qwen3",
            false,
        )
        .unwrap();
        connect_agent_at_path(
            CodingAgentKind::OpenCode,
            &oc_p,
            "http://127.0.0.1:11434",
            "cipanion",
            "Qwen3",
            false,
        )
        .unwrap();

        let cline_json = parse_json(&fs::read_to_string(&cline_p).unwrap()).unwrap();
        assert_eq!(
            cline_json.get("cline.openAiBaseUrl").and_then(|v| v.as_str()),
            Some("http://127.0.0.1:11434/v1")
        );
        let cursor_json = parse_json(&fs::read_to_string(&cursor_p).unwrap()).unwrap();
        assert_eq!(
            cursor_json.get("cursor.openAIBaseUrl").and_then(|v| v.as_str()),
            Some("http://127.0.0.1:11434/v1")
        );
        let oc_json = parse_json(&fs::read_to_string(&oc_p).unwrap()).unwrap();
        assert_eq!(
            oc_json.get("model").and_then(|v| v.as_str()),
            Some("cipanion/Qwen3")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
