//! Universal zero-dependency function/tool calling engine for OpenAI (`/v1/chat/completions`),
//! Anthropic (`/v1/messages`), and Ollama (`/api/chat`) coding agents (OpenCode, Claude Code,
//! VS Code Continue/Cline/Roo, LangChain, n8n).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::json::{JsonValue, parse_json};
use crate::tokenizer::{ChatRole, MultimodalMessage};

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

/// Normalized function/tool schema accepted across OpenAI, Anthropic, and Ollama protocols.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: JsonValue,
}

/// Extracted tool invocation emitted by a language model.
#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: JsonValue,
    pub arguments_json: String,
}

/// Parses OpenAI/Ollama `tools: [{ type: "function", function: { name, description, parameters } }]`.
pub fn parse_openai_tools(val: Option<&JsonValue>) -> Vec<ToolDef> {
    let Some(arr) = val.and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let description = func
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = func
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
        out.push(ToolDef {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    out
}

/// Parses Anthropic `tools: [{ name, description, input_schema }]`.
pub fn parse_anthropic_tools(val: Option<&JsonValue>) -> Vec<ToolDef> {
    let Some(arr) = val.and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(name) = item
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let description = item
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = item
            .get("input_schema")
            .or_else(|| item.get("parameters"))
            .cloned()
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new()));
        out.push(ToolDef {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    out
}

/// Formats a compact, Qwen/Llama/Gemma-compatible system prompt instruction block declaring
/// available tools and the `<tool_call>` JSON wire convention.
pub fn build_tools_system_prompt(tools: &[ToolDef]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "# Tools\n\
         You may call one or more functions to assist with the user query.\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for t in tools {
        let mut fn_obj = BTreeMap::new();
        fn_obj.insert("name".to_owned(), JsonValue::String(t.name.clone()));
        if !t.description.is_empty() {
            fn_obj.insert(
                "description".to_owned(),
                JsonValue::String(t.description.clone()),
            );
        }
        fn_obj.insert("parameters".to_owned(), t.parameters.clone());
        let mut wrap = BTreeMap::new();
        wrap.insert("type".to_owned(), JsonValue::String("function".to_owned()));
        wrap.insert("function".to_owned(), JsonValue::Object(fn_obj));
        out.push_str(&JsonValue::Object(wrap).to_json_string());
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": \"<function-name>\", \"arguments\": {<args-json-object>}}\n\
         </tool_call>\n\
         If no tool is needed, reply directly in plain text.",
    );
    out
}

/// Injects the tool declarations into the first system message (or prepends a new system message).
pub fn inject_tools_into_messages(messages: &mut Vec<MultimodalMessage>, tools: &[ToolDef]) {
    if tools.is_empty() {
        return;
    }
    let block = build_tools_system_prompt(tools);
    if let Some(first) = messages.first_mut()
        && first.role == ChatRole::System
    {
        if !first.content.is_empty() {
            first.content.push_str("\n\n");
        }
        first.content.push_str(&block);
    } else {
        messages.insert(
            0,
            MultimodalMessage {
                role: ChatRole::System,
                content: block,
                images: Vec::new(),
            },
        );
    }
}

/// Formats an assistant message's historical `tool_calls` into `<tool_call>` blocks for prompt replay.
pub fn format_assistant_tool_calls_for_prompt(tool_calls: &[JsonValue]) -> String {
    let mut out = String::new();
    for tc in tool_calls {
        let func = tc.get("function").unwrap_or(tc);
        let Some(name) = func.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let args_val = match func.get("arguments").or_else(|| func.get("input")) {
            Some(JsonValue::String(s)) => parse_json(s)
                .unwrap_or_else(|_| JsonValue::Object(BTreeMap::new())),
            Some(other) => other.clone(),
            None => JsonValue::Object(BTreeMap::new()),
        };
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), JsonValue::String(name.to_owned()));
        obj.insert("arguments".to_owned(), args_val);
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("<tool_call>\n");
        out.push_str(&JsonValue::Object(obj).to_json_string());
        out.push_str("\n</tool_call>");
    }
    out
}

/// Extracts tool calls emitted by a model in `<tool_call>...</tool_call>`, fenced JSON, or bare
/// JSON object formats. Returns `(remaining_plain_text, parsed_tool_calls)`.
pub fn extract_tool_calls(
    text: &str,
    allowed_tools: &[ToolDef],
    id_prefix: &str,
) -> (String, Vec<ParsedToolCall>) {
    if allowed_tools.is_empty() {
        return (text.to_owned(), Vec::new());
    }

    let mut calls = Vec::new();
    let mut remaining = String::with_capacity(text.len());
    let mut cursor = 0usize;

    // Pass 1: Extract `<tool_call> ... </tool_call>` tags (Qwen2.5/Qwen3/Hermes standard).
    while let Some(rel_start) = text[cursor..].find("<tool_call>") {
        let abs_start = cursor + rel_start;
        remaining.push_str(&text[cursor..abs_start]);
        let payload_start = abs_start + "<tool_call>".len();
        if let Some(rel_end) = text[payload_start..].find("</tool_call>") {
            let abs_end = payload_start + rel_end;
            let raw = text[payload_start..abs_end].trim();
            if let Some(parsed) = parse_tool_call_json(raw, allowed_tools, id_prefix) {
                calls.push(parsed);
            } else {
                // Keep malformed block as plain text so nothing is silently lost.
                remaining.push_str(&text[abs_start..abs_end + "</tool_call>".len()]);
            }
            cursor = abs_end + "</tool_call>".len();
        } else {
            // Unclosed `<tool_call>` at end of generation: still try parsing JSON inside it.
            let raw = text[payload_start..].trim();
            if let Some(parsed) = parse_tool_call_json(raw, allowed_tools, id_prefix) {
                calls.push(parsed);
                cursor = text.len();
            } else {
                remaining.push_str(&text[abs_start..]);
                cursor = text.len();
            }
            break;
        }
    }
    if cursor < text.len() {
        remaining.push_str(&text[cursor..]);
    }

    if !calls.is_empty() {
        return (remaining.trim().to_owned(), calls);
    }

    // Pass 2: Fallback for models that emit a fenced ```json { "name": ..., "arguments": ... } ```
    // block or a single bare JSON tool-call object without XML tags.
    let trimmed = text.trim();
    if let Some(stripped) = strip_fenced_json(trimmed)
        && let Some(parsed) = parse_tool_call_json(stripped, allowed_tools, id_prefix)
    {
        return (String::new(), vec![parsed]);
    }
    if trimmed.starts_with('{')
        && trimmed.ends_with('}')
        && let Some(parsed) = parse_tool_call_json(trimmed, allowed_tools, id_prefix)
    {
        return (String::new(), vec![parsed]);
    }

    (text.to_owned(), Vec::new())
}

fn strip_fenced_json(s: &str) -> Option<&str> {
    let rest = s
        .strip_prefix("```json")
        .or_else(|| s.strip_prefix("```JSON"))
        .or_else(|| s.strip_prefix("```"))?;
    let inner = rest.strip_suffix("```")?;
    Some(inner.trim())
}

fn parse_tool_call_json(
    raw: &str,
    allowed_tools: &[ToolDef],
    id_prefix: &str,
) -> Option<ParsedToolCall> {
    let val = parse_json(raw).ok()?;
    let name = val
        .get("name")
        .or_else(|| val.get("tool"))
        .and_then(JsonValue::as_str)?
        .trim();
    if name.is_empty() || !allowed_tools.iter().any(|t| t.name == name) {
        return None;
    }
    let arguments = match val
        .get("arguments")
        .or_else(|| val.get("parameters"))
        .or_else(|| val.get("input"))
    {
        Some(JsonValue::String(s)) => {
            parse_json(s).unwrap_or_else(|_| JsonValue::Object(BTreeMap::new()))
        }
        Some(other) => other.clone(),
        None => JsonValue::Object(BTreeMap::new()),
    };
    let arguments_json = arguments.to_json_string();
    let seq = TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    Some(ParsedToolCall {
        id: format!("{id_prefix}_{seq}"),
        name: name.to_owned(),
        arguments,
        arguments_json,
    })
}
