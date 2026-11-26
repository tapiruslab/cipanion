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

/// Incremental output emitted by [`ReasoningStreamSplitter`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReasoningChunk {
    /// Tokens belonging to the model's internal reasoning/thinking block.
    pub reasoning: String,
    /// Tokens belonging to the visible assistant response.
    pub content: String,
}

const REASONING_PAIRS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("<|channel|>analysis<|message|>", "<|end|><|start|>assistant<|channel|>final<|message|>"),
    ("<|channel|>analysis", "<|channel|>final<|message|>"),
];

/// Stateful zero-allocation-friendly incremental splitter that separates reasoning/thinking
/// channels (`<think>...</think>`, `<thought>...</thought>`, GPT-OSS Harmony channels) from
/// visible assistant text across arbitrary token boundaries.
#[derive(Debug, Clone)]
pub struct ReasoningStreamSplitter {
    in_reasoning: bool,
    active_close_tag: &'static str,
    pending: String,
}

impl Default for ReasoningStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ReasoningStreamSplitter {
    pub fn new() -> Self {
        Self {
            in_reasoning: false,
            active_close_tag: "",
            pending: String::new(),
        }
    }

    /// Pushes a new streamed text delta and returns cleanly split reasoning vs content slices.
    pub fn push(&mut self, delta: &str) -> ReasoningChunk {
        let mut out = ReasoningChunk::default();
        if delta.is_empty() {
            return out;
        }
        self.pending.push_str(delta);

        loop {
            if self.in_reasoning {
                let close = self.active_close_tag;
                if let Some(pos) = self.pending.find(close) {
                    out.reasoning.push_str(&self.pending[..pos]);
                    let after = pos + close.len();
                    self.pending.drain(..after);
                    self.in_reasoning = false;
                    self.active_close_tag = "";
                    // Trim a single leading newline immediately after a closing tag for cleanliness.
                    if self.pending.starts_with('\n') && out.content.is_empty() {
                        self.pending.drain(..1);
                    }
                    continue;
                }
                // Keep only a suffix that could be a partial prefix of `close`.
                let keep = partial_suffix_match(&self.pending, &[close]);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    out.reasoning.push_str(&self.pending[..flush_len]);
                    self.pending.drain(..flush_len);
                }
                break;
            } else {
                // Find earliest opening reasoning tag in pending buffer.
                let mut earliest: Option<(usize, &'static str, &'static str)> = None;
                for &(open, close) in REASONING_PAIRS {
                    if let Some(pos) = self.pending.find(open) {
                        if earliest.is_none_or(|(best_pos, _, _)| pos < best_pos) {
                            earliest = Some((pos, open, close));
                        }
                    }
                }
                if let Some((pos, open, close)) = earliest {
                    out.content.push_str(&self.pending[..pos]);
                    let after = pos + open.len();
                    self.pending.drain(..after);
                    self.in_reasoning = true;
                    self.active_close_tag = close;
                    continue;
                }
                let open_tags: [&str; 5] = [
                    REASONING_PAIRS[0].0,
                    REASONING_PAIRS[1].0,
                    REASONING_PAIRS[2].0,
                    REASONING_PAIRS[3].0,
                    REASONING_PAIRS[4].0,
                ];
                let keep = partial_suffix_match(&self.pending, &open_tags);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    out.content.push_str(&self.pending[..flush_len]);
                    self.pending.drain(..flush_len);
                }
                break;
            }
        }

        out
    }

    /// Flushes any buffered trailing characters at end-of-stream.
    pub fn finish(&mut self) -> ReasoningChunk {
        let mut out = ReasoningChunk::default();
        if !self.pending.is_empty() {
            if self.in_reasoning {
                out.reasoning.push_str(&self.pending);
            } else {
                out.content.push_str(&self.pending);
            }
            self.pending.clear();
        }
        out
    }
}

/// Splits a completed model response into `(reasoning, visible_content)`.
pub fn split_reasoning_text(text: &str) -> (String, String) {
    let mut splitter = ReasoningStreamSplitter::new();
    let mut c1 = splitter.push(text);
    let c2 = splitter.finish();
    c1.reasoning.push_str(&c2.reasoning);
    c1.content.push_str(&c2.content);
    (c1.reasoning.trim().to_owned(), c1.content.trim().to_owned())
}

/// Returns the longest suffix byte length of `buf` that is a proper prefix of any tag in `tags`.
fn partial_suffix_match(buf: &str, tags: &[&str]) -> usize {
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    let max_check = buf.len().min(max_tag.saturating_sub(1));
    let mut best = 0usize;
    for len in 1..=max_check {
        let start = buf.len() - len;
        if !buf.is_char_boundary(start) {
            continue;
        }
        let suffix = &buf[start..];
        if tags.iter().any(|t| t.starts_with(suffix)) {
            best = len;
        }
    }
    best
}

/// Real-time events emitted by [`StreamingToolCallParser`].
#[derive(Debug, Clone)]
pub enum StreamToolEvent {
    /// Visible assistant text that is guaranteed not to be inside a `<tool_call>` tag.
    TextDelta(String),
    /// A new tool invocation began streaming (name has been identified).
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// Incremental JSON arguments delta for an in-flight tool call.
    ToolCallArgsDelta { index: usize, delta: String },
    /// A tool call completed cleanly.
    ToolCallComplete { index: usize, call: ParsedToolCall },
}

/// Stateful incremental `<tool_call>` parser enabling true real-time SSE tool-call streaming
/// (text streams with zero wait, tool names & argument deltas stream before `</tool_call>` arrives).
pub struct StreamingToolCallParser<'a> {
    allowed_tools: &'a [ToolDef],
    id_prefix: &'a str,
    pending: String,
    in_tool_block: bool,
    current_block: String,
    started_call: Option<(usize, String, String)>, // (index, id, name)
    emitted_args_bytes: usize,
    next_call_index: usize,
    emitted_any_text: bool,
    emitted_any_tool: bool,
    raw_fallback_buf: String,
}

impl<'a> StreamingToolCallParser<'a> {
    pub fn new(allowed_tools: &'a [ToolDef], id_prefix: &'a str) -> Self {
        Self {
            allowed_tools,
            id_prefix,
            pending: String::new(),
            in_tool_block: false,
            current_block: String::new(),
            started_call: None,
            emitted_args_bytes: 0,
            next_call_index: 0,
            emitted_any_text: false,
            emitted_any_tool: false,
            raw_fallback_buf: String::new(),
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.emitted_any_tool
    }

    /// Feeds newly generated visible text (after reasoning splitting) and emits streaming events.
    pub fn push(&mut self, delta: &str) -> Vec<StreamToolEvent> {
        let mut events = Vec::new();
        if delta.is_empty() {
            return events;
        }
        if self.allowed_tools.is_empty() {
            self.emitted_any_text = true;
            events.push(StreamToolEvent::TextDelta(delta.to_owned()));
            return events;
        }

        // If no `<tool_call>` and no text yet, buffer very small leading `{` / "```" prefixes
        // in case the model outputs a bare or fenced JSON tool call instead of XML tags.
        if !self.in_tool_block
            && !self.emitted_any_text
            && !self.emitted_any_tool
            && self.pending.is_empty()
        {
            self.raw_fallback_buf.push_str(delta);
            let trimmed = self.raw_fallback_buf.trim_start();
            if trimmed.is_empty() {
                return events;
            }
            if trimmed.starts_with('{') || trimmed.starts_with("```") {
                // Keep buffering bare/fenced JSON until finish() unless it grows huge or has no name.
                if self.raw_fallback_buf.len() < 8192 {
                    return events;
                }
            }
            let buf = std::mem::take(&mut self.raw_fallback_buf);
            self.pending.push_str(&buf);
        } else if !self.raw_fallback_buf.is_empty() {
            self.raw_fallback_buf.push_str(delta);
            if self.raw_fallback_buf.len() < 8192 {
                return events;
            }
            let buf = std::mem::take(&mut self.raw_fallback_buf);
            self.pending.push_str(&buf);
        } else {
            self.pending.push_str(delta);
        }

        self.drain_pending(&mut events);
        events
    }

    /// Flushes remaining buffered content at end-of-stream.
    pub fn finish(&mut self) -> Vec<StreamToolEvent> {
        let mut events = Vec::new();
        if !self.raw_fallback_buf.is_empty() {
            let buf = std::mem::take(&mut self.raw_fallback_buf);
            let (plain, calls) = extract_tool_calls(&buf, self.allowed_tools, self.id_prefix);
            if !plain.is_empty() {
                self.emitted_any_text = true;
                events.push(StreamToolEvent::TextDelta(plain));
            }
            for tc in calls {
                let idx = self.next_call_index;
                self.next_call_index += 1;
                self.emitted_any_tool = true;
                events.push(StreamToolEvent::ToolCallStart {
                    index: idx,
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                });
                events.push(StreamToolEvent::ToolCallArgsDelta {
                    index: idx,
                    delta: tc.arguments_json.clone(),
                });
                events.push(StreamToolEvent::ToolCallComplete {
                    index: idx,
                    call: tc,
                });
            }
            return events;
        }

        if self.in_tool_block {
            self.current_block.push_str(&self.pending);
            self.pending.clear();
            self.finalize_tool_block(&mut events);
        } else if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            self.emitted_any_text = true;
            events.push(StreamToolEvent::TextDelta(rem));
        }
        events
    }

    fn drain_pending(&mut self, events: &mut Vec<StreamToolEvent>) {
        loop {
            if self.in_tool_block {
                if let Some(pos) = self.pending.find("</tool_call>") {
                    self.current_block.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + "</tool_call>".len());
                    self.finalize_tool_block(events);
                    continue;
                }
                let keep = partial_suffix_match(&self.pending, &["</tool_call>"]);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    self.current_block.push_str(&self.pending[..flush_len]);
                    self.pending.drain(..flush_len);
                    self.try_emit_incremental_tool_delta(events);
                }
                break;
            } else {
                if let Some(pos) = self.pending.find("<tool_call>") {
                    let before = &self.pending[..pos];
                    if !before.is_empty() {
                        self.emitted_any_text = true;
                        events.push(StreamToolEvent::TextDelta(before.to_owned()));
                    }
                    self.pending.drain(..pos + "<tool_call>".len());
                    self.in_tool_block = true;
                    self.current_block.clear();
                    self.started_call = None;
                    self.emitted_args_bytes = 0;
                    continue;
                }
                let keep = partial_suffix_match(&self.pending, &["<tool_call>"]);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    let chunk = self.pending[..flush_len].to_owned();
                    self.pending.drain(..flush_len);
                    self.emitted_any_text = true;
                    events.push(StreamToolEvent::TextDelta(chunk));
                }
                break;
            }
        }
    }

    fn try_emit_incremental_tool_delta(&mut self, events: &mut Vec<StreamToolEvent>) {
        // 1. Detect function name as soon as `"name": "..."` completes inside the block.
        if self.started_call.is_none()
            && let Some(name) = extract_partial_json_string_field(&self.current_block, "name")
            && self.allowed_tools.iter().any(|t| t.name == name)
        {
            let idx = self.next_call_index;
            self.next_call_index += 1;
            let seq = TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
            let id = format!("{}_{seq}", self.id_prefix);
            self.emitted_any_tool = true;
            events.push(StreamToolEvent::ToolCallStart {
                index: idx,
                id: id.clone(),
                name: name.clone(),
            });
            self.started_call = Some((idx, id, name));
        }

        // 2. Stream raw JSON argument characters once `"arguments":` starts.
        if let Some((idx, _, _)) = self.started_call
            && let Some(args_slice) = extract_partial_arguments_slice(&self.current_block)
            && args_slice.len() > self.emitted_args_bytes
            && args_slice.is_char_boundary(self.emitted_args_bytes)
        {
            let delta = &args_slice[self.emitted_args_bytes..];
            if !delta.is_empty() {
                self.emitted_args_bytes = args_slice.len();
                events.push(StreamToolEvent::ToolCallArgsDelta {
                    index: idx,
                    delta: delta.to_owned(),
                });
            }
        }
    }

    fn finalize_tool_block(&mut self, events: &mut Vec<StreamToolEvent>) {
        self.in_tool_block = false;
        let raw = self.current_block.trim().to_owned();
        self.current_block.clear();
        let started = self.started_call.take();

        if let Some(mut parsed) = parse_tool_call_json(&raw, self.allowed_tools, self.id_prefix) {
            self.emitted_any_tool = true;
            let idx = if let Some((idx, id, _)) = started {
                parsed.id = id;
                // Emit any un-emitted tail of arguments if the partial slice missed closing braces.
                if let Some(args_slice) = extract_partial_arguments_slice(&raw) {
                    if args_slice.len() > self.emitted_args_bytes
                        && args_slice.is_char_boundary(self.emitted_args_bytes)
                    {
                        let tail = &args_slice[self.emitted_args_bytes..];
                        if !tail.is_empty() {
                            events.push(StreamToolEvent::ToolCallArgsDelta {
                                index: idx,
                                delta: tail.to_owned(),
                            });
                        }
                    }
                } else if self.emitted_args_bytes == 0 {
                    events.push(StreamToolEvent::ToolCallArgsDelta {
                        index: idx,
                        delta: parsed.arguments_json.clone(),
                    });
                }
                idx
            } else {
                let idx = self.next_call_index;
                self.next_call_index += 1;
                events.push(StreamToolEvent::ToolCallStart {
                    index: idx,
                    id: parsed.id.clone(),
                    name: parsed.name.clone(),
                });
                events.push(StreamToolEvent::ToolCallArgsDelta {
                    index: idx,
                    delta: parsed.arguments_json.clone(),
                });
                idx
            };
            events.push(StreamToolEvent::ToolCallComplete {
                index: idx,
                call: parsed,
            });
        } else if started.is_none() && !raw.is_empty() {
            // Malformed block before start: preserve as text so nothing is lost.
            self.emitted_any_text = true;
            events.push(StreamToolEvent::TextDelta(format!(
                "<tool_call>{raw}</tool_call>"
            )));
        }
        self.emitted_args_bytes = 0;
    }
}

fn extract_partial_json_string_field(buf: &str, field: &str) -> Option<String> {
    let needle = format!("\"{field}\"");
    let pos = buf.find(&needle)?;
    let rest = buf[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut i = 1usize;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            let lit = &rest[..=i];
            return parse_json(lit)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned));
        }
        i += 1;
    }
    None
}

fn extract_partial_arguments_slice(buf: &str) -> Option<&str> {
    for key in ["\"arguments\"", "\"parameters\"", "\"input\""] {
        if let Some(pos) = buf.find(key) {
            let rest = buf[pos + key.len()..].trim_start();
            let Some(after_colon) = rest.strip_prefix(':') else {
                continue;
            };
            let trimmed = after_colon.trim_start();
            if !trimmed.starts_with('{') {
                return None;
            }
            // Track brace depth so we stop cleanly at the matching closing `}` of arguments,
            // excluding the outer tool_call object's closing `}`.
            let bytes = trimmed.as_bytes();
            let mut depth = 0i32;
            let mut in_str = false;
            let mut esc = false;
            for (i, &b) in bytes.iter().enumerate() {
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                    continue;
                }
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(&trimmed[..=i]);
                        }
                    }
                    _ => {}
                }
            }
            return Some(trimmed);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_splitter_handles_chunked_think_and_harmony_tags() {
        let mut s = ReasoningStreamSplitter::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        for tok in ["<thi", "nk>step ", "1 + 1", "</thi", "nk>\nThe answer is 2."] {
            let c = s.push(tok);
            reasoning.push_str(&c.reasoning);
            content.push_str(&c.content);
        }
        let end = s.finish();
        reasoning.push_str(&end.reasoning);
        content.push_str(&end.content);
        assert_eq!(reasoning, "step 1 + 1");
        assert_eq!(content, "The answer is 2.");

        let (r2, c2) = split_reasoning_text(
            "<|channel|>analysis<|message|>check sql<|end|><|start|>assistant<|channel|>final<|message|>SELECT 1;",
        );
        assert_eq!(r2, "check sql");
        assert_eq!(c2, "SELECT 1;");
    }

    #[test]
    fn streaming_tool_parser_emits_real_time_name_and_argument_deltas() {
        let tools = vec![ToolDef {
            name: "get_weather".to_owned(),
            description: "Weather".to_owned(),
            parameters: JsonValue::Object(BTreeMap::new()),
        }];
        let mut parser = StreamingToolCallParser::new(&tools, "call_test");
        let mut events = Vec::new();
        for tok in [
            "Checking ",
            "now.<tool_",
            "call>{\"name\":\"get_weather\",",
            "\"arguments\":{\"city\":",
            "\"Kuala Lumpur\"}}",
            "</tool_call>",
        ] {
            events.extend(parser.push(tok));
        }
        events.extend(parser.finish());

        let text: String = events
            .iter()
            .filter_map(|e| match e {
                StreamToolEvent::TextDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Checking now.");

        let started = events.iter().any(|e| {
            matches!(e, StreamToolEvent::ToolCallStart { name, .. } if name == "get_weather")
        });
        assert!(started);

        let args_streamed: String = events
            .iter()
            .filter_map(|e| match e {
                StreamToolEvent::ToolCallArgsDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(args_streamed, r#"{"city":"Kuala Lumpur"}"#);
    }
}
