//! Zero-dependency Strict JSON Schema Grammar Engine for decoder-level Structured Outputs.
//!
//! Supports OpenAI `response_format: { type: "json_schema", json_schema: { schema: ... } }` and
//! Ollama `format: { ... }` schemas with incremental byte-level prefix validation:
//! - Types: `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, and type unions
//! - Object constraints: `properties`, `required`, `additionalProperties` (bool or sub-schema), no duplicate keys
//! - Array constraints: `items`, `minItems`, `maxItems`
//! - String constraints: `enum`, `const`, `minLength`, `maxLength`
//! - Numeric constraints: `minimum`, `maximum`, integer vs floating-point validation
//! - Combinators & references: `anyOf`, `oneOf`, `$defs` / `definitions` + local `$ref`
//! - **Single-Pass Reasoning Mode**: optionally permits `<think>...</think>`, `<thought>...</thought>`,
//!   or GPT-OSS `<|channel|>analysis...<|channel|>final<|message|>` reasoning prefixes before enforcing
//!   strict schema conformance on the final JSON output.

use std::collections::{BTreeMap, BTreeSet};

use crate::json::{JsonValue, parse_json};
use crate::sampler::JsonConstraint;

const MAX_SCHEMA_DEPTH: usize = 32;

/// Unified structured output constraint enforced at token-sampling time.
#[derive(Debug, Clone)]
pub enum StructuredOutputConstraint {
    /// Generic valid JSON object/array constraint (`response_format: json_object` / `format: "json"`).
    JsonObject(JsonConstraint),
    /// Strict JSON Schema grammar constraint (`response_format: json_schema` / `format: { ... }`).
    JsonSchema(Box<JsonSchemaConstraint>),
}

impl StructuredOutputConstraint {
    #[inline]
    pub fn is_complete(&self) -> bool {
        match self {
            Self::JsonObject(c) => c.is_complete(),
            Self::JsonSchema(c) => c.is_complete(),
        }
    }

    #[inline]
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        match self {
            Self::JsonObject(c) => c.accepts_bytes(bytes),
            Self::JsonSchema(c) => c.accepts_bytes(bytes),
        }
    }

    #[inline]
    pub fn advance(&mut self, bytes: &[u8]) {
        match self {
            Self::JsonObject(c) => c.advance(bytes),
            Self::JsonSchema(c) => c.advance(bytes),
        }
    }
}

/// Internal compiled JSON Schema node.
#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer {
        minimum: Option<f64>,
        maximum: Option<f64>,
    },
    Number {
        minimum: Option<f64>,
        maximum: Option<f64>,
    },
    String {
        min_length: Option<usize>,
        max_length: Option<usize>,
    },
    Enum(Vec<JsonValue>),
    Array {
        items: Box<SchemaNode>,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object {
        properties: BTreeMap<String, SchemaNode>,
        required: BTreeSet<String>,
        additional: AdditionalProps,
    },
    AnyOf(Vec<SchemaNode>),
}

#[derive(Debug, Clone)]
enum AdditionalProps {
    AllowAny,
    Disallow,
    Schema(Box<SchemaNode>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ThinkingPhase {
    /// No thinking tag seen yet; whitespace, opening thinking tag, or schema start allowed.
    Ready,
    /// Inside `<think>...</think>` or similar block; wait for matching close tag.
    InThinking { close_tag: &'static str },
    /// Thinking finished (or skipped); strictly enforce JSON Schema from `json_start`.
    EnforcingJson,
}

const THINK_TAG_PAIRS: &[(&str, &str)] = &[
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("<|channel|>analysis", "<|channel|>final<|message|>"),
];

/// Incremental byte-level JSON Schema constraint for decoder token masking.
#[derive(Debug, Clone)]
pub struct JsonSchemaConstraint {
    root: SchemaNode,
    allow_thinking_prefix: bool,
    thinking_phase: ThinkingPhase,
    buffer: Vec<u8>,
    json_start: usize,
    completed: bool,
}

impl JsonSchemaConstraint {
    /// Compiles a JSON Schema document into a streaming decoder constraint.
    pub fn from_schema(schema: &JsonValue, allow_thinking_prefix: bool) -> Self {
        let defs = collect_defs(schema);
        let root = compile_node(schema, &defs, 0);
        let thinking_phase = if allow_thinking_prefix {
            ThinkingPhase::Ready
        } else {
            ThinkingPhase::EnforcingJson
        };
        Self {
            root,
            allow_thinking_prefix,
            thinking_phase,
            buffer: Vec::with_capacity(256),
            json_start: 0,
            completed: false,
        }
    }

    /// Returns `true` once a complete, schema-valid top-level JSON value has been emitted.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.completed
    }

    /// Returns `true` if appending `bytes` keeps the output on a valid prefix path of the schema.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if self.completed {
            return bytes.iter().all(|b| b.is_ascii_whitespace());
        }
        let mut probe = self.clone();
        probe.advance_checked(bytes)
    }

    /// Advances the constraint state with emitted token `bytes`.
    pub fn advance(&mut self, bytes: &[u8]) {
        let _ = self.advance_checked(bytes);
    }

    /// Validates a complete parsed [`JsonValue`] against the compiled schema.
    pub fn validate_value(&self, val: &JsonValue) -> bool {
        validate_complete(&self.root, val)
    }

    fn advance_checked(&mut self, bytes: &[u8]) -> bool {
        if self.completed {
            if bytes.iter().all(|b| b.is_ascii_whitespace()) {
                self.buffer.extend_from_slice(bytes);
                return true;
            }
            return false;
        }

        self.buffer.extend_from_slice(bytes);

        if self.allow_thinking_prefix {
            match self.thinking_phase {
                ThinkingPhase::Ready => {
                    let s = match std::str::from_utf8(&self.buffer) {
                        Ok(v) => v,
                        Err(_) => {
                            // Incomplete UTF-8 inside non-JSON prefix: only valid if could still be whitespace/tag.
                            return false;
                        }
                    };
                    let trimmed = s.trim_start();
                    if trimmed.is_empty() {
                        return true;
                    }
                    // Check if we opened a known thinking tag.
                    for &(open, close) in THINK_TAG_PAIRS {
                        if trimmed.starts_with(open) {
                            self.thinking_phase = ThinkingPhase::InThinking { close_tag: close };
                            return self.check_thinking_close();
                        }
                        if open.starts_with(trimmed) {
                            // Valid prefix of a thinking open tag (e.g. "<thi").
                            return true;
                        }
                    }
                    // Otherwise model chose to jump straight into JSON without thinking.
                    let leading_ws = s.len() - trimmed.len();
                    self.json_start = leading_ws;
                    self.thinking_phase = ThinkingPhase::EnforcingJson;
                }
                ThinkingPhase::InThinking { .. } => {
                    return self.check_thinking_close();
                }
                ThinkingPhase::EnforcingJson => {}
            }
        }

        self.validate_json_prefix()
    }

    fn check_thinking_close(&mut self) -> bool {
        let ThinkingPhase::InThinking { close_tag } = self.thinking_phase else {
            return true;
        };
        // Inside thinking block, arbitrary UTF-8 (or incomplete trailing UTF-8 sequence) is allowed.
        let lossy = String::from_utf8_lossy(&self.buffer);
        if let Some(pos) = lossy.find(close_tag) {
            let after = pos + close_tag.len();
            // Byte position in self.buffer matches lossy when thinking is valid UTF-8 before close_tag.
            if let Some(raw_pos) = find_subslice(&self.buffer, close_tag.as_bytes()) {
                self.json_start = raw_pos + close_tag.len();
                self.thinking_phase = ThinkingPhase::EnforcingJson;
                return self.validate_json_prefix();
            }
            let _ = after;
        }
        true
    }

    fn validate_json_prefix(&mut self) -> bool {
        let slice = &self.buffer[self.json_start..];
        let mut cur = PrefixCursor {
            bytes: slice,
            pos: 0,
        };
        match cur.check_node(&self.root, 0) {
            ParseOutcome::Incomplete => true,
            ParseOutcome::Complete => {
                cur.skip_ws();
                if cur.pos == cur.bytes.len() {
                    self.completed = true;
                    true
                } else {
                    false
                }
            }
            ParseOutcome::Invalid => false,
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn collect_defs(root: &JsonValue) -> BTreeMap<String, JsonValue> {
    let mut defs = BTreeMap::new();
    for key in ["$defs", "definitions"] {
        if let Some(obj) = root.get(key).and_then(JsonValue::as_object) {
            for (k, v) in obj {
                defs.insert(k.clone(), v.clone());
            }
        }
    }
    defs
}

fn compile_node(val: &JsonValue, defs: &BTreeMap<String, JsonValue>, depth: usize) -> SchemaNode {
    if depth >= MAX_SCHEMA_DEPTH {
        return SchemaNode::Any;
    }
    let Some(obj) = val.as_object() else {
        return if val.as_bool() == Some(false) {
            SchemaNode::Enum(Vec::new())
        } else {
            SchemaNode::Any
        };
    };

    // Resolve local `$ref` (`#/$defs/Name` or `#/definitions/Name`).
    if let Some(ref_str) = obj.get("$ref").and_then(JsonValue::as_str) {
        let name = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"));
        if let Some(def_name) = name
            && let Some(target) = defs.get(def_name)
        {
            return compile_node(target, defs, depth + 1);
        }
    }

    // `const` exact value.
    if let Some(c) = obj.get("const") {
        return SchemaNode::Enum(vec![c.clone()]);
    }

    // `enum` set of allowed values.
    if let Some(arr) = obj.get("enum").and_then(JsonValue::as_array) {
        return SchemaNode::Enum(arr.to_vec());
    }

    // `anyOf` / `oneOf` union branches.
    for comb in ["anyOf", "oneOf"] {
        if let Some(arr) = obj.get(comb).and_then(JsonValue::as_array) {
            let branches: Vec<SchemaNode> = arr
                .iter()
                .map(|sub| compile_node(sub, defs, depth + 1))
                .collect();
            if !branches.is_empty() {
                return SchemaNode::AnyOf(branches);
            }
        }
    }

    // Type union array: e.g. `"type": ["string", "null"]`.
    if let Some(types) = obj.get("type").and_then(JsonValue::as_array) {
        let mut branches = Vec::new();
        for t in types {
            if let Some(ts) = t.as_str() {
                branches.push(compile_typed(ts, obj, defs, depth));
            }
        }
        if !branches.is_empty() {
            return if branches.len() == 1 {
                branches.remove(0)
            } else {
                SchemaNode::AnyOf(branches)
            };
        }
    }

    let type_name = obj.get("type").and_then(JsonValue::as_str).or_else(|| {
        if obj.contains_key("properties") || obj.contains_key("required") {
            Some("object")
        } else if obj.contains_key("items") {
            Some("array")
        } else {
            None
        }
    });

    match type_name {
        Some(t) => compile_typed(t, obj, defs, depth),
        None => SchemaNode::Any,
    }
}

fn compile_typed(
    type_name: &str,
    obj: &BTreeMap<String, JsonValue>,
    defs: &BTreeMap<String, JsonValue>,
    depth: usize,
) -> SchemaNode {
    match type_name {
        "null" => SchemaNode::Null,
        "boolean" => SchemaNode::Bool,
        "integer" => SchemaNode::Integer {
            minimum: obj.get("minimum").and_then(JsonValue::as_f64),
            maximum: obj.get("maximum").and_then(JsonValue::as_f64),
        },
        "number" => SchemaNode::Number {
            minimum: obj.get("minimum").and_then(JsonValue::as_f64),
            maximum: obj.get("maximum").and_then(JsonValue::as_f64),
        },
        "string" => SchemaNode::String {
            min_length: obj
                .get("minLength")
                .and_then(JsonValue::as_u64)
                .map(|v| v as usize),
            max_length: obj
                .get("maxLength")
                .and_then(JsonValue::as_u64)
                .map(|v| v as usize),
        },
        "array" => {
            let items = obj
                .get("items")
                .map(|s| compile_node(s, defs, depth + 1))
                .unwrap_or(SchemaNode::Any);
            let min_items = obj
                .get("minItems")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0) as usize;
            let max_items = obj
                .get("maxItems")
                .and_then(JsonValue::as_u64)
                .map(|v| v as usize);
            SchemaNode::Array {
                items: Box::new(items),
                min_items,
                max_items,
            }
        }
        "object" => {
            let mut properties = BTreeMap::new();
            if let Some(props) = obj.get("properties").and_then(JsonValue::as_object) {
                for (k, v) in props {
                    properties.insert(k.clone(), compile_node(v, defs, depth + 1));
                }
            }
            let mut required = BTreeSet::new();
            if let Some(req) = obj.get("required").and_then(JsonValue::as_array) {
                for item in req {
                    if let Some(s) = item.as_str() {
                        required.insert(s.to_owned());
                    }
                }
            }
            let additional = match obj.get("additionalProperties") {
                Some(JsonValue::Bool(false)) => AdditionalProps::Disallow,
                Some(JsonValue::Bool(true)) | None => AdditionalProps::AllowAny,
                Some(sub) => AdditionalProps::Schema(Box::new(compile_node(sub, defs, depth + 1))),
            };
            SchemaNode::Object {
                properties,
                required,
                additional,
            }
        }
        _ => SchemaNode::Any,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseOutcome {
    Complete,
    Incomplete,
    Invalid,
}

#[derive(Clone)]
struct PrefixCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PrefixCursor<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn check_node(&mut self, node: &SchemaNode, depth: usize) -> ParseOutcome {
        if depth > MAX_SCHEMA_DEPTH {
            return ParseOutcome::Invalid;
        }
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return ParseOutcome::Incomplete;
        }
        match node {
            SchemaNode::Any => self.check_any(depth),
            SchemaNode::Null => self.check_literal(b"null"),
            SchemaNode::Bool => self.check_bool(),
            SchemaNode::Integer { minimum, maximum } => {
                self.check_number(true, *minimum, *maximum)
            }
            SchemaNode::Number { minimum, maximum } => {
                self.check_number(false, *minimum, *maximum)
            }
            SchemaNode::String {
                min_length,
                max_length,
            } => self.check_string(*min_length, *max_length),
            SchemaNode::Enum(values) => self.check_enum(values),
            SchemaNode::Array {
                items,
                min_items,
                max_items,
            } => self.check_array(items, *min_items, *max_items, depth),
            SchemaNode::Object {
                properties,
                required,
                additional,
            } => self.check_object(properties, required, additional, depth),
            SchemaNode::AnyOf(branches) => {
                let saved = self.pos;
                let mut any_incomplete = false;
                for branch in branches {
                    let mut sub = self.clone();
                    match sub.check_node(branch, depth + 1) {
                        ParseOutcome::Complete => {
                            self.pos = sub.pos;
                            return ParseOutcome::Complete;
                        }
                        ParseOutcome::Incomplete => {
                            any_incomplete = true;
                        }
                        ParseOutcome::Invalid => {}
                    }
                    self.pos = saved;
                }
                if any_incomplete {
                    self.pos = self.bytes.len();
                    ParseOutcome::Incomplete
                } else {
                    ParseOutcome::Invalid
                }
            }
        }
    }

    fn check_literal(&mut self, lit: &[u8]) -> ParseOutcome {
        let rem = &self.bytes[self.pos..];
        let cmp_len = rem.len().min(lit.len());
        if rem[..cmp_len] != lit[..cmp_len] {
            return ParseOutcome::Invalid;
        }
        if rem.len() < lit.len() {
            self.pos = self.bytes.len();
            return ParseOutcome::Incomplete;
        }
        self.pos += lit.len();
        ParseOutcome::Complete
    }

    fn check_bool(&mut self) -> ParseOutcome {
        let saved = self.pos;
        match self.check_literal(b"true") {
            ParseOutcome::Invalid => {
                self.pos = saved;
                self.check_literal(b"false")
            }
            other => other,
        }
    }

    fn check_number(
        &mut self,
        integer_only: bool,
        minimum: Option<f64>,
        maximum: Option<f64>,
    ) -> ParseOutcome {
        let start = self.pos;
        let len = self.bytes.len();

        // Optional leading minus.
        if self.pos < len && self.bytes[self.pos] == b'-' {
            if let Some(min_v) = minimum
                && min_v >= 0.0
            {
                return ParseOutcome::Invalid;
            }
            self.pos += 1;
            if self.pos >= len {
                return ParseOutcome::Incomplete;
            }
        }

        // Integer part.
        match self.bytes.get(self.pos).copied() {
            Some(b'0') => {
                self.pos += 1;
                // Leading zero cannot be followed by another digit.
                if let Some(b'0'..=b'9') = self.bytes.get(self.pos).copied() {
                    return ParseOutcome::Invalid;
                }
            }
            Some(b'1'..=b'9') => {
                while self.pos < len && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            None => return ParseOutcome::Incomplete,
            _ => return ParseOutcome::Invalid,
        }

        // Fractional part (forbidden for integer).
        if self.pos < len && self.bytes[self.pos] == b'.' {
            if integer_only {
                return ParseOutcome::Invalid;
            }
            self.pos += 1;
            if self.pos >= len {
                return ParseOutcome::Incomplete;
            }
            if !self.bytes[self.pos].is_ascii_digit() {
                return ParseOutcome::Invalid;
            }
            while self.pos < len && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }

        // Exponent part (forbidden for integer).
        if self.pos < len && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E') {
            if integer_only {
                return ParseOutcome::Invalid;
            }
            self.pos += 1;
            if self.pos >= len {
                return ParseOutcome::Incomplete;
            }
            if self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-' {
                self.pos += 1;
                if self.pos >= len {
                    return ParseOutcome::Incomplete;
                }
            }
            if !self.bytes[self.pos].is_ascii_digit() {
                return ParseOutcome::Invalid;
            }
            while self.pos < len && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }

        // If the number runs up to the end of input, it could still receive more digits.
        if self.pos == len {
            // Check premature overflow only when strictly positive & > max without decimals.
            if let Ok(s) = std::str::from_utf8(&self.bytes[start..self.pos])
                && let Ok(v) = s.parse::<f64>()
                && let Some(max_v) = maximum
                && v >= 0.0
                && max_v >= 0.0
                && v > max_v
            {
                return ParseOutcome::Invalid;
            }
            return ParseOutcome::Incomplete;
        }

        // Delimiter reached: verify numeric range.
        let Ok(s) = std::str::from_utf8(&self.bytes[start..self.pos]) else {
            return ParseOutcome::Invalid;
        };
        let Ok(val) = s.parse::<f64>() else {
            return ParseOutcome::Invalid;
        };
        if !val.is_finite() {
            return ParseOutcome::Invalid;
        }
        if let Some(min_v) = minimum
            && val < min_v
        {
            return ParseOutcome::Invalid;
        }
        if let Some(max_v) = maximum
            && val > max_v
        {
            return ParseOutcome::Invalid;
        }
        ParseOutcome::Complete
    }

    fn check_string(&mut self, min_length: Option<usize>, max_length: Option<usize>) -> ParseOutcome {
        if self.peek() != Some(b'"') {
            return ParseOutcome::Invalid;
        }
        self.pos += 1;
        let mut char_count = 0usize;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if let Some(min_l) = min_length
                    && char_count < min_l
                {
                    return ParseOutcome::Invalid;
                }
                self.pos += 1;
                return ParseOutcome::Complete;
            }
            if b < 0x20 {
                return ParseOutcome::Invalid;
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return ParseOutcome::Incomplete;
                }
                let esc = self.bytes[self.pos];
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        self.pos += 1;
                        char_count += 1;
                    }
                    b'u' => {
                        self.pos += 1;
                        for _ in 0..4 {
                            if self.pos >= self.bytes.len() {
                                return ParseOutcome::Incomplete;
                            }
                            if !self.bytes[self.pos].is_ascii_hexdigit() {
                                return ParseOutcome::Invalid;
                            }
                            self.pos += 1;
                        }
                        char_count += 1;
                    }
                    _ => return ParseOutcome::Invalid,
                }
            } else {
                // Count UTF-8 leading bytes as characters.
                if (b & 0xC0) != 0x80 {
                    char_count += 1;
                }
                self.pos += 1;
            }
            if let Some(max_l) = max_length
                && char_count > max_l
            {
                return ParseOutcome::Invalid;
            }
        }
        ParseOutcome::Incomplete
    }

    fn check_enum(&mut self, values: &[JsonValue]) -> ParseOutcome {
        if values.is_empty() {
            return ParseOutcome::Invalid;
        }
        let rem = &self.bytes[self.pos..];
        let mut any_prefix = false;
        let mut best_complete_len: Option<usize> = None;

        for val in values {
            let serialized = val.to_json_string();
            let target = serialized.as_bytes();
            let cmp = rem.len().min(target.len());
            if rem[..cmp] == target[..cmp] {
                if rem.len() < target.len() {
                    any_prefix = true;
                } else {
                    // For numbers/identifiers, ensure next byte is a valid delimiter or EOF.
                    let after = rem.get(target.len()).copied();
                    let is_delim = matches!(
                        after,
                        None | Some(b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']')
                    );
                    if is_delim || matches!(val, JsonValue::String(_)) {
                        best_complete_len = Some(
                            best_complete_len.map_or(target.len(), |prev| prev.max(target.len())),
                        );
                    }
                }
            }
        }

        if let Some(clen) = best_complete_len {
            // If rem is strictly longer than clen, consume clen and mark complete.
            // If rem == clen and another enum item has clen as a proper prefix, keep Incomplete if ambiguous.
            if rem.len() > clen || !any_prefix {
                self.pos += clen;
                return ParseOutcome::Complete;
            }
            self.pos = self.bytes.len();
            return ParseOutcome::Incomplete;
        }
        if any_prefix {
            self.pos = self.bytes.len();
            ParseOutcome::Incomplete
        } else {
            ParseOutcome::Invalid
        }
    }

    fn check_array(
        &mut self,
        item_schema: &SchemaNode,
        min_items: usize,
        max_items: Option<usize>,
        depth: usize,
    ) -> ParseOutcome {
        if self.peek() != Some(b'[') {
            return ParseOutcome::Invalid;
        }
        self.pos += 1;
        let mut count = 0usize;

        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return ParseOutcome::Incomplete;
        }
        if self.peek() == Some(b']') {
            if count < min_items {
                return ParseOutcome::Invalid;
            }
            self.pos += 1;
            return ParseOutcome::Complete;
        }

        loop {
            if let Some(max_n) = max_items
                && count >= max_n
            {
                return ParseOutcome::Invalid;
            }
            match self.check_node(item_schema, depth + 1) {
                ParseOutcome::Incomplete => return ParseOutcome::Incomplete,
                ParseOutcome::Invalid => return ParseOutcome::Invalid,
                ParseOutcome::Complete => count += 1,
            }
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return ParseOutcome::Incomplete;
            }
            match self.bytes[self.pos] {
                b',' => {
                    if let Some(max_n) = max_items
                        && count >= max_n
                    {
                        return ParseOutcome::Invalid;
                    }
                    self.pos += 1;
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return ParseOutcome::Incomplete;
                    }
                }
                b']' => {
                    if count < min_items {
                        return ParseOutcome::Invalid;
                    }
                    self.pos += 1;
                    return ParseOutcome::Complete;
                }
                _ => return ParseOutcome::Invalid,
            }
        }
    }

    fn check_object(
        &mut self,
        properties: &BTreeMap<String, SchemaNode>,
        required: &BTreeSet<String>,
        additional: &AdditionalProps,
        depth: usize,
    ) -> ParseOutcome {
        if self.peek() != Some(b'{') {
            return ParseOutcome::Invalid;
        }
        self.pos += 1;
        let mut seen_keys: BTreeSet<String> = BTreeSet::new();

        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return ParseOutcome::Incomplete;
        }
        if self.peek() == Some(b'}') {
            if !required.is_empty() {
                return ParseOutcome::Invalid;
            }
            self.pos += 1;
            return ParseOutcome::Complete;
        }

        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return ParseOutcome::Incomplete;
            }
            if self.peek() != Some(b'"') {
                return ParseOutcome::Invalid;
            }

            let key_start = self.pos;
            match self.parse_key_string() {
                KeyOutcome::Invalid => return ParseOutcome::Invalid,
                KeyOutcome::Incomplete(partial_raw) => {
                    // When `additionalProperties: false`, verify partial key is a prefix of some
                    // remaining allowed property name so the decoder guides keys accurately.
                    if matches!(additional, AdditionalProps::Disallow) {
                        let any_match = properties.keys().any(|k| {
                            !seen_keys.contains(k) && k.as_bytes().starts_with(partial_raw)
                        });
                        if !any_match {
                            return ParseOutcome::Invalid;
                        }
                    }
                    return ParseOutcome::Incomplete;
                }
                KeyOutcome::Complete(key_name) => {
                    let _ = key_start;
                    if seen_keys.contains(&key_name) {
                        return ParseOutcome::Invalid;
                    }
                    let val_schema: &SchemaNode = if let Some(prop_schema) = properties.get(&key_name)
                    {
                        prop_schema
                    } else {
                        match additional {
                            AdditionalProps::Disallow => return ParseOutcome::Invalid,
                            AdditionalProps::AllowAny => &SchemaNode::Any,
                            AdditionalProps::Schema(sub) => sub.as_ref(),
                        }
                    };
                    seen_keys.insert(key_name);

                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return ParseOutcome::Incomplete;
                    }
                    if self.bytes[self.pos] != b':' {
                        return ParseOutcome::Invalid;
                    }
                    self.pos += 1;

                    match self.check_node(val_schema, depth + 1) {
                        ParseOutcome::Incomplete => return ParseOutcome::Incomplete,
                        ParseOutcome::Invalid => return ParseOutcome::Invalid,
                        ParseOutcome::Complete => {}
                    }
                }
            }

            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return ParseOutcome::Incomplete;
            }
            match self.bytes[self.pos] {
                b',' => {
                    // If additionalProperties is disallowed and all known properties are already emitted,
                    // forbid a trailing comma.
                    if matches!(additional, AdditionalProps::Disallow)
                        && seen_keys.len() >= properties.len()
                    {
                        return ParseOutcome::Invalid;
                    }
                    self.pos += 1;
                }
                b'}' => {
                    if !required.iter().all(|req| seen_keys.contains(req)) {
                        return ParseOutcome::Invalid;
                    }
                    self.pos += 1;
                    return ParseOutcome::Complete;
                }
                _ => return ParseOutcome::Invalid,
            }
        }
    }

    fn parse_key_string(&mut self) -> KeyOutcome<'a> {
        debug_assert_eq!(self.peek(), Some(b'"'));
        let content_start = self.pos + 1;
        let saved = self.pos;
        match self.check_string(None, None) {
            ParseOutcome::Invalid => KeyOutcome::Invalid,
            ParseOutcome::Incomplete => {
                KeyOutcome::Incomplete(&self.bytes[content_start..])
            }
            ParseOutcome::Complete => {
                let raw_literal = &self.bytes[saved..self.pos];
                let Ok(s) = std::str::from_utf8(raw_literal) else {
                    return KeyOutcome::Invalid;
                };
                match parse_json(s) {
                    Ok(JsonValue::String(decoded)) => KeyOutcome::Complete(decoded),
                    _ => KeyOutcome::Invalid,
                }
            }
        }
    }

    fn check_any(&mut self, depth: usize) -> ParseOutcome {
        self.skip_ws();
        match self.peek() {
            None => ParseOutcome::Incomplete,
            Some(b'{') => self.check_object(
                &BTreeMap::new(),
                &BTreeSet::new(),
                &AdditionalProps::AllowAny,
                depth,
            ),
            Some(b'[') => self.check_array(&SchemaNode::Any, 0, None, depth),
            Some(b'"') => self.check_string(None, None),
            Some(b't' | b'f') => self.check_bool(),
            Some(b'n') => self.check_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.check_number(false, None, None),
            _ => ParseOutcome::Invalid,
        }
    }
}

enum KeyOutcome<'a> {
    Complete(String),
    Incomplete(&'a [u8]),
    Invalid,
}

fn validate_complete(node: &SchemaNode, val: &JsonValue) -> bool {
    match node {
        SchemaNode::Any => true,
        SchemaNode::Null => matches!(val, JsonValue::Null),
        SchemaNode::Bool => matches!(val, JsonValue::Bool(_)),
        SchemaNode::Integer { minimum, maximum } => {
            let Some(n) = val.as_f64() else {
                return false;
            };
            if !n.is_finite() || n.fract() != 0.0 {
                return false;
            }
            minimum.is_none_or(|m| n >= m) && maximum.is_none_or(|m| n <= m)
        }
        SchemaNode::Number { minimum, maximum } => {
            let Some(n) = val.as_f64() else {
                return false;
            };
            n.is_finite() && minimum.is_none_or(|m| n >= m) && maximum.is_none_or(|m| n <= m)
        }
        SchemaNode::String {
            min_length,
            max_length,
        } => {
            let Some(s) = val.as_str() else {
                return false;
            };
            let len = s.chars().count();
            min_length.is_none_or(|m| len >= m) && max_length.is_none_or(|m| len <= m)
        }
        SchemaNode::Enum(allowed) => allowed.iter().any(|a| a == val),
        SchemaNode::Array {
            items,
            min_items,
            max_items,
        } => {
            let Some(arr) = val.as_array() else {
                return false;
            };
            if arr.len() < *min_items || max_items.is_some_and(|m| arr.len() > m) {
                return false;
            }
            arr.iter().all(|el| validate_complete(items, el))
        }
        SchemaNode::Object {
            properties,
            required,
            additional,
        } => {
            let Some(map) = val.as_object() else {
                return false;
            };
            if !required.iter().all(|k| map.contains_key(k)) {
                return false;
            }
            for (k, v) in map {
                if let Some(ps) = properties.get(k) {
                    if !validate_complete(ps, v) {
                        return false;
                    }
                } else {
                    match additional {
                        AdditionalProps::AllowAny => {}
                        AdditionalProps::Disallow => return false,
                        AdditionalProps::Schema(sub) => {
                            if !validate_complete(sub, v) {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        }
        SchemaNode::AnyOf(branches) => branches.iter().any(|b| validate_complete(b, val)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_enforces_required_keys_enum_and_types() {
        let schema = parse_json(
            r#"{
                "type": "object",
                "properties": {
                    "status": { "type": "string", "enum": ["paid", "pending"] },
                    "amount": { "type": "integer", "minimum": 1, "maximum": 10000 },
                    "tags": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 2 }
                },
                "required": ["status", "amount"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();

        let mut c = JsonSchemaConstraint::from_schema(&schema, false);
        // Reject unknown key prefix when additionalProperties=false
        assert!(!c.accepts_bytes(br#"{"foo"#));
        // Reject premature close missing required fields
        assert!(!c.accepts_bytes(b"{}"));

        // Stream valid object token-by-token
        for chunk in [
            r#"{"sta"#,
            r#"tus":"pa"#,
            r#"id","am"#,
            r#"ount":42,"#,
            r#""tags":["inv"]}"#,
        ] {
            assert!(c.accepts_bytes(chunk.as_bytes()), "failed chunk: {chunk}");
            c.advance(chunk.as_bytes());
        }
        assert!(c.is_complete());

        // Reject invalid enum value
        let c2 = JsonSchemaConstraint::from_schema(&schema, false);
        assert!(!c2.accepts_bytes(br#"{"status":"unknown""#));

        // Reject float for integer field
        let c3 = JsonSchemaConstraint::from_schema(&schema, false);
        assert!(!c3.accepts_bytes(br#"{"status":"paid","amount":12.5}"#));

        // Reject array exceeding maxItems
        let c4 = JsonSchemaConstraint::from_schema(&schema, false);
        assert!(!c4.accepts_bytes(br#"{"status":"paid","amount":5,"tags":["a","b","c"]}"#));
    }

    #[test]
    fn schema_single_pass_thinking_prefix_then_strict_json() {
        let schema = parse_json(
            r#"{
                "type": "object",
                "properties": { "answer": { "type": "integer" } },
                "required": ["answer"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();

        let mut c = JsonSchemaConstraint::from_schema(&schema, true);
        for chunk in [
            "<thi",
            "nk>Let me compute 6 * 7 = 42.</thi",
            "nk>\n",
            r#"{"ans"#,
            r#"wer":42}"#,
        ] {
            assert!(c.accepts_bytes(chunk.as_bytes()), "chunk rejected: {chunk}");
            c.advance(chunk.as_bytes());
        }
        assert!(c.is_complete());

        // After </think>, invalid JSON must be rejected strictly
        let mut c2 = JsonSchemaConstraint::from_schema(&schema, true);
        c2.advance(b"<think>thinking</think>\n");
        assert!(!c2.accepts_bytes(b"Here is the answer: "));
        assert!(c2.accepts_bytes(br#"{"answer":7}"#));
    }

    #[test]
    fn schema_resolves_defs_ref_and_any_of() {
        let schema = parse_json(
            r##"{
                "$defs": {
                    "Item": {
                        "type": "object",
                        "properties": { "name": { "type": "string", "minLength": 2 } },
                        "required": ["name"],
                        "additionalProperties": false
                    }
                },
                "type": "object",
                "properties": {
                    "item": { "anyOf": [ { "$ref": "#/$defs/Item" }, { "type": "null" } ] }
                },
                "required": ["item"],
                "additionalProperties": false
            }"##,
        )
        .unwrap();

        let mut c_null = JsonSchemaConstraint::from_schema(&schema, false);
        assert!(c_null.accepts_bytes(br#"{"item":null}"#));
        c_null.advance(br#"{"item":null}"#);
        assert!(c_null.is_complete());

        let mut c_obj = JsonSchemaConstraint::from_schema(&schema, false);
        assert!(!c_obj.accepts_bytes(br#"{"item":{"name":"x"}}"#)); // minLength: 2
        assert!(c_obj.accepts_bytes(br#"{"item":{"name":"ok"}}"#));
        c_obj.advance(br#"{"item":{"name":"ok"}}"#);
        assert!(c_obj.is_complete());
    }
}
