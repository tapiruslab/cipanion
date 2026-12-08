//! Pure-Rust GGUF tokenizer supporting SentencePiece (`llama`) and Byte-Level BPE (`gpt2`/`qwen`/`llama3`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use cipanion_core::GgufIndex;

use crate::error::{Result, RuntimeError};

/// SentencePiece word-boundary marker (`▁`, U+2581).
const SPM_SPACE: char = '\u{2581}';

/// Tokenizer algorithm encoded inside GGUF metadata (`tokenizer.ggml.model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece,
    Bpe,
}

/// Chat role used when applying built-in chat templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl ChatRole {
    pub fn parse(role: &str) -> Self {
        match role.trim().to_ascii_lowercase().as_str() {
            "system" | "developer" => Self::System,
            "assistant" => Self::Assistant,
            _ => Self::User,
        }
    }
}

/// Single chat turn for OpenAI-compatible `/v1/chat/completions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

/// Multimodal chat turn carrying text plus optional base64 image data URLs (`data:image/...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultimodalMessage {
    pub role: ChatRole,
    pub content: String,
    pub images: Vec<String>,
}

/// Chat prompt template format detected from GGUF tokenizer metadata and special tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatTemplateFormat {
    Llama3,
    Llama4,
    CommandR,
    Granite,
    Phi4,
    Phi3,
    Zephyr,
    Tulu,
    DeepSeek,
    SmolVlm,
    ChatMl,
    Gemma,
    Gemma4,
    Harmony,
    Llama2Inst,
}

/// Internal sentinel injected into formatted multimodal prompts so the runtime knows the exact
/// sequence position where each encoded image's visual embeddings belong.
pub const IMAGE_PLACEHOLDER_SENTINEL: &str = "\u{E000}CIPANION_IMG\u{E001}";

/// In-memory GGUF tokenizer with zero external dependencies.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    kind: TokenizerKind,
    vocab: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_tokens: [Option<u32>; 256],
    special_tokens: Vec<(String, u32)>,
    stop_token_ids: HashSet<u32>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    unk_token_id: Option<u32>,
    add_bos_token: bool,
    add_space_prefix: bool,
    chat_template: Option<String>,
}

impl Tokenizer {
    /// Lazily loads tokenizer tables from `path` (or shard 0 for multi-shard split GGUFs) using offsets indexed in `gguf`.
    pub fn from_gguf_file<P: AsRef<Path>>(path: P, gguf: &GgufIndex) -> Result<Self> {
        let primary_path = gguf
            .shard_paths
            .first()
            .map(PathBuf::as_path)
            .unwrap_or_else(|| path.as_ref());
        let file = File::open(primary_path)?;
        let mut reader = BufReader::new(file);

        let vocab = gguf
            .read_string_array(&mut reader, "tokenizer.ggml.tokens", 16 * 1024 * 1024)?
            .ok_or_else(|| {
                RuntimeError::Tokenizer(
                    "missing `tokenizer.ggml.tokens` metadata array in GGUF".to_owned(),
                )
            })?;

        let scores = gguf
            .read_f32_array(&mut reader, "tokenizer.ggml.scores")?
            .unwrap_or_else(|| vec![0.0; vocab.len()]);
        let token_types = gguf
            .read_i32_array(&mut reader, "tokenizer.ggml.token_type")?
            .unwrap_or_else(|| vec![1; vocab.len()]);
        let merges = gguf
            .read_string_array(&mut reader, "tokenizer.ggml.merges", 16 * 1024 * 1024)?
            .unwrap_or_default();

        let model_str = gguf.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model_str {
            "gpt2" | "bpe" => TokenizerKind::Bpe,
            _ if !merges.is_empty() => TokenizerKind::Bpe,
            _ => TokenizerKind::SentencePiece,
        };

        let bos_token_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_token_id = gguf.get_u32("tokenizer.ggml.eos_token_id");
        let eot_token_id = gguf.get_u32("tokenizer.ggml.eot_token_id");
        let unk_token_id = gguf.get_u32("tokenizer.ggml.unknown_token_id");
        let add_bos_token = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(kind == TokenizerKind::SentencePiece && bos_token_id.is_some());
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(kind == TokenizerKind::SentencePiece);
        let chat_template = gguf.get_str("tokenizer.chat_template").map(str::to_owned);

        Self::from_parts(
            kind,
            vocab,
            scores,
            token_types,
            merges,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
            chat_template,
        )
    }

    /// Constructs a tokenizer directly from in-memory tables (useful for tests or synthetic models).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        kind: TokenizerKind,
        vocab: Vec<String>,
        mut scores: Vec<f32>,
        mut token_types: Vec<i32>,
        merges: Vec<String>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        eot_token_id: Option<u32>,
        unk_token_id: Option<u32>,
        add_bos_token: bool,
        add_space_prefix: bool,
        chat_template: Option<String>,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(RuntimeError::Tokenizer(
                "tokenizer vocabulary cannot be empty".to_owned(),
            ));
        }

        scores.resize(vocab.len(), 0.0);
        token_types.resize(vocab.len(), 1);

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut byte_tokens = [None; 256];
        let mut special_tokens = Vec::new();
        let mut stop_token_ids = HashSet::new();

        for (idx, piece) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(piece.clone()).or_insert(id);

            if let Some(byte_val) = parse_hex_byte_token(piece) {
                byte_tokens[byte_val as usize] = Some(id);
            }

            let ttype = token_types[idx];
            // GGUF token types: 3 = CONTROL, 4 = USER_DEFINED.
            if (ttype == 3 || ttype == 4) && !piece.is_empty() {
                special_tokens.push((piece.clone(), id));
            }

            if matches!(
                piece.as_str(),
                "</s>"
                    | "<|endoftext|>"
                    | "<|eot_id|>"
                    | "<|eom_id|>"
                    | "<|eot|>"
                    | "<|eom|>"
                    | "<|end_of_text|>"
                    | "<|im_end|>"
                    | "<end_of_turn>"
                    | "<turn|>"
                    | "<|return|>"
                    | "<|end|>"
                    | "<|END_OF_TURN_TOKEN|>"
                    | "<|eot_token|>"
                    | "<end_of_utterance>"
                    | "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>"
            ) {
                stop_token_ids.insert(id);
            }
        }

        // Longest special tokens first so greedy prefix scanning matches accurately.
        special_tokens.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        if let Some(eos) = eos_token_id {
            stop_token_ids.insert(eos);
        }
        if let Some(eot) = eot_token_id {
            stop_token_ids.insert(eot);
        }

        let mut bpe_ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.into_iter().enumerate() {
            if let Some((left, right)) = line.split_once(' ') {
                bpe_ranks.insert((left.to_owned(), right.to_owned()), rank);
            }
        }

        Ok(Self {
            kind,
            vocab,
            scores,
            token_types,
            token_to_id,
            bpe_ranks,
            byte_tokens,
            special_tokens,
            stop_token_ids,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
            chat_template,
        })
    }

    /// Creates a minimal ASCII-capable fallback tokenizer when a GGUF file lacks vocab metadata.
    pub fn fallback(vocab_size: usize) -> Result<Self> {
        let size = vocab_size.max(4);
        let mut vocab = Vec::with_capacity(size);
        let mut token_types = vec![1i32; size];
        vocab.push("<unk>".to_owned());
        token_types[0] = 2;
        vocab.push("<s>".to_owned());
        token_types[1] = 3;
        vocab.push("</s>".to_owned());
        token_types[2] = 3;
        for (i, ttype) in token_types.iter_mut().enumerate().skip(3) {
            if i - 3 < 256 {
                vocab.push(format!("<0x{:02X}>", i - 3));
                *ttype = 6;
            } else {
                vocab.push(format!("tok_{i}"));
            }
        }
        Self::from_parts(
            TokenizerKind::SentencePiece,
            vocab,
            vec![0.0; size],
            token_types,
            Vec::new(),
            Some(1),
            Some(2),
            None,
            Some(0),
            true,
            false,
            None,
        )
    }

    #[inline]
    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    #[inline]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    #[inline]
    fn eos_token_str(&self) -> Option<&str> {
        self.eos_token_id
            .and_then(|id| self.vocab.get(id as usize))
            .map(String::as_str)
    }

    #[inline]
    pub fn unk_token_id(&self) -> Option<u32> {
        self.unk_token_id
    }

    #[inline]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_token_ids.contains(&token_id)
    }

    #[inline]
    pub fn is_special_token(&self, token_id: u32) -> bool {
        self.token_types
            .get(token_id as usize)
            .is_some_and(|&t| t == 3 || t == 4)
    }

    #[inline]
    pub fn piece(&self, token_id: u32) -> Option<&str> {
        self.vocab.get(token_id as usize).map(String::as_str)
    }

    /// Encodes `text` into GGUF token IDs.
    pub fn encode(&self, text: &str, add_bos: Option<bool>) -> Vec<u32> {
        let mut out = Vec::new();
        let segments = if text.is_empty() {
            Vec::new()
        } else {
            self.split_special_tokens(text)
        };
        let should_add_bos = add_bos.unwrap_or(self.add_bos_token);
        if should_add_bos
            && let Some(bos) = self.bos_token_id
        {
            let already_has_bos = matches!(
                segments.first(),
                Some(TextSegment::Special(id)) if *id == bos
            ) || self
                .vocab
                .get(bos as usize)
                .is_some_and(|bos_str| !bos_str.is_empty() && text.starts_with(bos_str.as_str()));
            if !already_has_bos {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        let mut is_first_normal = true;
        for seg in segments {
            match seg {
                TextSegment::Special(id) => {
                    out.push(id);
                }
                TextSegment::Normal(chunk) => {
                    if chunk.is_empty() {
                        continue;
                    }
                    match self.kind {
                        TokenizerKind::SentencePiece => {
                            self.encode_spm_segment(chunk, is_first_normal, &mut out);
                        }
                        TokenizerKind::Bpe => {
                            self.encode_bpe_segment(chunk, &mut out);
                        }
                    }
                    is_first_normal = false;
                }
            }
        }

        out
    }

    /// Decodes a single token ID into raw UTF-8 bytes (preserving partial multi-byte sequences).
    pub fn token_to_bytes(&self, token_id: u32, skip_special: bool) -> Vec<u8> {
        let Some(piece) = self.vocab.get(token_id as usize) else {
            return Vec::new();
        };
        // Preserve reasoning delimiters (`<think>`, `</think>`, `<|thought|>`, `<|/thought|>`)
        // even when `skip_special` is true so Studio and API clients can cleanly fold reasoning.
        let is_reasoning_tag = matches!(
            piece.as_str(),
            "<think>" | "</think>" | "<|thought|>" | "<|/thought|>"
        );
        if skip_special && self.is_special_token(token_id) && !is_reasoning_tag {
            return Vec::new();
        }
        if let Some(b) = parse_hex_byte_token(piece) {
            return vec![b];
        }

        match self.kind {
            TokenizerKind::SentencePiece => piece.replace(SPM_SPACE, " ").into_bytes(),
            TokenizerKind::Bpe => gpt2_piece_to_bytes(piece),
        }
    }

    /// Decodes a complete token sequence into a UTF-8 `String`.
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut decoder = Utf8StreamDecoder::new();
        let mut out = String::new();
        for &tok in tokens {
            let bytes = self.token_to_bytes(tok, skip_special);
            out.push_str(&decoder.push_bytes(&bytes));
        }
        out.push_str(&decoder.flush());
        out
    }

    fn has_think_tokens(&self) -> bool {
        self.token_to_id.contains_key("<think>") && self.token_to_id.contains_key("</think>")
    }

    fn detect_chat_format(&self, arch: &str) -> ChatTemplateFormat {
        let hint = self.chat_template.as_deref().unwrap_or("");
        if hint.contains("<|header_start|>")
            || self.token_to_id.contains_key("<|header_start|>")
            || arch.eq_ignore_ascii_case("llama4")
        {
            return ChatTemplateFormat::Llama4;
        }
        if hint.contains("<|start_header_id|>")
            || self.token_to_id.contains_key("<|start_header_id|>")
        {
            return ChatTemplateFormat::Llama3;
        }
        if hint.contains("<|turn>")
            || self.token_to_id.contains_key("<|turn>")
            || matches!(arch, "gemma4" | "gemma4-assistant")
        {
            return ChatTemplateFormat::Gemma4;
        }
        if (hint.contains("<|start|>") && hint.contains("<|message|>"))
            || (self.token_to_id.contains_key("<|start|>")
                && self.token_to_id.contains_key("<|message|>"))
            || arch.eq_ignore_ascii_case("gpt-oss")
        {
            return ChatTemplateFormat::Harmony;
        }
        if hint.contains("<|im_sep|>") || self.token_to_id.contains_key("<|im_sep|>") {
            return ChatTemplateFormat::Phi4;
        }
        if hint.contains("<|START_OF_TURN_TOKEN|>")
            || self.token_to_id.contains_key("<|START_OF_TURN_TOKEN|>")
            || arch.starts_with("command-r")
            || arch.starts_with("cohere")
        {
            return ChatTemplateFormat::CommandR;
        }
        if hint.contains("<|start_of_role|>")
            || self.token_to_id.contains_key("<|start_of_role|>")
            || arch.starts_with("granite")
        {
            return ChatTemplateFormat::Granite;
        }
        let has_chatml_tokens =
            hint.contains("<|im_start|>") || self.token_to_id.contains_key("<|im_start|>");
        if (hint.contains("<|user|>") && hint.contains("<|end|>"))
            || (self.token_to_id.contains_key("<|user|>")
                && self.token_to_id.contains_key("<|end|>"))
            || (arch.eq_ignore_ascii_case("phi3") && !has_chatml_tokens)
        {
            return ChatTemplateFormat::Phi3;
        }
        if (hint.contains("<|user|>") && hint.contains("</s>"))
            || (self.token_to_id.contains_key("<|user|>")
                && self.token_to_id.contains_key("</s>")
                && !hint.contains("<|endoftext|>")
                && !arch.starts_with("olmo"))
        {
            return ChatTemplateFormat::Zephyr;
        }
        if (hint.contains("<|user|>") && hint.contains("<|assistant|>"))
            || (self.token_to_id.contains_key("<|user|>")
                && self.token_to_id.contains_key("<|assistant|>"))
            || arch.starts_with("olmo")
        {
            return ChatTemplateFormat::Tulu;
        }
        if hint.contains("<\u{ff5c}User\u{ff5c}>")
            || hint.contains("<\u{ff5c}Assistant\u{ff5c}>")
            || self.token_to_id.contains_key("<\u{ff5c}User\u{ff5c}>")
            || (arch.starts_with("deepseek") && !has_chatml_tokens)
        {
            return ChatTemplateFormat::DeepSeek;
        }
        if hint.contains("<end_of_utterance>")
            || self.token_to_id.contains_key("<end_of_utterance>")
        {
            return ChatTemplateFormat::SmolVlm;
        }
        if has_chatml_tokens
            || arch.starts_with("qwen")
            || arch.starts_with("yi")
            || arch.starts_with("internlm2")
            || arch.starts_with("nemotron")
        {
            return ChatTemplateFormat::ChatMl;
        }
        if hint.contains("<start_of_turn>")
            || self.token_to_id.contains_key("<start_of_turn>")
            || arch.starts_with("gemma")
        {
            return ChatTemplateFormat::Gemma;
        }
        ChatTemplateFormat::Llama2Inst
    }

    /// Formats OpenAI-style chat messages into a model-appropriate prompt string.
    pub fn format_chat_prompt(&self, arch: &str, messages: &[ChatMessage]) -> String {
        self.format_chat_prompt_with_options(arch, messages, None)
    }

    /// Formats OpenAI-style chat messages with optional explicit thinking control (`enable_thinking`).
    pub fn format_chat_prompt_with_options(
        &self,
        arch: &str,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> String {
        let mut prompt = String::new();
        match self.detect_chat_format(arch) {
            ChatTemplateFormat::Llama3 => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|start_header_id|>");
                    prompt.push_str(role);
                    prompt.push_str("<|end_header_id|>\n\n");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|eot_id|>");
                }
                prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateFormat::Llama4 => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|header_start|>");
                    prompt.push_str(role);
                    prompt.push_str("<|header_end|>\n\n");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|eot|>");
                }
                prompt.push_str("<|header_start|>assistant<|header_end|>\n\n");
            }
            ChatTemplateFormat::Gemma4 => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "model",
                    };
                    prompt.push_str("<|turn>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    prompt.push_str(&msg.content);
                    prompt.push_str("<turn|>\n");
                }
                prompt.push_str("<|turn>model\n");
            }
            ChatTemplateFormat::Harmony => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "developer",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|start|>");
                    prompt.push_str(role);
                    prompt.push_str("<|message|>");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|end|>");
                }
                prompt.push_str("<|start|>assistant<|channel|>final<|message|>");
            }
            ChatTemplateFormat::CommandR => {
                for msg in messages {
                    let role_tok = match msg.role {
                        ChatRole::System => "<|SYSTEM_TOKEN|>",
                        ChatRole::User => "<|USER_TOKEN|>",
                        ChatRole::Assistant => "<|CHATBOT_TOKEN|>",
                    };
                    prompt.push_str("<|START_OF_TURN_TOKEN|>");
                    prompt.push_str(role_tok);
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|END_OF_TURN_TOKEN|>");
                }
                prompt.push_str("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
            }
            ChatTemplateFormat::Granite => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|start_of_role|>");
                    prompt.push_str(role);
                    prompt.push_str("<|end_of_role|>");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|end_of_text|>\n");
                }
                prompt.push_str("<|start_of_role|>assistant<|end_of_role|>");
            }
            ChatTemplateFormat::Phi4 => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(role);
                    prompt.push_str("<|im_sep|>");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|im_end|>");
                }
                prompt.push_str("<|im_start|>assistant<|im_sep|>");
            }
            ChatTemplateFormat::Phi3 => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|");
                    prompt.push_str(role);
                    prompt.push_str("|>\n");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|end|>\n");
                }
                prompt.push_str("<|assistant|>\n");
            }
            ChatTemplateFormat::Zephyr => {
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|");
                    prompt.push_str(role);
                    prompt.push_str("|>\n");
                    prompt.push_str(&msg.content);
                    prompt.push_str("</s>\n");
                }
                prompt.push_str("<|assistant|>\n");
            }
            ChatTemplateFormat::Tulu => {
                let eos = self.eos_token_str().unwrap_or("<|endoftext|>");
                for msg in messages {
                    match msg.role {
                        ChatRole::System => {
                            prompt.push_str("<|system|>\n");
                            prompt.push_str(&msg.content);
                            prompt.push('\n');
                        }
                        ChatRole::User => {
                            prompt.push_str("<|user|>\n");
                            prompt.push_str(&msg.content);
                            prompt.push('\n');
                        }
                        ChatRole::Assistant => {
                            prompt.push_str("<|assistant|>\n");
                            prompt.push_str(&msg.content);
                            prompt.push_str(eos);
                            prompt.push('\n');
                        }
                    }
                }
                prompt.push_str("<|assistant|>\n");
            }
            ChatTemplateFormat::DeepSeek => {
                let supports_think_tags = self.has_think_tokens();
                let mut first_sys = true;
                let mut last_user_directive: Option<bool> = None;
                for msg in messages {
                    match msg.role {
                        ChatRole::System => {
                            if !first_sys {
                                prompt.push_str("\n\n");
                            }
                            prompt.push_str(&msg.content);
                            first_sys = false;
                        }
                        ChatRole::User => {
                            prompt.push_str("<\u{ff5c}User\u{ff5c}>");
                            if supports_think_tags {
                                let (cleaned, directive) = strip_think_directives(&msg.content);
                                last_user_directive = directive;
                                prompt.push_str(&cleaned);
                            } else {
                                prompt.push_str(&msg.content);
                            }
                        }
                        ChatRole::Assistant => {
                            prompt.push_str("<\u{ff5c}Assistant\u{ff5c}>");
                            prompt.push_str(&msg.content);
                            prompt.push_str("<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>");
                        }
                    }
                }
                prompt.push_str("<\u{ff5c}Assistant\u{ff5c}>");
                if supports_think_tags && last_user_directive.or(enable_thinking) == Some(false) {
                    prompt.push_str("<think>\n</think>\n");
                }
            }
            ChatTemplateFormat::SmolVlm => {
                // Exact SmolVLM / SmolVLM2 / Idefics3 chat format:
                // `<|im_start|>User: {msg}<end_of_utterance>\nAssistant:`
                prompt.push_str("<|im_start|>");
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "System",
                        ChatRole::User => "User",
                        ChatRole::Assistant => "Assistant",
                    };
                    prompt.push_str(role);
                    if msg.content.starts_with(IMAGE_PLACEHOLDER_SENTINEL)
                        || msg.content.starts_with("<image>")
                    {
                        prompt.push(':');
                    } else {
                        prompt.push_str(": ");
                    }
                    prompt.push_str(&msg.content);
                    prompt.push_str("<end_of_utterance>\n");
                }
                prompt.push_str("Assistant:");
            }
            ChatTemplateFormat::ChatMl => {
                if !messages.iter().any(|m| m.role == ChatRole::System) {
                    prompt.push_str("<|im_start|>system\nYou are a helpful AI assistant fluent in Bahasa Melayu (BM) and English. When the user speaks Bahasa Melayu or asks \"boleh cakap BM?\", reply in standard Malaysian Bahasa Melayu (for example: \"Ya, saya boleh berbahasa Melayu. Bagaimana saya boleh membantu anda hari ini?\"). Always use Malaysian Malay words (\"boleh\", \"faham\", \"anda\") instead of Indonesian (\"bisa\", \"mengerti\").<|im_end|>\n");
                }
                let supports_think_tags = is_qwen3_thinking_arch(arch) || self.has_think_tokens();
                let mut last_user_directive: Option<bool> = None;
                for msg in messages {
                    let role = match msg.role {
                        ChatRole::System => "system",
                        ChatRole::User => "user",
                        ChatRole::Assistant => "assistant",
                    };
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    if supports_think_tags && msg.role == ChatRole::User {
                        let (cleaned, directive) = strip_think_directives(&msg.content);
                        last_user_directive = directive;
                        prompt.push_str(&cleaned);
                    } else {
                        prompt.push_str(&msg.content);
                    }
                    prompt.push_str("<|im_end|>\n");
                }
                prompt.push_str("<|im_start|>assistant\n");
                if supports_think_tags && last_user_directive.or(enable_thinking) == Some(false) {
                    prompt.push_str("<think>\n\n</think>\n\n");
                }
            }
            ChatTemplateFormat::Gemma => {
                let mut system_parts: Vec<&str> = Vec::new();
                let mut rest_start = 0usize;
                while rest_start < messages.len() && messages[rest_start].role == ChatRole::System {
                    let s = messages[rest_start].content.trim();
                    if !s.is_empty() {
                        system_parts.push(s);
                    }
                    rest_start += 1;
                }
                let mut pending_system = system_parts.join("\n\n");
                let loop_msgs = &messages[rest_start..];
                if loop_msgs.is_empty() && !pending_system.is_empty() {
                    prompt.push_str("<start_of_turn>user\n");
                    prompt.push_str(&pending_system);
                    prompt.push_str("<end_of_turn>\n");
                } else {
                    for (idx, msg) in loop_msgs.iter().enumerate() {
                        let role = match msg.role {
                            ChatRole::System | ChatRole::User => "user",
                            ChatRole::Assistant => "model",
                        };
                        prompt.push_str("<start_of_turn>");
                        prompt.push_str(role);
                        prompt.push('\n');
                        if idx == 0 && !pending_system.is_empty() {
                            prompt.push_str(&pending_system);
                            prompt.push_str("\n\n");
                            pending_system.clear();
                        }
                        prompt.push_str(&msg.content);
                        prompt.push_str("<end_of_turn>\n");
                    }
                }
                prompt.push_str("<start_of_turn>model\n");
            }
            ChatTemplateFormat::Llama2Inst => {
                // Classic Llama-2 / Mistral `[INST]` style fallback.
                let mut system_buf = String::new();
                for msg in messages {
                    match msg.role {
                        ChatRole::System => {
                            if !system_buf.is_empty() {
                                system_buf.push('\n');
                            }
                            system_buf.push_str(&msg.content);
                        }
                        ChatRole::User => {
                            prompt.push_str("[INST] ");
                            if !system_buf.is_empty() {
                                prompt.push_str("<<SYS>>\n");
                                prompt.push_str(&system_buf);
                                prompt.push_str("\n<</SYS>>\n\n");
                                system_buf.clear();
                            }
                            prompt.push_str(&msg.content);
                            prompt.push_str(" [/INST]");
                        }
                        ChatRole::Assistant => {
                            prompt.push(' ');
                            prompt.push_str(&msg.content);
                            prompt.push_str(" </s>");
                        }
                    }
                }
            }
        }
        prompt
    }

    /// Formats a single continuation user+assistant turn suffix to branch directly off an active
    /// KV-cached conversation (preserving 100% of prior prefix KV tokens).
    pub fn format_branch_turn(&self, arch: &str, user_msg: &str, disable_thinking: bool) -> String {
        match self.detect_chat_format(arch) {
            ChatTemplateFormat::Llama3 => format!(
                "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ),
            ChatTemplateFormat::Llama4 => format!(
                "<|eot|><|header_start|>user<|header_end|>\n\n{user_msg}<|eot|><|header_start|>assistant<|header_end|>\n\n"
            ),
            ChatTemplateFormat::Gemma4 => format!(
                "<turn|>\n<|turn>user\n{user_msg}<turn|>\n<|turn>model\n"
            ),
            ChatTemplateFormat::Harmony => format!(
                "<|end|><|start|>user<|message|>{user_msg}<|end|><|start|>assistant<|channel|>final<|message|>"
            ),
            ChatTemplateFormat::CommandR => format!(
                "<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|USER_TOKEN|>{user_msg}<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
            ),
            ChatTemplateFormat::Granite => format!(
                "<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{user_msg}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
            ),
            ChatTemplateFormat::Phi4 => format!(
                "<|im_end|><|im_start|>user<|im_sep|>{user_msg}<|im_end|><|im_start|>assistant<|im_sep|>"
            ),
            ChatTemplateFormat::Phi3 => {
                format!("<|end|>\n<|user|>\n{user_msg}<|end|>\n<|assistant|>\n")
            }
            ChatTemplateFormat::Zephyr => {
                format!("</s>\n<|user|>\n{user_msg}</s>\n<|assistant|>\n")
            }
            ChatTemplateFormat::Tulu => {
                let eos = self.eos_token_str().unwrap_or("<|endoftext|>");
                format!("{eos}\n<|user|>\n{user_msg}\n<|assistant|>\n")
            }
            ChatTemplateFormat::DeepSeek => {
                let mut s = format!(
                    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>{user_msg}<\u{ff5c}Assistant\u{ff5c}>"
                );
                if disable_thinking && self.has_think_tokens() {
                    s.push_str("<think>\n</think>\n");
                }
                s
            }
            ChatTemplateFormat::SmolVlm => format!(
                "<end_of_utterance>\nUser: {user_msg}<end_of_utterance>\nAssistant:"
            ),
            ChatTemplateFormat::ChatMl => {
                let mut s = format!(
                    "<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
                );
                if disable_thinking && (is_qwen3_thinking_arch(arch) || self.has_think_tokens()) {
                    s.push_str("<think>\n\n</think>\n\n");
                }
                s
            }
            ChatTemplateFormat::Gemma => format!(
                "<end_of_turn>\n<start_of_turn>user\n{user_msg}<end_of_turn>\n<start_of_turn>model\n"
            ),
            ChatTemplateFormat::Llama2Inst => format!(" </s>[INST] {user_msg} [/INST]"),
        }
    }

    /// Returns turn-boundary stop strings appropriate for the detected chat template so models
    /// stop cleanly instead of continuing into simulated user/system turns.
    pub fn default_chat_stop_sequences(&self, arch: &str) -> Vec<&'static str> {
        match self.detect_chat_format(arch) {
            ChatTemplateFormat::Llama3 => vec!["<|eot_id|>", "<|start_header_id|>"],
            ChatTemplateFormat::Llama4 => vec!["<|eot|>", "<|header_start|>"],
            ChatTemplateFormat::CommandR => {
                vec!["<|END_OF_TURN_TOKEN|>", "<|START_OF_TURN_TOKEN|>"]
            }
            ChatTemplateFormat::Granite => vec!["<|end_of_text|>", "<|start_of_role|>"],
            ChatTemplateFormat::Phi4 => vec!["<|im_end|>", "<|im_start|>"],
            ChatTemplateFormat::Phi3 => vec!["<|end|>", "<|user|>", "<|system|>"],
            ChatTemplateFormat::Zephyr => vec!["</s>", "<|user|>", "<|system|>"],
            ChatTemplateFormat::Tulu => vec!["<|user|>", "<|system|>", "<|endoftext|>", "</s>"],
            ChatTemplateFormat::DeepSeek => {
                vec!["<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>", "<\u{ff5c}User\u{ff5c}>"]
            }
            ChatTemplateFormat::SmolVlm => vec!["<end_of_utterance>", "\nUser:"],
            ChatTemplateFormat::ChatMl => vec!["<|im_end|>", "<|im_start|>"],
            ChatTemplateFormat::Gemma => vec!["<end_of_turn>", "<start_of_turn>"],
            ChatTemplateFormat::Gemma4 => vec!["<turn|>", "<|turn>"],
            ChatTemplateFormat::Harmony => vec!["<|end|>", "<|start|>"],
            ChatTemplateFormat::Llama2Inst => vec!["</s>", "[INST]"],
        }
    }

    /// Appends any missing template stop sequences for `arch` into `stop_sequences`.
    pub fn merge_default_chat_stops(&self, arch: &str, stop_sequences: &mut Vec<String>) {
        for stop in self.default_chat_stop_sequences(arch) {
            if !stop_sequences.iter().any(|s| s == stop) {
                stop_sequences.push(stop.to_owned());
            }
        }
    }

    /// Formats multimodal chat messages into a prompt containing [`IMAGE_PLACEHOLDER_SENTINEL`]
    /// markers at each image insertion point, returning `(formatted_prompt, ordered_image_urls)`.
    pub fn format_multimodal_prompt(
        &self,
        arch: &str,
        messages: &[MultimodalMessage],
    ) -> (String, Vec<String>) {
        self.format_multimodal_prompt_with_options(arch, messages, None)
    }

    /// Formats multimodal chat messages with optional explicit thinking control (`enable_thinking`).
    pub fn format_multimodal_prompt_with_options(
        &self,
        arch: &str,
        messages: &[MultimodalMessage],
        enable_thinking: Option<bool>,
    ) -> (String, Vec<String>) {
        let mut flat_messages = Vec::with_capacity(messages.len());
        let mut images = Vec::new();
        let is_gemma = arch.starts_with("gemma") || self.token_to_id.contains_key("<start_of_image>");
        let has_gemma_img_tags = self.token_to_id.contains_key("<start_of_image>")
            && self.token_to_id.contains_key("<end_of_image>");
        let has_qwen_vision_tags = self.token_to_id.contains_key("<|vision_start|>")
            && self.token_to_id.contains_key("<|vision_end|>");

        for m in messages {
            if m.images.is_empty() {
                flat_messages.push(ChatMessage {
                    role: m.role,
                    content: m.content.clone(),
                });
            } else {
                let mut combined = String::new();
                for img in &m.images {
                    images.push(img.clone());
                    if is_gemma && has_gemma_img_tags {
                        combined.push_str("\n\n<start_of_image>");
                        combined.push_str(IMAGE_PLACEHOLDER_SENTINEL);
                        combined.push_str("<end_of_image>\n\n");
                    } else if has_qwen_vision_tags {
                        combined.push_str("<|vision_start|>");
                        combined.push_str(IMAGE_PLACEHOLDER_SENTINEL);
                        combined.push_str("<|vision_end|>");
                    } else {
                        combined.push_str(IMAGE_PLACEHOLDER_SENTINEL);
                        combined.push('\n');
                    }
                }
                combined.push_str(&m.content);
                flat_messages.push(ChatMessage {
                    role: m.role,
                    content: combined,
                });
            }
        }

        let prompt = self.format_chat_prompt_with_options(arch, &flat_messages, enable_thinking);
        (prompt, images)
    }

    fn split_special_tokens<'a>(&self, text: &'a str) -> Vec<TextSegment<'a>> {
        if self.special_tokens.is_empty() {
            return vec![TextSegment::Normal(text)];
        }
        let mut segments = Vec::new();
        let mut cursor = 0usize;
        let mut normal_start = 0usize;

        while cursor < text.len() {
            let rest = &text[cursor..];
            let mut matched = None;
            for (tok, id) in &self.special_tokens {
                if rest.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }

            if let Some((len, id)) = matched {
                if cursor > normal_start {
                    segments.push(TextSegment::Normal(&text[normal_start..cursor]));
                }
                segments.push(TextSegment::Special(id));
                cursor += len;
                normal_start = cursor;
            } else {
                let ch_len = rest.chars().next().map_or(1, char::len_utf8);
                cursor += ch_len;
            }
        }

        if normal_start < text.len() {
            segments.push(TextSegment::Normal(&text[normal_start..]));
        }
        segments
    }

    fn encode_spm_segment(&self, text: &str, is_first: bool, out: &mut Vec<u32>) {
        let mut normalized = String::with_capacity(text.len() + 4);
        if is_first && self.add_space_prefix && !text.starts_with(SPM_SPACE) {
            normalized.push(SPM_SPACE);
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push(SPM_SPACE);
            } else {
                normalized.push(ch);
            }
        }

        // Doubly-linked contiguous byte-slice arena: O(N log N) merges with ZERO per-char String allocations.
        let mut nodes = build_symbol_arena(&normalized);
        if nodes.is_empty() {
            return;
        }

        let mut heap: BinaryHeap<SpmCandidate> = BinaryHeap::with_capacity(nodes.len());
        for i in 0..nodes.len().saturating_sub(1) {
            let right = nodes[i].next;
            if right != NO_LINK {
                let slice = &normalized[nodes[i].start..nodes[right].end];
                if let Some(&id) = self.token_to_id.get(slice) {
                    heap.push(SpmCandidate {
                        score: self.scores[id as usize],
                        left: i,
                        right,
                        left_len: nodes[i].len(),
                        right_len: nodes[right].len(),
                    });
                }
            }
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left;
            let r = cand.right;
            if nodes[l].deleted
                || nodes[r].deleted
                || nodes[l].next != r
                || nodes[l].len() != cand.left_len
                || nodes[r].len() != cand.right_len
            {
                continue;
            }

            // Merge `r` into `l` in O(1) by extending `nodes[l].end`!
            nodes[l].end = nodes[r].end;
            nodes[r].deleted = true;
            let next_r = nodes[r].next;
            nodes[l].next = next_r;
            if next_r != NO_LINK {
                nodes[next_r].prev = l;
            }

            let prev_l = nodes[l].prev;
            if prev_l != NO_LINK {
                let slice = &normalized[nodes[prev_l].start..nodes[l].end];
                if let Some(&id) = self.token_to_id.get(slice) {
                    heap.push(SpmCandidate {
                        score: self.scores[id as usize],
                        left: prev_l,
                        right: l,
                        left_len: nodes[prev_l].len(),
                        right_len: nodes[l].len(),
                    });
                }
            }
            if next_r != NO_LINK {
                let slice = &normalized[nodes[l].start..nodes[next_r].end];
                if let Some(&id) = self.token_to_id.get(slice) {
                    heap.push(SpmCandidate {
                        score: self.scores[id as usize],
                        left: l,
                        right: next_r,
                        left_len: nodes[l].len(),
                        right_len: nodes[next_r].len(),
                    });
                }
            }
        }

        let mut cur = 0usize;
        while cur != NO_LINK {
            let sym = &normalized[nodes[cur].start..nodes[cur].end];
            if let Some(&id) = self.token_to_id.get(sym) {
                out.push(id);
            } else {
                for b in sym.as_bytes() {
                    if let Some(byte_id) = self.byte_tokens[*b as usize] {
                        out.push(byte_id);
                    } else if let Some(unk) = self.unk_token_id {
                        out.push(unk);
                    }
                }
            }
            cur = nodes[cur].next;
        }
    }

    fn encode_bpe_segment(&self, text: &str, out: &mut Vec<u32>) {
        for chunk in pretokenize_bpe(text) {
            let encoded_chunk = bytes_to_gpt2_string(chunk.as_bytes());
            if let Some(&direct_id) = self.token_to_id.get(&encoded_chunk) {
                out.push(direct_id);
                continue;
            }

            let mut nodes = build_symbol_arena(&encoded_chunk);
            if nodes.is_empty() {
                continue;
            }

            if !self.bpe_ranks.is_empty() {
                let mut heap: BinaryHeap<BpeRankCandidate> = BinaryHeap::with_capacity(nodes.len());
                for i in 0..nodes.len().saturating_sub(1) {
                    let r = nodes[i].next;
                    if r != NO_LINK
                        && let Some(rank) = self.lookup_bpe_rank(&encoded_chunk, &nodes[i], &nodes[r])
                    {
                        heap.push(BpeRankCandidate {
                            rank,
                            left: i,
                            right: r,
                            left_len: nodes[i].len(),
                            right_len: nodes[r].len(),
                        });
                    }
                }

                while let Some(cand) = heap.pop() {
                    let l = cand.left;
                    let r = cand.right;
                    if nodes[l].deleted
                        || nodes[r].deleted
                        || nodes[l].next != r
                        || nodes[l].len() != cand.left_len
                        || nodes[r].len() != cand.right_len
                    {
                        continue;
                    }

                    nodes[l].end = nodes[r].end;
                    nodes[r].deleted = true;
                    let next_r = nodes[r].next;
                    nodes[l].next = next_r;
                    if next_r != NO_LINK {
                        nodes[next_r].prev = l;
                    }

                    let prev_l = nodes[l].prev;
                    if prev_l != NO_LINK
                        && let Some(rank) =
                            self.lookup_bpe_rank(&encoded_chunk, &nodes[prev_l], &nodes[l])
                    {
                        heap.push(BpeRankCandidate {
                            rank,
                            left: prev_l,
                            right: l,
                            left_len: nodes[prev_l].len(),
                            right_len: nodes[l].len(),
                        });
                    }
                    if next_r != NO_LINK
                        && let Some(rank) =
                            self.lookup_bpe_rank(&encoded_chunk, &nodes[l], &nodes[next_r])
                    {
                        heap.push(BpeRankCandidate {
                            rank,
                            left: l,
                            right: next_r,
                            left_len: nodes[l].len(),
                            right_len: nodes[next_r].len(),
                        });
                    }
                }
            } else {
                let mut heap: BinaryHeap<SpmCandidate> = BinaryHeap::with_capacity(nodes.len());
                for i in 0..nodes.len().saturating_sub(1) {
                    let r = nodes[i].next;
                    if r != NO_LINK {
                        let slice = &encoded_chunk[nodes[i].start..nodes[r].end];
                        if let Some(&id) = self.token_to_id.get(slice) {
                            heap.push(SpmCandidate {
                                score: self.scores[id as usize],
                                left: i,
                                right: r,
                                left_len: nodes[i].len(),
                                right_len: nodes[r].len(),
                            });
                        }
                    }
                }

                while let Some(cand) = heap.pop() {
                    let l = cand.left;
                    let r = cand.right;
                    if nodes[l].deleted
                        || nodes[r].deleted
                        || nodes[l].next != r
                        || nodes[l].len() != cand.left_len
                        || nodes[r].len() != cand.right_len
                    {
                        continue;
                    }
                    nodes[l].end = nodes[r].end;
                    nodes[r].deleted = true;
                    let next_r = nodes[r].next;
                    nodes[l].next = next_r;
                    if next_r != NO_LINK {
                        nodes[next_r].prev = l;
                    }
                    let prev_l = nodes[l].prev;
                    if prev_l != NO_LINK {
                        let slice = &encoded_chunk[nodes[prev_l].start..nodes[l].end];
                        if let Some(&id) = self.token_to_id.get(slice) {
                            heap.push(SpmCandidate {
                                score: self.scores[id as usize],
                                left: prev_l,
                                right: l,
                                left_len: nodes[prev_l].len(),
                                right_len: nodes[l].len(),
                            });
                        }
                    }
                    if next_r != NO_LINK {
                        let slice = &encoded_chunk[nodes[l].start..nodes[next_r].end];
                        if let Some(&id) = self.token_to_id.get(slice) {
                            heap.push(SpmCandidate {
                                score: self.scores[id as usize],
                                left: l,
                                right: next_r,
                                left_len: nodes[l].len(),
                                right_len: nodes[next_r].len(),
                            });
                        }
                    }
                }
            }

            let mut cur = 0usize;
            while cur != NO_LINK {
                let sym = &encoded_chunk[nodes[cur].start..nodes[cur].end];
                if let Some(&id) = self.token_to_id.get(sym) {
                    out.push(id);
                } else if let Some(unk) = self.unk_token_id {
                    out.push(unk);
                }
                cur = nodes[cur].next;
            }
        }
    }

    #[inline]
    fn lookup_bpe_rank(&self, text: &str, left: &SymbolNode, right: &SymbolNode) -> Option<usize> {
        let l_str = &text[left.start..left.end];
        let r_str = &text[right.start..right.end];
        self.bpe_ranks
            .get(&(l_str.to_owned(), r_str.to_owned()))
            .copied()
    }
}

const NO_LINK: usize = usize::MAX;

#[derive(Clone, Copy)]
struct SymbolNode {
    start: usize,
    end: usize,
    prev: usize,
    next: usize,
    deleted: bool,
}

impl SymbolNode {
    #[inline]
    const fn len(&self) -> usize {
        self.end - self.start
    }
}

fn build_symbol_arena(text: &str) -> Vec<SymbolNode> {
    let mut nodes: Vec<SymbolNode> = Vec::new();
    for (byte_start, ch) in text.char_indices() {
        let idx = nodes.len();
        let prev = if idx == 0 { NO_LINK } else { idx - 1 };
        nodes.push(SymbolNode {
            start: byte_start,
            end: byte_start + ch.len_utf8(),
            prev,
            next: NO_LINK,
            deleted: false,
        });
        if idx > 0 {
            nodes[idx - 1].next = idx;
        }
    }
    nodes
}

#[derive(Clone, Copy)]
struct SpmCandidate {
    score: f32,
    left: usize,
    right: usize,
    left_len: usize,
    right_len: usize,
}

impl PartialEq for SpmCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.left == other.left
    }
}

impl Eq for SpmCandidate {}

impl PartialOrd for SpmCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpmCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by score; ties broken by earliest left position (`other.left.cmp(&self.left)`).
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BpeRankCandidate {
    rank: usize,
    left: usize,
    right: usize,
    left_len: usize,
    right_len: usize,
}

impl PartialOrd for BpeRankCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BpeRankCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by rank; ties broken by earliest left position.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

enum TextSegment<'a> {
    Normal(&'a str),
    Special(u32),
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across streamed tokens.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Pushes decoded token bytes and returns all newly completed valid UTF-8 text.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();

        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid_up_to prefix must be valid UTF-8");
                        out.push_str(valid_str);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        let drain_len = invalid_len.min(self.pending.len());
                        self.pending.drain(..drain_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence: wait for the next token.
                        break;
                    }
                }
            }
        }

        out
    }

    /// Flushes any remaining incomplete bytes at end-of-stream using replacement characters.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

fn parse_hex_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Lightweight GPT-2 / Llama-3 style pre-tokenizer grouping optional leading space with words/numbers.
fn pretokenize_bpe(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let start = i;
        let ch = text[i..].chars().next().unwrap();

        if ch == '\r' || ch == '\n' {
            i += ch.len_utf8();
            while i < len {
                let next = text[i..].chars().next().unwrap();
                if next == '\r' || next == '\n' {
                    i += next.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Optional single leading space attached to the following word/number/punctuation.
        if ch == ' ' {
            let next_pos = i + 1;
            if next_pos < len {
                let next = text[next_pos..].chars().next().unwrap();
                if next != ' ' && next != '\r' && next != '\n' {
                    i = next_pos;
                    if next.is_alphabetic() {
                        while i < len {
                            let c = text[i..].chars().next().unwrap();
                            if c.is_alphabetic() {
                                i += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                    } else if next.is_ascii_digit() {
                        let mut digits = 0usize;
                        while i < len && digits < 3 {
                            let c = text[i..].chars().next().unwrap();
                            if c.is_ascii_digit() {
                                i += c.len_utf8();
                                digits += 1;
                            } else {
                                break;
                            }
                        }
                    } else {
                        i += next.len_utf8();
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            // Consecutive spaces stay grouped.
            while i < len && bytes[i] == b' ' {
                i += 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        if ch.is_alphabetic() {
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
        } else if ch.is_ascii_digit() {
            let mut digits = 0usize;
            while i < len && digits < 3 {
                let c = text[i..].chars().next().unwrap();
                if c.is_ascii_digit() {
                    i += c.len_utf8();
                    digits += 1;
                } else {
                    break;
                }
            }
        } else {
            i += ch.len_utf8();
        }
        chunks.push(&text[start..i]);
    }

    chunks
}

/// Standard GPT-2 byte -> Unicode code point bijection.
#[inline]
fn gpt2_byte_to_char(b: u8) -> char {
    let table = gpt2_byte_table();
    table[b as usize]
}

fn gpt2_byte_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut direct = [false; 256];
    for b in 33u8..=126 {
        table[b as usize] = b as char;
        direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        table[b as usize] = b as char;
        direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        table[b as usize] = b as char;
        direct[b as usize] = true;
    }
    let mut extra = 256u32;
    for b in 0u16..256 {
        let idx = b as usize;
        if !direct[idx] {
            table[idx] = char::from_u32(extra).expect("valid unicode scalar");
            extra += 1;
        }
    }
    table
}

fn bytes_to_gpt2_string(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(gpt2_byte_to_char(b));
    }
    out
}

fn gpt2_piece_to_bytes(piece: &str) -> Vec<u8> {
    let table = gpt2_byte_table();
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(pos) = table.iter().position(|&c| c == ch) {
            out.push(pos as u8);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

fn is_qwen3_thinking_arch(arch: &str) -> bool {
    arch.trim().to_ascii_lowercase().starts_with("qwen3")
}

fn strip_think_directives(text: &str) -> (String, Option<bool>) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    let mut directive: Option<bool> = None;

    while i < n {
        let prev_ok = i == 0 || text[..i].chars().next_back().is_some_and(char::is_whitespace);
        if prev_ok && bytes[i] == b'/' {
            let matched = if n - i >= 9 && bytes[i..i + 9].eq_ignore_ascii_case(b"/no_think") {
                Some((9usize, false))
            } else if n - i >= 6 && bytes[i..i + 6].eq_ignore_ascii_case(b"/think") {
                Some((6usize, true))
            } else {
                None
            };
            if let Some((len, enable)) = matched {
                let after = i + len;
                let next_ok = after == n
                    || text[after..].chars().next().is_some_and(|c| {
                        c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':' | '!' | '?')
                    });
                if next_ok {
                    directive = Some(enable);
                    if out.is_empty() {
                        i = after;
                        while i < n && matches!(bytes[i], b' ' | b'\t') {
                            i += 1;
                        }
                    } else {
                        while out.ends_with(' ') || out.ends_with('\t') {
                            out.pop();
                        }
                        i = after;
                        if i < n && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                            out.push(' ');
                        }
                    }
                    continue;
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    if directive.is_none() {
        return (text.to_owned(), None);
    }
    (out.trim_end().to_owned(), directive)
}
