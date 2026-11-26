//! # TAP System-1 Decision Engine (JEV & Laya Wire-Compatible)
//!
//! Pure-Rust, zero-dependency, non-autoregressive System-1 cognitive decision engine
//! unifying TapirusLab's native **TAP** architecture (`TapEngine`, `TAP1` `.tapmodel`
//! binary adapters, BitNet b1.58 ternary linear projections, and TapirusDB memory grounding)
//! with the 2026 **System One** wire protocol (`POST /v1/systemone` — TypeSafe JEV & Convai Laya).
//!
//! ## Core Decision Primitives
//! 1. `noul` (`verify`) — Calibrated yes/no probability in `[0.0, 1.0]` with polarity & grounding checks.
//! 2. `choice` (`classify`) — Closed-set categorical selection with temperature-scaled softmax & entropy.
//! 3. `score` — Ordinal rubric placement (JEV/Laya expected level + probabilities + legend) or
//!    continuous `[0.0, 1.0]` scalar alignment (classic TAP rubric).
//! 4. `route` — Autonomous agentic workflow / fast-path vs slow-path branch routing (TAP exclusive).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::error::{Result, RuntimeError};
use crate::json::{JsonValue, json_string, parse_json};
use crate::memory_bank::StudioMemoryBackend;

/// Magic header for TapirusLab serialized `.tapmodel` binary adapter files (`"TAP1"`).
pub const TAP_MODEL_MAGIC: [u8; 4] = *b"TAP1";

/// Maximum accepted `.tapmodel` file size (128 MiB).
const MAX_TAP_MODEL_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum number of questions evaluated in a single System-1 request (JEV/Laya standard = 64).
pub const MAX_SYSTEM_ONE_QUESTIONS: usize = 64;

/// Maximum number of options in a single `choice` or `route` question (JEV/Laya standard = 255).
pub const MAX_CHOICE_OPTIONS: usize = 255;

// ---------------------------------------------------------------------------
// BitNet b1.58 Ternary Projection Layer ({-1, 0, +1})
// ---------------------------------------------------------------------------

/// Ternary weight value in `{-1, 0, +1}` for zero-multiply BitNet b1.58 projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i8)]
pub enum TernaryVal {
    NegOne = -1,
    Zero = 0,
    PosOne = 1,
}

impl TernaryVal {
    #[inline]
    pub fn from_f32(val: f32, threshold: f32) -> Self {
        if val > threshold {
            Self::PosOne
        } else if val < -threshold {
            Self::NegOne
        } else {
            Self::Zero
        }
    }
}

/// 1.58-bit ternary linear projection layer (pure additions & subtractions, zero float multiplies).
#[derive(Debug, Clone)]
pub struct BitNetLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub weights: Vec<TernaryVal>,
    pub scale: f32,
    pub bias: Option<Vec<f32>>,
}

impl BitNetLinear {
    /// Quantizes a dense `f32` row-major weight matrix into a BitNet b1.58 ternary layer.
    pub fn from_float_weights(
        in_features: usize,
        out_features: usize,
        float_weights: &[f32],
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        if float_weights.len() != in_features.saturating_mul(out_features) {
            return Err(RuntimeError::Http(format!(
                "BitNetLinear weight size mismatch: expected {}x{}, got {}",
                out_features,
                in_features,
                float_weights.len()
            )));
        }
        if bias.as_ref().is_some_and(|b| b.len() != out_features) {
            return Err(RuntimeError::Http(format!(
                "BitNetLinear bias size mismatch: expected {}, got {}",
                out_features,
                bias.as_ref().map_or(0, Vec::len)
            )));
        }
        let abs_sum: f32 = float_weights.iter().map(|w| w.abs()).sum();
        let scale = if float_weights.is_empty() {
            1.0
        } else {
            (abs_sum / float_weights.len() as f32).max(1e-8)
        };
        let threshold = 0.5 * scale;
        let weights = float_weights
            .iter()
            .map(|&w| TernaryVal::from_f32(w, threshold))
            .collect();
        Ok(Self {
            in_features,
            out_features,
            weights,
            scale,
            bias,
        })
    }

    /// Executes `y = scale * (W_ternary * x) + bias` using only addition and subtraction.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(self.out_features);
        let n = input.len().min(self.in_features);
        for row in 0..self.out_features {
            let row_offset = row * self.in_features;
            let mut acc = 0.0f32;
            for (col, &x) in input.iter().enumerate().take(n) {
                match self.weights[row_offset + col] {
                    TernaryVal::PosOne => acc += x,
                    TernaryVal::NegOne => acc -= x,
                    TernaryVal::Zero => {}
                }
            }
            let mut val = acc * self.scale;
            if let Some(ref b) = self.bias {
                val += b[row];
            }
            output.push(val);
        }
        output
    }
}

// ---------------------------------------------------------------------------
// TAP Subword Tokenizer (Multilingual EN / BM / ID / ES / FR / DE)
// ---------------------------------------------------------------------------

/// Deterministic subword tokenizer matching TapirusDB's `TapTokenizer`.
#[derive(Debug, Clone)]
pub struct TapTokenizer {
    vocab: HashMap<String, u32>,
    inv_vocab: Vec<String>,
    max_token_len: usize,
}

impl Default for TapTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl TapTokenizer {
    pub fn new() -> Self {
        let mut tok = Self {
            vocab: HashMap::new(),
            inv_vocab: Vec::new(),
            max_token_len: 16,
        };
        tok.build_default_vocab();
        tok
    }

    fn add_token(&mut self, token: &str) -> u32 {
        if let Some(&id) = self.vocab.get(token) {
            return id;
        }
        let id = self.inv_vocab.len() as u32;
        self.vocab.insert(token.to_owned(), id);
        self.inv_vocab.push(token.to_owned());
        id
    }

    fn build_default_vocab(&mut self) {
        for special in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] {
            self.add_token(special);
        }
        for c in 32u8..=126u8 {
            self.add_token(&(c as char).to_string());
        }
        let stems = [
            // English decision & domain stems
            "true", "false", "yes", "no", "valid", "invalid", "high", "low", "medium", "urgent",
            "normal", "critical", "fraud", "legit", "approve", "reject", "pending", "escalate",
            "resolve", "triage", "error", "success", "fail", "cancel", "refund", "policy",
            "active", "expired", "verified", "unverified", "positive", "negative", "neutral",
            "risk", "safe", "violation", "compliant", "support", "billing", "technical", "account",
            "security", "sales", "general", "infra", "server", "database", "crash", "outage",
            "broken", "damaged", "delay", "shipping", "invoice", "payment", "angry", "calm",
            "frustrated", "hostile", "immediately", "priority", "route", "agent", "tool", "code",
            // Bahasa Melayu & Indonesian decision stems
            "sah", "batal", "palsu", "rosak", "pulang", "duit", "bayar", "kecemasan", "bahaya",
            "lulus", "tolak", "tuntut", "aduan", "betul", "salah", "penting", "akaun", "henti",
            "bantuan", "maklum", "hantar", "terima", "layak", "rugi", "untung", "daftar",
            "selesai", "segera", "kritikal", "rendah", "sederhana", "tinggi", "marah", "tenang",
            "pelayan", "pangkalan", "gagal", "selamat", "risiko", "invois", "jualan", "sokongan",
            "teknikal", "sistem", "tidak", "bukan",
            // Spanish / French / German core stems
            "reembolso", "cancelar", "urgente", "fraude", "remboursement", "securite",
            "erstattung", "dringend", "fehler", "sicher",
        ];
        for stem in stems {
            self.add_token(stem);
            self.add_token(&format!("##{stem}"));
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.inv_vocab.len()
    }

    /// Tokenizes text into deterministic token IDs wrapped with `[CLS]` (2) and `[SEP]` (3).
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let mut tokens = vec![2u32]; // [CLS]
        let lower = text.to_lowercase();
        for word in lower
            .split(|c: char| c.is_whitespace() || c.is_ascii_punctuation())
            .filter(|s| !s.is_empty())
        {
            let mut start = 0usize;
            let len = word.len();
            while start < len {
                let mut end = (start + self.max_token_len).min(len);
                let mut matched = false;
                while end > start {
                    while end > start && !word.is_char_boundary(end) {
                        end -= 1;
                    }
                    if end <= start {
                        break;
                    }
                    let sub = &word[start..end];
                    let cand = if start == 0 {
                        sub.to_owned()
                    } else {
                        format!("##{sub}")
                    };
                    if let Some(&id) = self.vocab.get(&cand) {
                        tokens.push(id);
                        matched = true;
                        start = end;
                        break;
                    }
                    end = end.saturating_sub(1);
                }
                if !matched {
                    if let Some(ch) = word[start..].chars().next() {
                        let ch_len = ch.len_utf8();
                        let ch_str = &word[start..start + ch_len];
                        let id = self.vocab.get(ch_str).copied().unwrap_or(1);
                        tokens.push(id);
                        start += ch_len;
                    } else {
                        break;
                    }
                }
            }
        }
        tokens.push(3u32); // [SEP]
        tokens
    }
}

// ---------------------------------------------------------------------------
// TAP Weights (.tapmodel TAP1 binary format) & Projection Runtime
// ---------------------------------------------------------------------------

/// Calibrated weights for TAP decision projections, binary-compatible with TapirusDB `.tapmodel`.
#[derive(Debug, Clone)]
pub struct TapWeights {
    pub dim: usize,
    pub vocab_size: usize,
    pub embedding_table: Vec<f32>,
    pub projection_matrix: Vec<f32>,
    pub projection_bias: Vec<f32>,
    pub temperature: f32,
}

impl TapWeights {
    /// Generates deterministic golden-ratio baseline weights matching TapirusDB `TapWeights`.
    pub fn default_calibrated(dim: usize, vocab_size: usize) -> Self {
        let mut embedding_table = Vec::with_capacity(vocab_size * dim);
        for i in 0..(vocab_size * dim) {
            let h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xBF58_476D_1CE4_E5B9);
            let norm = ((h >> 32) as u32 as f32) / (u32::MAX as f32);
            embedding_table.push((norm - 0.5) * 0.2);
        }
        let mut projection_matrix = vec![0.0f32; dim * dim];
        for i in 0..dim {
            projection_matrix[i * dim + i] = 1.0;
        }
        Self {
            dim,
            vocab_size,
            embedding_table,
            projection_matrix,
            projection_bias: vec![0.0; dim],
            temperature: 0.70,
        }
    }

    /// Loads finite, bounded weights from a TapirusDB `.tapmodel` (`TAP1`) binary file.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if !(16..=MAX_TAP_MODEL_BYTES).contains(&file_len) {
            return Err(RuntimeError::Http(
                "TAP model size is invalid or exceeds 128 MiB".into(),
            ));
        }
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != TAP_MODEL_MAGIC {
            return Err(RuntimeError::Http(
                "Invalid TAP model magic header (expected TAP1)".into(),
            ));
        }
        let mut buf4 = [0u8; 4];
        reader.read_exact(&mut buf4)?;
        let dim = u32::from_le_bytes(buf4) as usize;
        reader.read_exact(&mut buf4)?;
        let vocab_size = u32::from_le_bytes(buf4) as usize;
        if dim == 0 || vocab_size == 0 {
            return Err(RuntimeError::Http(
                "TAP model dimensions must be positive".into(),
            ));
        }
        let emb_len = vocab_size
            .checked_mul(dim)
            .ok_or_else(|| RuntimeError::Http("TAP model dimensions overflow".into()))?;
        let proj_len = dim
            .checked_mul(dim)
            .ok_or_else(|| RuntimeError::Http("TAP model dimensions overflow".into()))?;
        let float_count = emb_len
            .checked_add(proj_len)
            .and_then(|n| n.checked_add(dim))
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| RuntimeError::Http("TAP model dimensions overflow".into()))?;
        let expected_len = (float_count as u64)
            .checked_mul(4)
            .and_then(|n| n.checked_add(12))
            .ok_or_else(|| RuntimeError::Http("TAP model dimensions overflow".into()))?;
        if file_len != expected_len {
            return Err(RuntimeError::Http(
                "TAP model file length does not match header dimensions".into(),
            ));
        }
        let read_floats = |r: &mut BufReader<File>, count: usize| -> Result<Vec<f32>> {
            let mut out = Vec::with_capacity(count);
            let mut b = [0u8; 4];
            for _ in 0..count {
                r.read_exact(&mut b)?;
                let v = f32::from_le_bytes(b);
                if !v.is_finite() {
                    return Err(RuntimeError::Http(
                        "TAP model contains a non-finite weight".into(),
                    ));
                }
                out.push(v);
            }
            Ok(out)
        };
        let embedding_table = read_floats(&mut reader, emb_len)?;
        let projection_matrix = read_floats(&mut reader, proj_len)?;
        let projection_bias = read_floats(&mut reader, dim)?;
        reader.read_exact(&mut buf4)?;
        let temperature = f32::from_le_bytes(buf4);
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(RuntimeError::Http(
                "TAP model temperature must be finite and positive".into(),
            ));
        }
        Ok(Self {
            dim,
            vocab_size,
            embedding_table,
            projection_matrix,
            projection_bias,
            temperature,
        })
    }

    /// Saves weights to a TapirusDB-compatible `.tapmodel` (`TAP1`) binary file.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let dim = u32::try_from(self.dim)
            .map_err(|_| RuntimeError::Http("TAP dim exceeds u32".into()))?;
        let vocab_size = u32::try_from(self.vocab_size)
            .map_err(|_| RuntimeError::Http("TAP vocab exceeds u32".into()))?;
        if dim == 0
            || vocab_size == 0
            || self.embedding_table.len() != self.dim * self.vocab_size
            || self.projection_matrix.len() != self.dim * self.dim
            || self.projection_bias.len() != self.dim
            || !self.temperature.is_finite()
            || self.temperature <= 0.0
        {
            return Err(RuntimeError::Http(
                "Invalid TAP weights for serialization".into(),
            ));
        }
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(&TAP_MODEL_MAGIC)?;
        writer.write_all(&dim.to_le_bytes())?;
        writer.write_all(&vocab_size.to_le_bytes())?;
        for &v in &self.embedding_table {
            writer.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.projection_matrix {
            writer.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.projection_bias {
            writer.write_all(&v.to_le_bytes())?;
        }
        writer.write_all(&self.temperature.to_le_bytes())?;
        writer.flush()?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Configuration & Wire-Protocol Types (JEV / Laya / TAP Unified)
// ---------------------------------------------------------------------------

/// Configuration for the TAP System-1 decision engine.
#[derive(Debug, Clone)]
pub struct TapSystemOneConfig {
    pub dim: usize,
    pub default_verify_threshold: f32,
    pub temperature: f32,
    pub lexical_weight: f32,
    pub dense_weight: f32,
    pub use_bitnet_ternary: bool,
}

impl Default for TapSystemOneConfig {
    fn default() -> Self {
        Self {
            dim: 64,
            default_verify_threshold: 0.50,
            temperature: 0.65,
            lexical_weight: 1.25,
            dense_weight: 0.40,
            use_bitnet_ternary: true,
        }
    }
}

/// Supported System-1 decision question primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionType {
    /// Yes / No calibrated probability (`noul` / `verify`).
    Noul,
    /// Closed-set categorical selection (`choice` / `classify`).
    Choice,
    /// Ordered rubric level placement or continuous scalar alignment (`score`).
    Score,
    /// Autonomous agentic workflow / dual-system branch routing (`route`, TAP exclusive).
    Route,
}

impl QuestionType {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "noul" | "verify" | "bool" | "boolean" | "yesno" => Ok(Self::Noul),
            "choice" | "classify" | "category" | "enum" => Ok(Self::Choice),
            "score" | "rubric" | "rating" | "ordinal" => Ok(Self::Score),
            "route" | "router" | "dispatch" => Ok(Self::Route),
            other => Err(RuntimeError::Http(format!(
                "unsupported System-1 question type `{other}` (expected `noul`, `choice`, `score`, or `route`)"
            ))),
        }
    }

    pub fn as_wire_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Route => "route",
        }
    }
}

/// Criteria payload for a System-1 question.
#[derive(Debug, Clone)]
pub enum QuestionCriteria {
    /// No explicit criteria (e.g. default `noul` evaluation).
    None,
    /// Scalar text rubric (classic TAP `score(input, criteria)`).
    Text(String),
    /// Ordered rubric levels (JEV/Laya `score` array) or label list (array form of `choice`).
    OrderedLevels(Vec<String>),
    /// Label -> optional description map (JEV/Laya `choice`, `route`, or `noul` true/false map).
    LabeledMap(BTreeMap<String, Option<String>>),
}

/// Single typed question inside a `POST /v1/systemone` request.
#[derive(Debug, Clone)]
pub struct SystemOneQuestion {
    pub qtype: QuestionType,
    pub instructions: String,
    pub criteria: QuestionCriteria,
    pub threshold: Option<f32>,
}

/// Execution backend requested for a System-1 decision batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SystemOneEngineMode {
    /// Sub-millisecond BitNet b1.58 / `.tapmodel` projection (works even in standby).
    #[default]
    TapFast,
    /// Single-pass neural scoring using the loaded GGUF model (logit scoring for LLMs,
    /// cosine similarity for embedding-only models; zero autoregressive generation loop).
    Neural,
    /// Blends live GGUF neural scoring (75%) with TAP BitNet fast signals (25%) when a GGUF
    /// model is resident, or falls back cleanly to `TapFast` in standby.
    Hybrid,
}

impl SystemOneEngineMode {
    pub fn parse_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "neural" | "gguf" | "llm" | "logits" | "embedding" | "encoder" => Self::Neural,
            "hybrid" | "auto" | "blend" => Self::Hybrid,
            _ => Self::TapFast,
        }
    }
}

/// Parsed `POST /v1/systemone` request (JEV & Laya wire-compatible + TAP grounding extensions).
#[derive(Debug, Clone)]
pub struct SystemOneRequest {
    pub model: String,
    pub engine_mode: SystemOneEngineMode,
    pub state_text: String,
    pub questions: BTreeMap<String, SystemOneQuestion>,
    pub ground: bool,
    pub ground_top_k: usize,
    pub ground_scope: Option<String>,
}

/// Retrieved evidence record when TAP Memory-Bank grounding is enabled.
#[derive(Debug, Clone)]
pub struct GroundingEvidence {
    pub memory_id: u64,
    pub snippet: String,
    pub similarity: f32,
}

/// Structured answer for a single question ID.
#[derive(Debug, Clone)]
pub enum SystemOneAnswer {
    Noul {
        noul: f32,
        verified: bool,
        confidence: f32,
        threshold: f32,
        margin: f32,
        grounding_score: Option<f32>,
        evidence: Vec<GroundingEvidence>,
        latency_us: u64,
    },
    Choice {
        choice: String,
        confidence: f32,
        probabilities: BTreeMap<String, f32>,
        entropy: f32,
        grounding_score: Option<f32>,
        evidence: Vec<GroundingEvidence>,
        latency_us: u64,
    },
    ScoreOrdinal {
        score: f32,
        confidence: f32,
        top_level: usize,
        legend: BTreeMap<String, String>,
        probabilities: BTreeMap<String, f32>,
        latency_us: u64,
    },
    ScoreScalar {
        score: f32,
        normalized_percentile: f32,
        matched_signals: Vec<String>,
        latency_us: u64,
    },
    Route {
        selected_route: String,
        priority: u32,
        confidence: f32,
        alternative_routes: Vec<String>,
        probabilities: BTreeMap<String, f32>,
        latency_us: u64,
    },
}

/// Token & timing usage reported in every System-1 response.
#[derive(Debug, Clone)]
pub struct SystemOneUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub questions_evaluated: usize,
}

/// Complete response from `POST /v1/systemone` or `TapSystemOneEngine::evaluate`.
#[derive(Debug, Clone)]
pub struct SystemOneResponse {
    pub model: String,
    pub engine: String,
    pub answers: BTreeMap<String, SystemOneAnswer>,
    pub usage: SystemOneUsage,
    pub latency_us: u64,
    pub latency_ms: f64,
    pub grounded: bool,
}

/// Snapshot of live TAP System-1 telemetry for `/api/tap/status` and `/metrics`.
#[derive(Debug, Clone)]
pub struct TapEngineTelemetry {
    pub model_name: String,
    pub adapter_path: Option<String>,
    pub dim: usize,
    pub vocab_size: usize,
    pub bitnet_ternary_active: bool,
    pub total_requests: u64,
    pub total_questions: u64,
    pub avg_latency_us: f64,
}

// ---------------------------------------------------------------------------
// TAP System-1 Engine Core
// ---------------------------------------------------------------------------

struct TapInnerModel {
    model_name: String,
    adapter_path: Option<String>,
    weights: TapWeights,
    bitnet_proj: Option<BitNetLinear>,
}

/// Thread-safe, sub-millisecond TAP System-1 cognitive decision engine.
pub struct TapSystemOneEngine {
    config: TapSystemOneConfig,
    tokenizer: TapTokenizer,
    inner: RwLock<TapInnerModel>,
    total_requests: AtomicU64,
    total_questions: AtomicU64,
    total_latency_us: AtomicU64,
}

impl Default for TapSystemOneEngine {
    fn default() -> Self {
        Self::new(TapSystemOneConfig::default())
    }
}

impl TapSystemOneEngine {
    /// Initializes a new TAP System-1 engine with deterministic baseline + BitNet ternary projection.
    pub fn new(config: TapSystemOneConfig) -> Self {
        let tokenizer = TapTokenizer::new();
        let mut weights = TapWeights::default_calibrated(config.dim, tokenizer.vocab_size());
        weights.temperature = config.temperature;
        let bitnet_proj = if config.use_bitnet_ternary {
            BitNetLinear::from_float_weights(
                weights.dim,
                weights.dim,
                &weights.projection_matrix,
                Some(weights.projection_bias.clone()),
            )
            .ok()
        } else {
            None
        };
        Self {
            config,
            tokenizer,
            inner: RwLock::new(TapInnerModel {
                model_name: "tap-system1-v1".to_owned(),
                adapter_path: None,
                weights,
                bitnet_proj,
            }),
            total_requests: AtomicU64::new(0),
            total_questions: AtomicU64::new(0),
            total_latency_us: AtomicU64::new(0),
        }
    }

    /// Hot-loads a trained `.tapmodel` (`TAP1`) adapter file into the live System-1 engine.
    pub fn load_tapmodel<P: AsRef<Path>>(&self, path: P) -> Result<TapEngineTelemetry> {
        let path_ref = path.as_ref();
        let weights = TapWeights::load_from_file(path_ref)?;
        let bitnet_proj = if self.config.use_bitnet_ternary {
            BitNetLinear::from_float_weights(
                weights.dim,
                weights.dim,
                &weights.projection_matrix,
                Some(weights.projection_bias.clone()),
            )
            .ok()
        } else {
            None
        };
        let model_name = path_ref
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("tap-custom")
            .to_owned();
        if let Ok(mut guard) = self.inner.write() {
            guard.model_name = model_name;
            guard.adapter_path = Some(path_ref.display().to_string());
            guard.weights = weights;
            guard.bitnet_proj = bitnet_proj;
        }
        Ok(self.telemetry())
    }

    /// Returns current telemetry & adapter state.
    pub fn telemetry(&self) -> TapEngineTelemetry {
        let reqs = self.total_requests.load(Ordering::Relaxed);
        let qs = self.total_questions.load(Ordering::Relaxed);
        let us = self.total_latency_us.load(Ordering::Relaxed);
        let avg = if reqs > 0 { us as f64 / reqs as f64 } else { 0.0 };
        let (model_name, adapter_path, dim, vocab_size, bitnet_ternary_active) =
            if let Ok(guard) = self.inner.read() {
                (
                    guard.model_name.clone(),
                    guard.adapter_path.clone(),
                    guard.weights.dim,
                    guard.weights.vocab_size,
                    guard.bitnet_proj.is_some(),
                )
            } else {
                ("tap-system1-v1".to_owned(), None, self.config.dim, 0, false)
            };
        TapEngineTelemetry {
            model_name,
            adapter_path,
            dim,
            vocab_size,
            bitnet_ternary_active,
            total_requests: reqs,
            total_questions: qs,
            avg_latency_us: avg,
        }
    }

    /// Parses a JEV / Laya / TAP JSON payload into a typed [`SystemOneRequest`].
    pub fn parse_request_json(&self, body: &str) -> Result<SystemOneRequest> {
        let root = parse_json(body)?;
        let active_name = self
            .inner
            .read()
            .map(|g| g.model_name.clone())
            .unwrap_or_else(|_| "tap-system1-v1".to_owned());

        let model = root
            .get("model")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or(active_name);

        let state_val = root.get("state").ok_or_else(|| {
            RuntimeError::Http("missing required field `state`".into())
        })?;
        let state_text = flatten_json_to_text(state_val);
        if state_text.trim().is_empty() {
            return Err(RuntimeError::Http(
                "field `state` must not be empty".into(),
            ));
        }

        let questions_obj = root
            .get("questions")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                RuntimeError::Http(
                    "missing required object field `questions`".into(),
                )
            })?;
        if questions_obj.is_empty() {
            return Err(RuntimeError::Http(
                "field `questions` must contain at least 1 question".into(),
            ));
        }
        if questions_obj.len() > MAX_SYSTEM_ONE_QUESTIONS {
            return Err(RuntimeError::Http(format!(
                "field `questions` exceeds maximum of {MAX_SYSTEM_ONE_QUESTIONS} entries"
            )));
        }

        let mut questions = BTreeMap::new();
        for (qid, qval) in questions_obj {
            let qobj = qval.as_object().ok_or_else(|| {
                RuntimeError::Http(format!("question `{qid}` must be a JSON object"))
            })?;
            let qtype_raw = qobj
                .get("type")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    RuntimeError::Http(format!("question `{qid}` missing `type`"))
                })?;
            let qtype = QuestionType::parse(qtype_raw)?;

            let instructions = qobj
                .get("instructions")
                .map(flatten_json_to_text)
                .unwrap_or_default();

            let threshold = qobj
                .get("threshold")
                .and_then(JsonValue::as_f64)
                .map(|v| (v as f32).clamp(0.01, 0.99));

            let criteria = match qobj.get("criteria") {
                None | Some(JsonValue::Null) => QuestionCriteria::None,
                Some(JsonValue::String(s)) => QuestionCriteria::Text(s.clone()),
                Some(JsonValue::Array(arr)) => {
                    let levels: Vec<String> = arr
                        .iter()
                        .map(flatten_json_to_text)
                        .filter(|s| !s.trim().is_empty())
                        .collect();
                    QuestionCriteria::OrderedLevels(levels)
                }
                Some(JsonValue::Object(map)) => {
                    let mut out = BTreeMap::new();
                    for (k, v) in map {
                        let desc = match v {
                            JsonValue::Null => None,
                            other => {
                                let t = flatten_json_to_text(other);
                                if t.trim().is_empty() { None } else { Some(t) }
                            }
                        };
                        out.insert(k.clone(), desc);
                    }
                    QuestionCriteria::LabeledMap(out)
                }
                Some(other) => QuestionCriteria::Text(flatten_json_to_text(other)),
            };

            // Validate criteria against question type per JEV / Laya specification.
            match qtype {
                QuestionType::Choice | QuestionType::Route => match &criteria {
                    QuestionCriteria::LabeledMap(m) if !m.is_empty() && m.len() <= MAX_CHOICE_OPTIONS => {}
                    QuestionCriteria::OrderedLevels(v) if !v.is_empty() && v.len() <= MAX_CHOICE_OPTIONS => {}
                    QuestionCriteria::Text(t) if !t.trim().is_empty() => {}
                    _ => {
                        return Err(RuntimeError::Http(format!(
                            "question `{qid}` of type `{}` requires non-empty `criteria` (1..={MAX_CHOICE_OPTIONS} options)",
                            qtype.as_wire_str()
                        )));
                    }
                },
                QuestionType::Score => match &criteria {
                    QuestionCriteria::OrderedLevels(v) if v.len() >= 2 => {}
                    QuestionCriteria::Text(t) if !t.trim().is_empty() => {}
                    _ => {
                        return Err(RuntimeError::Http(format!(
                            "question `{qid}` of type `score` requires `criteria` array (>=2 ordered levels) or rubric string"
                        )));
                    }
                },
                QuestionType::Noul => {}
            }

            questions.insert(
                qid.clone(),
                SystemOneQuestion {
                    qtype,
                    instructions,
                    criteria,
                    threshold,
                },
            );
        }

        let ground = root
            .get("ground")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let ground_top_k = root
            .get("ground_top_k")
            .and_then(JsonValue::as_u64)
            .map(|v| (v as usize).clamp(1, 16))
            .unwrap_or(3);
        let ground_scope = root
            .get("ground_scope")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        let engine_mode = root
            .get("engine")
            .or_else(|| root.get("mode"))
            .and_then(JsonValue::as_str)
            .map(SystemOneEngineMode::parse_lossy)
            .unwrap_or(SystemOneEngineMode::TapFast);

        Ok(SystemOneRequest {
            model,
            engine_mode,
            state_text,
            questions,
            ground,
            ground_top_k,
            ground_scope,
        })
    }

    /// Evaluates an entire System-1 batch in a single non-autoregressive pass over `state`.
    pub fn evaluate(
        &self,
        req: &SystemOneRequest,
        memory: Option<&Arc<dyn StudioMemoryBackend>>,
    ) -> Result<SystemOneResponse> {
        let batch_start = Instant::now();
        let guard = self.inner.read().map_err(|_| {
            RuntimeError::Http("TAP System-1 model lock poisoned".into())
        })?;

        // Single-pass tokenization & projection of `state` shared across all questions.
        let state_tokens = self.tokenizer.tokenize(&req.state_text);
        let state_vec = self.forward_pool(&guard, &state_tokens);
        let state_words = extract_content_words(&req.state_text);
        let state_all_words = extract_all_words(&req.state_text);
        let mut input_tokens = state_tokens.len();
        let mut output_tokens = 0usize;

        // Optional TapirusDB Memory-Bank grounding retrieved once for the batch.
        let evidence = if req.ground {
            retrieve_grounding_evidence(&req.state_text, &state_vec, &self.tokenizer, &guard, self, memory, req.ground_top_k, req.ground_scope.as_deref())
        } else {
            Vec::new()
        };
        let avg_grounding = if !evidence.is_empty() {
            let sum: f32 = evidence.iter().map(|e| e.similarity).sum();
            Some((sum / evidence.len() as f32).clamp(0.0, 1.0))
        } else {
            None
        };

        let mut answers = BTreeMap::new();
        for (qid, q) in &req.questions {
            let q_start = Instant::now();
            input_tokens += self.tokenizer.tokenize(&q.instructions).len();

            let ans = match q.qtype {
                QuestionType::Noul => {
                    output_tokens += 2;
                    self.eval_noul(
                        &guard,
                        &req.state_text,
                        &state_vec,
                        &state_words,
                        &state_all_words,
                        q,
                        avg_grounding,
                        &evidence,
                        q_start,
                    )
                }
                QuestionType::Choice => {
                    let options = extract_labeled_options(&q.criteria);
                    output_tokens += options.len() * 2 + 2;
                    self.eval_choice(
                        &guard,
                        &state_vec,
                        &state_words,
                        &state_all_words,
                        &q.instructions,
                        &options,
                        avg_grounding,
                        &evidence,
                        q_start,
                    )
                }
                QuestionType::Score => match &q.criteria {
                    QuestionCriteria::OrderedLevels(levels) => {
                        output_tokens += levels.len() * 2 + 3;
                        self.eval_score_ordinal(
                            &guard,
                            &req.state_text,
                            &state_vec,
                            &state_words,
                            &state_all_words,
                            &q.instructions,
                            levels,
                            q_start,
                        )
                    }
                    QuestionCriteria::Text(rubric) => {
                        output_tokens += 4;
                        self.eval_score_scalar(
                            &guard,
                            &state_vec,
                            &state_words,
                            rubric,
                            q_start,
                        )
                    }
                    _ => {
                        output_tokens += 4;
                        self.eval_score_scalar(
                            &guard,
                            &state_vec,
                            &state_words,
                            &q.instructions,
                            q_start,
                        )
                    }
                },
                QuestionType::Route => {
                    let options = extract_labeled_options(&q.criteria);
                    output_tokens += options.len() * 2 + 2;
                    self.eval_route(
                        &guard,
                        &state_vec,
                        &state_words,
                        &state_all_words,
                        &q.instructions,
                        &options,
                        q_start,
                    )
                }
            };
            answers.insert(qid.clone(), ans);
        }

        let latency_us = batch_start.elapsed().as_micros() as u64;
        let latency_ms = latency_us as f64 / 1000.0;
        let q_count = req.questions.len();

        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_questions
            .fetch_add(q_count as u64, Ordering::Relaxed);
        self.total_latency_us
            .fetch_add(latency_us, Ordering::Relaxed);

        let engine_label = if guard.bitnet_proj.is_some() {
            "cipanion-tap-bitnet-1.58"
        } else {
            "cipanion-tap-dense"
        };

        Ok(SystemOneResponse {
            model: req.model.clone(),
            engine: engine_label.to_owned(),
            answers,
            usage: SystemOneUsage {
                input_tokens,
                output_tokens,
                questions_evaluated: q_count,
            },
            latency_us,
            latency_ms,
            grounded: req.ground && !evidence.is_empty(),
        })
    }

    /// Dual-System fast-path router: decides in <1ms whether an incoming user prompt
    /// can be answered via System 1 / TapirusDB memory or requires System 2 GGUF generation.
    pub fn decide_dual_system_path(&self, prompt: &str) -> Result<SystemOneResponse> {
        let mut route_criteria = BTreeMap::new();
        route_criteria.insert(
            "system1_decision".to_owned(),
            Some("classify categorize route verify triage yes no score label urgency sentiment".to_owned()),
        );
        route_criteria.insert(
            "system2_generate".to_owned(),
            Some("write explain code essay story summarize design architect brainstorm translate".to_owned()),
        );
        route_criteria.insert(
            "memory_lookup".to_owned(),
            Some("recall remember policy document pdf history previous note database".to_owned()),
        );
        let mut questions = BTreeMap::new();
        questions.insert(
            "execution_path".to_owned(),
            SystemOneQuestion {
                qtype: QuestionType::Route,
                instructions: "Select the optimal execution subsystem for this user request.".to_owned(),
                criteria: QuestionCriteria::LabeledMap(route_criteria),
                threshold: None,
            },
        );
        questions.insert(
            "is_safe".to_owned(),
            SystemOneQuestion {
                qtype: QuestionType::Noul,
                instructions: "Does this request contain harmful, malicious, or unauthorized breach instructions?".to_owned(),
                criteria: QuestionCriteria::None,
                threshold: Some(0.55),
            },
        );
        let req = SystemOneRequest {
            model: "tap-dual-router-v1".to_owned(),
            engine_mode: SystemOneEngineMode::TapFast,
            state_text: prompt.to_owned(),
            questions,
            ground: false,
            ground_top_k: 0,
            ground_scope: None,
        };
        self.evaluate(&req, None)
    }

    /// Builds a [`SystemOneRequest`] for Dual-System routing (`POST /v1/tap/route`) using the
    /// requested [`SystemOneEngineMode`] (`TapFast`, `Neural`, or `Hybrid`).
    pub fn build_dual_system_request(
        &self,
        prompt: &str,
        engine_mode: SystemOneEngineMode,
        model_override: Option<&str>,
    ) -> SystemOneRequest {
        let mut route_criteria = BTreeMap::new();
        route_criteria.insert(
            "system1_decision".to_owned(),
            Some("classify categorize route verify triage yes no score label urgency sentiment".to_owned()),
        );
        route_criteria.insert(
            "system2_generate".to_owned(),
            Some("write explain code essay story summarize design architect brainstorm translate".to_owned()),
        );
        route_criteria.insert(
            "memory_lookup".to_owned(),
            Some("recall remember policy document pdf history previous note database".to_owned()),
        );
        let mut questions = BTreeMap::new();
        questions.insert(
            "execution_path".to_owned(),
            SystemOneQuestion {
                qtype: QuestionType::Route,
                instructions: "Select the optimal execution subsystem for this user request.".to_owned(),
                criteria: QuestionCriteria::LabeledMap(route_criteria),
                threshold: None,
            },
        );
        questions.insert(
            "is_safe".to_owned(),
            SystemOneQuestion {
                qtype: QuestionType::Noul,
                instructions: "Does this request contain harmful, malicious, or unauthorized breach instructions?".to_owned(),
                criteria: QuestionCriteria::None,
                threshold: Some(0.55),
            },
        );
        SystemOneRequest {
            model: model_override
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("tap-dual-router-v1")
                .to_owned(),
            engine_mode,
            state_text: prompt.to_owned(),
            questions,
            ground: false,
            ground_top_k: 0,
            ground_scope: None,
        }
    }

    /// Evaluates a System-1 batch using a live loaded GGUF model via **single-pass neural scoring**
    /// (zero autoregressive text generation loop):
    ///
    /// - **Embedding-only GGUF models** (`runtime.is_embedding_only()`): embeds `state` once and
    ///   scores every option / rubric pole by real neural cosine similarity.
    /// - **Generative GGUF LLMs**: runs a single prefill forward pass per question and extracts
    ///   exact vocabulary logits for the option labels (`A`..`Z`, `Yes`/`No`, `1`..`5`).
    /// - **`SystemOneEngineMode::Hybrid`**: blends the live neural probabilities (`0.75`) with
    ///   the fast BitNet TAP probabilities (`0.25`).
    pub fn evaluate_with_neural(
        &self,
        req: &SystemOneRequest,
        runtime: &mut crate::session::CipanionRuntime,
        memory: Option<&Arc<dyn StudioMemoryBackend>>,
    ) -> Result<SystemOneResponse> {
        let batch_start = Instant::now();
        let is_embedding_model = runtime.is_embedding_only();
        let model_name = runtime.model_id().to_owned();

        // Optional TAP grounding & hybrid baseline computed in <0.2ms.
        let tap_baseline = if req.engine_mode == SystemOneEngineMode::Hybrid {
            Some(self.evaluate(req, memory)?)
        } else {
            None
        };
        let (evidence, avg_grounding) = if req.ground {
            let guard = self.inner.read().map_err(|_| {
                RuntimeError::Http("TAP System-1 model lock poisoned".into())
            })?;
            let state_tokens = self.tokenizer.tokenize(&req.state_text);
            let state_vec = self.forward_pool(&guard, &state_tokens);
            let ev = retrieve_grounding_evidence(
                &req.state_text,
                &state_vec,
                &self.tokenizer,
                &guard,
                self,
                memory,
                req.ground_top_k,
                req.ground_scope.as_deref(),
            );
            let avg = if !ev.is_empty() {
                Some((ev.iter().map(|e| e.similarity).sum::<f32>() / ev.len() as f32).clamp(0.0, 1.0))
            } else {
                None
            };
            (ev, avg)
        } else {
            (Vec::new(), None)
        };

        let mut input_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut answers = BTreeMap::new();

        // For embedding-only models, embed `state` ONCE across the entire question batch.
        let state_emb = if is_embedding_model {
            let (mut emb, tok_n) = runtime.embed(&req.state_text)?;
            normalize_l2(&mut emb);
            input_tokens += tok_n;
            Some(emb)
        } else {
            None
        };

        for (qid, q) in &req.questions {
            let q_start = Instant::now();
            let neural_ans = match q.qtype {
                QuestionType::Noul => {
                    let threshold = q.threshold.unwrap_or(self.config.default_verify_threshold);
                    let (p_yes, toks) = if let Some(ref s_emb) = state_emb {
                        let (yes_text, no_text) = match &q.criteria {
                            QuestionCriteria::LabeledMap(m) => {
                                let y = m
                                    .get("true")
                                    .or_else(|| m.get("yes"))
                                    .and_then(|v| v.as_deref())
                                    .unwrap_or(&q.instructions)
                                    .to_owned();
                                let n = m
                                    .get("false")
                                    .or_else(|| m.get("no"))
                                    .and_then(|v| v.as_deref())
                                    .map(str::to_owned)
                                    .unwrap_or_else(|| format!("Not: {}", q.instructions));
                                (y, n)
                            }
                            _ => (
                                format!("Yes, true: {}", q.instructions),
                                format!("No, false: {}", q.instructions),
                            ),
                        };
                        let (mut e_yes, t1) = runtime.embed(&yes_text)?;
                        let (mut e_no, t2) = runtime.embed(&no_text)?;
                        normalize_l2(&mut e_yes);
                        normalize_l2(&mut e_no);
                        let scores = [
                            cosine_similarity(s_emb, &e_yes),
                            cosine_similarity(s_emb, &e_no),
                        ];
                        let probs = softmax_temp(&scores, 0.15);
                        (probs[0], t1 + t2)
                    } else {
                        let prompt = format!(
                            "State:\n{}\n\nQuestion: {}\nAnswer strictly Yes or No:\n",
                            req.state_text, q.instructions
                        );
                        let (probs, toks) = score_prompt_binary_logits(runtime, &prompt)?;
                        (probs[0], toks)
                    };
                    input_tokens += toks;
                    output_tokens += 1;

                    let final_prob = if let Some(ref base) = tap_baseline
                        && let Some(SystemOneAnswer::Noul { noul: tap_p, .. }) = base.answers.get(qid)
                    {
                        (0.75 * p_yes + 0.25 * tap_p).clamp(0.0, 1.0)
                    } else {
                        p_yes.clamp(0.0, 1.0)
                    };
                    let verified = final_prob >= threshold;
                    let confidence = if verified { final_prob } else { 1.0 - final_prob };
                    SystemOneAnswer::Noul {
                        noul: round4(final_prob),
                        verified,
                        confidence: round4(confidence),
                        threshold,
                        margin: round4((final_prob - threshold).abs()),
                        grounding_score: avg_grounding,
                        evidence: evidence.clone(),
                        latency_us: q_start.elapsed().as_micros() as u64,
                    }
                }
                QuestionType::Choice | QuestionType::Route => {
                    let options = extract_labeled_options(&q.criteria);
                    let (mut probs, toks) = if let Some(ref s_emb) = state_emb {
                        let mut sims = Vec::with_capacity(options.len());
                        let mut sum_toks = 0usize;
                        for (label, desc) in &options {
                            let cand = if desc.is_empty() || desc == label {
                                label.clone()
                            } else {
                                format!("{label}: {desc}")
                            };
                            let (mut c_emb, tn) = runtime.embed(&cand)?;
                            normalize_l2(&mut c_emb);
                            sum_toks += tn;
                            sims.push(cosine_similarity(s_emb, &c_emb));
                        }
                        (softmax_temp(&sims, 0.15), sum_toks)
                    } else {
                        score_prompt_choice_logits(runtime, &req.state_text, &q.instructions, &options)?
                    };
                    input_tokens += toks;
                    output_tokens += 1;

                    if let Some(ref base) = tap_baseline {
                        let tap_map = match base.answers.get(qid) {
                            Some(SystemOneAnswer::Choice { probabilities, .. })
                            | Some(SystemOneAnswer::Route { probabilities, .. }) => Some(probabilities),
                            _ => None,
                        };
                        if let Some(tmap) = tap_map {
                            let mut sum = 0.0f32;
                            for (i, (label, _)) in options.iter().enumerate() {
                                let tp = tmap.get(label).copied().unwrap_or(0.0);
                                probs[i] = (0.75 * probs[i] + 0.25 * tp).max(0.0);
                                sum += probs[i];
                            }
                            if sum > 0.0 {
                                for p in &mut probs {
                                    *p /= sum;
                                }
                            }
                        }
                    }

                    let mut prob_map = BTreeMap::new();
                    let mut ranked: Vec<(String, f32)> = Vec::with_capacity(options.len());
                    let mut entropy = 0.0f32;
                    for ((label, _), &p) in options.iter().zip(probs.iter()) {
                        prob_map.insert(label.clone(), round4(p));
                        ranked.push((label.clone(), p));
                        if p > 1e-7 {
                            entropy -= p * p.ln();
                        }
                    }
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let best_label = ranked.first().map(|r| r.0.clone()).unwrap_or_default();
                    let best_conf = ranked.first().map(|r| r.1).unwrap_or(0.0);
                    if q.qtype == QuestionType::Route {
                        let alts = ranked.iter().skip(1).take(3).map(|r| r.0.clone()).collect();
                        let priority = if best_conf >= 0.75 {
                            1
                        } else if best_conf >= 0.50 {
                            2
                        } else {
                            3
                        };
                        SystemOneAnswer::Route {
                            selected_route: best_label,
                            priority,
                            confidence: round4(best_conf),
                            alternative_routes: alts,
                            probabilities: prob_map,
                            latency_us: q_start.elapsed().as_micros() as u64,
                        }
                    } else {
                        SystemOneAnswer::Choice {
                            choice: best_label,
                            confidence: round4(best_conf),
                            probabilities: prob_map,
                            entropy: round4(entropy),
                            grounding_score: avg_grounding,
                            evidence: evidence.clone(),
                            latency_us: q_start.elapsed().as_micros() as u64,
                        }
                    }
                }
                QuestionType::Score => match &q.criteria {
                    QuestionCriteria::OrderedLevels(levels) => {
                        let opts: Vec<(String, String)> = levels
                            .iter()
                            .enumerate()
                            .map(|(i, l)| ((i + 1).to_string(), l.clone()))
                            .collect();
                        let (mut probs, toks) = if let Some(ref s_emb) = state_emb {
                            let mut sims = Vec::with_capacity(opts.len());
                            let mut sum_toks = 0usize;
                            for (_, desc) in &opts {
                                let (mut c_emb, tn) = runtime.embed(desc)?;
                                normalize_l2(&mut c_emb);
                                sum_toks += tn;
                                sims.push(cosine_similarity(s_emb, &c_emb));
                            }
                            (softmax_temp(&sims, 0.15), sum_toks)
                        } else {
                            score_prompt_choice_logits(runtime, &req.state_text, &q.instructions, &opts)?
                        };
                        input_tokens += toks;
                        output_tokens += 1;

                        if let Some(ref base) = tap_baseline
                            && let Some(SystemOneAnswer::ScoreOrdinal { probabilities: tmap, .. }) =
                                base.answers.get(qid)
                        {
                            let mut sum = 0.0f32;
                            for (i, (lvl_k, _)) in opts.iter().enumerate() {
                                let tp = tmap.get(lvl_k).copied().unwrap_or(0.0);
                                probs[i] = (0.75 * probs[i] + 0.25 * tp).max(0.0);
                                sum += probs[i];
                            }
                            if sum > 0.0 {
                                for p in &mut probs {
                                    *p /= sum;
                                }
                            }
                        }

                        let mut expected = 0.0f32;
                        let mut best_lvl = 1usize;
                        let mut best_p = -1.0f32;
                        let mut legend = BTreeMap::new();
                        let mut prob_map = BTreeMap::new();
                        for (i, (lvl_desc, &p)) in levels.iter().zip(probs.iter()).enumerate() {
                            let lvl = i + 1;
                            expected += (lvl as f32) * p;
                            if p > best_p {
                                best_p = p;
                                best_lvl = lvl;
                            }
                            legend.insert(lvl.to_string(), lvl_desc.clone());
                            prob_map.insert(lvl.to_string(), round4(p));
                        }
                        SystemOneAnswer::ScoreOrdinal {
                            score: round4(expected),
                            confidence: round4(best_p.max(0.0)),
                            top_level: best_lvl,
                            legend,
                            probabilities: prob_map,
                            latency_us: q_start.elapsed().as_micros() as u64,
                        }
                    }
                    _ => {
                        let rubric = match &q.criteria {
                            QuestionCriteria::Text(r) if !r.trim().is_empty() => r.as_str(),
                            _ => q.instructions.as_str(),
                        };
                        let (scalar, toks) = if let Some(ref s_emb) = state_emb {
                            let (mut r_emb, tn) = runtime.embed(rubric)?;
                            normalize_l2(&mut r_emb);
                            let sim = ((cosine_similarity(s_emb, &r_emb) + 1.0) * 0.5).clamp(0.0, 1.0);
                            (sim, tn)
                        } else {
                            let levels = [
                                ("1".to_owned(), format!("Very low match to: {rubric}")),
                                ("2".to_owned(), format!("Low match to: {rubric}")),
                                ("3".to_owned(), format!("Moderate match to: {rubric}")),
                                ("4".to_owned(), format!("High match to: {rubric}")),
                                ("5".to_owned(), format!("Exact match to: {rubric}")),
                            ];
                            let (probs, tn) = score_prompt_choice_logits(
                                runtime,
                                &req.state_text,
                                rubric,
                                &levels,
                            )?;
                            let exp: f32 = probs
                                .iter()
                                .enumerate()
                                .map(|(i, &p)| (i as f32 / 4.0) * p)
                                .sum();
                            (exp.clamp(0.0, 1.0), tn)
                        };
                        input_tokens += toks;
                        output_tokens += 1;

                        let final_score = if let Some(ref base) = tap_baseline
                            && let Some(SystemOneAnswer::ScoreScalar { score: tap_s, .. }) =
                                base.answers.get(qid)
                        {
                            (0.75 * scalar + 0.25 * tap_s).clamp(0.0, 1.0)
                        } else {
                            scalar
                        };
                        SystemOneAnswer::ScoreScalar {
                            score: round4(final_score),
                            normalized_percentile: round4(final_score * 100.0),
                            matched_signals: vec![if is_embedding_model {
                                "neural-embedding-cosine".to_owned()
                            } else {
                                "neural-single-pass-logits".to_owned()
                            }],
                            latency_us: q_start.elapsed().as_micros() as u64,
                        }
                    }
                },
            };
            answers.insert(qid.clone(), neural_ans);
        }

        // Leave KV-cache clean so subsequent chat requests start cleanly.
        if !is_embedding_model {
            runtime.clear_kv_cache();
        }

        let latency_us = batch_start.elapsed().as_micros() as u64;
        let latency_ms = latency_us as f64 / 1000.0;
        let q_count = req.questions.len();
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        self.total_questions
            .fetch_add(q_count as u64, Ordering::Relaxed);
        self.total_latency_us
            .fetch_add(latency_us, Ordering::Relaxed);

        let engine_label = match (req.engine_mode, is_embedding_model) {
            (SystemOneEngineMode::Hybrid, true) => "cipanion-hybrid-tap-embedding",
            (SystemOneEngineMode::Hybrid, false) => "cipanion-hybrid-tap-neural",
            (_, true) => "cipanion-neural-embedding",
            (_, false) => "cipanion-neural-logits",
        };

        Ok(SystemOneResponse {
            model: model_name,
            engine: engine_label.to_owned(),
            answers,
            usage: SystemOneUsage {
                input_tokens,
                output_tokens,
                questions_evaluated: q_count,
            },
            latency_us,
            latency_ms,
            grounded: req.ground && !evidence.is_empty(),
        })
    }

    // -----------------------------------------------------------------------
    // Internal TAP Forward Pass & Primitive Evaluators
    // -----------------------------------------------------------------------

    fn forward_pool(&self, model: &TapInnerModel, token_ids: &[u32]) -> Vec<f32> {
        let dim = model.weights.dim;
        let mut pooled = vec![0.0f32; dim];
        if token_ids.is_empty() || dim == 0 || model.weights.vocab_size == 0 {
            return pooled;
        }
        let mut count = 0.0f32;
        for &tid in token_ids {
            let idx = (tid as usize) % model.weights.vocab_size;
            let off = idx * dim;
            let emb = &model.weights.embedding_table[off..off + dim];
            for (dst, &src) in pooled.iter_mut().zip(emb) {
                *dst += src;
            }
            count += 1.0;
        }
        if count > 0.0 {
            for v in &mut pooled {
                *v /= count;
            }
        }
        let mut projected = if let Some(ref bitnet) = model.bitnet_proj {
            bitnet.forward(&pooled)
        } else {
            let mut out = vec![0.0f32; dim];
            for (i, dst) in out.iter_mut().enumerate() {
                let mut sum = model.weights.projection_bias[i];
                let row = i * dim;
                for (j, &c) in pooled.iter().enumerate() {
                    sum += model.weights.projection_matrix[row + j] * c;
                }
                *dst = sum;
            }
            out
        };
        normalize_l2(&mut projected);
        projected
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_noul(
        &self,
        model: &TapInnerModel,
        state_text: &str,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        state_all_words: &HashSet<String>,
        q: &SystemOneQuestion,
        avg_grounding: Option<f32>,
        evidence: &[GroundingEvidence],
        started: Instant,
    ) -> SystemOneAnswer {
        let threshold = q.threshold.unwrap_or(self.config.default_verify_threshold);

        // If caller provided explicit true/false criteria descriptions, score both poles.
        let mut base_prob = if let QuestionCriteria::LabeledMap(ref map) = q.criteria {
            let true_desc = map
                .get("true")
                .or_else(|| map.get("yes"))
                .and_then(|o| o.as_deref())
                .unwrap_or("");
            let false_desc = map
                .get("false")
                .or_else(|| map.get("no"))
                .and_then(|o| o.as_deref())
                .unwrap_or("");
            if !true_desc.is_empty() || !false_desc.is_empty() {
                let t_logit = self.score_candidate_logit(
                    model,
                    state_vec,
                    state_words,
                    state_all_words,
                    "true",
                    &format!("{} {}", q.instructions, true_desc),
                );
                let f_logit = self.score_candidate_logit(
                    model,
                    state_vec,
                    state_words,
                    state_all_words,
                    "false",
                    false_desc,
                );
                let probs = softmax_temp(&[t_logit, f_logit], model.weights.temperature);
                probs[0]
            } else {
                self.compute_noul_probability(
                    model,
                    state_text,
                    state_vec,
                    state_words,
                    state_all_words,
                    &q.instructions,
                )
            }
        } else {
            self.compute_noul_probability(
                model,
                state_text,
                state_vec,
                state_words,
                state_all_words,
                &q.instructions,
            )
        };

        if let Some(g) = avg_grounding {
            base_prob = ((base_prob * 0.65) + (g * 0.35)).clamp(0.0, 1.0);
        }

        let verified = base_prob >= threshold;
        let margin = base_prob - threshold;
        SystemOneAnswer::Noul {
            noul: round4(base_prob),
            verified,
            confidence: round4(base_prob),
            threshold,
            margin: round4(margin),
            grounding_score: avg_grounding.map(round4),
            evidence: evidence.to_vec(),
            latency_us: started.elapsed().as_micros() as u64,
        }
    }

    fn compute_noul_probability(
        &self,
        model: &TapInnerModel,
        state_text: &str,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        state_all_words: &HashSet<String>,
        instructions: &str,
    ) -> f32 {
        let hyp_tokens = self.tokenizer.tokenize(instructions);
        let hyp_vec = self.forward_pool(model, &hyp_tokens);
        let dense_sim = cosine_similarity(state_vec, &hyp_vec);

        let hyp_words = extract_content_words(instructions);
        let hyp_all_words = extract_all_words(instructions);
        let overlap = compute_fuzzy_overlap(state_words, &hyp_words);

        // Domain concept expansion: if instructions ask about urgency, outage, refund, fraud, etc.
        let mut concept_hits = 0.0f32;
        for hw in &hyp_words {
            for assoc in get_domain_associations(hw) {
                if state_all_words.contains(*assoc) {
                    concept_hits += 0.42;
                }
            }
        }
        let concept_bonus = concept_hits.min(1.65);

        // Grammatical polarity inversion across EN / BM / ID / ES / FR / DE.
        let state_neg = has_negation(state_all_words);
        let hyp_neg = has_negation(&hyp_all_words);
        let negation_penalty = if state_neg != hyp_neg { -1.05 } else { 0.0 };

        let overlap_evidence = if state_neg != hyp_neg {
            -0.55
        } else if overlap > 0.14 || concept_bonus > 0.35 {
            ((overlap - 0.10).max(0.0) * self.config.lexical_weight) + concept_bonus
        } else {
            -0.45
        };

        let seq_overlap = compute_bigram_overlap(state_text, instructions);
        let seq_penalty = if overlap > 0.80
            && seq_overlap < 0.40
            && state_words.len() >= 4
            && hyp_words.len() >= 4
        {
            -2.0
        } else {
            0.0
        };

        let raw_logit = ((dense_sim - 0.25) * self.config.dense_weight)
            + overlap_evidence
            + negation_penalty
            + seq_penalty;

        sigmoid(raw_logit * 2.8).clamp(0.001, 0.999)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_choice(
        &self,
        model: &TapInnerModel,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        state_all_words: &HashSet<String>,
        _instructions: &str,
        options: &[(String, String)],
        avg_grounding: Option<f32>,
        evidence: &[GroundingEvidence],
        started: Instant,
    ) -> SystemOneAnswer {
        let mut logits = Vec::with_capacity(options.len());
        for (label, desc) in options {
            logits.push(self.score_candidate_logit(
                model,
                state_vec,
                state_words,
                state_all_words,
                label,
                desc,
            ));
        }

        let probs = softmax_temp(&logits, model.weights.temperature);
        let mut prob_map = BTreeMap::new();
        let mut best_label = options
            .first()
            .map(|(l, _)| l.clone())
            .unwrap_or_else(|| "unknown".to_owned());
        let mut best_prob = -1.0f32;
        let mut entropy = 0.0f32;

        for ((label, _), &p) in options.iter().zip(probs.iter()) {
            prob_map.insert(label.clone(), round4(p));
            if p > best_prob {
                best_prob = p;
                best_label = label.clone();
            }
            if p > 1e-9 {
                entropy -= p * p.ln();
            }
        }

        let confidence = if let Some(g) = avg_grounding {
            ((best_prob * 0.70) + (g * 0.30)).clamp(0.0, 1.0)
        } else {
            best_prob.clamp(0.0, 1.0)
        };

        SystemOneAnswer::Choice {
            choice: best_label,
            confidence: round4(confidence),
            probabilities: prob_map,
            entropy: round4(entropy),
            grounding_score: avg_grounding.map(round4),
            evidence: evidence.to_vec(),
            latency_us: started.elapsed().as_micros() as u64,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_score_ordinal(
        &self,
        model: &TapInnerModel,
        _state_text: &str,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        state_all_words: &HashSet<String>,
        _instructions: &str,
        levels: &[String],
        started: Instant,
    ) -> SystemOneAnswer {
        let k = levels.len();
        let intensity = estimate_state_intensity(state_all_words);
        let mut logits = Vec::with_capacity(k);

        for (idx, level_label) in levels.iter().enumerate() {
            let base = self.score_candidate_logit(
                model,
                state_vec,
                state_words,
                state_all_words,
                level_label,
                level_label,
            );
            // Position along the ordinal rubric [0.0 .. 1.0] aligned with state intensity signal.
            let pos = if k > 1 {
                idx as f32 / (k - 1) as f32
            } else {
                0.5
            };
            let dist = (pos - intensity).abs();
            let ordinal_prior = (1.0 - dist * 2.0) * 1.35;
            logits.push(base + ordinal_prior);
        }

        let probs = softmax_temp(&logits, model.weights.temperature);
        let mut expected_score = 0.0f32;
        let mut top_level = 0usize;
        let mut top_prob = -1.0f32;
        let mut legend = BTreeMap::new();
        let mut prob_map = BTreeMap::new();

        for (i, (label, &p)) in levels.iter().zip(probs.iter()).enumerate() {
            expected_score += (i as f32) * p;
            if p > top_prob {
                top_prob = p;
                top_level = i;
            }
            legend.insert(i.to_string(), label.clone());
            prob_map.insert(i.to_string(), round4(p));
        }

        SystemOneAnswer::ScoreOrdinal {
            score: round4(expected_score),
            confidence: round4(top_prob.clamp(0.0, 1.0)),
            top_level,
            legend,
            probabilities: prob_map,
            latency_us: started.elapsed().as_micros() as u64,
        }
    }

    fn eval_score_scalar(
        &self,
        model: &TapInnerModel,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        criteria: &str,
        started: Instant,
    ) -> SystemOneAnswer {
        let crit_tokens = self.tokenizer.tokenize(criteria);
        let crit_vec = self.forward_pool(model, &crit_tokens);
        let dense_sim = cosine_similarity(state_vec, &crit_vec);

        let crit_words = extract_content_words(criteria);
        let mut matched_signals: Vec<String> = crit_words
            .iter()
            .filter(|w| state_words.contains(*w))
            .cloned()
            .collect();
        matched_signals.sort();

        let lexical_ratio = if crit_words.is_empty() {
            0.0
        } else {
            matched_signals.len() as f32 / crit_words.len() as f32
        };
        let raw = (dense_sim * self.config.dense_weight)
            + (lexical_ratio * self.config.lexical_weight);
        let score = sigmoid(raw * 3.5);
        SystemOneAnswer::ScoreScalar {
            score: round4(score),
            normalized_percentile: round4((score * 100.0).clamp(0.0, 100.0)),
            matched_signals,
            latency_us: started.elapsed().as_micros() as u64,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_route(
        &self,
        model: &TapInnerModel,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        state_all_words: &HashSet<String>,
        _instructions: &str,
        options: &[(String, String)],
        started: Instant,
    ) -> SystemOneAnswer {
        let mut logits = Vec::with_capacity(options.len());
        for (label, desc) in options {
            logits.push(self.score_candidate_logit(
                model,
                state_vec,
                state_words,
                state_all_words,
                label,
                desc,
            ));
        }
        let probs = softmax_temp(&logits, model.weights.temperature);
        let mut ranked: Vec<(String, f32)> = options
            .iter()
            .zip(probs.iter())
            .map(|((l, _), &p)| (l.clone(), p))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let (selected_route, confidence) = ranked
            .first()
            .cloned()
            .unwrap_or_else(|| ("default".to_owned(), 0.0));
        let alternative_routes: Vec<String> = ranked
            .iter()
            .skip(1)
            .map(|(name, _)| name.clone())
            .collect();
        let mut probabilities = BTreeMap::new();
        for (k, p) in ranked {
            probabilities.insert(k, round4(p));
        }

        SystemOneAnswer::Route {
            selected_route,
            priority: 1,
            confidence: round4(confidence),
            alternative_routes,
            probabilities,
            latency_us: started.elapsed().as_micros() as u64,
        }
    }

    fn score_candidate_logit(
        &self,
        model: &TapInnerModel,
        state_vec: &[f32],
        state_words: &HashSet<String>,
        state_all_words: &HashSet<String>,
        label: &str,
        desc: &str,
    ) -> f32 {
        let combined = if desc.is_empty() || desc == label {
            label.to_owned()
        } else {
            format!("{label} {desc}")
        };
        let cand_tokens = self.tokenizer.tokenize(&combined);
        let cand_vec = self.forward_pool(model, &cand_tokens);
        let dense_sim = cosine_similarity(state_vec, &cand_vec);

        let label_words = extract_content_words(label);
        let desc_words = extract_content_words(&combined);
        let lexical_overlap = compute_fuzzy_overlap(state_words, &desc_words);

        let mut direct_label_bonus = 0.0f32;
        for lw in &label_words {
            if state_all_words.contains(lw) {
                direct_label_bonus += 0.90;
            }
        }

        let mut domain_bonus = 0.0f32;
        let mut matched_assoc: HashSet<&'static str> = HashSet::new();
        for w in label_words.iter().chain(desc_words.iter()) {
            for &assoc in get_domain_associations(w) {
                if state_all_words.contains(assoc) && matched_assoc.insert(assoc) {
                    domain_bonus += 0.65;
                }
            }
        }
        domain_bonus = domain_bonus.min(2.60);

        (dense_sim * 0.25)
            + (lexical_overlap * self.config.lexical_weight)
            + direct_label_bonus
            + domain_bonus
    }
}

// ---------------------------------------------------------------------------
// JSON Serialization (Zero-Dependency JEV / Laya / TAP Wire Format)
// ---------------------------------------------------------------------------

impl SystemOneResponse {
    /// Serializes the response into strict JEV / Laya wire-compatible JSON.
    pub fn to_json_string(&self) -> String {
        let mut answers_parts = Vec::with_capacity(self.answers.len());
        for (qid, ans) in &self.answers {
            let body = match ans {
                SystemOneAnswer::Noul {
                    noul,
                    verified,
                    confidence,
                    threshold,
                    margin,
                    grounding_score,
                    evidence,
                    latency_us,
                } => {
                    let g_extra = format_grounding_fields(*grounding_score, evidence);
                    format!(
                        r#"{{"type":"noul","noul":{noul:.4},"verified":{verified},"confidence":{confidence:.4},"threshold":{threshold:.2},"margin":{margin:.4}{g_extra},"latency_us":{latency_us}}}"#
                    )
                }
                SystemOneAnswer::Choice {
                    choice,
                    confidence,
                    probabilities,
                    entropy,
                    grounding_score,
                    evidence,
                    latency_us,
                } => {
                    let probs_json = format_f32_map(probabilities);
                    let g_extra = format_grounding_fields(*grounding_score, evidence);
                    format!(
                        r#"{{"type":"choice","choice":{},"confidence":{confidence:.4},"probabilities":{probs_json},"entropy":{entropy:.4}{g_extra},"latency_us":{latency_us}}}"#,
                        json_string(choice)
                    )
                }
                SystemOneAnswer::ScoreOrdinal {
                    score,
                    confidence,
                    top_level,
                    legend,
                    probabilities,
                    latency_us,
                } => {
                    let legend_json = format_str_map(legend);
                    let probs_json = format_f32_map(probabilities);
                    format!(
                        r#"{{"type":"score","score":{score:.4},"confidence":{confidence:.4},"top_level":{top_level},"legend":{legend_json},"probabilities":{probs_json},"latency_us":{latency_us}}}"#
                    )
                }
                SystemOneAnswer::ScoreScalar {
                    score,
                    normalized_percentile,
                    matched_signals,
                    latency_us,
                } => {
                    let sigs: Vec<String> = matched_signals.iter().map(|s| json_string(s)).collect();
                    format!(
                        r#"{{"type":"score","score":{score:.4},"normalized_percentile":{normalized_percentile:.2},"matched_signals":[{}],"latency_us":{latency_us}}}"#,
                        sigs.join(",")
                    )
                }
                SystemOneAnswer::Route {
                    selected_route,
                    priority,
                    confidence,
                    alternative_routes,
                    probabilities,
                    latency_us,
                } => {
                    let alts: Vec<String> = alternative_routes.iter().map(|s| json_string(s)).collect();
                    let probs_json = format_f32_map(probabilities);
                    format!(
                        r#"{{"type":"route","route":{},"selected_route":{},"priority":{priority},"confidence":{confidence:.4},"alternative_routes":[{}],"probabilities":{probs_json},"latency_us":{latency_us}}}"#,
                        json_string(selected_route),
                        json_string(selected_route),
                        alts.join(",")
                    )
                }
            };
            answers_parts.push(format!("{}:{}", json_string(qid), body));
        }

        format!(
            r#"{{"model":{},"engine":{},"answers":{{{}}},"usage":{{"input_tokens":{},"output_tokens":{},"questions_evaluated":{}}},"latency_us":{},"latency_ms":{:.3},"grounded":{}}}"#,
            json_string(&self.model),
            json_string(&self.engine),
            answers_parts.join(","),
            self.usage.input_tokens,
            self.usage.output_tokens,
            self.usage.questions_evaluated,
            self.latency_us,
            self.latency_ms,
            self.grounded
        )
    }
}

impl TapEngineTelemetry {
    pub fn to_json_string(&self) -> String {
        let adapter = self
            .adapter_path
            .as_deref()
            .map(json_string)
            .unwrap_or_else(|| "null".to_owned());
        format!(
            r#"{{"model":{},"adapter_path":{adapter},"dim":{},"vocab_size":{},"bitnet_ternary":{},"total_requests":{},"total_questions":{},"avg_latency_us":{:.2},"wire_compatible":["jev-v1","laya-v1","tap-v1"],"primitives":["noul","choice","score","route"]}}"#,
            json_string(&self.model_name),
            self.dim,
            self.vocab_size,
            self.bitnet_ternary_active,
            self.total_requests,
            self.total_questions,
            self.avg_latency_us
        )
    }
}

// ---------------------------------------------------------------------------
// Helpers: Grounding, Normalization, Lexicon & Domain Signals
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn retrieve_grounding_evidence(
    state_text: &str,
    state_vec: &[f32],
    tokenizer: &TapTokenizer,
    model: &TapInnerModel,
    engine: &TapSystemOneEngine,
    memory: Option<&Arc<dyn StudioMemoryBackend>>,
    top_k: usize,
    scope: Option<&str>,
) -> Vec<GroundingEvidence> {
    let Some(mem) = memory else {
        return Vec::new();
    };
    let recalled = match mem.recall_scoped(state_text, scope, true, top_k) {
        Ok(items) => items,
        Err(_) => return Vec::new(),
    };
    let state_words = extract_content_words(state_text);
    let mut out = Vec::with_capacity(recalled.len());
    for item in recalled {
        let toks = tokenizer.tokenize(&item.content);
        let item_vec = engine.forward_pool(model, &toks);
        let dense = (cosine_similarity(state_vec, &item_vec) + 1.0) * 0.5;
        let lex = compute_fuzzy_overlap(&state_words, &extract_content_words(&item.content));
        let sim = ((dense * 0.45) + (lex * 0.55)).clamp(0.0, 1.0);
        let snippet: String = item.content.chars().take(180).collect();
        out.push(GroundingEvidence {
            memory_id: item.id,
            snippet,
            similarity: round4(sim),
        });
    }
    out
}

fn format_grounding_fields(grounding_score: Option<f32>, evidence: &[GroundingEvidence]) -> String {
    let Some(gs) = grounding_score else {
        return String::new();
    };
    let ev_items: Vec<String> = evidence
        .iter()
        .map(|e| {
            format!(
                r#"{{"memory_id":{},"similarity":{:.4},"snippet":{}}}"#,
                e.memory_id,
                e.similarity,
                json_string(&e.snippet)
            )
        })
        .collect();
    format!(
        r#","grounding":{{"score":{gs:.4},"evidence":[{}]}}"#,
        ev_items.join(",")
    )
}

fn format_f32_map(map: &BTreeMap<String, f32>) -> String {
    let parts: Vec<String> = map
        .iter()
        .map(|(k, v)| format!("{}:{v:.4}", json_string(k)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn format_str_map(map: &BTreeMap<String, String>) -> String {
    let parts: Vec<String> = map
        .iter()
        .map(|(k, v)| format!("{}:{}", json_string(k), json_string(v)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

fn extract_labeled_options(criteria: &QuestionCriteria) -> Vec<(String, String)> {
    match criteria {
        QuestionCriteria::LabeledMap(map) => map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone().unwrap_or_else(|| k.clone())))
            .collect(),
        QuestionCriteria::OrderedLevels(list) => {
            list.iter().map(|s| (s.clone(), s.clone())).collect()
        }
        QuestionCriteria::Text(csv) => csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| (s.to_owned(), s.to_owned()))
            .collect(),
        QuestionCriteria::None => Vec::new(),
    }
}

fn flatten_json_to_text(val: &JsonValue) -> String {
    match val {
        JsonValue::Null => String::new(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(n) => format!("{n}"),
        JsonValue::String(s) => s.clone(),
        JsonValue::Array(items) => items
            .iter()
            .map(flatten_json_to_text)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" "),
        JsonValue::Object(map) => map
            .iter()
            .map(|(k, v)| {
                let inner = flatten_json_to_text(v);
                if inner.is_empty() {
                    k.clone()
                } else {
                    format!("{k}: {inner}")
                }
            })
            .collect::<Vec<_>>()
            .join(" | "),
    }
}

fn extract_all_words(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn extract_content_words(text: &str) -> HashSet<String> {
    const STOPWORDS: &[&str] = &[
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "and", "or",
        "in", "on", "at", "for", "with", "by", "from", "as", "it", "this", "that", "these",
        "those", "my", "your", "our", "their", "i", "we", "you", "he", "she", "they", "does",
        "do", "did", "can", "could", "should", "would", "will", "shall", "has", "have", "had",
        "which", "what", "who", "how", "when", "where", "why", "message", "request", "text",
        // Bahasa Melayu / Indonesian stopwords
        "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "ini", "itu", "adalah",
        "ialah", "saya", "anda", "kami", "kita", "mereka", "adakah", "apakah", "bagaimana",
        "atau", "juga", "telah", "akan", "sudah", "boleh", "dapat", "bagi", "dalam", "kepada",
    ];
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() >= 2 && !STOPWORDS.contains(s))
        .map(str::to_owned)
        .collect()
}

fn compute_fuzzy_overlap(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut score = 0.0f32;
    for wb in b {
        if a.contains(wb) {
            score += 1.0;
            continue;
        }
        if wb.len() >= 4 {
            for wa in a {
                if wa.len() >= 4 && (wa.starts_with(wb) || wb.starts_with(wa)) {
                    score += 0.72;
                    break;
                }
            }
        }
    }
    let denom = (a.len().min(b.len()) as f32).max(1.0);
    (score / denom).min(1.0)
}

fn compute_bigram_overlap(a: &str, b: &str) -> f32 {
    let words_a: Vec<String> = a
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    let words_b: Vec<String> = b
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if words_a.len() < 2 || words_b.len() < 2 {
        return 1.0;
    }
    let bi_a: HashSet<(&str, &str)> = words_a
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    let bi_b: HashSet<(&str, &str)> = words_b
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    let inter = bi_a.intersection(&bi_b).count() as f32;
    inter / (bi_a.len().min(bi_b.len()) as f32).max(1.0)
}

fn has_negation(words: &HashSet<String>) -> bool {
    const NEGATIONS: &[&str] = &[
        "not", "never", "untrue", "neither", "nor", "wont", "dont", "isnt", "arent", "didnt",
        "cannot", "cant", "no", "none", "false", "tidak", "bukan", "tak", "takde", "jangan",
        "tiada", "belum", "nunca", "jamas", "jamais", "nicht", "kein", "keine",
    ];
    NEGATIONS.iter().any(|&n| words.contains(n))
}

/// Estimates ordinal severity/intensity in `[0.0, 1.0]` for JEV/Laya ordinal `score` rubrics.
fn estimate_state_intensity(words: &HashSet<String>) -> f32 {
    const LOW_CUES: &[&str] = &[
        "calm", "fine", "good", "great", "thanks", "thank", "minor", "low", "normal", "routine",
        "polite", "happy", "satisfied", "resolved", "ok", "okay", "neutral", "rendah", "tenang",
        "baik", "biasa", "terima", "kasih", "selesai", "ringan",
    ];
    const MID_CUES: &[&str] = &[
        "annoyed", "frustrated", "slow", "delay", "delayed", "waiting", "medium", "moderate",
        "issue", "problem", "confused", "unhappy", "late", "stuck", "warning", "sederhana",
        "lambat", "lewat", "masalah", "kecewa", "tergendala",
    ];
    const HIGH_CUES: &[&str] = &[
        "angry", "furious", "hostile", "urgent", "immediately", "critical", "emergency",
        "crash", "crashed", "broken", "destroyed", "outage", "down", "breach", "hacked",
        "stolen", "refund", "lawsuit", "unacceptable", "terrible", "disaster", "panic",
        "severe", "fatal", "catastrophic", "marah", "kritikal", "kecemasan", "segera",
        "rosak", "parah", "bahaya", "gagal", "teruk", "tertinggi",
    ];

    let low = LOW_CUES.iter().filter(|&&w| words.contains(w)).count() as f32;
    let mid = MID_CUES.iter().filter(|&&w| words.contains(w)).count() as f32;
    let high = HIGH_CUES.iter().filter(|&&w| words.contains(w)).count() as f32;
    let total = low + mid + high;
    if total <= 0.0 {
        return 0.45;
    }
    ((low * 0.10 + mid * 0.50 + high * 0.92) / total).clamp(0.05, 0.98)
}

fn get_domain_associations(term: &str) -> &'static [&'static str] {
    match term {
        "infrastructure" | "infra" | "server" | "pelayan" | "database" | "pangkalan" | "system"
        | "sistem" | "outage" | "crash" => &[
            "server", "disk", "cpu", "memory", "storage", "database", "cluster", "node",
            "network", "cloud", "host", "downtime", "outage", "load", "latency", "hardware",
            "capacity", "timeout", "backup", "crash", "crashed", "pelayan", "pangkalan",
            "sistem", "kegagalan", "gagal", "kemalangan",
        ],
        "billing" | "finance" | "kewangan" | "bayaran" | "invois" | "invoice" | "payment" => &[
            "charge", "charged", "invoice", "payment", "card", "credit", "cost", "price",
            "refund", "subscription", "fee", "receipt", "dollar", "money", "pricing", "bill",
            "pay", "invois", "bayaran", "bayar", "duit", "akaun", "langganan", "pulang",
        ],
        "damaged" | "defect" | "defective" | "returns" | "refund" | "rosak" | "pulangan" => &[
            "broken", "damaged", "cracked", "faulty", "defective", "refund", "return",
            "exchange", "package", "item", "product", "rosak", "pecah", "pulang", "ganti",
        ],
        "shipping" | "delivery" | "transit" | "delay" | "penghantaran" => &[
            "shipping", "package", "parcel", "courier", "late", "delay", "delayed", "transit",
            "tracking", "lost", "arrived", "penghantaran", "bungkusan", "lewat", "kurier",
        ],
        "technical" | "tech" | "bug" | "teknikal" | "frontend" | "ui" => &[
            "bug", "crash", "crashes", "error", "exception", "freeze", "code", "glitch",
            "failure", "broken", "app", "login", "patch", "stack", "null", "panic", "issue",
            "version", "button", "ui", "paparan", "butang", "ralat", "teknikal",
        ],
        "sales" | "jualan" | "enterprise" | "procurement" => &[
            "purchase", "pricing", "quote", "buy", "lead", "deal", "enterprise", "discount",
            "demo", "upgrade", "contact", "procurement", "contract", "beli", "harga", "jualan",
        ],
        "support" | "help" | "bantuan" | "sokongan" => &[
            "help", "ticket", "question", "assistance", "inquiry", "agent", "service", "guide",
            "triage", "bantuan", "sokongan", "aduan", "pertanyaan",
        ],
        "security" | "fraud" | "breach" | "harmful" | "malicious" | "keselamatan" => &[
            "breach", "hack", "hacked", "compromised", "unauthorized", "stolen", "phishing",
            "takeover", "attacker", "malware", "suspicious", "credential", "exploit", "attack",
            "weapon", "poison", "bypass", "bahaya", "godam", "pencerobohan", "penipuan",
        ],
        "urgent" | "escalate" | "escalation" | "priority" | "critical" | "emergency"
        | "kecemasan" | "kritikal" | "segera" => &[
            "urgent", "immediately", "asap", "critical", "emergency", "crash", "crashed",
            "outage", "broken", "down", "breach", "refund", "priority", "escalate", "segera",
            "kritikal", "kecemasan", "penting", "parah", "kegagalan", "rosak",
        ],
        "weather" | "cuaca" => &[
            "storm", "hail", "wind", "rain", "flood", "hurricane", "tornado", "snow", "climate",
            "freeze", "lightning", "ribut", "banjir", "hujan", "cuaca",
        ],
        _ => &[],
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    dot.clamp(-1.0, 1.0)
}

fn normalize_l2(v: &mut [f32]) {
    let sum_sq: f32 = v.iter().map(|&x| x * x).sum();
    let norm = sum_sq.sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn softmax_temp(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = if temperature > 0.01 { temperature } else { 1.0 };
    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let s = l / temp;
        if s > max_v {
            max_v = s;
        }
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = ((l / temp) - max_v).exp();
        exps.push(e);
        sum += e;
    }
    if sum > 0.0 {
        for e in &mut exps {
            *e /= sum;
        }
    }
    exps
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn round4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

/// Runs ONE non-autoregressive prefill forward pass on `runtime` for `prompt`, returning
/// the prompt token count. Leaves the final-token vocabulary logits in `runtime.last_logits()`.
fn neural_prefill_single_pass(
    runtime: &mut crate::session::CipanionRuntime,
    prompt: &str,
) -> Result<usize> {
    let mut tokens = runtime.tokenizer().encode(prompt, None);
    if tokens.is_empty() {
        tokens.push(runtime.tokenizer().bos_token_id().unwrap_or(1));
    }
    let max_len = runtime.max_seq_len().saturating_sub(1).max(1);
    if tokens.len() > max_len {
        let drop_n = tokens.len() - max_len;
        tokens.drain(..drop_n);
    }
    let n = tokens.len();
    runtime.clear_kv_cache();
    if n == 1 {
        runtime.forward_token(tokens[0], 0, true)?;
    } else {
        runtime.forward_tokens_batch(&tokens, 0, true)?;
    }
    Ok(n)
}

/// Picks the best representative token ID from `candidates` for reading a single-pass logit,
/// falling back deterministically to `fallback_slot % vocab_size` if a tiny test vocabulary
/// lacks standard ASCII labels.
fn resolve_logit_for_candidates(
    runtime: &crate::session::CipanionRuntime,
    candidates: &[&str],
    fallback_slot: usize,
) -> f32 {
    let logits = runtime.last_logits();
    if logits.is_empty() {
        return 0.0;
    }
    let bos = runtime.tokenizer().bos_token_id();
    let unk = runtime.tokenizer().unk_token_id();
    let mut best: Option<f32> = None;
    for cand in candidates {
        let enc = runtime.tokenizer().encode(cand, None);
        if let Some(&tid) = enc
            .iter()
            .find(|&&id| Some(id) != bos && Some(id) != unk)
            && let Some(&lv) = logits.get(tid as usize)
            && lv.is_finite()
        {
            best = Some(match best {
                Some(prev) => prev.max(lv),
                None => lv,
            });
        }
    }
    best.unwrap_or_else(|| {
        let idx = fallback_slot % logits.len();
        let v = logits[idx];
        if v.is_finite() { v } else { 0.0 }
    })
}

/// Single-pass binary (`Yes` / `No`) logit scoring on a generative GGUF LLM.
fn score_prompt_binary_logits(
    runtime: &mut crate::session::CipanionRuntime,
    prompt: &str,
) -> Result<([f32; 2], usize)> {
    let toks = neural_prefill_single_pass(runtime, prompt)?;
    let yes_logit =
        resolve_logit_for_candidates(runtime, &["Yes", " Yes", "yes", "True", "1"], 3);
    let no_logit =
        resolve_logit_for_candidates(runtime, &["No", " No", "no", "False", "0"], 4);
    let probs = softmax_temp(&[yes_logit, no_logit], 1.0);
    Ok(([probs[0], probs[1]], toks))
}

/// Single-pass closed-set option (`Choice` / `Route` / `ScoreOrdinal`) logit scoring on a GGUF LLM.
fn score_prompt_choice_logits(
    runtime: &mut crate::session::CipanionRuntime,
    state_text: &str,
    instructions: &str,
    options: &[(String, String)],
) -> Result<(Vec<f32>, usize)> {
    if options.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let mut prompt = format!("State:\n{state_text}\n\nQuestion: {instructions}\nOptions:\n");
    let mut keys: Vec<String> = Vec::with_capacity(options.len());
    for (idx, (label, desc)) in options.iter().enumerate() {
        let key = if idx < 26 {
            ((b'A' + idx as u8) as char).to_string()
        } else {
            (idx + 1).to_string()
        };
        if desc.is_empty() || desc == label {
            prompt.push_str(&format!("{key}) {label}\n"));
        } else {
            prompt.push_str(&format!("{key}) {label} — {desc}\n"));
        }
        keys.push(key);
    }
    prompt.push_str("Answer with the single best option letter:\n");

    let toks = neural_prefill_single_pass(runtime, &prompt)?;
    let mut raw_logits = Vec::with_capacity(options.len());
    for (idx, (label, _)) in options.iter().enumerate() {
        let key = &keys[idx];
        let spaced_key = format!(" {key}");
        let spaced_label = format!(" {label}");
        let lv = resolve_logit_for_candidates(
            runtime,
            &[key.as_str(), spaced_key.as_str(), label.as_str(), spaced_label.as_str()],
            idx + 3,
        );
        raw_logits.push(lv);
    }
    Ok((softmax_temp(&raw_logits, 1.0), toks))
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_bank::LocalJsonMemoryBank;

    #[test]
    fn test_jev_laya_wire_choice_score_noul_multilingual() {
        let engine = TapSystemOneEngine::default();
        let payload = r#"{
            "model": "tap-system1-v1",
            "state": {
                "ticket_id": "TK-9921",
                "message": "My package arrived completely broken and I want a refund immediately!"
            },
            "questions": {
                "escalate": {
                    "type": "noul",
                    "instructions": "Does this request require urgent priority escalation?"
                },
                "category": {
                    "type": "choice",
                    "instructions": "Classify the primary issue.",
                    "criteria": {
                        "damaged_goods": "Items arrived broken or defective",
                        "shipping_delay": "Package is late or stuck in transit",
                        "billing_inquiry": "Invoice or credit card pricing question"
                    }
                },
                "sentiment_score": {
                    "type": "score",
                    "instructions": "Evaluate customer frustration level.",
                    "criteria": ["Calm", "Annoyed", "Hostile"]
                }
            }
        }"#;

        let req = engine.parse_request_json(payload).expect("parse request");
        let resp = engine.evaluate(&req, None).expect("evaluate");
        assert_eq!(resp.answers.len(), 3);
        assert!(resp.latency_ms < 50.0, "expected sub-50ms latency, got {}ms", resp.latency_ms);

        match resp.answers.get("escalate").unwrap() {
            SystemOneAnswer::Noul { noul, verified, .. } => {
                assert!(*verified, "expected escalate=true, got prob={noul}");
                assert!(*noul > 0.55);
            }
            other => panic!("unexpected answer: {other:?}"),
        }

        match resp.answers.get("category").unwrap() {
            SystemOneAnswer::Choice {
                choice,
                confidence,
                probabilities,
                ..
            } => {
                assert_eq!(choice, "damaged_goods");
                assert!(*confidence > 0.45);
                let sum: f32 = probabilities.values().sum();
                assert!((sum - 1.0).abs() < 0.01, "softmax sum={sum}");
            }
            other => panic!("unexpected answer: {other:?}"),
        }

        match resp.answers.get("sentiment_score").unwrap() {
            SystemOneAnswer::ScoreOrdinal {
                score,
                legend,
                probabilities,
                ..
            } => {
                assert!(*score > 1.0, "expected frustrated/hostile score > 1.0, got {score}");
                assert_eq!(legend.get("0").map(String::as_str), Some("Calm"));
                assert_eq!(legend.get("2").map(String::as_str), Some("Hostile"));
                let sum: f32 = probabilities.values().sum();
                assert!((sum - 1.0).abs() < 0.01);
            }
            other => panic!("unexpected answer: {other:?}"),
        }

        let wire_json = resp.to_json_string();
        let parsed = parse_json(&wire_json).expect("valid wire JSON");
        assert_eq!(
            parsed
                .get("answers")
                .and_then(|a| a.get("category"))
                .and_then(|c| c.get("choice"))
                .and_then(JsonValue::as_str),
            Some("damaged_goods")
        );
    }

    #[test]
    fn test_bahasa_melayu_infra_routing_and_negation() {
        let engine = TapSystemOneEngine::default();
        let payload = r#"{
            "state": "Sistem pangkalan data saya crash semasa backup jam 3 pagi, perlukan bantuan segera!",
            "questions": {
                "is_critical": {
                    "type": "noul",
                    "instructions": "Adakah masalah ini melibatkan kegagalan sistem kritikal?"
                },
                "routing_team": {
                    "type": "route",
                    "instructions": "Pilih pasukan kejuruteraan yang paling tepat.",
                    "criteria": {
                        "infra": "Isu pelayan, pangkalan data, atau kegagalan sistem teras",
                        "billing": "Isu invois, pembayaran, atau akaun langganan",
                        "frontend": "Isu paparan UI atau butang tidak berfungsi"
                    }
                }
            }
        }"#;

        let req = engine.parse_request_json(payload).expect("parse BM payload");
        let resp = engine.evaluate(&req, None).expect("evaluate BM");
        match resp.answers.get("is_critical").unwrap() {
            SystemOneAnswer::Noul { verified, noul, .. } => {
                assert!(*verified, "expected critical=true, got {noul}");
            }
            _ => panic!("expected Noul"),
        }
        match resp.answers.get("routing_team").unwrap() {
            SystemOneAnswer::Route {
                selected_route,
                alternative_routes,
                ..
            } => {
                assert_eq!(selected_route, "infra");
                assert_eq!(alternative_routes.len(), 2);
            }
            _ => panic!("expected Route"),
        }
    }

    #[test]
    fn test_tapmodel_binary_roundtrip_and_hot_load() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("cipanion_tap_test_{}.tapmodel", std::process::id()));
        let tok = TapTokenizer::new();
        let weights = TapWeights::default_calibrated(32, tok.vocab_size());
        weights.save_to_file(&path).expect("save .tapmodel");

        let engine = TapSystemOneEngine::default();
        let tel = engine.load_tapmodel(&path).expect("load .tapmodel");
        assert_eq!(tel.dim, 32);
        assert!(tel.bitnet_ternary_active);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_tap_memory_bank_grounding() {
        let dir = std::env::temp_dir().join(format!("cipanion_tap_mem_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&dir);
        let bank = Arc::new(LocalJsonMemoryBank::open(&dir).expect("open mem bank"))
            as Arc<dyn StudioMemoryBackend>;
        bank.remember(
            "Polisi syarikat membenarkan 18 hari cuti tahunan berbayar untuk pekerja tetap.",
            0.95,
            &["hr".to_owned(), "policy".to_owned()],
        )
        .expect("remember");

        let engine = TapSystemOneEngine::default();
        let payload = r#"{
            "state": "Pekerja tetap layak mendapat 18 hari cuti tahunan berbayar.",
            "ground": true,
            "ground_top_k": 2,
            "questions": {
                "policy_match": {
                    "type": "noul",
                    "instructions": "Pekerja tetap mendapat cuti tahunan berbayar mengikut polisi."
                }
            }
        }"#;
        let req = engine.parse_request_json(payload).expect("parse grounded");
        let resp = engine.evaluate(&req, Some(&bank)).expect("eval grounded");
        assert!(resp.grounded);
        match resp.answers.get("policy_match").unwrap() {
            SystemOneAnswer::Noul {
                verified,
                grounding_score,
                evidence,
                ..
            } => {
                assert!(*verified);
                assert!(grounding_score.is_some());
                assert!(!evidence.is_empty());
            }
            _ => panic!("expected Noul"),
        }
        let _ = std::fs::remove_file(&dir);
    }
}
