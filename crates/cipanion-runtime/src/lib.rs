//! End-to-end inference runtime, GGUF tokenizer, token sampler, and OpenAI-compatible HTTP server (`Phase 5`).

pub mod advisor;
pub mod agent_connect;
pub mod audio;
pub mod cluster;
pub mod continuous_batch;
pub(crate) mod dflash;
pub mod emeans;
pub mod error;
pub mod governance;
pub mod grammar;
pub mod hf_discover;
pub mod json;
pub mod knowledge_graph;
pub mod mcp;
pub mod memory_bank;
pub mod model_hub;
pub mod modelfile;
pub(crate) mod mtp;
pub mod office;
pub mod pdf;
pub mod pool;
pub mod qwen3_asr;
pub mod rag;
pub mod sampler;
pub mod server;
pub mod session;
pub mod system_one;
pub mod tapisaurus;
pub mod tokenizer;
pub mod tools;
pub mod updater;
pub mod vision;
pub mod web_crawler;
pub mod web_search;
pub mod webui;

/// Configures a background subprocess to run without spawning a console window on Windows (`CREATE_NO_WINDOW`).
#[inline]
pub(crate) fn configure_silent_command(
    cmd: &mut std::process::Command,
) -> &mut std::process::Command {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

pub use advisor::{
    AuxiliaryDraftNote, HardwareAdviceReport, HardwareTier, RecommendedModelPick,
    build_hardware_advice, build_hardware_advice_with_local, classify_hardware_tier,
    format_hardware_advice_json,
};
pub use agent_connect::{
    AgentConnectResult, AgentStatus, CodingAgentKind, connect_agent, detect_agent_status,
    detect_installed_agents, disconnect_agent, format_agents_status_json,
};
pub use audio::{
    LocalWhisperModel, TranscriptionResult, TranscriptionSegment, WhisperHparams, WhisperModel,
    build_slaney_mel_filters, compute_unpadded_whisper_mel, compute_whisper_mel,
    decode_wav_to_16k_mono, discover_local_whisper_models, is_qwen3_asr_filename,
    is_whisper_model_filename, split_pcm16k_chunks,
};
pub use qwen3_asr::Qwen3AsrModel;
pub use knowledge_graph::{GraphExpansion, KnowledgeGraph, KnowledgeGraphStatus, KnowledgeGraphStore};
pub use cluster::{
    ClusterRouter, ClusterRouterConfig, ClusterSupervisor, ClusterTelemetry, ReplicaBackend,
    StressConfig, StressReport, run_http_stress_test, serve_cluster_on_listener,
};
pub use continuous_batch::{
    BatchStreamEvent, ContinuousBatchQueue, ContinuousBatchRequest, ContinuousBatchTelemetry,
    ContinuousBatchTelemetrySnapshot,
};
pub use emeans::{
    DEFAULT_EMEANS_DIMS, EMEANS_IVF_THRESHOLD, EMeansConfig, EMeansIndex,
    extract_cluster_keywords, hash_embed_text,
};
pub use error::{Result, RuntimeError};
pub use governance::{
    ApiKeyRule, ApiRole, AuditEvent, AuditLogger, AuditVerifyReport, AuthDenial, AuthPrincipal,
    RbacAuthorizer, required_role_for_route, verify_audit_log_chain,
};
pub use grammar::{JsonSchemaConstraint, StructuredOutputConstraint};
pub use json::{JsonValue, json_string, parse_json};
pub use mcp::{
    MCP_PROTOCOL_VERSION, McpClientRegistry, McpHostBridge, McpServerEntry, handle_mcp_jsonrpc,
    run_mcp_stdio_loop,
};
pub use pool::{LoadedModelSummary, MultiModelPool, ParallelSlotGuard, PoolTelemetry};
pub use memory_bank::{
    AsyncMemoryBankWorker, CandidateFact, ConsolidationActionRecord, ConsolidationJobSnapshot,
    ConsolidationReport, DEFAULT_MEMORY_SCOPE, LocalJsonMemoryBank, MemoryBankStats,
    MemoryConsolidationOp, SleepConsolidationConfig, SleepConsolidationReport, StudioMemoryBackend,
    StudioMemoryItem, build_sleep_consolidation_prompt, classify_fact_structure, consolidate_facts,
    extract_candidate_facts, format_consolidation_report_json, format_sleep_report_json,
    normalize_scope, parse_candidate_facts_json, rank_memory_candidates, rerank_with_mmr,
    run_sleep_time_consolidation,
};
pub use model_hub::{
    CURATED_MODELS, CatalogModel, DownloadManager, DownloadProgress, ExternalModelCandidate,
    LocalModelInfo, OffloadReport, discover_external_gguf_models, evaluate_hardware_fit,
    find_companion_mmproj, format_models_hub_json, is_embedding_only_model, models_dir,
    offload_local_model, recommend_profile, resolve_managed_model_files,
    scan_lmstudio_models_in_dir, scan_local_models, scan_ollama_models_in_dir,
};
pub use modelfile::{
    ModelAlias, Modelfile, aliases_dir, copy_model_alias, delete_model_alias, list_model_aliases,
    load_model_alias, resolve_local_model_spec, save_model_alias,
};
pub use office::{
    OfficeKind, extract_docx_text, extract_office_text, extract_office_text_with_progress,
    extract_pptx_text, extract_xlsx_text, is_office_extension,
};
pub use pdf::{extract_pdf_info_metadata, extract_pdf_text, extract_pdf_text_with_progress};
pub use rag::{
    BatchDocumentInput, CHUNKER_SCHEMA_VERSION, DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_CHARS, FolderScanOutcome, FolderSyncReport, IngestReport,
    LocalJsonProjectRagStore, NeuralChunkVector, NeuralRagStatus, NeuralRagVectorStore,
    RagChunkInput, RagChunkRecord, RagClusterSummary, RagHit, RagProgressReporter,
    RagProgressSnapshot, RagTopicCluster, ScannedGroundingFile, StudioDocument, StudioProject,
    StudioProjectRagBackend, chunk_document, chunked_content_hash, clean_excerpt,
    compute_phrase_proximity_boost, generate_studio_id, is_attribution_metadata_chunk,
    is_cross_script_hash_mismatch, is_global_corpus_overview_query, is_overview_or_author_query,
    is_rag_stopword, is_readable_grounding_text, is_supported_grounding_path,
    merge_adjacent_chunk_text,
    normalize_unicode_term, rerank_rag_hits_mmr, scan_folder_grounding_files,
    scan_folder_grounding_files_with_pdf_extractor, sha256_hex, split_expanded_rag_queries,
    stem_term_multilingual, tokenize_bm25_terms, unix_timestamp_secs,
};
pub use sampler::{JsonConstraint, Rng, Sampler, SamplingParams};
pub use server::{
    ServerConfig, serve_http, serve_http_optional, serve_http_optional_with_backends,
    serve_on_listener, serve_on_listener_optional, serve_on_listener_optional_with_backends,
    serve_on_listener_optional_with_memory,
};
pub use session::{
    CipanionRuntime, GeneratedToken, GenerationParams, GenerationStats, PerplexityReport,
    RagRewriteOutcome, RuntimeConfig, RuntimeProfile, StopReason, preflight_validate_gguf,
};
pub use system_one::{
    BitNetLinear, GroundingEvidence, MAX_CHOICE_OPTIONS, MAX_SYSTEM_ONE_QUESTIONS,
    QuestionCriteria, QuestionType, SystemOneAnswer, SystemOneEngineMode, SystemOneQuestion,
    SystemOneRequest, SystemOneResponse, SystemOneUsage, TAP_MODEL_MAGIC, TapEngineTelemetry,
    TapSystemOneConfig, TapSystemOneEngine, TapTokenizer, TapWeights, TernaryVal,
};
pub use tapisaurus::{
    TapisaurusClientConfig, TapisaurusHttpClient, TapisaurusRemoteMemoryBank,
    TapisaurusRemoteProjectRagStore,
};
pub use tokenizer::{
    ChatMessage, ChatRole, MultimodalMessage, Tokenizer, TokenizerKind, Utf8StreamDecoder,
};
pub use tools::{
    ParsedToolCall, ReasoningChunk, ReasoningStreamSplitter, StreamToolEvent,
    StreamingToolCallParser, ToolDef, build_tools_system_prompt, extract_tool_calls,
    inject_tools_into_messages, parse_anthropic_tools, parse_openai_tools, split_reasoning_text,
};
pub use updater::{
    CURRENT_VERSION, SelfUpdateReport, UpdateCheckCache, UpdateInfo, UpdateRestartMode,
    check_for_updates_live, compare_semver, format_update_info_json,
    is_running_desktop_studio_binary, is_newer_version, is_update_check_disabled,
    resolve_http_restart_mode, sanitize_strict_version, trigger_self_update,
    trigger_self_update_with_options,
};
pub use vision::{
    ImageCacheStats, RgbImage, VisionProjector, VisionProjectorKind, VisionProjectorMeta,
    decode_image_bytes, decode_image_data_url,
};
pub use web_crawler::{
    CrawledPage, FetchedResource, MAX_WEB_CRAWL_DEPTH, MAX_WEB_CRAWL_PAGES, ParsedUrl,
    WebCrawlConfig, WebCrawlReport, canonicalize_url, crawl_website_with_fetcher,
    crawl_website_with_progress, extract_html_attribution_metadata, html_to_clean_markdown,
    is_safe_public_web_url, parse_github_repo_url, parse_llms_txt_links, parse_sitemap_xml,
    resolve_link,
};
pub use webui::{EDITION_NAME, INDEX_HTML};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use cipanion_compute::{GgmlType, KvCachePrecision, quantize_f32_to_q4_0, quantize_f32_to_q8_0};

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_gguf_path(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "cipanion_runtime_test_{}_{}_{}.gguf",
            std::process::id(),
            id,
            tag
        ))
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(buf, val);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(val));
    }

    fn write_kv_str_array(buf: &mut Vec<u8>, key: &str, items: &[&str]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            write_gguf_str(buf, s);
        }
    }

    fn write_kv_f32_array(buf: &mut Vec<u8>, key: &str, items: &[f32]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &v in items {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_kv_i32_array(buf: &mut Vec<u8>, key: &str, items: &[i32]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &v in items {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn q8_matrix(rows: usize, cols: usize, seed: f32) -> Vec<u8> {
        let row_bytes = (cols / 32) * 34;
        let mut out = vec![0u8; rows * row_bytes];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = (((r * 19 + c * 7) as f32) * 0.05 + seed).sin() * 0.25;
            }
            quantize_f32_to_q8_0(&row, &mut out[r * row_bytes..(r + 1) * row_bytes]).unwrap();
        }
        out
    }

    fn q4_matrix(rows: usize, cols: usize, seed: f32) -> Vec<u8> {
        let row_bytes = (cols / 32) * 18;
        let mut out = vec![0u8; rows * row_bytes];
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = (((r * 13 + c * 5) as f32) * 0.04 + seed).cos() * 0.25;
            }
            quantize_f32_to_q4_0(&row, &mut out[r * row_bytes..(r + 1) * row_bytes]).unwrap();
        }
        out
    }

    /// Builds a complete synthetic quantized GGUF model (dense or MoE) with embedded tokenizer.
    fn write_synthetic_model(path: &PathBuf, is_moe: bool, tied_embeddings: bool) {
        let hidden = 128usize;
        let ffn = 128usize;
        let n_heads = 4u32;
        let n_kv_heads = 2u32;
        let kv_dim = (hidden / n_heads as usize) * n_kv_heads as usize;
        let n_layers = 2usize;

        let vocab = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}hello",
            "\u{2581}world",
            "\u{2581}cipanion",
            "\u{2581}rust",
            "\u{2581}fast",
            "!",
            "h",
            "e",
            "l",
            "o",
            "\u{2581}",
        ];
        let vocab_size = vocab.len();
        let scores = vec![
            0.0, 0.0, 0.0, -1.0, -1.1, -1.2, -1.3, -1.4, -1.5, -5.0, -5.1, -5.2, -5.3, -5.4,
        ];
        let token_types = vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        tensors.push((
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab_size as u64],
            GgmlType::Q8_0,
            q8_matrix(vocab_size, hidden, 0.2),
        ));

        let ones = f32_bytes(&vec![1.0f32; hidden]);
        for l in 0..n_layers {
            let s = (l + 1) as f32 * 0.3;
            tensors.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                ones.clone(),
            ));
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![hidden as u64, hidden as u64],
                GgmlType::Q4_0,
                q4_matrix(hidden, hidden, s),
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q8_0,
                q8_matrix(kv_dim, hidden, s + 0.1),
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q8_0,
                q8_matrix(kv_dim, hidden, s + 0.2),
            ));
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![hidden as u64, hidden as u64],
                GgmlType::Q4_0,
                q4_matrix(hidden, hidden, s + 0.3),
            ));
            tensors.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                ones.clone(),
            ));

            if is_moe {
                let n_experts = 4usize;
                tensors.push((
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    vec![hidden as u64, n_experts as u64],
                    GgmlType::F32,
                    f32_bytes(&(0..n_experts * hidden).map(|i| ((i as f32) * 0.13).sin()).collect::<Vec<_>>()),
                ));
                let mut gate_exps = Vec::new();
                let mut up_exps = Vec::new();
                let mut down_exps = Vec::new();
                for e in 0..n_experts {
                    let es = s + (e as f32) * 0.17;
                    gate_exps.extend_from_slice(&q4_matrix(ffn, hidden, es));
                    up_exps.extend_from_slice(&q4_matrix(ffn, hidden, es + 0.05));
                    down_exps.extend_from_slice(&q4_matrix(hidden, ffn, es + 0.09));
                }
                tensors.push((
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    vec![hidden as u64, ffn as u64, n_experts as u64],
                    GgmlType::Q4_0,
                    gate_exps,
                ));
                tensors.push((
                    format!("blk.{l}.ffn_up_exps.weight"),
                    vec![hidden as u64, ffn as u64, n_experts as u64],
                    GgmlType::Q4_0,
                    up_exps,
                ));
                tensors.push((
                    format!("blk.{l}.ffn_down_exps.weight"),
                    vec![ffn as u64, hidden as u64, n_experts as u64],
                    GgmlType::Q4_0,
                    down_exps,
                ));
            } else {
                tensors.push((
                    format!("blk.{l}.ffn_gate.weight"),
                    vec![hidden as u64, ffn as u64],
                    GgmlType::Q4_0,
                    q4_matrix(ffn, hidden, s + 0.4),
                ));
                tensors.push((
                    format!("blk.{l}.ffn_up.weight"),
                    vec![hidden as u64, ffn as u64],
                    GgmlType::Q4_0,
                    q4_matrix(ffn, hidden, s + 0.5),
                ));
                tensors.push((
                    format!("blk.{l}.ffn_down.weight"),
                    vec![ffn as u64, hidden as u64],
                    GgmlType::Q4_0,
                    q4_matrix(hidden, ffn, s + 0.6),
                ));
            }
        }

        tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones,
        ));
        if !tied_embeddings {
            tensors.push((
                "output.weight".to_owned(),
                vec![hidden as u64, vocab_size as u64],
                GgmlType::Q8_0,
                q8_matrix(vocab_size, hidden, 1.5),
            ));
        }

        let alignment = 32usize;
        let kv_count: u64 = if is_moe { 19 } else { 17 };
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        write_kv_str(&mut buf, "general.architecture", "llama");
        write_kv_str(
            &mut buf,
            "general.name",
            if is_moe { "Cipanion-Tiny-MoE" } else { "Cipanion-Tiny-Dense" },
        );
        write_kv_u32(&mut buf, "llama.block_count", n_layers as u32);
        write_kv_u32(&mut buf, "llama.context_length", 128);
        write_kv_u32(&mut buf, "llama.embedding_length", hidden as u32);
        write_kv_u32(&mut buf, "llama.attention.head_count", n_heads);
        write_kv_u32(&mut buf, "llama.attention.head_count_kv", n_kv_heads);
        write_kv_u32(&mut buf, "llama.feed_forward_length", ffn as u32);
        write_kv_f32(&mut buf, "llama.rope.freq_base", 10_000.0);
        write_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        if is_moe {
            write_kv_u32(&mut buf, "llama.expert_count", 4);
            write_kv_u32(&mut buf, "llama.expert_used_count", 2);
        }
        write_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        write_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab);
        write_kv_f32_array(&mut buf, "tokenizer.ggml.scores", &scores);
        write_kv_i32_array(&mut buf, "tokenizer.ggml.token_type", &token_types);
        write_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        write_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        write_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", true);

        let mut data_section = Vec::new();
        let mut rel_offsets = Vec::with_capacity(tensors.len());
        for (_, _, _, payload) in &tensors {
            let aligned = data_section.len().next_multiple_of(alignment);
            data_section.resize(aligned, 0);
            rel_offsets.push(data_section.len() as u64);
            data_section.extend_from_slice(payload);
        }

        for ((name, dims, ty, _), rel_off) in tensors.iter().zip(rel_offsets.iter()) {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }

        let aligned_hdr = buf.len().next_multiple_of(alignment);
        buf.resize(aligned_hdr, 0);
        buf.extend_from_slice(&data_section);
        fs::write(path, &buf).unwrap();
    }

    #[test]
    fn sentencepiece_and_bpe_tokenizers_roundtrip_and_stream_utf8() {
        // 1. SentencePiece with byte fallback and special token.
        let mut spm_vocab = vec![
            "<unk>".to_owned(),
            "<s>".to_owned(),
            "</s>".to_owned(),
            "\u{2581}hello".to_owned(),
            "\u{2581}world".to_owned(),
            "!".to_owned(),
            "\u{2581}".to_owned(),
            "h".to_owned(),
            "e".to_owned(),
            "l".to_owned(),
            "o".to_owned(),
            "he".to_owned(),
            "ll".to_owned(),
            "\u{2581}he".to_owned(),
            "\u{2581}hell".to_owned(),
            "w".to_owned(),
            "r".to_owned(),
            "d".to_owned(),
            "\u{2581}w".to_owned(),
            "\u{2581}wo".to_owned(),
            "\u{2581}wor".to_owned(),
            "\u{2581}worl".to_owned(),
        ];
        let mut spm_scores = vec![
            0.0, 0.0, 0.0, -1.0, -1.0, -1.5, -5.0, -5.0, -5.0, -5.0, -5.0, -4.0, -4.0, -3.0, -2.0,
            -5.0, -5.0, -5.0, -4.0, -3.5, -3.0, -2.0,
        ];
        let mut spm_types = vec![1; spm_vocab.len()];
        spm_types[0] = 2;
        spm_types[1] = 3;
        spm_types[2] = 3;
        for b in 0u8..=255 {
            spm_vocab.push(format!("<0x{b:02X}>"));
            spm_scores.push(-10.0);
            spm_types.push(6);
        }

        let spm = Tokenizer::from_parts(
            TokenizerKind::SentencePiece,
            spm_vocab,
            spm_scores,
            spm_types,
            Vec::new(),
            Some(1),
            Some(2),
            None,
            Some(0),
            true,
            true,
            None,
        )
        .unwrap();

        let ids = spm.encode("hello world! 🚀", None);
        assert_eq!(ids[0], 1); // BOS
        let decoded = spm.decode(&ids, true);
        assert_eq!(decoded, " hello world! 🚀");

        // 2. GPT-2 / Qwen Byte-Level BPE with merges and special tokens.
        let bpe_vocab = vec![
            "<|im_start|>".to_owned(),
            "<|im_end|>".to_owned(),
            "h".to_owned(),
            "i".to_owned(),
            "hi".to_owned(),
            "\u{0120}".to_owned(), // space 'Ġ'
            "r".to_owned(),
            "u".to_owned(),
            "s".to_owned(),
            "t".to_owned(),
            "\u{0120}r".to_owned(),
            "us".to_owned(),
            "\u{0120}rus".to_owned(),
            "\u{0120}rust".to_owned(),
        ];
        let bpe_types = vec![3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        let merges = vec![
            "h i".to_owned(),
            "\u{0120} r".to_owned(),
            "u s".to_owned(),
            "\u{0120}r us".to_owned(),
            "\u{0120}rus t".to_owned(),
        ];

        let bpe = Tokenizer::from_parts(
            TokenizerKind::Bpe,
            bpe_vocab,
            vec![0.0; 14],
            bpe_types,
            merges,
            None,
            Some(1),
            None,
            None,
            false,
            false,
            None,
        )
        .unwrap();

        let bpe_ids = bpe.encode("<|im_start|>hi rust<|im_end|>", Some(false));
        assert_eq!(bpe_ids, vec![0, 4, 13, 1]);
        assert_eq!(bpe.decode(&bpe_ids, true), "hi rust");

        // 3. Streaming UTF-8 decoder handles 4-byte emoji split across 4 tokens.
        let emoji_bytes = "🚀".as_bytes();
        assert_eq!(emoji_bytes.len(), 4);
        let mut dec = Utf8StreamDecoder::new();
        assert_eq!(dec.push_bytes(&emoji_bytes[0..1]), "");
        assert_eq!(dec.push_bytes(&emoji_bytes[1..2]), "");
        assert_eq!(dec.push_bytes(&emoji_bytes[2..3]), "");
        assert_eq!(dec.push_bytes(&emoji_bytes[3..4]), "🚀");

        // 4. Universal chat template detection + double-BOS deduplication + extended stop tokens.
        assert_eq!(spm.encode("<s>hello", None).iter().filter(|&&t| t == 1).count(), 1);

        let phi4_tok = Tokenizer::from_parts(
            TokenizerKind::Bpe,
            vec![
                "<|im_start|>".to_owned(),
                "<|im_sep|>".to_owned(),
                "<|im_end|>".to_owned(),
                "hi".to_owned(),
            ],
            vec![0.0; 4],
            vec![3, 3, 3, 1],
            Vec::new(),
            None,
            Some(2),
            None,
            None,
            false,
            false,
            None,
        )
        .unwrap();
        let phi4_prompt = phi4_tok.format_chat_prompt(
            "phi3",
            &[
                ChatMessage {
                    role: ChatRole::System,
                    content: "Sys".to_owned(),
                },
                ChatMessage {
                    role: ChatRole::User,
                    content: "Hi".to_owned(),
                },
            ],
        );
        assert_eq!(
            phi4_prompt,
            "<|im_start|>system<|im_sep|>Sys<|im_end|><|im_start|>user<|im_sep|>Hi<|im_end|><|im_start|>assistant<|im_sep|>"
        );
        assert!(phi4_tok.format_branch_turn("phi3", "Next", false).contains("<|im_sep|>Next"));

        let ds_tok = Tokenizer::from_parts(
            TokenizerKind::Bpe,
            vec![
                "<\u{ff5c}User\u{ff5c}>".to_owned(),
                "<\u{ff5c}Assistant\u{ff5c}>".to_owned(),
                "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>".to_owned(),
                "hi".to_owned(),
            ],
            vec![0.0; 4],
            vec![3, 3, 3, 1],
            Vec::new(),
            None,
            None,
            None,
            None,
            false,
            false,
            None,
        )
        .unwrap();
        assert!(ds_tok.is_stop_token(2));
        let ds_prompt = ds_tok.format_chat_prompt(
            "deepseek2",
            &[ChatMessage {
                role: ChatRole::User,
                content: "Kira 1+1".to_owned(),
            }],
        );
        assert_eq!(
            ds_prompt,
            "<\u{ff5c}User\u{ff5c}>Kira 1+1<\u{ff5c}Assistant\u{ff5c}>"
        );

        let phi3_tok = Tokenizer::from_parts(
            TokenizerKind::SentencePiece,
            vec![
                "<|user|>".to_owned(),
                "<|assistant|>".to_owned(),
                "<|end|>".to_owned(),
                "hi".to_owned(),
            ],
            vec![0.0; 4],
            vec![3, 3, 3, 1],
            Vec::new(),
            None,
            None,
            None,
            None,
            false,
            false,
            None,
        )
        .unwrap();
        let phi3_prompt = phi3_tok.format_chat_prompt(
            "phi3",
            &[ChatMessage {
                role: ChatRole::User,
                content: "Hello".to_owned(),
            }],
        );
        assert_eq!(phi3_prompt, "<|user|>\nHello<|end|>\n<|assistant|>\n");
    }

    #[test]
    fn sampler_respects_greedy_repeat_penalty_and_determinism() {
        let logits = vec![0.1, 2.5, 2.4, -1.0, f32::NAN];

        // Greedy picks argmax (token 1), ignoring NaN.
        let mut greedy = Sampler::new(SamplingParams::greedy());
        assert_eq!(greedy.sample(&logits, &[]), 1);

        // Repeat penalty on token 1 drops it below token 2.
        let mut penalized = Sampler::new(SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.5,
            repeat_last_n: 8,
            ..SamplingParams::greedy()
        });
        assert_eq!(penalized.sample(&logits, &[1]), 2);

        // Same seed yields identical stochastic sequence.
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.01,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 12345,
            ..SamplingParams::default()
        };
        let mut s1 = Sampler::new(params);
        let mut s2 = Sampler::new(params);
        let seq1: Vec<u32> = (0..16).map(|_| s1.sample(&logits, &[])).collect();
        let seq2: Vec<u32> = (0..16).map(|_| s2.sample(&logits, &[])).collect();
        assert_eq!(seq1, seq2);

        // JsonConstraint enforces valid JSON start, string escapes, and balanced completion.
        let mut jc = JsonConstraint::new();
        assert!(!jc.accepts_bytes(b"hello"));
        assert!(jc.accepts_bytes(b"{\"key\":"));
        jc.advance(b"{\"key\": \"val\\\"1\", \"n\": [1, 2]}");
        assert!(jc.is_complete());
        assert!(!jc.accepts_bytes(b"extra"));
        assert!(jc.accepts_bytes(b"\n"));
    }

    #[test]
    fn end_to_end_dense_and_moe_gguf_generation_works() {
        // Test 1: Dense model with tied embeddings + Q8_0 KV-cache + streaming ring_slots=1.
        let dense_path = temp_gguf_path("dense_tied");
        write_synthetic_model(&dense_path, false, true);

        let mut dense_rt = CipanionRuntime::open(
            &dense_path,
            RuntimeConfig {
                context_len: Some(64),
                kv_precision: KvCachePrecision::Q8_0,
                ring_slots: Some(1), // Force eviction/streaming across the 2 layers.
                io_workers: 1,
                num_threads: 2,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        assert!(dense_rt.tied_embeddings());
        assert!(!dense_rt.keep_layers_warm());

        let mut streamed_pieces = Vec::new();
        let stats = dense_rt
            .generate(
                "hello world",
                &GenerationParams {
                    max_tokens: 6,
                    sampling: SamplingParams::greedy(),
                    stop_sequences: Vec::new(),
                    add_bos: Some(true),
                    ..GenerationParams::default()
                },
                |tok| {
                    streamed_pieces.push(tok.text.clone());
                    true
                },
            )
            .unwrap();
        assert!(stats.prompt_tokens >= 2);
        assert_eq!(stats.prefix_cache_tokens, 0);
        assert!(stats.generated_tokens >= 1 && stats.generated_tokens <= 6);
        assert!(stats.nvme_bytes_read > 0);
        assert_eq!(streamed_pieces.concat(), stats.text);

        // Verify automatic prefix KV-cache reuse when a follow-up prompt shares a prefix.
        let stats2 = dense_rt
            .generate(
                "hello world cipanion",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    stop_sequences: Vec::new(),
                    add_bos: Some(true),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(
            stats2.prefix_cache_tokens >= 2,
            "expected prefix KV-cache reuse >= 2 tokens, got {}",
            stats2.prefix_cache_tokens
        );

        // Test 2: MoE model with untied output.weight + Smart MoE LRU caching.
        let moe_path = temp_gguf_path("moe_untied");
        write_synthetic_model(&moe_path, true, false);

        let mut moe_rt = CipanionRuntime::open(
            &moe_path,
            RuntimeConfig {
                context_len: Some(64),
                kv_precision: KvCachePrecision::F16,
                moe_cache_bytes: Some(4 * 1024 * 1024),
                num_threads: 2,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        assert!(!moe_rt.tied_embeddings());

        let moe_stats = moe_rt
            .generate(
                "hello cipanion",
                &GenerationParams {
                    max_tokens: 5,
                    sampling: SamplingParams {
                        temperature: 0.7,
                        seed: 99,
                        ..SamplingParams::default()
                    },
                    stop_sequences: Vec::new(),
                    add_bos: Some(true),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(moe_stats.generated_tokens >= 1);
        assert!(
            moe_stats.moe_cache_hits > 0,
            "repeated token steps should hit the MoE LRU cache"
        );

        let _ = fs::remove_file(&dense_path);
        let _ = fs::remove_file(&moe_path);
    }

    #[test]
    fn openai_http_server_handles_models_completions_and_sse_chat() {
        let model_path = temp_gguf_path("http_server");
        write_synthetic_model(&model_path, false, false);

        let runtime = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                context_len: Some(64),
                num_threads: 2,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let rt_arc = Arc::new(Mutex::new(runtime));
        let rt_srv = Arc::clone(&rt_arc);

        let handle = thread::spawn(move || {
            serve_on_listener(listener, rt_srv, ServerConfig::default(), shutdown_srv).unwrap();
        });

        // 0. GET / (Embedded Cipanion Studio Web UI) & GET /api/status
        let ui_resp = http_exchange(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(ui_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(ui_resp.contains("Content-Type: text/html; charset=utf-8"));
        assert!(ui_resp.contains("Cipanion Studio"));

        let status_resp = http_exchange(addr, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(status_resp.starts_with("HTTP/1.1 200 OK"));
        let status_body = status_resp.split("\r\n\r\n").nth(1).unwrap();
        let status_json = parse_json(status_body).unwrap();
        assert_eq!(
            status_json
                .get("model")
                .and_then(|m| m.get("id"))
                .and_then(JsonValue::as_str),
            Some("Cipanion-Tiny-Dense")
        );
        assert!(
            status_json
                .get("hardware")
                .and_then(|h| h.get("simd_isa"))
                .and_then(JsonValue::as_str)
                .is_some()
        );

        // 1. GET /v1/models
        let models_resp = http_exchange(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(models_resp.starts_with("HTTP/1.1 200 OK"));
        let models_body = models_resp.split("\r\n\r\n").nth(1).unwrap();
        let models_json = parse_json(models_body).unwrap();
        assert_eq!(models_json.get("object").and_then(JsonValue::as_str), Some("list"));
        assert_eq!(
            models_json
                .get("data")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(|m| m.get("id"))
                .and_then(JsonValue::as_str),
            Some("Cipanion-Tiny-Dense")
        );

        // 2. POST /v1/completions (non-streaming)
        let cmpl_payload = r#"{"prompt":"hello world","max_tokens":4,"temperature":0.0}"#;
        let cmpl_req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            cmpl_payload.len(),
            cmpl_payload
        );
        let cmpl_resp = http_exchange(addr, &cmpl_req);
        assert!(
            cmpl_resp.starts_with("HTTP/1.1 200 OK"),
            "unexpected /v1/completions response: {cmpl_resp}"
        );
        let cmpl_body = cmpl_resp.split("\r\n\r\n").nth(1).unwrap();
        let cmpl_json = parse_json(cmpl_body).unwrap();
        assert_eq!(
            cmpl_json.get("object").and_then(JsonValue::as_str),
            Some("text_completion")
        );
        assert!(
            cmpl_json
                .get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0)
                >= 1
        );

        // 3. POST /v1/chat/completions (SSE stream: true)
        let chat_payload = r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            chat_payload.len(),
            chat_payload
        );
        let chat_resp = http_exchange(addr, &chat_req);
        assert!(chat_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(chat_resp.contains("text/event-stream"));
        assert!(chat_resp.contains("\"chat.completion.chunk\""));
        assert!(chat_resp.contains("\"cipanion\":{"));
        assert!(chat_resp.contains("data: [DONE]"));

        // 4. POST /api/cache/clear & GET /metrics (Prometheus)
        let clear_resp = http_exchange(
            addr,
            "POST /api/cache/clear HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(clear_resp.starts_with("HTTP/1.1 200 OK"));
        let clear_body = clear_resp.split("\r\n\r\n").nth(1).unwrap();
        let clear_json = parse_json(clear_body).unwrap();
        assert_eq!(clear_json.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            clear_json.get("cached_tokens").and_then(JsonValue::as_u64),
            Some(0)
        );

        let metrics_resp = http_exchange(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(metrics_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(metrics_resp.contains("text/plain; version=0.0.4"));
        assert!(metrics_resp.contains("cipanion_up 1"));
        assert!(metrics_resp.contains("cipanion_kv_cache_tokens 0"));

        // Verify edition profile defaults (Eco / Balanced / HPC) & Model Hub API
        let eco = RuntimeConfig::for_profile(RuntimeProfile::Eco);
        assert_eq!(eco.kv_precision, KvCachePrecision::Q8_0);
        assert_eq!(eco.ring_slots, None);
        assert_eq!(eco.scheduler.ring_buffer_slots, 2);
        let hpc = RuntimeConfig::for_profile(RuntimeProfile::Hpc);
        assert_eq!(hpc.io_workers, 4);
        assert!(!hpc.evict_os_page_cache);

        let hub_resp = http_exchange(
            addr,
            "GET /api/models/local HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(hub_resp.starts_with("HTTP/1.1 200 OK"));
        let hub_body = hub_resp.split("\r\n\r\n").nth(1).unwrap();
        let hub_json = parse_json(hub_body).unwrap();
        assert!(
            hub_json
                .get("catalog")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| !a.is_empty())
        );

        let reload_payload = format!(
            r#"{{"path":{},"profile":"eco"}}"#,
            json_string(&model_path.to_string_lossy())
        );
        let reload_req = format!(
            "POST /api/models/load HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            reload_payload.len(),
            reload_payload
        );
        let reload_resp = http_exchange(addr, &reload_req);
        assert!(reload_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(reload_resp.contains(r#""profile":"eco""#));

        shutdown.store(true, Ordering::Relaxed);
        handle.join().unwrap();
        let _ = fs::remove_file(&model_path);
    }

    #[test]
    fn vision_image_decoders_png_bmp_ppm_and_base64() {
        // 1. Minimal valid 2x2 RGBA PNG (uncompressed zlib stored block, filter=0):
        //    Pixels: (255,0,0,255), (0,255,0,255) / (0,0,255,255), (255,255,0,255)
        let mut raw_scanlines = Vec::new();
        raw_scanlines.push(0); // filter None row 0
        raw_scanlines.extend_from_slice(&[255, 0, 0, 255, 0, 255, 0, 255]);
        raw_scanlines.push(0); // filter None row 1
        raw_scanlines.extend_from_slice(&[0, 0, 255, 255, 255, 255, 0, 255]);

        // Zlib wrapper around a single stored deflate block (BFINAL=1, BTYPE=0).
        let mut zlib = vec![0x78, 0x01, 0x01];
        let len = raw_scanlines.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines);
        zlib.extend_from_slice(&[0, 0, 0, 0]); // adler32 placeholder (not checked)

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]| {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            out.extend_from_slice(&0u32.to_be_bytes());
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);

        let decoded = decode_image_bytes(&png).expect("decode PNG");
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 2);
        assert_eq!(&decoded.rgb[0..3], &[255, 0, 0]);
        assert_eq!(&decoded.rgb[3..6], &[0, 255, 0]);
        assert_eq!(&decoded.rgb[6..9], &[0, 0, 255]);
        assert_eq!(&decoded.rgb[9..12], &[255, 255, 0]);

        // 2. Binary PPM (P6)
        let mut ppm = b"P6\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let ppm_img = decode_image_bytes(&ppm).expect("decode PPM");
        assert_eq!(ppm_img.width, 2);
        assert_eq!(ppm_img.height, 1);
        assert_eq!(ppm_img.rgb, vec![10, 20, 30, 40, 50, 60]);

        // 3. Base64 data URL round-trip on PPM
        let b64 = encode_base64_for_test(&ppm);
        let url = format!("data:image/x-portable-pixmap;base64,{b64}");
        let via_url = decode_image_data_url(&url).expect("decode data URL");
        assert_eq!(via_url, ppm_img);
    }

    #[test]
    fn multimodal_vision_projector_and_end_to_end_chat_generation() {
        // Build a synthetic LLM (hidden=32) + paired synthetic `idefics3` mmproj (image_size=8, patch=2,
        // grid=4x4=16 patches, scale_factor=2 -> 2x2=4 visual tokens of dim 32).
        let llm_path = temp_gguf_path("mm_llm");
        let mm_path = temp_gguf_path("mm_proj");
        write_synthetic_model(&llm_path, false, true);

        let d_v = 16usize;
        let d_ff = 32usize;
        let proj_dim = 128usize; // matches write_synthetic_model's hidden=128
        let patch = 2usize;
        let img_size = 8usize;
        let grid = img_size / patch;
        let n_patches = grid * grid;
        let scale = 2usize;
        let merged_dim = d_v * scale * scale;

        let ones_v = f32_bytes(&vec![1.0f32; d_v]);
        let zeros_v = f32_bytes(&vec![0.0f32; d_v]);
        let zeros_ff = f32_bytes(&vec![0.0f32; d_ff]);
        let mat = |rows: usize, cols: usize, seed: f32| -> Vec<u8> {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32 * 0.17 + seed).sin()) * 0.15)
                .collect();
            f32_bytes(&vals)
        };

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = vec![
            (
                "v.patch_embd.weight".to_owned(),
                vec![patch as u64, patch as u64, 3, d_v as u64],
                GgmlType::F32,
                mat(d_v, 3 * patch * patch, 0.1),
            ),
            (
                "v.patch_embd.bias".to_owned(),
                vec![d_v as u64],
                GgmlType::F32,
                zeros_v.clone(),
            ),
            (
                "v.position_embd.weight".to_owned(),
                vec![d_v as u64, n_patches as u64],
                GgmlType::F32,
                mat(n_patches, d_v, 0.2),
            ),
            (
                "v.blk.0.ln1.weight".to_owned(),
                vec![d_v as u64],
                GgmlType::F32,
                ones_v.clone(),
            ),
            (
                "v.blk.0.ln1.bias".to_owned(),
                vec![d_v as u64],
                GgmlType::F32,
                zeros_v.clone(),
            ),
        ];
        for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            tensors.push((
                format!("v.blk.0.{name}.weight"),
                vec![d_v as u64, d_v as u64],
                GgmlType::F32,
                mat(d_v, d_v, 0.3),
            ));
            tensors.push((
                format!("v.blk.0.{name}.bias"),
                vec![d_v as u64],
                GgmlType::F32,
                zeros_v.clone(),
            ));
        }
        tensors.push((
            "v.blk.0.ln2.weight".to_owned(),
            vec![d_v as u64],
            GgmlType::F32,
            ones_v.clone(),
        ));
        tensors.push((
            "v.blk.0.ln2.bias".to_owned(),
            vec![d_v as u64],
            GgmlType::F32,
            zeros_v.clone(),
        ));
        // SmolVLM / idefics3 naming: ffn_down expands (d_v -> d_ff), ffn_up contracts (d_ff -> d_v).
        tensors.push((
            "v.blk.0.ffn_down.weight".to_owned(),
            vec![d_v as u64, d_ff as u64],
            GgmlType::F32,
            mat(d_ff, d_v, 0.4),
        ));
        tensors.push((
            "v.blk.0.ffn_down.bias".to_owned(),
            vec![d_ff as u64],
            GgmlType::F32,
            zeros_ff,
        ));
        tensors.push((
            "v.blk.0.ffn_up.weight".to_owned(),
            vec![d_ff as u64, d_v as u64],
            GgmlType::F32,
            mat(d_v, d_ff, 0.5),
        ));
        tensors.push((
            "v.blk.0.ffn_up.bias".to_owned(),
            vec![d_v as u64],
            GgmlType::F32,
            zeros_v.clone(),
        ));
        tensors.push((
            "v.post_ln.weight".to_owned(),
            vec![d_v as u64],
            GgmlType::F32,
            ones_v,
        ));
        tensors.push((
            "v.post_ln.bias".to_owned(),
            vec![d_v as u64],
            GgmlType::F32,
            zeros_v,
        ));
        tensors.push((
            "mm.model.fc.weight".to_owned(),
            vec![merged_dim as u64, proj_dim as u64],
            GgmlType::F32,
            mat(proj_dim, merged_dim, 0.6),
        ));

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes());
        write_kv_str(&mut buf, "general.architecture", "clip");
        write_kv_str(&mut buf, "general.name", "Synthetic-SigLIP-Test");
        write_kv_str(&mut buf, "clip.projector_type", "idefics3");
        write_kv_bool(&mut buf, "clip.has_vision_encoder", true);
        write_kv_bool(&mut buf, "clip.use_gelu", true);
        write_kv_u32(&mut buf, "clip.vision.image_size", img_size as u32);
        write_kv_u32(&mut buf, "clip.vision.patch_size", patch as u32);
        write_kv_u32(&mut buf, "clip.vision.embedding_length", d_v as u32);
        write_kv_u32(&mut buf, "clip.vision.feed_forward_length", d_ff as u32);
        write_kv_u32(&mut buf, "clip.vision.block_count", 1);
        write_kv_u32(&mut buf, "clip.vision.attention.head_count", 4);
        write_kv_u32(&mut buf, "clip.vision.projection_dim", proj_dim as u32);
        write_kv_u32(&mut buf, "clip.vision.projector.scale_factor", scale as u32);
        write_kv_f32(&mut buf, "clip.vision.attention.layer_norm_epsilon", 1e-6);

        let alignment = 32usize;
        let mut data_section = Vec::new();
        let mut rel_offsets = Vec::with_capacity(tensors.len());
        for (_, _, _, payload) in &tensors {
            let aligned = data_section.len().next_multiple_of(alignment);
            data_section.resize(aligned, 0);
            rel_offsets.push(data_section.len() as u64);
            data_section.extend_from_slice(payload);
        }
        for ((name, dims, ty, _), rel_off) in tensors.iter().zip(rel_offsets.iter()) {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }
        let aligned_hdr = buf.len().next_multiple_of(alignment);
        buf.resize(aligned_hdr, 0);
        buf.extend_from_slice(&data_section);
        fs::write(&mm_path, &buf).unwrap();

        let cfg = RuntimeConfig {
            mmproj_path: Some(mm_path.clone()),
            use_gpu: false,
            ..RuntimeConfig::default()
        };
        let mut rt = CipanionRuntime::open(&llm_path, cfg).expect("open multimodal runtime");
        assert!(rt.has_vision());
        assert_eq!(rt.vision_meta().unwrap().output_token_count(), 4);

        let mut ppm = b"P6\n4 4\n255\n".to_vec();
        for i in 0..(4 * 4 * 3) {
            ppm.push((i * 11 % 256) as u8);
        }
        let data_url = format!(
            "data:image/x-portable-pixmap;base64,{}",
            encode_base64_for_test(&ppm)
        );
        let msgs = vec![MultimodalMessage {
            role: ChatRole::User,
            content: "hello".to_owned(),
            images: vec![data_url],
        }];
        let params = GenerationParams {
            max_tokens: 4,
            sampling: SamplingParams::greedy(),
            ..GenerationParams::default()
        };
        let stats = rt
            .generate_multimodal_chat(&msgs, &params, |_| true)
            .expect("multimodal chat generation succeeds");
        assert!(stats.prompt_tokens >= 5); // 4 visual tokens + text tokens
        assert!(stats.generated_tokens >= 1);

        let _ = fs::remove_file(&llm_path);
        let _ = fs::remove_file(&mm_path);
    }

    #[test]
    fn tool_calling_prompt_injection_and_multi_format_parser() {
        let raw_tools = parse_json(
            r#"[
              {
                "type": "function",
                "function": {
                  "name": "read_file",
                  "description": "Read a file from the workspace",
                  "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
                }
              },
              {
                "type": "function",
                "function": {
                  "name": "run_shell",
                  "description": "Run a shell command",
                  "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
                }
              }
            ]"#,
        )
        .unwrap();
        let tools = parse_openai_tools(Some(&raw_tools));
        assert_eq!(tools.len(), 2);

        let mut msgs = vec![MultimodalMessage {
            role: ChatRole::User,
            content: "Check Cargo.toml".to_owned(),
            images: Vec::new(),
        }];
        inject_tools_into_messages(&mut msgs, &tools);
        assert_eq!(msgs[0].role, ChatRole::System);
        assert!(msgs[0].content.contains("<tools>"));
        assert!(msgs[0].content.contains("read_file"));

        // Case 1: Multiple `<tool_call>` XML tags with surrounding text.
        let model_out = "Checking now.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"run_shell\",\"arguments\":{\"cmd\":\"cargo test\"}}\n</tool_call>";
        let (plain, calls) = extract_tool_calls(model_out, &tools, "call_test");
        assert_eq!(plain, "Checking now.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, r#"{"path":"Cargo.toml"}"#);
        assert!(calls[0].id.starts_with("call_test_"));
        assert_eq!(calls[1].name, "run_shell");

        // Case 2: Fenced JSON block fallback.
        let fenced = "```json\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}\n```";
        let (plain2, calls2) = extract_tool_calls(fenced, &tools, "toolu_test");
        assert!(plain2.is_empty());
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "read_file");

        // Case 3: Plain text without tool calls stays untouched.
        let (plain3, calls3) = extract_tool_calls("All tests pass!", &tools, "call_test");
        assert_eq!(plain3, "All tests pass!");
        assert!(calls3.is_empty());
    }

    #[test]
    fn universal_gateway_anthropic_ollama_tools_and_auth() {
        let path = temp_gguf_path("gateway");
        write_synthetic_model(&path, false, false);

        let runtime = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                context_len: Some(128),
                num_threads: 1,
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown);
        let rt_arc = Arc::new(Mutex::new(runtime));

        let srv_cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(std::time::Duration::from_secs(5)),
            api_key: Some("secret-cipanion-key".to_owned()),
            ..ServerConfig::default()
        };

        let handle = thread::spawn(move || {
            let _ = serve_on_listener(listener, rt_arc, srv_cfg, shutdown_bg);
        });

        // 1. Unauthenticated request to `/v1/models` must return 401 Unauthorized.
        let unauth = http_exchange(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 401"), "got: {unauth}");

        // 2. `/health` remains accessible without auth.
        let health = http_exchange(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200"), "got: {health}");

        // 3. Anthropic Messages API (`POST /v1/messages`) with `x-api-key` (non-streaming).
        let anth_body = r#"{"model":"claude-sonnet-4-5","max_tokens":4,"system":"Be concise.","messages":[{"role":"user","content":"hello"}],"tools":[{"name":"read_file","description":"Read file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}]}"#;
        let anth_req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-cipanion-key\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            anth_body.len(),
            anth_body
        );
        let anth_resp = http_exchange(addr, &anth_req);
        assert!(anth_resp.starts_with("HTTP/1.1 200"), "got: {anth_resp}");
        assert!(anth_resp.contains(r#""type":"message""#), "got: {anth_resp}");
        assert!(anth_resp.contains(r#""input_tokens""#), "got: {anth_resp}");

        // 4. Anthropic streaming SSE (`POST /v1/messages` with `"stream":true`).
        let anth_stream_body = r#"{"model":"claude-sonnet-4-5","max_tokens":3,"stream":true,"messages":[{"role":"user","content":"hello"}]}"#;
        let anth_stream_req = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-cipanion-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            anth_stream_body.len(),
            anth_stream_body
        );
        let anth_stream_resp = http_exchange(addr, &anth_stream_req);
        assert!(anth_stream_resp.contains("event: message_start"), "got: {anth_stream_resp}");
        assert!(anth_stream_resp.contains("event: content_block_delta"), "got: {anth_stream_resp}");
        assert!(anth_stream_resp.contains("event: message_stop"), "got: {anth_stream_resp}");

        // 5. Anthropic token counting (`POST /v1/messages/count_tokens`).
        let cnt_body = r#"{"model":"cipanion","messages":[{"role":"user","content":"hello world"}]}"#;
        let cnt_req = format!(
            "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nx-api-key: secret-cipanion-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            cnt_body.len(),
            cnt_body
        );
        let cnt_resp = http_exchange(addr, &cnt_req);
        assert!(cnt_resp.starts_with("HTTP/1.1 200"), "got: {cnt_resp}");
        assert!(cnt_resp.contains(r#""input_tokens":"#), "got: {cnt_resp}");

        // 6. Ollama Native API (`GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/chat`, `POST /api/generate`).
        let tags = http_exchange(
            addr,
            "GET /api/tags HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-cipanion-key\r\nConnection: close\r\n\r\n",
        );
        assert!(tags.starts_with("HTTP/1.1 200"), "got: {tags}");
        assert!(tags.contains(r#""models":["#), "got: {tags}");

        let ps = http_exchange(
            addr,
            "GET /api/ps HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-cipanion-key\r\nConnection: close\r\n\r\n",
        );
        assert!(ps.starts_with("HTTP/1.1 200"), "got: {ps}");
        assert!(ps.contains(r#""size_vram""#), "got: {ps}");

        let show_body = r#"{"model":"cipanion"}"#;
        let show_req = format!(
            "POST /api/show HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-cipanion-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            show_body.len(),
            show_body
        );
        let show_resp = http_exchange(addr, &show_req);
        assert!(show_resp.contains(r#""tools""#), "got: {show_resp}");

        let ollama_chat_body = r#"{"model":"cipanion","stream":false,"options":{"num_predict":3,"temperature":0},"messages":[{"role":"user","content":"hello"}]}"#;
        let ollama_chat_req = format!(
            "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-cipanion-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ollama_chat_body.len(),
            ollama_chat_body
        );
        let ollama_chat_resp = http_exchange(addr, &ollama_chat_req);
        assert!(ollama_chat_resp.starts_with("HTTP/1.1 200"), "got: {ollama_chat_resp}");
        assert!(ollama_chat_resp.contains(r#""done":true"#), "got: {ollama_chat_resp}");

        let ollama_gen_body = r#"{"model":"cipanion","prompt":"hello","stream":true,"options":{"num_predict":2}}"#;
        let ollama_gen_req = format!(
            "POST /api/generate HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-cipanion-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ollama_gen_body.len(),
            ollama_gen_body
        );
        let ollama_gen_resp = http_exchange(addr, &ollama_gen_req);
        assert!(ollama_gen_resp.contains("application/x-ndjson"), "got: {ollama_gen_resp}");
        assert!(ollama_gen_resp.contains(r#""done":true"#), "got: {ollama_gen_resp}");

        // 7. OpenAI `/v1/chat/completions` with `max_completion_tokens` + `tools` + Bearer auth.
        let oai_body = r#"{"model":"gpt-4o","max_completion_tokens":3,"temperature":0,"messages":[{"role":"user","content":"hello"}],"tools":[{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object"}}}]}"#;
        let oai_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-cipanion-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            oai_body.len(),
            oai_body
        );
        let oai_resp = http_exchange(addr, &oai_req);
        assert!(oai_resp.starts_with("HTTP/1.1 200"), "got: {oai_resp}");
        assert!(oai_resp.contains(r#""chat.completion""#), "got: {oai_resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn speculative_decoding_is_bit_exact_and_cuts_nvme_streaming_io() {
        let path = temp_gguf_path("speculative_nvme");
        write_synthetic_model(&path, false, false);

        // Force strict NVMe streaming mode (`ring_slots = 1`, `keep_layers_warm = false`)
        // so every target forward pass streams layers from disk, mirroring 70B on 4GB VRAM.
        let base_cfg = RuntimeConfig {
            context_len: Some(64),
            kv_precision: KvCachePrecision::F32,
            num_threads: 1,
            use_gpu: false,
            ring_slots: Some(1),
            io_workers: 1,
            ngram_speculative: false,
            ..RuntimeConfig::default()
        };
        let mut baseline_rt = CipanionRuntime::open(&path, base_cfg.clone()).unwrap();
        assert!(!baseline_rt.keep_layers_warm());

        let params = GenerationParams {
            max_tokens: 12,
            sampling: SamplingParams::greedy(),
            stop_sequences: Vec::new(),
            add_bos: Some(true),
            ..GenerationParams::default()
        };
        let base_stats = baseline_rt.generate("hello", &params, |_| true).unwrap();
        assert_eq!(base_stats.speculative_rounds, 0);
        assert!(base_stats.generated_tokens >= 6);

        // Now run with Speculative Decoding (`draft_tokens = 4`) using the draft model in RAM
        // verifying 5 positions per single batched NVMe pass!
        let mut spec_cfg = base_cfg;
        spec_cfg.draft_model_path = Some(path.clone());
        spec_cfg.draft_tokens = 4;
        let mut spec_rt = CipanionRuntime::open(&path, spec_cfg).unwrap();
        assert!(spec_rt.has_draft_model());

        let spec_stats = spec_rt.generate("hello", &params, |_| true).unwrap();

        // 1. Lossless exactness: greedy output must be 100% identical to baseline!
        assert_eq!(spec_stats.text, base_stats.text);
        assert_eq!(spec_stats.generated_tokens, base_stats.generated_tokens);
        // 2. Self-draft achieves 100% acceptance across speculative rounds.
        assert!(spec_stats.speculative_rounds > 0);
        assert_eq!(spec_stats.speculative_accepted, spec_stats.speculative_drafted);
        assert!((spec_stats.speculative_acceptance_rate() - 1.0).abs() < 1e-6);
        // 3. Single-pass batched NVMe verification drastically reduces disk bytes read!
        assert!(
            spec_stats.nvme_bytes_read < base_stats.nvme_bytes_read / 2,
            "expected speculative NVMe bytes ({}) < half of baseline ({})",
            spec_stats.nvme_bytes_read,
            base_stats.nvme_bytes_read
        );

        // 4. Also verify stochastic temperature > 0 speculative rejection sampling runs cleanly.
        let stoch_params = GenerationParams {
            max_tokens: 8,
            sampling: SamplingParams {
                temperature: 0.8,
                top_k: 4,
                top_p: 0.95,
                min_p: 0.0,
                repeat_penalty: 1.05,
                repeat_last_n: 16,
                seed: 777,
                ..SamplingParams::default()
            },
            stop_sequences: Vec::new(),
            add_bos: Some(true),
            ..GenerationParams::default()
        };
        spec_rt.clear_kv_cache();
        let stoch_stats = spec_rt.generate("hello", &stoch_params, |_| true).unwrap();
        assert!(stoch_stats.generated_tokens > 0);
        assert!(stoch_stats.speculative_rounds > 0);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn model_offload_and_ollama_delete_reclaim_disk_space_safely() {
        // Use an isolated temporary models directory so we never touch the user's `~/.cipanion/models`.
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let test_dir = std::env::temp_dir().join(format!(
            "cipanion_offload_test_{}_{}",
            std::process::id(),
            id
        ));
        let outside_file = std::env::temp_dir().join(format!(
            "cipanion_outside_protected_{}_{}.gguf",
            std::process::id(),
            id
        ));
        let _ = fs::create_dir_all(&test_dir);
        fs::write(&outside_file, b"GGUF_OUTSIDE_PROTECTED").unwrap();

        // Point `CIPANION_MODELS_DIR` at our isolated directory for this test.
        // SAFETY: single-process test verifying `models_dir()` resolution with cleanup.
        unsafe {
            std::env::set_var("CIPANION_MODELS_DIR", &test_dir);
        }

        // 1. Refuse offloading any file outside the managed models directory.
        let outside_err = offload_local_model(&outside_file.to_string_lossy());
        assert!(
            outside_err.is_err(),
            "must refuse deleting files outside models_dir"
        );
        assert!(outside_file.is_file(), "outside file must remain untouched");

        // 2. Multi-shard split GGUF offload removes ALL shards + stale `.part` file.
        let shard1 = test_dir.join("BigModel-70B-Q4_K_M-00001-of-00002.gguf");
        let shard2 = test_dir.join("BigModel-70B-Q4_K_M-00002-of-00002.gguf");
        let shard1_part = test_dir.join("BigModel-70B-Q4_K_M-00001-of-00002.gguf.part");
        fs::write(&shard1, vec![1u8; 2048]).unwrap();
        fs::write(&shard2, vec![2u8; 3072]).unwrap();
        fs::write(&shard1_part, vec![3u8; 512]).unwrap();

        let split_report = offload_local_model(&shard1.to_string_lossy()).unwrap();
        assert_eq!(split_report.freed_bytes, 2048 + 3072 + 512);
        assert_eq!(split_report.removed_files.len(), 3);
        assert!(!shard1.exists() && !shard2.exists() && !shard1_part.exists());

        // 3. Companion vision projector (`mmproj`) is removed when exclusive to the offloaded model.
        let vlm_model = test_dir.join("SmolVLM-256M-Instruct-Q8_0.gguf");
        let vlm_mmproj = test_dir.join("mmproj-SmolVLM-256M-Instruct-f16.gguf");
        fs::write(&vlm_model, vec![4u8; 1000]).unwrap();
        fs::write(&vlm_mmproj, vec![5u8; 600]).unwrap();

        let vlm_report = offload_local_model("smolvlm-256m").unwrap();
        assert_eq!(vlm_report.catalog_id, Some("smolvlm-256m"));
        assert_eq!(vlm_report.freed_bytes, 1600);
        assert!(!vlm_model.exists() && !vlm_mmproj.exists());

        // 4. Live HTTP server test: offloading an ACTIVE loaded model auto-unloads first
        //    (preventing Windows OS file-lock errors) and supports Ollama `DELETE /api/delete`.
        let active_model = test_dir.join("Qwen3-0.6B-Q4_K_M.gguf");
        let ollama_model = test_dir.join("SmolLM2-135M-Instruct-Q4_K_M.gguf");
        write_synthetic_model(&active_model, false, false);
        write_synthetic_model(&ollama_model, false, false);

        let rt = CipanionRuntime::open(
            &active_model,
            RuntimeConfig {
                context_len: Some(32),
                num_threads: 1,
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_cl = Arc::clone(&shutdown);
        let rt_slot = Arc::new(Mutex::new(Some(rt)));
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(std::time::Duration::from_secs(5)),
            api_key: None,
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional(
                listener,
                rt_slot,
                RuntimeProfile::Balanced,
                cfg,
                shutdown_cl,
            );
        });

        // Offload the currently ACTIVE model via Studio endpoint `POST /api/models/offload`.
        let offload_body = format!(r#"{{"path":{}}}"#, json_string(&active_model.to_string_lossy()));
        let offload_req = format!(
            "POST /api/models/offload HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            offload_body.len(),
            offload_body
        );
        let offload_resp = http_exchange(addr, &offload_req);
        assert!(offload_resp.starts_with("HTTP/1.1 200"), "got: {offload_resp}");
        assert!(offload_resp.contains(r#""unloaded_active":true"#), "got: {offload_resp}");
        assert!(offload_resp.contains(r#""catalog_id":"qwen3-0.6b""#), "got: {offload_resp}");
        assert!(!active_model.exists(), "active model file should be deleted after auto-unload");

        // Offload second model via Ollama-compatible `DELETE /api/delete`.
        let del_body = r#"{"model":"smollm2-135m:latest"}"#;
        let del_req = format!(
            "DELETE /api/delete HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            del_body.len(),
            del_body
        );
        let del_resp = http_exchange(addr, &del_req);
        assert!(del_resp.starts_with("HTTP/1.1 200"), "got: {del_resp}");
        assert!(del_resp.contains(r#""status":"success""#), "got: {del_resp}");
        assert!(!ollama_model.exists(), "ollama-deleted model file should be removed");

        // Cancel download endpoint responds cleanly even when idle.
        let cancel_req = "POST /api/models/download/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let cancel_resp = http_exchange(addr, cancel_req);
        assert!(cancel_resp.starts_with("HTTP/1.1 200"), "got: {cancel_resp}");
        assert!(cancel_resp.contains(r#""ok":true"#), "got: {cancel_resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        unsafe {
            std::env::remove_var("CIPANION_MODELS_DIR");
        }
        let _ = fs::remove_file(&outside_file);
        let _ = fs::remove_dir_all(&test_dir);
    }

    #[test]
    fn studio_project_folder_manager_and_local_rag_end_to_end() {
        let base_dir = std::env::temp_dir().join(format!(
            "cipanion_rag_test_{}_{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let proj_dir = base_dir.join("sample_project");
        let docs_sub = proj_dir.join("docs");
        let ignored_git = proj_dir.join(".git");
        fs::create_dir_all(&docs_sub).unwrap();
        fs::create_dir_all(&ignored_git).unwrap();

        fs::write(
            proj_dir.join("README.md"),
            "# Geografi Malaysia\n\nKelantan terletak di timur laut Semenanjung Malaysia, bersempadan dengan Thailand di utara dan Terengganu di tenggara. Ibu negeri Kelantan ialah Kota Bharu.\n\n## Ekonomi\n\nEkonomi Kelantan meliputi pertanian, kraftangan batik, dan pelancongan budaya.",
        )
        .unwrap();
        fs::write(
            docs_sub.join("polisi_cuti.md"),
            "# Polisi Cuti Tahunan\n\nPekerja tetap layak mendapat 18 hari cuti tahunan berbayar dan 14 hari cuti sakit setiap tahun.",
        )
        .unwrap();
        fs::write(ignored_git.join("config"), "should_never_be_indexed").unwrap();

        // Verify pure-Rust SHA-256 against official NIST test vector ("abc").
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let store_path = base_dir.join("studio_projects.json");
        let rag = Arc::new(LocalJsonProjectRagStore::open(store_path.clone()).unwrap());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let rag_backend: Arc<dyn StudioProjectRagBackend> = rag;
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                ServerConfig::default(),
                shutdown_srv,
                None,
                Some(rag_backend),
            );
        });
        thread::sleep(std::time::Duration::from_millis(25));

        // 1. Create project linked to local folder.
        let create_body = format!(
            r#"{{"name":"Projek Malaysia","description":"Nota fakta & polisi","system_prompt":"Jawab berdasarkan dokumen projek sahaja.","folder_path":{}}}"#,
            json_string(&proj_dir.to_string_lossy())
        );
        let create_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/projects HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                create_body.len(),
                create_body
            ),
        );
        assert!(create_resp.starts_with("HTTP/1.1 200"), "got: {create_resp}");
        let create_json = parse_json(create_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let proj_id = create_json
            .get("project")
            .and_then(|p| p.get("id"))
            .and_then(JsonValue::as_str)
            .unwrap()
            .to_owned();

        // 2. Sync linked OS folder (should index 2 files, skip .git).
        let sync_body = format!(r#"{{"project_id":{}}}"#, json_string(&proj_id));
        let sync_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/projects/sync HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sync_body.len(),
                sync_body
            ),
        );
        assert!(sync_resp.starts_with("HTTP/1.1 200"), "got: {sync_resp}");
        assert!(sync_resp.contains(r#""ingested_files":2"#), "got: {sync_resp}");
        assert!(!sync_resp.contains("should_never_be_indexed"), "got: {sync_resp}");

        // 3. Re-sync unchanged folder -> deduplicated (0 newly ingested, 2 skipped_unchanged).
        let sync2_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/projects/sync HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sync_body.len(),
                sync_body
            ),
        );
        assert!(sync2_resp.contains(r#""ingested_files":0"#), "got: {sync2_resp}");
        assert!(sync2_resp.contains(r#""skipped_unchanged":2"#), "got: {sync2_resp}");

        // 4. Query RAG for Kelantan geography -> hits README.md with Kota Bharu.
        let q_body = format!(
            r#"{{"project_id":{},"query":"Di mana letaknya Kelantan dan apa ibu negerinya?","limit":3}}"#,
            json_string(&proj_id)
        );
        let q_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/rag/query HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                q_body.len(),
                q_body
            ),
        );
        assert!(q_resp.starts_with("HTTP/1.1 200"), "got: {q_resp}");
        assert!(q_resp.contains("Kota Bharu"), "got: {q_resp}");
        assert!(q_resp.contains("README.md"), "got: {q_resp}");

        // 4b. Unrelated 1-word chitchat with zero lexical overlap skips RAG grounding immediately (`0 ms`).
        let chat_body = format!(
            r#"{{"project_id":{},"query":"malas","limit":3}}"#,
            json_string(&proj_id)
        );
        let chat_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/rag/query HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                chat_body.len(),
                chat_body
            ),
        );
        assert!(chat_resp.starts_with("HTTP/1.1 200"), "got: {chat_resp}");
        assert!(chat_resp.contains(r#""skipped_chitchat":true"#), "got: {chat_resp}");
        assert!(chat_resp.contains(r#""count":0"#), "got: {chat_resp}");

        let banter_body = format!(
            r#"{{"project_id":{},"query":"awak la","limit":3}}"#,
            json_string(&proj_id)
        );
        let banter_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/rag/query HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                banter_body.len(),
                banter_body
            ),
        );
        assert!(banter_resp.starts_with("HTTP/1.1 200"), "got: {banter_resp}");
        assert!(banter_resp.contains(r#""skipped_chitchat":true"#), "got: {banter_resp}");
        assert!(banter_resp.contains(r#""out_of_scope":false"#), "got: {banter_resp}");

        // 5. Manual grounding note ingest + list docs + delete project cleanly.
        let ing_body = format!(
            r##"{{"project_id":{},"filename":"nota_manual.md","content":"# Kod Projek\n\nKod rahsia projek ialah TAPIR-2026."}}"##,
            json_string(&proj_id)
        );
        let ing_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/rag/ingest HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ing_body.len(),
                ing_body
            ),
        );
        assert!(ing_resp.starts_with("HTTP/1.1 200"), "got: {ing_resp}");
        assert!(ing_resp.contains(r#""deduplicated":false"#), "got: {ing_resp}");

        let docs_resp = http_exchange(
            addr,
            &format!(
                "GET /api/studio/rag/docs?project_id={} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                proj_id
            ),
        );
        assert!(docs_resp.contains("nota_manual.md"), "got: {docs_resp}");
        assert!(docs_resp.contains("docs/polisi_cuti.md"), "got: {docs_resp}");

        // 6. Out-of-scope partial-word collision gate: "polisi makan zirafah" hits generic
        //    word "polisi" in polisi_cuti.md, but "makan" and "zirafah" are absent from the
        //    corpus so the corpus-grounding gate rejects the noise rather than citing polisi_cuti.md.
        let oos_body = format!(
            r#"{{"project_id":{},"query":"polisi makan zirafah","limit":3}}"#,
            json_string(&proj_id)
        );
        let oos_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/rag/query HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                oos_body.len(),
                oos_body
            ),
        );
        assert!(oos_resp.starts_with("HTTP/1.1 200"), "got: {oos_resp}");
        assert!(oos_resp.contains(r#""out_of_scope":true"#), "got: {oos_resp}");
        assert!(oos_resp.contains(r#""count":0"#), "got: {oos_resp}");

        let del_body = format!(r#"{{"id":{}}}"#, json_string(&proj_id));
        let del_resp = http_exchange(
            addr,
            &format!(
                "POST /api/studio/projects/delete HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                del_body.len(),
                del_body
            ),
        );
        assert!(del_resp.contains(r#""deleted":true"#), "got: {del_resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn preflight_validator_rejects_unsupported_arch_quant_and_missing_tensors() {
        // 1. Valid synthetic dense model passes preflight cleanly.
        let valid_path = temp_gguf_path("preflight_valid");
        write_synthetic_model(&valid_path, false, true);
        assert!(preflight_validate_gguf(&valid_path).is_ok());
        let _ = fs::remove_file(&valid_path);

        // 2. Non-transformer architecture (e.g. mamba) fails upfront with clear message.
        let mamba_path = temp_gguf_path("preflight_mamba");
        let mut mamba_buf = Vec::new();
        mamba_buf.extend_from_slice(b"GGUF");
        mamba_buf.extend_from_slice(&3u32.to_le_bytes());
        mamba_buf.extend_from_slice(&0u64.to_le_bytes());
        mamba_buf.extend_from_slice(&1u64.to_le_bytes());
        write_kv_str(&mut mamba_buf, "general.architecture", "mamba");
        fs::write(&mamba_path, &mamba_buf).unwrap();
        let err = preflight_validate_gguf(&mamba_path).unwrap_err();
        assert!(matches!(err, RuntimeError::UnsupportedModel(_)));
        assert!(err.to_string().contains("mamba"), "got: {err}");
        let _ = fs::remove_file(&mamba_path);

        // 3. Previously unsupported IQ3_S (21) is now accepted; unsupported raw tensor types (e.g. I64 = 27) fail preflight before allocation.
        let build_dense_test_gguf = |path: &std::path::Path, attn_q_dtype: u32, attn_q_bytes: u64| {
            let mut buf = Vec::new();
            let n_tensors = 11u64;
            let q_kv = 6u64;
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&n_tensors.to_le_bytes());
            buf.extend_from_slice(&q_kv.to_le_bytes());
            write_kv_str(&mut buf, "general.architecture", "llama");
            write_kv_u32(&mut buf, "llama.block_count", 1);
            write_kv_u32(&mut buf, "llama.context_length", 128);
            write_kv_u32(&mut buf, "llama.embedding_length", 256);
            write_kv_u32(&mut buf, "llama.attention.head_count", 4);
            write_kv_u32(&mut buf, "llama.attention.head_count_kv", 4);
            let mut offset = 0u64;
            let tensor_specs: [(&str, [u64; 2], u32, u64); 11] = [
                ("token_embd.weight", [256, 4], 8, 256 * 4 / 32 * 34),
                ("output_norm.weight", [256, 0], 0, 256 * 4),
                ("blk.0.attn_norm.weight", [256, 0], 0, 256 * 4),
                ("blk.0.attn_q.weight", [256, 256], attn_q_dtype, attn_q_bytes),
                ("blk.0.attn_k.weight", [256, 256], 8, 256 * 256 / 32 * 34),
                ("blk.0.attn_v.weight", [256, 256], 8, 256 * 256 / 32 * 34),
                ("blk.0.attn_output.weight", [256, 256], 8, 256 * 256 / 32 * 34),
                ("blk.0.ffn_norm.weight", [256, 0], 0, 256 * 4),
                ("blk.0.ffn_gate.weight", [256, 256], 8, 256 * 256 / 32 * 34),
                ("blk.0.ffn_up.weight", [256, 256], 8, 256 * 256 / 32 * 34),
                ("blk.0.ffn_down.weight", [256, 256], 8, 256 * 256 / 32 * 34),
            ];
            for (name, dims, dtype, size) in &tensor_specs {
                write_gguf_str(&mut buf, name);
                if dims[1] == 0 {
                    buf.extend_from_slice(&1u32.to_le_bytes());
                    buf.extend_from_slice(&dims[0].to_le_bytes());
                } else {
                    buf.extend_from_slice(&2u32.to_le_bytes());
                    buf.extend_from_slice(&dims[0].to_le_bytes());
                    buf.extend_from_slice(&dims[1].to_le_bytes());
                }
                buf.extend_from_slice(&dtype.to_le_bytes());
                buf.extend_from_slice(&offset.to_le_bytes());
                offset = (offset + *size).next_multiple_of(32);
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            buf.resize(buf.len() + offset as usize, 0);
            fs::write(path, &buf).unwrap();
        };

        let quant_path = temp_gguf_path("preflight_iq3s");
        build_dense_test_gguf(&quant_path, 21, 110 * 256); // IQ3_S (110B / 256 elems)
        assert!(preflight_validate_gguf(&quant_path).is_ok());
        let _ = fs::remove_file(&quant_path);

        let unsup_path = temp_gguf_path("preflight_i64");
        build_dense_test_gguf(&unsup_path, 27, 256 * 256 * 8); // I64
        let qerr = preflight_validate_gguf(&unsup_path).unwrap_err();
        assert!(matches!(qerr, RuntimeError::UnsupportedModel(_)));
        assert!(qerr.to_string().contains("I64"), "got: {qerr}");
        let _ = fs::remove_file(&unsup_path);
    }

    fn encode_base64_for_test(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn context_overflow_preserves_generous_reply_budget() {
        let path = temp_gguf_path("ctx_overflow_budget");
        write_synthetic_model(&path, false, true);

        let mut rt = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                context_len: Some(128),
                kv_precision: KvCachePrecision::F16,
                num_threads: 2,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        assert_eq!(rt.max_seq_len(), 128);

        let overflow_prompt = vec![3u32; 200];
        let stats = rt
            .generate_from_tokens(
                &overflow_prompt,
                &GenerationParams {
                    max_tokens: 100,
                    sampling: SamplingParams::greedy(),
                    stop_sequences: Vec::new(),
                    add_bos: Some(false),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();

        assert_eq!(stats.prompt_tokens, 64);
        assert!(stats.generated_tokens >= 1);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn curated_catalog_contains_high_performance_qwen3_embedding_tiers() {
        let mut ids = std::collections::HashSet::new();
        for item in CURATED_MODELS {
            assert!(ids.insert(item.id), "duplicate catalog id {}", item.id);
            assert!(item.size_bytes > 0);
            assert!(item.url.starts_with("https://huggingface.co/"));
        }
        let emb_ids: Vec<&str> = CURATED_MODELS
            .iter()
            .filter(|m| m.category == "embedding")
            .map(|m| m.id)
            .collect();
        assert!(emb_ids.contains(&"embeddinggemma-2"));
        assert!(emb_ids.contains(&"embeddinggemma-300m"));
        assert!(emb_ids.contains(&"qwen3-embedding-0.6b"));
        assert!(emb_ids.contains(&"qwen3-embedding-4b"));
        assert!(emb_ids.contains(&"qwen3-embedding-8b"));
        let all_ids: Vec<&str> = CURATED_MODELS.iter().map(|m| m.id).collect();
        assert!(all_ids.contains(&"gemma4-e2b"));
        assert!(all_ids.contains(&"gemma4-e4b"));
        assert!(all_ids.contains(&"qwen3.5-4b"));
        assert!(all_ids.contains(&"gpt-oss-20b"));
    }

    fn write_kv_u32_array(buf: &mut Vec<u8>, key: &str, items: &[u32]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &v in items {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_kv_bool_array(buf: &mut Vec<u8>, key: &str, items: &[bool]) {
        write_gguf_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &v in items {
            buf.push(u8::from(v));
        }
    }

    fn f32_matrix(rows: usize, cols: usize, seed: f32) -> Vec<u8> {
        let mut vals = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                vals.push((((r * 17 + c * 11) as f32) * 0.07 + seed).sin() * 0.15);
            }
        }
        f32_bytes(&vals)
    }

    fn build_custom_gguf(
        path: &PathBuf,
        arch: &str,
        extra_kv_count: u64,
        write_extra_kvs: impl FnOnce(&mut Vec<u8>),
        tensors: &[(String, Vec<u64>, GgmlType, Vec<u8>)],
    ) {
        let vocab = [
            "<unk>",
            "<s>",
            "</s>",
            "a",
            "b",
            "c",
            "d",
            "\u{2581}",
        ];
        let scores = vec![0.0, 0.0, 0.0, -1.0, -1.1, -1.2, -1.3, -1.4];
        let token_types = vec![2, 3, 3, 1, 1, 1, 1, 1];
        let alignment = 32usize;
        let kv_count = 9 + extra_kv_count;

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        write_kv_str(&mut buf, "general.architecture", arch);
        write_kv_str(&mut buf, "general.name", &format!("Cipanion-Test-{arch}"));
        write_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        write_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab);
        write_kv_f32_array(&mut buf, "tokenizer.ggml.scores", &scores);
        write_kv_i32_array(&mut buf, "tokenizer.ggml.token_type", &token_types);
        write_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        write_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        write_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", true);
        write_extra_kvs(&mut buf);

        let mut data_section = Vec::new();
        let mut rel_offsets = Vec::with_capacity(tensors.len());
        for (_, _, _, payload) in tensors {
            let aligned = data_section.len().next_multiple_of(alignment);
            data_section.resize(aligned, 0);
            rel_offsets.push(data_section.len() as u64);
            data_section.extend_from_slice(payload);
        }
        for ((name, dims, ty, _), rel_off) in tensors.iter().zip(rel_offsets.iter()) {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }
        let aligned_hdr = buf.len().next_multiple_of(alignment);
        buf.resize(aligned_hdr, 0);
        buf.extend_from_slice(&data_section);
        fs::write(path, &buf).unwrap();
    }

    #[test]
    fn nextgen_engine_1_llama4_irope_and_weight_before_ffn_moe_works() {
        let path = temp_gguf_path("engine_llama4");
        let hidden = 32usize;
        let ffn = 32usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let kv_dim = (hidden / n_heads) * n_kv;
        let vocab = 8usize;
        let n_experts = 4usize;
        let ones = f32_bytes(&vec![1.0f32; hidden]);
        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.1),
        )];
        for l in 0..4usize {
            let s = (l + 1) as f32 * 0.2;
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones.clone()));
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s)));
            tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.1)));
            tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.2)));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.3)));
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones.clone()));
            tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, s + 0.4)));
            tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.5)));
            tensors.push((format!("blk.{l}.ffn_up_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.6)));
            tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![ffn as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn, s + 0.7)));
            tensors.push((format!("blk.{l}.ffn_gate_shexp.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.8)));
            tensors.push((format!("blk.{l}.ffn_up_shexp.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.9)));
            tensors.push((format!("blk.{l}.ffn_down_shexp.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 1.0)));
        }
        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones));

        build_custom_gguf(
            &path,
            "llama4",
            12,
            |buf| {
                write_kv_u32(buf, "llama4.block_count", 4);
                write_kv_u32(buf, "llama4.context_length", 64);
                write_kv_u32(buf, "llama4.embedding_length", hidden as u32);
                write_kv_u32(buf, "llama4.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "llama4.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "llama4.feed_forward_length", ffn as u32);
                write_kv_u32(buf, "llama4.expert_count", n_experts as u32);
                write_kv_u32(buf, "llama4.expert_used_count", 1);
                write_kv_u32(buf, "llama4.attention.sliding_window", 16);
                write_kv_f32(buf, "llama4.attention.temperature_scale", 0.1);
                write_kv_u32(buf, "llama4.attention.temperature_length", 16);
                write_kv_f32(buf, "llama4.attention.layer_norm_rms_epsilon", 1e-5);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        assert!(rt.arch().layer_uses_rope(0));
        assert!(!rt.arch().layer_uses_rope(3));
        let stats = rt
            .generate(
                "hello world",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(stats.generated_tokens >= 1);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn nextgen_engine_2_openai_gpt_oss_sinks_and_swiglu_oai_moe_works() {
        let path = temp_gguf_path("engine_gpt_oss");
        let hidden = 32usize;
        let ffn = 32usize;
        let n_heads = 4usize;
        let n_kv = 2usize;
        let kv_dim = (hidden / n_heads) * n_kv;
        let vocab = 8usize;
        let n_experts = 4usize;
        let ones = f32_bytes(&vec![1.0f32; hidden]);
        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.2),
        )];
        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.25;
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones.clone()));
            tensors.push((format!("blk.{l}.attn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones.clone()));
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s)));
            tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.1)));
            tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.2)));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.3)));
            tensors.push((format!("blk.{l}.attn_output.bias"), vec![hidden as u64], GgmlType::F32, f32_bytes(&vec![0.02f32; hidden])));
            tensors.push((format!("blk.{l}.attn_sinks.weight"), vec![n_heads as u64], GgmlType::F32, f32_bytes(&[0.5, -0.2, 0.1, 0.3])));
            tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, s + 0.4)));
            tensors.push((format!("blk.{l}.ffn_gate_inp.bias"), vec![n_experts as u64], GgmlType::F32, f32_bytes(&[0.1, -0.1, 0.05, 0.0])));
            tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.5)));
            tensors.push((format!("blk.{l}.ffn_gate_exps.bias"), vec![ffn as u64, n_experts as u64], GgmlType::F32, f32_bytes(&vec![0.01f32; n_experts * ffn])));
            tensors.push((format!("blk.{l}.ffn_up_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.6)));
            tensors.push((format!("blk.{l}.ffn_up_exps.bias"), vec![ffn as u64, n_experts as u64], GgmlType::F32, f32_bytes(&vec![0.02f32; n_experts * ffn])));
            tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![ffn as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn, s + 0.7)));
            tensors.push((format!("blk.{l}.ffn_down_exps.bias"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_bytes(&vec![-0.01f32; n_experts * hidden])));
        }
        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones));
        tensors.push(("output.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.9)));

        build_custom_gguf(
            &path,
            "gpt-oss",
            10,
            |buf| {
                write_kv_u32(buf, "gpt-oss.block_count", 2);
                write_kv_u32(buf, "gpt-oss.context_length", 64);
                write_kv_u32(buf, "gpt-oss.embedding_length", hidden as u32);
                write_kv_u32(buf, "gpt-oss.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "gpt-oss.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "gpt-oss.expert_feed_forward_length", ffn as u32);
                write_kv_u32(buf, "gpt-oss.expert_count", n_experts as u32);
                write_kv_u32(buf, "gpt-oss.expert_used_count", 2);
                write_kv_u32(buf, "gpt-oss.attention.sliding_window", 16);
                write_kv_f32(buf, "gpt-oss.attention.layer_norm_rms_epsilon", 1e-5);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        let stats = rt
            .generate(
                "hello rust",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(stats.generated_tokens >= 1);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn nextgen_engine_3_gemma4_ple_dual_moe_and_embeddinggemma2_bidirectional_work() {
        // Part A: Gemma 4 with per-layer head_count_kv, dual key_length, shared KV layer, PLE, dual-branch MoE & layer_output_scale.
        let path_g4 = temp_gguf_path("engine_gemma4");
        let hidden = 32usize;
        let ple_dim = 16usize;
        let ffn = 32usize;
        let n_heads = 2usize;
        let vocab = 8usize;
        let n_experts = 4usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        let ones_ple = f32_bytes(&vec![1.0f32; ple_dim]);
        let mut tensors = vec![
            ("token_embd.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.1)),
            ("per_layer_token_embd.weight".to_owned(), vec![(ple_dim * 3) as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, ple_dim * 3, 0.2)),
            ("per_layer_model_proj.weight".to_owned(), vec![hidden as u64, (ple_dim * 3) as u64], GgmlType::F32, f32_matrix(ple_dim * 3, hidden, 0.3)),
            ("per_layer_proj_norm.weight".to_owned(), vec![ple_dim as u64], GgmlType::F32, ones_ple),
        ];
        // Layer 0 (SWA, hd=8, kv=2, own KV), Layer 1 (Global, hd=16, kv=1, own KV, no wv -> uses wk), Layer 2 (SWA, hd=8, kv=2, shared KV from layer 0)
        for l in 0..3usize {
            let is_swa = l != 1;
            let hd = if is_swa { 8usize } else { 16usize };
            let n_kv = if is_swa { 2usize } else { 1usize };
            let q_dim = n_heads * hd;
            let kv_dim = n_kv * hd;
            let s = (l + 1) as f32 * 0.2;
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, q_dim as u64], GgmlType::F32, f32_matrix(q_dim, hidden, s)));
            tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])));
            if l < 2 {
                tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.1)));
                tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])));
                if l == 0 {
                    tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.2)));
                }
            }
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![q_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, q_dim, s + 0.3)));
            tensors.push((format!("blk.{l}.attn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.4)));
            tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.5)));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.6)));
            tensors.push((format!("blk.{l}.ffn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            if l == 1 {
                // Dual-branch MoE on layer 1
                tensors.push((format!("blk.{l}.pre_ffw_norm_2.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
                tensors.push((format!("blk.{l}.post_ffw_norm_1.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
                tensors.push((format!("blk.{l}.post_ffw_norm_2.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
                tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, s + 0.7)));
                tensors.push((format!("blk.{l}.ffn_gate_inp.scale"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
                tensors.push((format!("blk.{l}.ffn_gate_up_exps.weight"), vec![hidden as u64, (2 * ffn) as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * 2 * ffn, hidden, s + 0.8)));
                tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![ffn as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn, s + 0.9)));
            }
            tensors.push((format!("blk.{l}.inp_gate.weight"), vec![hidden as u64, ple_dim as u64], GgmlType::F32, f32_matrix(ple_dim, hidden, s + 1.0)));
            tensors.push((format!("blk.{l}.proj.weight"), vec![ple_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ple_dim, s + 1.1)));
            tensors.push((format!("blk.{l}.post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.layer_output_scale.weight"), vec![1], GgmlType::F32, f32_bytes(&[0.95f32])));
        }
        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));

        build_custom_gguf(
            &path_g4,
            "gemma4",
            17,
            |buf| {
                write_kv_u32(buf, "gemma4.block_count", 3);
                write_kv_u32(buf, "gemma4.context_length", 64);
                write_kv_u32(buf, "gemma4.embedding_length", hidden as u32);
                write_kv_u32(buf, "gemma4.embedding_length_per_layer_input", ple_dim as u32);
                write_kv_u32(buf, "gemma4.attention.head_count", n_heads as u32);
                write_kv_u32_array(buf, "gemma4.attention.head_count_kv", &[2, 1, 2]);
                write_kv_bool_array(buf, "gemma4.attention.sliding_window_pattern", &[true, false, true]);
                write_kv_u32(buf, "gemma4.attention.sliding_window", 16);
                write_kv_u32(buf, "gemma4.attention.shared_kv_layers", 1);
                write_kv_u32(buf, "gemma4.attention.key_length", 16);
                write_kv_u32(buf, "gemma4.attention.key_length_swa", 8);
                write_kv_u32(buf, "gemma4.feed_forward_length", ffn as u32);
                write_kv_u32(buf, "gemma4.expert_count", n_experts as u32);
                write_kv_u32(buf, "gemma4.expert_used_count", 2);
                write_kv_f32(buf, "gemma4.rope.freq_base", 1_000_000.0);
                write_kv_f32(buf, "gemma4.rope.freq_base_swa", 10_000.0);
                write_kv_f32(buf, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &tensors,
        );

        preflight_validate_gguf(&path_g4).unwrap();
        let mut rt_g4 = CipanionRuntime::open(&path_g4, RuntimeConfig::default()).unwrap();
        assert_eq!(rt_g4.arch().kv_source_layer(2), 0);
        let stats = rt_g4
            .generate(
                "hello cipanion",
                &GenerationParams {
                    max_tokens: 3,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(stats.generated_tokens >= 1);
        let _ = fs::remove_file(&path_g4);

        // Part B: EmbeddingGemma 2 bidirectional attention + PLE (without per_layer_token_embd) + `[32 -> 48]` output.weight projection + mean pooling.
        let path_eg2 = temp_gguf_path("engine_gemma_embedding2");
        let out_dim = 48usize;
        let mut eg_tensors = vec![
            ("token_embd.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.15)),
            ("per_layer_model_proj.weight".to_owned(), vec![hidden as u64, (ple_dim * 2) as u64], GgmlType::F32, f32_matrix(ple_dim * 2, hidden, 0.25)),
            ("per_layer_proj_norm.weight".to_owned(), vec![ple_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; ple_dim])),
        ];
        for l in 0..2usize {
            let hd = 16usize;
            let q_dim = n_heads * hd;
            let kv_dim = hd;
            let s = (l + 1) as f32 * 0.3;
            eg_tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            eg_tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, q_dim as u64], GgmlType::F32, f32_matrix(q_dim, hidden, s)));
            eg_tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])));
            eg_tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.1)));
            eg_tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])));
            eg_tensors.push((format!("blk.{l}.attn_output.weight"), vec![q_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, q_dim, s + 0.2)));
            eg_tensors.push((format!("blk.{l}.attn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            eg_tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            eg_tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.3)));
            eg_tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.4)));
            eg_tensors.push((format!("blk.{l}.ffn_down.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.5)));
            eg_tensors.push((format!("blk.{l}.ffn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            eg_tensors.push((format!("blk.{l}.inp_gate.weight"), vec![hidden as u64, ple_dim as u64], GgmlType::F32, f32_matrix(ple_dim, hidden, s + 0.6)));
            eg_tensors.push((format!("blk.{l}.proj.weight"), vec![ple_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ple_dim, s + 0.7)));
            eg_tensors.push((format!("blk.{l}.post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        }
        eg_tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h));
        eg_tensors.push(("output.weight".to_owned(), vec![hidden as u64, out_dim as u64], GgmlType::F32, f32_matrix(out_dim, hidden, 0.8)));

        build_custom_gguf(
            &path_eg2,
            "gemma-embedding2",
            12,
            |buf| {
                write_kv_u32(buf, "gemma-embedding2.block_count", 2);
                write_kv_u32(buf, "gemma-embedding2.context_length", 64);
                write_kv_u32(buf, "gemma-embedding2.embedding_length", hidden as u32);
                write_kv_u32(buf, "gemma-embedding2.embedding_length_per_layer_input", ple_dim as u32);
                write_kv_u32(buf, "gemma-embedding2.embedding_length_out", out_dim as u32);
                write_kv_u32(buf, "gemma-embedding2.attention.head_count", n_heads as u32);
                write_kv_u32_array(buf, "gemma-embedding2.attention.head_count_kv", &[1, 1]);
                write_kv_u32(buf, "gemma-embedding2.attention.key_length", 16);
                write_kv_u32(buf, "gemma-embedding2.feed_forward_length", ffn as u32);
                write_kv_bool(buf, "gemma-embedding2.attention.causal", false);
                write_kv_u32(buf, "gemma-embedding2.pooling_type", 1);
                write_kv_f32(buf, "gemma-embedding2.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &eg_tensors,
        );

        preflight_validate_gguf(&path_eg2).unwrap();
        let mut rt_eg2 = CipanionRuntime::open(&path_eg2, RuntimeConfig::default()).unwrap();
        let (emb_a, n_a) = rt_eg2.embed("a b").unwrap();
        let (emb_b, n_b) = rt_eg2.embed("c d").unwrap();
        let (emb_c, n_c) = rt_eg2.embed("a c b d").unwrap();
        assert_eq!(emb_a.len(), out_dim);
        assert!(n_a >= 2);
        let norm_a: f32 = emb_a.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_a - 1.0).abs() < 1e-4, "expected unit L2 norm, got {norm_a}");
        assert_ne!(emb_a, emb_b);

        // Verify packed multi-chunk `embed_batch` parity with isolated single `embed` passes.
        let batch_out = rt_eg2.embed_batch(&["a b", "c d", "a c b d"]).unwrap();
        assert_eq!(batch_out.len(), 3);
        let singles = [(&emb_a, n_a), (&emb_b, n_b), (&emb_c, n_c)];
        for (idx, ((bvec, btoks), (svec, stoks))) in batch_out.iter().zip(singles.iter()).enumerate() {
            assert_eq!(btoks, stoks, "token count mismatch at batch index {idx}");
            assert_eq!(bvec.len(), svec.len());
            let mut dot = 0.0f32;
            let mut max_diff = 0.0f32;
            for (&bv, &sv) in bvec.iter().zip(svec.iter()) {
                assert!(bv.is_finite(), "non-finite batch embedding at index {idx}");
                dot += bv * sv;
                max_diff = max_diff.max((bv - sv).abs());
            }
            assert!(dot >= 0.9999, "cosine parity too low at index {idx}: {dot}");
            assert!(max_diff < 1e-4, "max abs diff too high at index {idx}: {max_diff}");
        }
        let _ = fs::remove_file(&path_eg2);
    }

    #[test]
    fn nextgen_engine_4_deepseek2_native_absorbed_mla_and_moe_works() {
        let path = temp_gguf_path("engine_deepseek2");
        let hidden = 32usize;
        let ffn = 32usize;
        let n_heads = 2usize;
        let q_rank = 16usize;
        let kv_rank = 12usize;
        let n_rot = 4usize;
        let n_nope = 8usize;
        let n_k_mla = n_nope + n_rot; // 12
        let n_v_mla = 8usize;
        let vocab = 8usize;
        let n_experts = 4usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.1),
        )];
        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.2;
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.attn_q_a.weight"), vec![hidden as u64, q_rank as u64], GgmlType::F32, f32_matrix(q_rank, hidden, s)));
            tensors.push((format!("blk.{l}.attn_q_a_norm.weight"), vec![q_rank as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; q_rank])));
            tensors.push((format!("blk.{l}.attn_q_b.weight"), vec![q_rank as u64, (n_heads * n_k_mla) as u64], GgmlType::F32, f32_matrix(n_heads * n_k_mla, q_rank, s + 0.1)));
            tensors.push((format!("blk.{l}.attn_kv_a_mqa.weight"), vec![hidden as u64, (kv_rank + n_rot) as u64], GgmlType::F32, f32_matrix(kv_rank + n_rot, hidden, s + 0.2)));
            tensors.push((format!("blk.{l}.attn_kv_a_norm.weight"), vec![kv_rank as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; kv_rank])));
            tensors.push((format!("blk.{l}.attn_k_b.weight"), vec![n_nope as u64, kv_rank as u64, n_heads as u64], GgmlType::F32, f32_matrix(n_heads * kv_rank, n_nope, s + 0.3)));
            tensors.push((format!("blk.{l}.attn_v_b.weight"), vec![kv_rank as u64, n_v_mla as u64, n_heads as u64], GgmlType::F32, f32_matrix(n_heads * n_v_mla, kv_rank, s + 0.4)));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![(n_heads * n_v_mla) as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, n_heads * n_v_mla, s + 0.5)));
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            if l == 0 {
                tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.6)));
                tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.7)));
                tensors.push((format!("blk.{l}.ffn_down.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.8)));
            } else {
                tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, s + 0.6)));
                tensors.push((format!("blk.{l}.exp_probs_b.bias"), vec![n_experts as u64], GgmlType::F32, f32_bytes(&[0.1, -0.05, 0.02, 0.0])));
                tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.7)));
                tensors.push((format!("blk.{l}.ffn_up_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.8)));
                tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![ffn as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn, s + 0.9)));
                tensors.push((format!("blk.{l}.ffn_gate_shexp.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 1.0)));
                tensors.push((format!("blk.{l}.ffn_up_shexp.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 1.1)));
                tensors.push((format!("blk.{l}.ffn_down_shexp.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 1.2)));
            }
        }
        // Appended MTP/NextN block 2 (>= block_count) — must be cleanly ignored during normal generation!
        tensors.push(("blk.2.nextn.enorm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h));

        build_custom_gguf(
            &path,
            "deepseek2",
            17,
            |buf| {
                write_kv_u32(buf, "deepseek2.block_count", 2);
                write_kv_u32(buf, "deepseek2.context_length", 64);
                write_kv_u32(buf, "deepseek2.embedding_length", hidden as u32);
                write_kv_u32(buf, "deepseek2.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "deepseek2.attention.q_lora_rank", q_rank as u32);
                write_kv_u32(buf, "deepseek2.attention.kv_lora_rank", kv_rank as u32);
                write_kv_u32(buf, "deepseek2.attention.key_length_mla", n_k_mla as u32);
                write_kv_u32(buf, "deepseek2.attention.value_length_mla", n_v_mla as u32);
                write_kv_u32(buf, "deepseek2.rope.dimension_count", n_rot as u32);
                write_kv_str(buf, "deepseek2.rope.scaling.type", "yarn");
                write_kv_f32(buf, "deepseek2.rope.scaling.factor", 4.0);
                write_kv_f32(buf, "deepseek2.rope.scaling.yarn_log_multiplier", 0.1);
                write_kv_u32(buf, "deepseek2.leading_dense_block_count", 1);
                write_kv_u32(buf, "deepseek2.expert_count", n_experts as u32);
                write_kv_u32(buf, "deepseek2.expert_used_count", 2);
                write_kv_u32(buf, "deepseek2.expert_gating_func", 2);
                write_kv_f32(buf, "deepseek2.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        let stats = rt
            .generate(
                "hello world",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(stats.generated_tokens >= 1);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn nextgen_engine_5_qwen35_gated_deltanet_and_gated_full_attn_moe_works() {
        let path = temp_gguf_path("engine_qwen35moe");
        let hidden = 32usize;
        let ffn = 32usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 16usize;
        let q_dim = n_heads * head_dim; // 32
        let kv_dim = n_kv * head_dim; // 16
        let ssm_state = 8usize;
        let ssm_k_heads = 2usize;
        let ssm_v_heads = 4usize;
        let ssm_key_dim = ssm_state * ssm_k_heads; // 16
        let ssm_val_dim = ssm_state * ssm_v_heads; // 32
        let conv_dim = 2 * ssm_key_dim + ssm_val_dim; // 64
        let d_conv = 4usize;
        let n_experts = 4usize;
        let vocab = 8usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.1),
        )];
        // Layer 0: Gated DeltaNet recurrent layer + MoE + sigmoid-gated shared expert
        tensors.push(("blk.0.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.0.attn_post_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.0.attn_qkv_gate.weight".to_owned(), vec![hidden as u64, (conv_dim + ssm_val_dim) as u64], GgmlType::F32, f32_matrix(conv_dim + ssm_val_dim, hidden, 0.2)));
        tensors.push(("blk.0.ssm_conv1d.weight".to_owned(), vec![d_conv as u64, conv_dim as u64], GgmlType::F32, f32_matrix(conv_dim, d_conv, 0.3)));
        tensors.push(("blk.0.ssm_dt.bias".to_owned(), vec![ssm_v_heads as u64], GgmlType::F32, f32_bytes(&vec![0.1f32; ssm_v_heads])));
        tensors.push(("blk.0.ssm_a".to_owned(), vec![ssm_v_heads as u64], GgmlType::F32, f32_bytes(&vec![-0.5f32; ssm_v_heads])));
        tensors.push(("blk.0.ssm_beta_alpha.weight".to_owned(), vec![hidden as u64, (2 * ssm_v_heads) as u64], GgmlType::F32, f32_matrix(2 * ssm_v_heads, hidden, 0.4)));
        tensors.push(("blk.0.ssm_norm.weight".to_owned(), vec![ssm_state as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; ssm_state])));
        tensors.push(("blk.0.ssm_out.weight".to_owned(), vec![ssm_val_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ssm_val_dim, 0.5)));

        // Layer 1: Gated Full Attention (`wq` outputs `2 * q_dim` = [Q, gate]) + QK-Norm
        tensors.push(("blk.1.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.1.attn_post_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.1.attn_q.weight".to_owned(), vec![hidden as u64, (2 * q_dim) as u64], GgmlType::F32, f32_matrix(2 * q_dim, hidden, 0.6)));
        tensors.push(("blk.1.attn_k.weight".to_owned(), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, 0.7)));
        tensors.push(("blk.1.attn_v.weight".to_owned(), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, 0.8)));
        tensors.push(("blk.1.attn_q_norm.weight".to_owned(), vec![head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; head_dim])));
        tensors.push(("blk.1.attn_k_norm.weight".to_owned(), vec![head_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; head_dim])));
        tensors.push(("blk.1.attn_output.weight".to_owned(), vec![q_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, q_dim, 0.9)));

        // Both layers use MoE + sigmoid-gated shared expert
        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.4;
            tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, s)));
            tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.1)));
            tensors.push((format!("blk.{l}.ffn_up_exps.weight"), vec![hidden as u64, ffn as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn, hidden, s + 0.2)));
            tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![ffn as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn, s + 0.3)));
            tensors.push((format!("blk.{l}.ffn_gate_inp_shexp.weight"), vec![hidden as u64], GgmlType::F32, f32_bytes(&vec![0.05f32; hidden])));
            tensors.push((format!("blk.{l}.ffn_gate_shexp.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.4)));
            tensors.push((format!("blk.{l}.ffn_up_shexp.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.5)));
            tensors.push((format!("blk.{l}.ffn_down_shexp.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.6)));
        }
        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h));

        build_custom_gguf(
            &path,
            "qwen35moe",
            15,
            |buf| {
                write_kv_u32(buf, "qwen35moe.block_count", 2);
                write_kv_u32(buf, "qwen35moe.context_length", 64);
                write_kv_u32(buf, "qwen35moe.embedding_length", hidden as u32);
                write_kv_u32(buf, "qwen35moe.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "qwen35moe.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "qwen35moe.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "qwen35moe.full_attention_interval", 2);
                write_kv_u32(buf, "qwen35moe.ssm.conv_kernel", d_conv as u32);
                write_kv_u32(buf, "qwen35moe.ssm.inner_size", ssm_val_dim as u32);
                write_kv_u32(buf, "qwen35moe.ssm.state_size", ssm_state as u32);
                write_kv_u32(buf, "qwen35moe.ssm.time_step_rank", ssm_v_heads as u32);
                write_kv_u32(buf, "qwen35moe.ssm.group_count", ssm_k_heads as u32);
                write_kv_u32(buf, "qwen35moe.expert_count", n_experts as u32);
                write_kv_u32(buf, "qwen35moe.expert_used_count", 2);
                write_kv_f32(buf, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        assert!(rt.arch().is_recurrent_layer(0));
        assert!(!rt.arch().is_recurrent_layer(1));
        let stats1 = rt
            .generate(
                "hello cipanion",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(stats1.generated_tokens >= 1);
        // Resetting cache must reproduce identical greedy tokens (verifying recurrent state reset!).
        rt.clear_kv_cache();
        let stats2 = rt
            .generate(
                "hello cipanion",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(stats1.text, stats2.text);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn qwen35_dense_gpu_resident_matches_cpu_prefill_and_decode_parity() {
        let path = temp_gguf_path("qwen35_dense_gpu_resident");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 16usize;
        let q_dim = n_heads * head_dim; // 32
        let kv_dim = n_kv * head_dim; // 16
        let ssm_state = 8usize;
        let ssm_k_heads = 2usize;
        let ssm_v_heads = 4usize;
        let ssm_key_dim = ssm_state * ssm_k_heads; // 16
        let ssm_val_dim = ssm_state * ssm_v_heads; // 32
        let conv_dim = 2 * ssm_key_dim + ssm_val_dim; // 64
        let d_conv = 4usize;
        let vocab = 12usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.08),
        )];
        // Layer 0: Gated DeltaNet recurrent layer + dense SwiGLU FFN (AttnPostNorm as Pre-FFN norm)
        tensors.push((
            "blk.0.attn_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.0.attn_post_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.0.attn_qkv_gate.weight".to_owned(),
            vec![hidden as u64, (conv_dim + ssm_val_dim) as u64],
            GgmlType::F32,
            f32_matrix(conv_dim + ssm_val_dim, hidden, 0.12),
        ));
        tensors.push((
            "blk.0.ssm_conv1d.weight".to_owned(),
            vec![d_conv as u64, conv_dim as u64],
            GgmlType::F32,
            f32_matrix(conv_dim, d_conv, 0.18),
        ));
        tensors.push((
            "blk.0.ssm_dt.bias".to_owned(),
            vec![ssm_v_heads as u64],
            GgmlType::F32,
            f32_bytes(&vec![0.1f32; ssm_v_heads]),
        ));
        tensors.push((
            "blk.0.ssm_a".to_owned(),
            vec![ssm_v_heads as u64],
            GgmlType::F32,
            f32_bytes(&vec![-0.45f32; ssm_v_heads]),
        ));
        tensors.push((
            "blk.0.ssm_beta_alpha.weight".to_owned(),
            vec![hidden as u64, (2 * ssm_v_heads) as u64],
            GgmlType::F32,
            f32_matrix(2 * ssm_v_heads, hidden, 0.25),
        ));
        tensors.push((
            "blk.0.ssm_norm.weight".to_owned(),
            vec![ssm_state as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; ssm_state]),
        ));
        tensors.push((
            "blk.0.ssm_out.weight".to_owned(),
            vec![ssm_val_dim as u64, hidden as u64],
            GgmlType::F32,
            f32_matrix(hidden, ssm_val_dim, 0.22),
        ));

        // Layer 1: Gated Full Attention (`wq` outputs `2 * q_dim` = [Q, gate]) + QK-Norm + dense FFN
        tensors.push((
            "blk.1.attn_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.1.attn_post_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.1.attn_q.weight".to_owned(),
            vec![hidden as u64, (2 * q_dim) as u64],
            GgmlType::F32,
            f32_matrix(2 * q_dim, hidden, 0.16),
        ));
        tensors.push((
            "blk.1.attn_k.weight".to_owned(),
            vec![hidden as u64, kv_dim as u64],
            GgmlType::F32,
            f32_matrix(kv_dim, hidden, 0.21),
        ));
        tensors.push((
            "blk.1.attn_v.weight".to_owned(),
            vec![hidden as u64, kv_dim as u64],
            GgmlType::F32,
            f32_matrix(kv_dim, hidden, 0.27),
        ));
        tensors.push((
            "blk.1.attn_q_norm.weight".to_owned(),
            vec![head_dim as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; head_dim]),
        ));
        tensors.push((
            "blk.1.attn_k_norm.weight".to_owned(),
            vec![head_dim as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; head_dim]),
        ));
        tensors.push((
            "blk.1.attn_output.weight".to_owned(),
            vec![q_dim as u64, hidden as u64],
            GgmlType::F32,
            f32_matrix(hidden, q_dim, 0.31),
        ));

        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.14;
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::F32,
                f32_matrix(ffn, hidden, s),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::F32,
                f32_matrix(ffn, hidden, s + 0.05),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![ffn as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, ffn, s + 0.09),
            ));
        }
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h,
        ));

        build_custom_gguf(
            &path,
            "qwen35",
            13,
            |buf| {
                write_kv_u32(buf, "qwen35.block_count", 2);
                write_kv_u32(buf, "qwen35.context_length", 64);
                write_kv_u32(buf, "qwen35.embedding_length", hidden as u32);
                write_kv_u32(buf, "qwen35.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "qwen35.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "qwen35.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "qwen35.full_attention_interval", 2);
                write_kv_u32(buf, "qwen35.ssm.conv_kernel", d_conv as u32);
                write_kv_u32(buf, "qwen35.ssm.inner_size", ssm_val_dim as u32);
                write_kv_u32(buf, "qwen35.ssm.state_size", ssm_state as u32);
                write_kv_u32(buf, "qwen35.ssm.time_step_rank", ssm_v_heads as u32);
                write_kv_u32(buf, "qwen35.ssm.group_count", ssm_k_heads as u32);
                write_kv_f32(buf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut gpu_rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        if gpu_rt.gpu_resident_status() == "no-cuda" {
            let _ = fs::remove_file(&path);
            return;
        }
        assert_eq!(
            gpu_rt.gpu_resident_status(),
            "active",
            "Dense Qwen 3.5 should activate zero-sync GPU-resident path on CUDA"
        );
        assert!(
            gpu_rt.prefers_direct_gpu_resident(),
            "Qwen 3.5 GPU-resident runtime should route directly instead of continuous-batch fallback"
        );
        // Only Layer 1 (Full Attention) should allocate GPU KV-cache (`64 * 1 * 16 * 2 * 2 = 4096` B);
        // Layer 0 (Gated DeltaNet) must allocate 0 KV bytes.
        assert_eq!(gpu_rt.kv_cache_bytes(), 4096);
        let mut cpu_rt = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        assert_eq!(cpu_rt.gpu_resident_status(), "no-cuda");

        fn compare_logits(label: &str, gpu: &[f32], cpu: &[f32]) {
            assert_eq!(gpu.len(), cpu.len());
            let mut dot = 0.0f64;
            let mut norm_g = 0.0f64;
            let mut norm_c = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&g, &c) in gpu.iter().zip(cpu.iter()) {
                assert!(g.is_finite(), "{label}: GPU logit is not finite: {g}");
                assert!(c.is_finite(), "{label}: CPU logit is not finite: {c}");
                dot += (g as f64) * (c as f64);
                norm_g += (g as f64) * (g as f64);
                norm_c += (c as f64) * (c as f64);
                max_abs = max_abs.max((g - c).abs());
            }
            let cos = dot / (norm_g.sqrt() * norm_c.sqrt()).max(1e-12);
            eprintln!("[qwen35_gpu_parity] {label}: cos={cos:.6}, max_abs={max_abs:.6}");
            assert!(
                cos > 0.9995,
                "{label}: cosine similarity {cos} <= 0.9995"
            );
            assert!(max_abs < 5e-3, "{label}: max_abs {max_abs} >= 5e-3");
        }

        let prompt = [1u32, 3, 5, 7];
        let decode_toks = [2u32, 6, 9];

        // Prefill + 3 decode steps
        gpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        cpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        let mut run1_gpu = Vec::new();
        compare_logits("prefill_4", gpu_rt.last_logits(), cpu_rt.last_logits());
        run1_gpu.push(gpu_rt.last_logits().to_vec());

        for (i, &tok) in decode_toks.iter().enumerate() {
            let pos = prompt.len() + i;
            gpu_rt.forward_token(tok, pos, true).unwrap();
            cpu_rt.forward_token(tok, pos, true).unwrap();
            compare_logits(
                &format!("decode_{i}"),
                gpu_rt.last_logits(),
                cpu_rt.last_logits(),
            );
            run1_gpu.push(gpu_rt.last_logits().to_vec());
        }
        let (graph_caps, graph_launches) = gpu_rt.cuda_graph_stats();
        assert!(
            graph_caps >= 1 && graph_launches >= 3,
            "Expected Qwen 3.5 Dense DeltaNet+Attention full CUDA Graph capture & replay (caps={graph_caps}, launches={graph_launches})"
        );

        // Clear cache + GPU recurrent state and verify deterministic reset replay
        gpu_rt.clear_kv_cache();
        cpu_rt.clear_kv_cache();
        gpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        cpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        let max_reset_prefill: f32 = gpu_rt
            .last_logits()
            .iter()
            .zip(run1_gpu[0].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_reset_prefill < 1e-5,
            "GPU recurrent state reset prefill drift: {max_reset_prefill}"
        );
        for (i, &tok) in decode_toks.iter().enumerate() {
            let pos = prompt.len() + i;
            gpu_rt.forward_token(tok, pos, true).unwrap();
            let max_reset_dec: f32 = gpu_rt
                .last_logits()
                .iter()
                .zip(run1_gpu[i + 1].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                max_reset_dec < 1e-5,
                "GPU recurrent state reset decode_{i} drift: {max_reset_dec}"
            );
        }

        // Verify multi-turn recurrent prefix continuation + divergent prompt reset via generate_from_tokens
        gpu_rt.clear_kv_cache();
        cpu_rt.clear_kv_cache();
        let gen_params = GenerationParams {
            max_tokens: 2,
            sampling: SamplingParams::greedy(),
            ..GenerationParams::default()
        };
        let mut turn1_gpu_toks = Vec::new();
        let st1_gpu = gpu_rt
            .generate_from_tokens(&prompt, &gen_params, |ev| {
                turn1_gpu_toks.push(ev.id);
                true
            })
            .unwrap();
        let mut turn1_cpu_toks = Vec::new();
        let st1_cpu = cpu_rt
            .generate_from_tokens(&prompt, &gen_params, |ev| {
                turn1_cpu_toks.push(ev.id);
                true
            })
            .unwrap();
        assert_eq!(st1_gpu.prefix_cache_tokens, 0);
        assert_eq!(st1_cpu.prefix_cache_tokens, 0);
        assert_eq!(turn1_gpu_toks, turn1_cpu_toks);
        assert_eq!(gpu_rt.cached_token_count(), prompt.len() + 1);

        let mut turn2_prompt = prompt.to_vec();
        turn2_prompt.push(turn1_gpu_toks[0]);
        turn2_prompt.extend_from_slice(&[2, 6]);
        let mut turn2_gpu_toks = Vec::new();
        let st2_gpu = gpu_rt
            .generate_from_tokens(&turn2_prompt, &gen_params, |ev| {
                turn2_gpu_toks.push(ev.id);
                true
            })
            .unwrap();
        let mut turn2_cpu_toks = Vec::new();
        let st2_cpu = cpu_rt
            .generate_from_tokens(&turn2_prompt, &gen_params, |ev| {
                turn2_cpu_toks.push(ev.id);
                true
            })
            .unwrap();
        assert_eq!(st2_gpu.prefix_cache_tokens, prompt.len() + 1);
        assert_eq!(st2_cpu.prefix_cache_tokens, prompt.len() + 1);
        assert_eq!(turn2_gpu_toks, turn2_cpu_toks);
        compare_logits("multiturn_reuse", gpu_rt.last_logits(), cpu_rt.last_logits());

        // Divergent prompt (different prefix): must reset recurrent state instead of leaking history
        let divergent = [9u32, 4, 2, 1];
        let mut div_gpu_toks = Vec::new();
        let st_div_gpu = gpu_rt
            .generate_from_tokens(&divergent, &gen_params, |ev| {
                div_gpu_toks.push(ev.id);
                true
            })
            .unwrap();
        let mut div_cpu_toks = Vec::new();
        let st_div_cpu = cpu_rt
            .generate_from_tokens(&divergent, &gen_params, |ev| {
                div_cpu_toks.push(ev.id);
                true
            })
            .unwrap();
        assert_eq!(st_div_gpu.prefix_cache_tokens, 0);
        assert_eq!(st_div_cpu.prefix_cache_tokens, 0);
        assert_eq!(div_gpu_toks, div_cpu_toks);
        compare_logits("divergent_reset", gpu_rt.last_logits(), cpu_rt.last_logits());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn olmoe_gpu_resident_matches_cpu_prefill_and_decode_parity() {
        let path = temp_gguf_path("olmoe_gpu_resident");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let head_dim = 16usize;
        let q_dim = n_heads * head_dim; // 32
        let kv_dim = n_kv * head_dim; // 32
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 12usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.09),
        )];
        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.13;
            tensors.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                ones_h.clone(),
            ));
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![hidden as u64, q_dim as u64],
                GgmlType::F32,
                f32_matrix(q_dim, hidden, s),
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_matrix(kv_dim, hidden, s + 0.05),
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_matrix(kv_dim, hidden, s + 0.09),
            ));
            tensors.push((
                format!("blk.{l}.attn_q_norm.weight"),
                vec![head_dim as u64],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; head_dim]),
            ));
            tensors.push((
                format!("blk.{l}.attn_k_norm.weight"),
                vec![head_dim as u64],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; head_dim]),
            ));
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![q_dim as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, q_dim, s + 0.12),
            ));
            tensors.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                ones_h.clone(),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts, hidden, s + 0.16),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts * ffn, hidden, s + 0.21),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts * ffn, hidden, s + 0.27),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![ffn as u64, hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(hidden * n_experts, ffn, s + 0.31),
            ));
        }
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h,
        ));

        build_custom_gguf(
            &path,
            "olmoe",
            10,
            |buf| {
                write_kv_u32(buf, "olmoe.block_count", 2);
                write_kv_u32(buf, "olmoe.context_length", 64);
                write_kv_u32(buf, "olmoe.embedding_length", hidden as u32);
                write_kv_u32(buf, "olmoe.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "olmoe.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "olmoe.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "olmoe.expert_count", n_experts as u32);
                write_kv_u32(buf, "olmoe.expert_used_count", top_k as u32);
                write_kv_f32(buf, "olmoe.attention.layer_norm_rms_epsilon", 1e-6);
                write_kv_f32(buf, "olmoe.rope.freq_base", 10000.0);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut gpu_rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        if gpu_rt.gpu_resident_status() == "no-cuda" {
            let _ = fs::remove_file(&path);
            return;
        }
        assert_eq!(
            gpu_rt.gpu_resident_status(),
            "active",
            "OLMoE standard-attention SwiGLU MoE should activate GPU-resident path on CUDA"
        );
        assert!(
            gpu_rt.prefers_direct_gpu_resident(),
            "GPU-resident MoE runtime should route directly instead of slow continuous-batch fallback"
        );

        let mut cpu_rt = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        assert_eq!(cpu_rt.gpu_resident_status(), "no-cuda");

        fn compare_logits(label: &str, gpu: &[f32], cpu: &[f32]) {
            assert_eq!(gpu.len(), cpu.len());
            let mut dot = 0.0f64;
            let mut norm_g = 0.0f64;
            let mut norm_c = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&g, &c) in gpu.iter().zip(cpu.iter()) {
                assert!(g.is_finite(), "{label}: GPU logit is not finite: {g}");
                assert!(c.is_finite(), "{label}: CPU logit is not finite: {c}");
                dot += (g as f64) * (c as f64);
                norm_g += (g as f64) * (g as f64);
                norm_c += (c as f64) * (c as f64);
                max_abs = max_abs.max((g - c).abs());
            }
            let cos = dot / (norm_g.sqrt() * norm_c.sqrt()).max(1e-12);
            eprintln!("[olmoe_gpu_parity] {label}: cos={cos:.6}, max_abs={max_abs:.6}");
            assert!(
                cos > 0.9995,
                "{label}: cosine similarity {cos} <= 0.9995"
            );
            assert!(max_abs < 5e-3, "{label}: max_abs {max_abs} >= 5e-3");
        }

        let prompt = [1u32, 3, 5, 7];
        let decode_toks = [2u32, 6, 9];
        gpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        cpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        compare_logits("prefill_4", gpu_rt.last_logits(), cpu_rt.last_logits());

        for (i, &tok) in decode_toks.iter().enumerate() {
            let pos = prompt.len() + i;
            gpu_rt.forward_token(tok, pos, true).unwrap();
            cpu_rt.forward_token(tok, pos, true).unwrap();
            compare_logits(
                &format!("decode_{i}"),
                gpu_rt.last_logits(),
                cpu_rt.last_logits(),
            );
        }

        gpu_rt.clear_kv_cache();
        cpu_rt.clear_kv_cache();
        let gen_params = GenerationParams {
            max_tokens: 2,
            sampling: SamplingParams::greedy(),
            ..GenerationParams::default()
        };
        let mut t1_gpu = Vec::new();
        let _ = gpu_rt
            .generate_from_tokens(&prompt, &gen_params, |ev| {
                t1_gpu.push(ev.id);
                true
            })
            .unwrap();
        let mut t1_cpu = Vec::new();
        let _ = cpu_rt
            .generate_from_tokens(&prompt, &gen_params, |ev| {
                t1_cpu.push(ev.id);
                true
            })
            .unwrap();
        assert_eq!(t1_gpu, t1_cpu);

        let mut t2_prompt = prompt.to_vec();
        t2_prompt.push(t1_gpu[0]);
        t2_prompt.extend_from_slice(&[2, 6]);
        let mut t2_gpu = Vec::new();
        let st2_gpu = gpu_rt
            .generate_from_tokens(&t2_prompt, &gen_params, |ev| {
                t2_gpu.push(ev.id);
                true
            })
            .unwrap();
        let mut t2_cpu = Vec::new();
        let st2_cpu = cpu_rt
            .generate_from_tokens(&t2_prompt, &gen_params, |ev| {
                t2_cpu.push(ev.id);
                true
            })
            .unwrap();
        assert_eq!(st2_gpu.prefix_cache_tokens, prompt.len() + 1);
        assert_eq!(st2_cpu.prefix_cache_tokens, prompt.len() + 1);
        assert_eq!(t2_gpu, t2_cpu);
        compare_logits("multiturn_reuse", gpu_rt.last_logits(), cpu_rt.last_logits());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn nextgen_engine_6_nemotron_h_mamba2_attn_and_relu_sqr_moe_works() {
        let path = temp_gguf_path("engine_nemotron_h_moe");
        let hidden = 32usize;
        let latent_dim = 16usize;
        let ffn_exp = 24usize;
        let ffn_shexp = 24usize;
        let n_heads = 2usize;
        let head_dim = 16usize;
        let d_conv = 4usize;
        let d_inner = 32usize;
        let d_state = 8usize;
        let n_ssm_head = 4usize;
        let n_group = 2usize;
        let d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_ssm_head; // 64 + 32 + 4 = 100
        let conv_ch = d_inner + 2 * n_group * d_state; // 64
        let n_experts = 4usize;
        let vocab = 8usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.1),
        )];
        // Layer 0: Mamba-2 SSM block
        tensors.push(("blk.0.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.0.ssm_in.weight".to_owned(), vec![hidden as u64, d_in_proj as u64], GgmlType::F32, f32_matrix(d_in_proj, hidden, 0.2)));
        tensors.push(("blk.0.ssm_conv1d.weight".to_owned(), vec![d_conv as u64, conv_ch as u64], GgmlType::F32, f32_matrix(conv_ch, d_conv, 0.3)));
        tensors.push(("blk.0.ssm_conv1d.bias".to_owned(), vec![conv_ch as u64], GgmlType::F32, f32_bytes(&vec![0.01f32; conv_ch])));
        tensors.push(("blk.0.ssm_dt.bias".to_owned(), vec![n_ssm_head as u64], GgmlType::F32, f32_bytes(&vec![0.2f32; n_ssm_head])));
        tensors.push(("blk.0.ssm_a".to_owned(), vec![1, n_ssm_head as u64], GgmlType::F32, f32_bytes(&vec![-0.4f32; n_ssm_head])));
        tensors.push(("blk.0.ssm_d".to_owned(), vec![1, n_ssm_head as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; n_ssm_head])));
        tensors.push(("blk.0.ssm_norm.weight".to_owned(), vec![(d_inner / n_group) as u64, n_group as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; d_inner])));
        tensors.push(("blk.0.ssm_out.weight".to_owned(), vec![d_inner as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, d_inner, 0.4)));

        // Layer 1: Pure GQA Attention block (no RoPE)
        tensors.push(("blk.1.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.1.attn_q.weight".to_owned(), vec![hidden as u64, (n_heads * head_dim) as u64], GgmlType::F32, f32_matrix(n_heads * head_dim, hidden, 0.5)));
        tensors.push(("blk.1.attn_k.weight".to_owned(), vec![hidden as u64, head_dim as u64], GgmlType::F32, f32_matrix(head_dim, hidden, 0.6)));
        tensors.push(("blk.1.attn_v.weight".to_owned(), vec![hidden as u64, head_dim as u64], GgmlType::F32, f32_matrix(head_dim, hidden, 0.7)));
        tensors.push(("blk.1.attn_output.weight".to_owned(), vec![(n_heads * head_dim) as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, n_heads * head_dim, 0.8)));
        tensors.push(("blk.1.attn_output.bias".to_owned(), vec![hidden as u64], GgmlType::F32, f32_bytes(&vec![0.01f32; hidden])));

        // Layer 2: ReLU² MoE block with latent projections + gateless ReLU² shared expert
        tensors.push(("blk.2.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        tensors.push(("blk.2.ffn_gate_inp.weight".to_owned(), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, 0.9)));
        tensors.push(("blk.2.exp_probs_b.bias".to_owned(), vec![n_experts as u64], GgmlType::F32, f32_bytes(&[0.1, 0.0, -0.05, 0.02])));
        tensors.push(("blk.2.ffn_latent_down.weight".to_owned(), vec![hidden as u64, latent_dim as u64], GgmlType::F32, f32_matrix(latent_dim, hidden, 1.0)));
        tensors.push(("blk.2.ffn_latent_up.weight".to_owned(), vec![latent_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, latent_dim, 1.1)));
        tensors.push(("blk.2.ffn_up_exps.weight".to_owned(), vec![latent_dim as u64, ffn_exp as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn_exp, latent_dim, 1.2)));
        tensors.push(("blk.2.ffn_down_exps.weight".to_owned(), vec![ffn_exp as u64, latent_dim as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * latent_dim, ffn_exp, 1.3)));
        tensors.push(("blk.2.ffn_up_shexp.weight".to_owned(), vec![hidden as u64, ffn_shexp as u64], GgmlType::F32, f32_matrix(ffn_shexp, hidden, 1.4)));
        tensors.push(("blk.2.ffn_down_shexp.weight".to_owned(), vec![ffn_shexp as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn_shexp, 1.5)));

        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h));

        build_custom_gguf(
            &path,
            "nemotron_h_moe",
            17,
            |buf| {
                write_kv_u32(buf, "nemotron_h_moe.block_count", 3);
                write_kv_u32(buf, "nemotron_h_moe.context_length", 64);
                write_kv_u32(buf, "nemotron_h_moe.embedding_length", hidden as u32);
                write_kv_u32(buf, "nemotron_h_moe.attention.head_count", n_heads as u32);
                write_kv_u32_array(buf, "nemotron_h_moe.attention.head_count_kv", &[0, 1, 0]);
                write_kv_u32(buf, "nemotron_h_moe.attention.key_length", head_dim as u32);
                write_kv_u32_array(buf, "nemotron_h_moe.feed_forward_length", &[0, 0, ffn_exp as u32]);
                write_kv_u32(buf, "nemotron_h_moe.moe_latent_size", latent_dim as u32);
                write_kv_u32(buf, "nemotron_h_moe.expert_count", n_experts as u32);
                write_kv_u32(buf, "nemotron_h_moe.expert_used_count", 2);
                write_kv_u32(buf, "nemotron_h_moe.ssm.conv_kernel", d_conv as u32);
                write_kv_u32(buf, "nemotron_h_moe.ssm.inner_size", d_inner as u32);
                write_kv_u32(buf, "nemotron_h_moe.ssm.state_size", d_state as u32);
                write_kv_u32(buf, "nemotron_h_moe.ssm.time_step_rank", n_ssm_head as u32);
                write_kv_u32(buf, "nemotron_h_moe.ssm.group_count", n_group as u32);
                write_kv_f32(buf, "nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5);
                write_kv_f32(buf, "nemotron_h_moe.expert_weights_scale", 2.5);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        assert!(rt.arch().is_recurrent_layer(0));
        assert!(!rt.arch().is_recurrent_layer(1));
        let stats1 = rt
            .generate(
                "hello rust",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert!(stats1.generated_tokens >= 1);
        rt.clear_kv_cache();
        let stats2 = rt
            .generate(
                "hello rust",
                &GenerationParams {
                    max_tokens: 4,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(stats1.text, stats2.text);
        let _ = fs::remove_file(&path);
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let x = x as f64;
            let y = y as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom == 0.0 {
            0.0
        } else {
            (dot / denom) as f32
        }
    }

    #[test]
    fn nextgen_engine_7_qwen4exp_hc_qsa_ple_ngram_and_sigmoid_gdn_works() {
        let path = temp_gguf_path("engine_qwen4exp");
        let hidden = 8usize;
        let hc = 2usize;
        let hc_dim = hidden * hc;
        let hc_lr = 4usize;
        let vocab = 8usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 4usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let d_conv = 2usize;
        let ssm_state = 4usize;
        let ssm_k_heads = 2usize;
        let ssm_v_heads = 2usize;
        let ssm_val_dim = ssm_state * ssm_v_heads;
        let conv_dim = 2 * (ssm_state * ssm_k_heads) + ssm_val_dim;
        let ffn_exp = 6usize;
        let ffn_shexp = 4usize;
        let n_experts = 2usize;
        let ple_dim = 4usize;
        let ple_n_heads = 2usize;
        let ple_rows = 16usize;
        let idx_heads = 2usize;
        let idx_dim = 4usize;

        let ones_hc = f32_bytes(&vec![1.0; hidden * hc]);
        let ones_k = f32_bytes(&vec![1.0; head_dim]);
        let ones_idx = f32_bytes(&vec![1.0; idx_dim]);
        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = vec![
            (
                "token_embd.weight".to_owned(),
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_matrix(vocab, hidden, 0.12),
            ),
            (
                "per_layer_token_embd.weight".to_owned(),
                vec![ple_dim as u64, ple_rows as u64],
                GgmlType::F32,
                f32_matrix(ple_rows, ple_dim, 0.25),
            ),
        ];

        for l in 0..2usize {
            let s = (l as f32 + 1.0) * 0.1;
            if l == 0 {
                // Layer 0: PLE N-gram + Low-Rank HC (down_inject on attn, split on ffn) + GDN (sigmoid gate).
                tensors.push((format!("blk.{l}.ple_key.weight"), vec![(ple_n_heads * ple_dim) as u64, hc_dim as u64], GgmlType::F32, f32_matrix(hc_dim, ple_n_heads * ple_dim, s + 0.05)));
                tensors.push((format!("blk.{l}.ple_value.weight"), vec![(ple_n_heads * ple_dim) as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ple_n_heads * ple_dim, s + 0.06)));
                tensors.push((format!("blk.{l}.ple_norm_key.weight"), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc.clone()));
                tensors.push((format!("blk.{l}.ple_norm_query.weight"), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc.clone()));
                tensors.push((format!("blk.{l}.ple_norm_conv.weight"), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc.clone()));
                tensors.push((format!("blk.{l}.ple_conv1d.weight"), vec![2, 1, hc_dim as u64], GgmlType::F32, f32_matrix(hc_dim, 2, s + 0.07)));

                tensors.push((format!("blk.{l}.hc_attn_norm.weight"), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc.clone()));
                tensors.push((format!("blk.{l}.hc_attn_down_inject.weight"), vec![hc_dim as u64, (hc_lr + hc) as u64], GgmlType::F32, f32_matrix(hc_lr + hc, hc_dim, s + 0.1)));
                tensors.push((format!("blk.{l}.hc_attn_up.weight"), vec![hc_lr as u64, hc_dim as u64], GgmlType::F32, f32_matrix(hc_dim, hc_lr, s + 0.12)));

                tensors.push((format!("blk.{l}.attn_qkv_gate.weight"), vec![hidden as u64, (conv_dim + ssm_val_dim) as u64], GgmlType::F32, f32_matrix(conv_dim + ssm_val_dim, hidden, s + 0.2)));
                tensors.push((format!("blk.{l}.ssm_beta_alpha.weight"), vec![hidden as u64, (2 * ssm_v_heads) as u64], GgmlType::F32, f32_matrix(2 * ssm_v_heads, hidden, s + 0.25)));
                tensors.push((format!("blk.{l}.ssm_conv1d.weight"), vec![d_conv as u64, conv_dim as u64], GgmlType::F32, f32_matrix(conv_dim, d_conv, s + 0.3)));
                tensors.push((format!("blk.{l}.ssm_dt.bias"), vec![ssm_v_heads as u64], GgmlType::F32, f32_bytes(&[0.2, 0.4])));
                tensors.push((format!("blk.{l}.ssm_a"), vec![ssm_v_heads as u64], GgmlType::F32, f32_bytes(&[-0.5, -0.7])));
                tensors.push((format!("blk.{l}.ssm_norm.weight"), vec![ssm_state as u64], GgmlType::F32, ones_k.clone()));
                tensors.push((format!("blk.{l}.ssm_out.weight"), vec![ssm_val_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ssm_val_dim, s + 0.35)));
            } else {
                // Layer 1: Low-Rank HC + QSA Sparse Full Attention (`[q|gate]` interleaved + kpool=2).
                tensors.push((format!("blk.{l}.hc_attn_norm.weight"), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc.clone()));
                tensors.push((format!("blk.{l}.hc_attn_down.weight"), vec![hc_dim as u64, hc_lr as u64], GgmlType::F32, f32_matrix(hc_lr, hc_dim, s + 0.1)));
                tensors.push((format!("blk.{l}.hc_attn_inject.weight"), vec![hc_dim as u64, hc as u64], GgmlType::F32, f32_matrix(hc, hc_dim, s + 0.11)));
                tensors.push((format!("blk.{l}.hc_attn_up.weight"), vec![hc_lr as u64, hc_dim as u64], GgmlType::F32, f32_matrix(hc_dim, hc_lr, s + 0.12)));

                tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, (q_dim * 2) as u64], GgmlType::F32, f32_matrix(q_dim * 2, hidden, s + 0.2)));
                tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.25)));
                tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.3)));
                tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![head_dim as u64], GgmlType::F32, ones_k.clone()));
                tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![head_dim as u64], GgmlType::F32, ones_k.clone()));
                tensors.push((format!("blk.{l}.attn_output.weight"), vec![q_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, q_dim, s + 0.35)));

                tensors.push((format!("blk.{l}.indexer.q_proj.weight"), vec![hidden as u64, (idx_heads * idx_dim) as u64], GgmlType::F32, f32_matrix(idx_heads * idx_dim, hidden, s + 0.4)));
                tensors.push((format!("blk.{l}.indexer.k_proj.weight"), vec![hidden as u64, idx_dim as u64], GgmlType::F32, f32_matrix(idx_dim, hidden, s + 0.41)));
                tensors.push((format!("blk.{l}.indexer.q_norm.weight"), vec![idx_dim as u64], GgmlType::F32, ones_idx.clone()));
                tensors.push((format!("blk.{l}.indexer.k_norm.weight"), vec![idx_dim as u64], GgmlType::F32, ones_idx.clone()));
            }

            // Shared Low-Rank HC FFN + MoE + Gated Shared Expert (NO attn_norm / ffn_norm).
            tensors.push((format!("blk.{l}.hc_ffn_norm.weight"), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc.clone()));
            tensors.push((format!("blk.{l}.hc_ffn_down.weight"), vec![hc_dim as u64, hc_lr as u64], GgmlType::F32, f32_matrix(hc_lr, hc_dim, s + 0.5)));
            tensors.push((format!("blk.{l}.hc_ffn_inject.weight"), vec![hc_dim as u64, hc as u64], GgmlType::F32, f32_matrix(hc, hc_dim, s + 0.51)));
            tensors.push((format!("blk.{l}.hc_ffn_up.weight"), vec![hc_lr as u64, hc_dim as u64], GgmlType::F32, f32_matrix(hc_dim, hc_lr, s + 0.52)));

            tensors.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, s + 0.6)));
            tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![hidden as u64, ffn_exp as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn_exp, hidden, s + 0.65)));
            tensors.push((format!("blk.{l}.ffn_up_exps.weight"), vec![hidden as u64, ffn_exp as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn_exp, hidden, s + 0.7)));
            tensors.push((format!("blk.{l}.ffn_down_exps.weight"), vec![ffn_exp as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn_exp, s + 0.75)));

            tensors.push((format!("blk.{l}.ffn_gate_inp_shexp.weight"), vec![hidden as u64], GgmlType::F32, f32_bytes(&vec![0.1; hidden])));
            tensors.push((format!("blk.{l}.ffn_gate_shexp.weight"), vec![hidden as u64, ffn_shexp as u64], GgmlType::F32, f32_matrix(ffn_shexp, hidden, s + 0.8)));
            tensors.push((format!("blk.{l}.ffn_up_shexp.weight"), vec![hidden as u64, ffn_shexp as u64], GgmlType::F32, f32_matrix(ffn_shexp, hidden, s + 0.85)));
            tensors.push((format!("blk.{l}.ffn_down_shexp.weight"), vec![ffn_shexp as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn_shexp, s + 0.9)));
        }

        // Global HC Head ONLY (no `output_norm.weight`, matching `qwen4exp.cpp`!).
        let mut out_vals: Vec<f32> = (0..vocab * hidden)
            .map(|i| {
                let r = i / hidden;
                let c = i % hidden;
                (((r * 17 + c * 11) as f32) * 0.07 + 0.4).sin() * 0.15
            })
            .collect();
        for c in 0..hidden {
            // Keep EOS (id=2) logit strictly 0 and mirror token 4 = -token 3 so greedy decode emits real tokens.
            out_vals[2 * hidden + c] = 0.0;
            out_vals[4 * hidden + c] = -out_vals[3 * hidden + c];
        }
        tensors.push(("output_hc_norm.weight".to_owned(), vec![hidden as u64, hc as u64], GgmlType::F32, ones_hc));
        tensors.push(("output_hc_down.weight".to_owned(), vec![hc_dim as u64, hc_lr as u64], GgmlType::F32, f32_matrix(hc_lr, hc_dim, 0.3)));
        tensors.push(("output_hc_up.weight".to_owned(), vec![hc_lr as u64, hc_dim as u64], GgmlType::F32, f32_matrix(hc_dim, hc_lr, 0.35)));
        tensors.push(("output.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_bytes(&out_vals)));

        build_custom_gguf(
            &path,
            "qwen4exp",
            31,
            |buf| {
                write_kv_u32(buf, "qwen4exp.block_count", 2);
                write_kv_u32(buf, "qwen4exp.context_length", 64);
                write_kv_u32(buf, "qwen4exp.embedding_length", hidden as u32);
                write_kv_u32(buf, "qwen4exp.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "qwen4exp.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "qwen4exp.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "qwen4exp.full_attention_interval", 2);
                write_kv_u32(buf, "qwen4exp.ssm.conv_kernel", d_conv as u32);
                write_kv_u32(buf, "qwen4exp.ssm.inner_size", ssm_val_dim as u32);
                write_kv_u32(buf, "qwen4exp.ssm.state_size", ssm_state as u32);
                write_kv_u32(buf, "qwen4exp.ssm.time_step_rank", ssm_v_heads as u32);
                write_kv_u32(buf, "qwen4exp.ssm.group_count", ssm_k_heads as u32);
                write_kv_u32(buf, "qwen4exp.expert_count", n_experts as u32);
                write_kv_u32(buf, "qwen4exp.expert_used_count", 1);
                write_kv_u32(buf, "qwen4exp.expert_shared_feed_forward_length", ffn_shexp as u32);
                write_kv_f32(buf, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
                write_kv_u32(buf, "qwen4exp.hyper_connection.count", hc as u32);
                write_kv_u32(buf, "qwen4exp.hyper_connection.low_rank", hc_lr as u32);
                write_kv_u32(buf, "qwen4exp.attention.indexer.head_count", idx_heads as u32);
                write_kv_u32(buf, "qwen4exp.attention.indexer.key_length", idx_dim as u32);
                write_kv_u32(buf, "qwen4exp.attention.indexer.top_k", 2);
                write_kv_u32_array(buf, "qwen4exp.attention.compress_ratios", &[0, 2]);
                write_kv_u32_array(buf, "qwen4exp.ple.layers", &[0]);
                write_kv_u32(buf, "qwen4exp.ple.ngram_size", 2);
                write_kv_u32(buf, "qwen4exp.ple.heads_per_ngram", 2);
                write_kv_u32(buf, "qwen4exp.ple.conv_kernel", 2);
                write_kv_u32(buf, "qwen4exp.ple.eos_token_id", 0);
                write_kv_u32(buf, "qwen4exp.embedding_length_per_layer_input", ple_dim as u32);
                write_kv_u32_array(buf, "qwen4exp.ple.layer_multipliers", &[131, 257]);
                write_kv_u32_array(buf, "qwen4exp.ple.head_offsets", &[0, 8]);
                write_kv_u32_array(buf, "qwen4exp.ple.head_vocab_sizes", &[8, 8]);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        assert!(rt.arch().uses_hyper_connections());
        assert!(rt.arch().is_ple_hash_layer(0));
        assert!(!rt.arch().is_ple_hash_layer(1));
        assert!(rt.arch().is_sparse_indexer_layer(1));
        assert_eq!(rt.arch().qsa_compress_ratio(1), 2);

        let prompt = [2u32, 4, 6, 7];
        rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        let batch_logits = rt.last_logits().to_vec();
        assert!(batch_logits.iter().all(|v| v.is_finite()));

        rt.clear_kv_cache();
        for (p, &t) in prompt.iter().enumerate() {
            rt.forward_token(t, p, p + 1 == prompt.len()).unwrap();
        }
        let seq_logits = rt.last_logits().to_vec();
        assert!(cosine_sim(&batch_logits, &seq_logits) >= 0.9999);

        rt.clear_kv_cache();
        let gen_stats = rt
            .generate(
                "abcd",
                &GenerationParams {
                    max_tokens: 3,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(gen_stats.generated_tokens, 3);
        rt.clear_kv_cache();
        let gen_stats2 = rt
            .generate(
                "abcd",
                &GenerationParams {
                    max_tokens: 3,
                    sampling: SamplingParams::greedy(),
                    ..GenerationParams::default()
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(gen_stats.text, gen_stats2.text);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn nextgen_engine_8_deepseek4_hc_sinkhorn_dsa_mla_and_2026_arches_work() {
        // Part A: DeepSeek-V4 (`deepseek4`) Sinkhorn HC + MLA + DSA sparse indexer + MoE.
        let path_ds4 = temp_gguf_path("engine_deepseek4");
        let hidden = 8usize;
        let hc = 4usize;
        let hc_dim = hidden * hc;
        let mix_dim = (2 + hc) * hc;
        let vocab = 8usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = hidden / n_heads;
        let kv_dim = n_kv * head_dim;
        let q_rank = 4usize;
        let kv_rank = 4usize;
        let n_nope = 2usize;
        let n_rot = 2usize;
        let n_k_mla = n_nope + n_rot;
        let n_v_mla = 2usize;
        let idx_heads = 2usize;
        let idx_dim = 4usize;
        let ffn_exp = 6usize;
        let n_experts = 2usize;
        let ones_h = f32_bytes(&vec![1.0; hidden]);

        let ds4_tensors = vec![
            ("token_embd.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.1)),
            ("blk.0.hc_attn_fn.weight".to_owned(), vec![hc_dim as u64, mix_dim as u64], GgmlType::F32, f32_matrix(mix_dim, hc_dim, 0.05)),
            ("blk.0.hc_attn_base.weight".to_owned(), vec![mix_dim as u64], GgmlType::F32, f32_bytes(&vec![0.1; mix_dim])),
            ("blk.0.hc_attn_scale.weight".to_owned(), vec![3], GgmlType::F32, f32_bytes(&[0.5, 0.5, 0.5])),
            ("blk.0.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.attn_q_a.weight".to_owned(), vec![hidden as u64, q_rank as u64], GgmlType::F32, f32_matrix(q_rank, hidden, 0.12)),
            ("blk.0.attn_q_a_norm.weight".to_owned(), vec![q_rank as u64], GgmlType::F32, f32_bytes(&vec![1.0; q_rank])),
            ("blk.0.attn_q_b.weight".to_owned(), vec![q_rank as u64, (n_heads * n_k_mla) as u64], GgmlType::F32, f32_matrix(n_heads * n_k_mla, q_rank, 0.15)),
            ("blk.0.attn_kv_a_mqa.weight".to_owned(), vec![hidden as u64, (kv_rank + n_rot) as u64], GgmlType::F32, f32_matrix(kv_rank + n_rot, hidden, 0.18)),
            ("blk.0.attn_kv_a_norm.weight".to_owned(), vec![kv_rank as u64], GgmlType::F32, f32_bytes(&vec![1.0; kv_rank])),
            ("blk.0.attn_k_b.weight".to_owned(), vec![n_nope as u64, kv_rank as u64, n_heads as u64], GgmlType::F32, f32_matrix(n_heads * kv_rank, n_nope, 0.2)),
            ("blk.0.attn_v_b.weight".to_owned(), vec![kv_rank as u64, n_v_mla as u64, n_heads as u64], GgmlType::F32, f32_matrix(n_heads * n_v_mla, kv_rank, 0.22)),
            ("blk.0.attn_output.weight".to_owned(), vec![(n_heads * n_v_mla) as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, n_heads * n_v_mla, 0.24)),
            ("blk.0.indexer.attn_q_b.weight".to_owned(), vec![q_rank as u64, (idx_heads * idx_dim) as u64], GgmlType::F32, f32_matrix(idx_heads * idx_dim, q_rank, 0.25)),
            ("blk.0.indexer.attn_k.weight".to_owned(), vec![hidden as u64, idx_dim as u64], GgmlType::F32, f32_matrix(idx_dim, hidden, 0.26)),
            ("blk.0.indexer.k_norm.weight".to_owned(), vec![idx_dim as u64], GgmlType::F32, f32_bytes(&vec![1.0; idx_dim])),
            ("blk.0.indexer.k_norm.bias".to_owned(), vec![idx_dim as u64], GgmlType::F32, f32_bytes(&vec![0.0; idx_dim])),
            ("blk.0.indexer.proj.weight".to_owned(), vec![hidden as u64, idx_heads as u64], GgmlType::F32, f32_matrix(idx_heads, hidden, 0.27)),
            ("blk.0.hc_ffn_fn.weight".to_owned(), vec![hc_dim as u64, mix_dim as u64], GgmlType::F32, f32_matrix(mix_dim, hc_dim, 0.08)),
            ("blk.0.hc_ffn_base.weight".to_owned(), vec![mix_dim as u64], GgmlType::F32, f32_bytes(&vec![0.1; mix_dim])),
            ("blk.0.hc_ffn_scale.weight".to_owned(), vec![3], GgmlType::F32, f32_bytes(&[0.5, 0.5, 0.5])),
            ("blk.0.ffn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.ffn_gate_inp.weight".to_owned(), vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts, hidden, 0.3)),
            ("blk.0.exp_probs_b.bias".to_owned(), vec![n_experts as u64], GgmlType::F32, f32_bytes(&[0.05, -0.05])),
            ("blk.0.ffn_gate_exps.weight".to_owned(), vec![hidden as u64, ffn_exp as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn_exp, hidden, 0.32)),
            ("blk.0.ffn_up_exps.weight".to_owned(), vec![hidden as u64, ffn_exp as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * ffn_exp, hidden, 0.34)),
            ("blk.0.ffn_down_exps.weight".to_owned(), vec![ffn_exp as u64, hidden as u64, n_experts as u64], GgmlType::F32, f32_matrix(n_experts * hidden, ffn_exp, 0.36)),
            ("output_hc_fn.weight".to_owned(), vec![hc_dim as u64, mix_dim as u64], GgmlType::F32, f32_matrix(mix_dim, hc_dim, 0.09)),
            ("output_hc_base.weight".to_owned(), vec![mix_dim as u64], GgmlType::F32, f32_bytes(&vec![0.1; mix_dim])),
            ("output_hc_scale.weight".to_owned(), vec![3], GgmlType::F32, f32_bytes(&[0.5, 0.5, 0.5])),
            ("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("output.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.4)),
        ];

        build_custom_gguf(
            &path_ds4,
            "deepseek4",
            18,
            |buf| {
                write_kv_u32(buf, "deepseek4.block_count", 1);
                write_kv_u32(buf, "deepseek4.context_length", 32);
                write_kv_u32(buf, "deepseek4.embedding_length", hidden as u32);
                write_kv_u32(buf, "deepseek4.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "deepseek4.attention.q_lora_rank", q_rank as u32);
                write_kv_u32(buf, "deepseek4.attention.kv_lora_rank", kv_rank as u32);
                write_kv_u32(buf, "deepseek4.attention.key_length_mla", n_k_mla as u32);
                write_kv_u32(buf, "deepseek4.attention.value_length_mla", n_v_mla as u32);
                write_kv_u32(buf, "deepseek4.rope.dimension_count", n_rot as u32);
                write_kv_u32(buf, "deepseek4.expert_count", n_experts as u32);
                write_kv_u32(buf, "deepseek4.expert_used_count", 1);
                write_kv_f32(buf, "deepseek4.attention.layer_norm_rms_epsilon", 1e-6);
                write_kv_u32(buf, "deepseek4.hyper_connection.count", hc as u32);
                write_kv_u32(buf, "deepseek4.hyper_connection.sinkhorn_iterations", 10);
                write_kv_f32(buf, "deepseek4.hyper_connection.epsilon", 1e-4);
                write_kv_u32(buf, "deepseek4.attention.indexer.head_count", idx_heads as u32);
                write_kv_u32(buf, "deepseek4.attention.indexer.key_length", idx_dim as u32);
                write_kv_u32(buf, "deepseek4.attention.indexer.top_k", 2);
            },
            &ds4_tensors,
        );

        preflight_validate_gguf(&path_ds4).unwrap();
        let mut rt_ds4 = CipanionRuntime::open(&path_ds4, RuntimeConfig::default()).unwrap();
        let ds4_toks = [1u32, 3, 5, 7];
        rt_ds4.forward_tokens_batch(&ds4_toks, 0, true).unwrap();
        let ds4_b = rt_ds4.last_logits().to_vec();
        assert!(ds4_b.iter().all(|v| v.is_finite()));
        rt_ds4.clear_kv_cache();
        for (p, &t) in ds4_toks.iter().enumerate() {
            rt_ds4.forward_token(t, p, p + 1 == ds4_toks.len()).unwrap();
        }
        assert!(cosine_sim(&ds4_b, rt_ds4.last_logits()) >= 0.9999);
        let _ = fs::remove_file(&path_ds4);

        // Part B: GLM-4 (`glm4`) fused 2x `ffn_up.weight` + post-norms + SWA/sinks (`mimo2` check via `glm4`).
        let path_glm = temp_gguf_path("engine_glm4");
        let ffn = 6usize;
        let glm_tensors = vec![
            ("token_embd.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.1)),
            ("blk.0.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.attn_q.weight".to_owned(), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, 0.12)),
            ("blk.0.attn_k.weight".to_owned(), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, 0.14)),
            ("blk.0.attn_v.weight".to_owned(), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, 0.16)),
            ("blk.0.attn_output.weight".to_owned(), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, 0.18)),
            ("blk.0.attn_post_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.ffn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.ffn_up.weight".to_owned(), vec![hidden as u64, (2 * ffn) as u64], GgmlType::F32, f32_matrix(2 * ffn, hidden, 0.2)),
            ("blk.0.ffn_down.weight".to_owned(), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, 0.22)),
            ("blk.0.ffn_post_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h),
            ("output.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.3)),
        ];
        build_custom_gguf(
            &path_glm,
            "glm4",
            7,
            |buf| {
                write_kv_u32(buf, "glm4.block_count", 1);
                write_kv_u32(buf, "glm4.context_length", 32);
                write_kv_u32(buf, "glm4.embedding_length", hidden as u32);
                write_kv_u32(buf, "glm4.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "glm4.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "glm4.feed_forward_length", ffn as u32);
                write_kv_f32(buf, "glm4.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &glm_tensors,
        );
        preflight_validate_gguf(&path_glm).unwrap();
        let mut rt_glm = CipanionRuntime::open(&path_glm, RuntimeConfig::default()).unwrap();
        rt_glm.forward_tokens_batch(&[2, 5, 7], 0, true).unwrap();
        let glm_b = rt_glm.last_logits().to_vec();
        assert!(glm_b.iter().all(|v| v.is_finite()));
        rt_glm.clear_kv_cache();
        for (p, &t) in [2u32, 5, 7].iter().enumerate() {
            rt_glm.forward_token(t, p, p == 2).unwrap();
        }
        assert!(cosine_sim(&glm_b, rt_glm.last_logits()) >= 0.9999);
        let _ = fs::remove_file(&path_glm);
    }

    #[test]
    fn local_memory_bank_http_endpoints_consolidate_resolve_conflicts_and_isolate_scopes() {
        let bank_path = temp_gguf_path("memory_bank_http").with_extension("json");
        let bank: Arc<dyn StudioMemoryBackend> =
            Arc::new(LocalJsonMemoryBank::open(&bank_path).unwrap());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let slot: Arc<Mutex<Option<CipanionRuntime>>> = Arc::new(Mutex::new(None));
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(std::time::Duration::from_secs(5)),
            api_key: None,
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_memory(
                listener,
                slot,
                RuntimeProfile::Balanced,
                cfg,
                shutdown_srv,
                Some(bank),
            );
        });
        thread::sleep(std::time::Duration::from_millis(40));

        // 1. Sync Vertex-style `/v1/memory/generate`: extract GPU + name from Bahasa Melayu turn.
        let body1 = r#"{"user_text":"Nama saya Ahmad Faiz. Saya guna RTX 3050 6GB.","scope":"global","async":false}"#;
        let req1 = format!(
            "POST /v1/memory/generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body1.len(),
            body1
        );
        let resp1 = http_exchange(addr, &req1);
        assert!(resp1.contains("200 OK"), "resp1={resp1}");
        assert!(resp1.contains("\"added\":2"), "resp1={resp1}");

        // 2. Async `/v1/memory/generate`: GPU upgrade conflict resolution in background!
        let body2 = r#"{"user_text":"Sekarang saya sudah naik taraf ke RTX 4090 24GB.","scope":"global","async":true}"#;
        let req2 = format!(
            "POST /v1/memory/generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body2.len(),
            body2
        );
        let resp2 = http_exchange(addr, &req2);
        assert!(resp2.contains("202 Accepted"), "resp2={resp2}");
        assert!(resp2.contains("\"status\":\"queued\""), "resp2={resp2}");
        thread::sleep(std::time::Duration::from_millis(120));

        // 3. Verify conflict resolved: RTX 4090 is active rev 2, RTX 3050 is superseded in history.
        let list_active = http_exchange(
            addr,
            "GET /v1/memory?scope=global&history=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(list_active.contains("RTX 4090"), "list_active={list_active}");
        assert!(list_active.contains("\"revision\":2"), "list_active={list_active}");
        assert!(
            list_active.contains("\"conflicts_resolved\":1"),
            "list_active={list_active}"
        );

        let list_hist = http_exchange(
            addr,
            "GET /v1/memory?scope=global&history=1 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(list_hist.contains("\"active\":false"), "list_hist={list_hist}");
        assert!(list_hist.contains("RTX 3050"), "list_hist={list_hist}");

        // 4. Scoped project fact + `/v1/memory/retrieve` isolation.
        let body_p = r#"{"facts":[{"content":"Project Alpha uses TapirusDB v1.3","scope":"project:alpha","topic":"project_decision","entity":"project","attribute":"database"}],"scope":"project:alpha","async":false}"#;
        let req_p = format!(
            "POST /v1/memory/generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_p.len(),
            body_p
        );
        assert!(http_exchange(addr, &req_p).contains("\"added\":1"));

        let ret_body = r#"{"query":"TapirusDB GPU","scope":"project:alpha","include_global":true,"limit":4}"#;
        let req_ret = format!(
            "POST /v1/memory/retrieve HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ret_body.len(),
            ret_body
        );
        let resp_ret = http_exchange(addr, &req_ret);
        assert!(resp_ret.contains("Project Alpha uses TapirusDB v1.3"), "resp_ret={resp_ret}");
        assert!(resp_ret.contains("RTX 4090"), "resp_ret={resp_ret}");

        let ret_other = r#"{"query":"TapirusDB","scope":"project:beta","include_global":false,"limit":4}"#;
        let req_other = format!(
            "POST /v1/memory/retrieve HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            ret_other.len(),
            ret_other
        );
        let resp_other = http_exchange(addr, &req_other);
        assert!(!resp_other.contains("Project Alpha"), "resp_other={resp_other}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
        let _ = fs::remove_file(&bank_path);
    }

    #[test]
    fn batched_nextgen_dense_prefill_matches_sequential_token_by_token_parity() {
        use cipanion_compute::{
            ComputeConfig, ComputeEngine, ForwardLayerContext, KvCache, KvCacheConfig,
            KvCachePrecision, TransformerScratch, forward_layer_batch_ex, forward_layer_ex,
        };
        use cipanion_core::{GgufIndex, ModelLayout, ParseOptions};
        use cipanion_io_streamer::{LayerPrefetcher, PrefetchConfig};

        let hidden = 32usize;
        let ffn = 32usize;
        let ple_dim = 16usize;
        let n_heads = 2usize;
        let vocab = 8usize;
        let batch_size = 4usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        // Case 1: Gemma 4 dense layers (layer 0 = SWA own KV, layer 1 = Global no-wv K-reuse,
        // layer 2 = SWA shared KV from layer 0) + Per-Layer Embeddings + layer_output_scale!
        let path_g4 = temp_gguf_path("parity_gemma4_batch");
        let mut g4_tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.1),
        )];
        for l in 0..3usize {
            let is_swa = l != 1;
            let hd = if is_swa { 8usize } else { 16usize };
            let n_kv = if is_swa { 2usize } else { 1usize };
            let q_dim = n_heads * hd;
            let kv_dim = n_kv * hd;
            let s = (l + 1) as f32 * 0.17;
            g4_tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            g4_tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, q_dim as u64], GgmlType::F32, f32_matrix(q_dim, hidden, s)));
            g4_tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])));
            if l < 2 {
                g4_tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.05)));
                g4_tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])));
                if l == 0 {
                    g4_tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, s + 0.09)));
                }
            }
            g4_tensors.push((format!("blk.{l}.attn_output.weight"), vec![q_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, q_dim, s + 0.12)));
            g4_tensors.push((format!("blk.{l}.attn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            g4_tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            g4_tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.15)));
            g4_tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.18)));
            g4_tensors.push((format!("blk.{l}.ffn_down.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.21)));
            g4_tensors.push((format!("blk.{l}.ffn_post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            g4_tensors.push((format!("blk.{l}.inp_gate.weight"), vec![hidden as u64, ple_dim as u64], GgmlType::F32, f32_matrix(ple_dim, hidden, s + 0.25)));
            g4_tensors.push((format!("blk.{l}.proj.weight"), vec![ple_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ple_dim, s + 0.28)));
            g4_tensors.push((format!("blk.{l}.post_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            g4_tensors.push((format!("blk.{l}.layer_output_scale.weight"), vec![1], GgmlType::F32, f32_bytes(&[0.92f32])));
        }
        build_custom_gguf(
            &path_g4,
            "gemma4",
            15,
            |buf| {
                write_kv_u32(buf, "gemma4.block_count", 3);
                write_kv_u32(buf, "gemma4.context_length", 32);
                write_kv_u32(buf, "gemma4.embedding_length", hidden as u32);
                write_kv_u32(buf, "gemma4.embedding_length_per_layer_input", ple_dim as u32);
                write_kv_u32(buf, "gemma4.attention.head_count", n_heads as u32);
                write_kv_u32_array(buf, "gemma4.attention.head_count_kv", &[2, 1, 2]);
                write_kv_bool_array(buf, "gemma4.attention.sliding_window_pattern", &[true, false, true]);
                write_kv_u32(buf, "gemma4.attention.sliding_window", 16);
                write_kv_u32(buf, "gemma4.attention.shared_kv_layers", 1);
                write_kv_u32(buf, "gemma4.attention.key_length", 16);
                write_kv_u32(buf, "gemma4.attention.key_length_swa", 8);
                write_kv_u32(buf, "gemma4.feed_forward_length", ffn as u32);
                write_kv_f32(buf, "gemma4.rope.freq_base", 1_000_000.0);
                write_kv_f32(buf, "gemma4.rope.freq_base_swa", 10_000.0);
                write_kv_f32(buf, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &g4_tensors,
        );

        let index = GgufIndex::from_file(&path_g4, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);
        let arch = &layout.arch;
        let mut prefetcher =
            LayerPrefetcher::open(&path_g4, &index, &layout, PrefetchConfig::default()).unwrap();
        let engine = ComputeEngine::new(ComputeConfig {
            use_gpu: false,
            ..ComputeConfig::default()
        });

        let init_hidden: Vec<f32> = (0..batch_size * hidden)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        let ple_batch: Vec<f32> = (0..batch_size * ple_dim)
            .map(|i| ((i as f32 * 0.53).cos()) * 0.4)
            .collect();

        let mut h_batch = init_hidden.clone();
        let mut h_seq = init_hidden;
        let kv_cfg_g4 = KvCacheConfig {
            n_layers: 3,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 32,
            precision: KvCachePrecision::F32,
        };
        let mut kv_batch = KvCache::new(kv_cfg_g4).unwrap();
        let mut kv_seq = KvCache::new(kv_cfg_g4).unwrap();
        let mut scratch_b = TransformerScratch::for_arch(arch, 32);
        let mut scratch_s = TransformerScratch::for_arch(arch, 32);

        for l in 0..3u32 {
            let loaded = prefetcher.take_layer(l).unwrap();
            let mut ctx_b = ForwardLayerContext {
                recurrent: None,
                ple_input: Some(&ple_batch),
                lora: None,
                ..ForwardLayerContext::default()
            };
            forward_layer_batch_ex(
                &engine,
                &index,
                arch,
                &loaded,
                0,
                batch_size,
                &mut h_batch,
                &mut kv_batch,
                None,
                &mut ctx_b,
                &mut scratch_b,
            )
            .unwrap();

            for t in 0..batch_size {
                let mut ctx_s = ForwardLayerContext {
                    recurrent: None,
                    ple_input: Some(&ple_batch[t * ple_dim..(t + 1) * ple_dim]),
                    lora: None,
                    ..ForwardLayerContext::default()
                };
                forward_layer_ex(
                    &engine,
                    &index,
                    arch,
                    &loaded,
                    t,
                    &mut h_seq[t * hidden..(t + 1) * hidden],
                    &mut kv_seq,
                    None,
                    &mut ctx_s,
                    &mut scratch_s,
                )
                .unwrap();
            }
            prefetcher.release_layer(loaded, false).unwrap();
        }

        let max_diff = h_batch
            .iter()
            .zip(h_seq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Gemma 4 batched vs sequential parity mismatch: max_diff={max_diff}"
        );
        drop(prefetcher);
        let _ = fs::remove_file(&path_g4);

        // Case 2: Qwen 3.5 dense full-attention layer (gated 2*q_dim Q + attn_post_norm as Pre-FFN).
        let path_q35 = temp_gguf_path("parity_qwen35_batch");
        let hd = 16usize;
        let q_dim = n_heads * hd;
        let kv_dim = hd;
        let q35_tensors = vec![
            ("token_embd.weight".to_owned(), vec![hidden as u64, vocab as u64], GgmlType::F32, f32_matrix(vocab, hidden, 0.1)),
            ("blk.0.attn_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.attn_q.weight".to_owned(), vec![hidden as u64, (2 * q_dim) as u64], GgmlType::F32, f32_matrix(2 * q_dim, hidden, 0.2)),
            ("blk.0.attn_k.weight".to_owned(), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, 0.3)),
            ("blk.0.attn_v.weight".to_owned(), vec![hidden as u64, kv_dim as u64], GgmlType::F32, f32_matrix(kv_dim, hidden, 0.4)),
            ("blk.0.attn_q_norm.weight".to_owned(), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])),
            ("blk.0.attn_k_norm.weight".to_owned(), vec![hd as u64], GgmlType::F32, f32_bytes(&vec![1.0f32; hd])),
            ("blk.0.attn_output.weight".to_owned(), vec![q_dim as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, q_dim, 0.5)),
            ("blk.0.post_attention_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()),
            ("blk.0.ffn_gate.weight".to_owned(), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, 0.6)),
            ("blk.0.ffn_up.weight".to_owned(), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, 0.7)),
            ("blk.0.ffn_down.weight".to_owned(), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, 0.8)),
        ];
        build_custom_gguf(
            &path_q35,
            "qwen35",
            9,
            |buf| {
                write_kv_u32(buf, "qwen35.block_count", 1);
                write_kv_u32(buf, "qwen35.context_length", 32);
                write_kv_u32(buf, "qwen35.embedding_length", hidden as u32);
                write_kv_u32(buf, "qwen35.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "qwen35.attention.head_count_kv", 1);
                write_kv_u32(buf, "qwen35.attention.key_length", hd as u32);
                write_kv_u32(buf, "qwen35.feed_forward_length", ffn as u32);
                write_kv_u32(buf, "qwen35.full_attention_interval", 1);
                write_kv_f32(buf, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &q35_tensors,
        );

        let idx_q = GgufIndex::from_file(&path_q35, &ParseOptions::default()).unwrap();
        let lay_q = ModelLayout::from_gguf(&idx_q);
        let arch_q = &lay_q.arch;
        let mut pref_q =
            LayerPrefetcher::open(&path_q35, &idx_q, &lay_q, PrefetchConfig::default()).unwrap();
        let loaded_q = pref_q.take_layer(0).unwrap();
        let init_q: Vec<f32> = (0..batch_size * hidden)
            .map(|i| ((i as f32 * 0.29).cos()) * 0.5)
            .collect();
        let mut h_qb = init_q.clone();
        let mut h_qs = init_q;
        let kv_cfg_q = KvCacheConfig {
            n_layers: 1,
            n_kv_heads: 1,
            head_dim: hd,
            max_seq_len: 32,
            precision: KvCachePrecision::F32,
        };
        let mut kv_qb = KvCache::new(kv_cfg_q).unwrap();
        let mut kv_qs = KvCache::new(kv_cfg_q).unwrap();
        let mut sc_qb = TransformerScratch::for_arch(arch_q, 32);
        let mut sc_qs = TransformerScratch::for_arch(arch_q, 32);
        let mut ctx_empty = ForwardLayerContext::default();
        forward_layer_batch_ex(
            &engine,
            &idx_q,
            arch_q,
            &loaded_q,
            0,
            batch_size,
            &mut h_qb,
            &mut kv_qb,
            None,
            &mut ctx_empty,
            &mut sc_qb,
        )
        .unwrap();
        for t in 0..batch_size {
            forward_layer_ex(
                &engine,
                &idx_q,
                arch_q,
                &loaded_q,
                t,
                &mut h_qs[t * hidden..(t + 1) * hidden],
                &mut kv_qs,
                None,
                &mut ctx_empty,
                &mut sc_qs,
            )
            .unwrap();
        }
        pref_q.release_layer(loaded_q, false).unwrap();
        let max_diff_q = h_qb
            .iter()
            .zip(h_qs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_q < 1e-4,
            "Qwen 3.5 batched vs sequential parity mismatch: max_diff={max_diff_q}"
        );
        drop(pref_q);
        let _ = fs::remove_file(&path_q35);
    }

    #[test]
    fn runtime_lora_shifts_forward_logits_and_matches_batch_prefill() {
        let model_path = temp_gguf_path("zp_lora_base");
        let lora_path = temp_gguf_path("zp_lora_adapter");
        write_synthetic_model(&model_path, false, false);

        // Build a real GGUF LoRA adapter targeting attention Q, FFN down, and LM head (`output.weight`).
        let hidden = 128usize;
        let vocab = 14usize;
        let rank = 4usize;
        let lora_tensors = vec![
            (
                "blk.0.attn_q.weight.lora_a".to_owned(),
                vec![hidden as u64, rank as u64],
                GgmlType::F32,
                f32_matrix(rank, hidden, 0.31),
            ),
            (
                "blk.0.attn_q.weight.lora_b".to_owned(),
                vec![rank as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, rank, 0.73),
            ),
            (
                "blk.1.ffn_down.weight.lora_a".to_owned(),
                vec![hidden as u64, rank as u64],
                GgmlType::F32,
                f32_matrix(rank, hidden, 0.41),
            ),
            (
                "blk.1.ffn_down.weight.lora_b".to_owned(),
                vec![rank as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, rank, 0.89),
            ),
            (
                "output.weight.lora_a".to_owned(),
                vec![hidden as u64, rank as u64],
                GgmlType::F32,
                f32_matrix(rank, hidden, 0.53),
            ),
            (
                "output.weight.lora_b".to_owned(),
                vec![rank as u64, vocab as u64],
                GgmlType::F32,
                f32_matrix(vocab, rank, 0.97),
            ),
        ];
        build_custom_gguf(
            &lora_path,
            "llama",
            1,
            |buf| {
                write_kv_f32(buf, "adapter.lora.alpha", 8.0);
            },
            &lora_tensors,
        );

        let mut rt = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(32),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let prompt = [1u32, 3, 4];

        // 1. Baseline forward without any LoRA adapter.
        rt.clear_kv_cache();
        for (pos, &tok) in prompt.iter().enumerate() {
            rt.forward_token(tok, pos, pos + 1 == prompt.len()).unwrap();
        }
        let base_logits = rt.last_logits().to_vec();

        // 2. Attach LoRA with scale = 0.0 -> must be bit-identical to baseline.
        rt.attach_lora_adapter(&lora_path, 0.0).unwrap();
        rt.clear_kv_cache();
        for (pos, &tok) in prompt.iter().enumerate() {
            rt.forward_token(tok, pos, pos + 1 == prompt.len()).unwrap();
        }
        let zero_logits = rt.last_logits().to_vec();
        let zero_diff = base_logits
            .iter()
            .zip(zero_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            zero_diff < 1e-6,
            "LoRA scale=0.0 must match baseline logits, got max_diff={zero_diff}"
        );

        // 3. Attach LoRA with scale = 1.5 -> MUST measurably transform live logits!
        rt.clear_lora_adapters();
        let adapted_count = rt.attach_lora_adapter(&lora_path, 1.5).unwrap();
        assert_eq!(adapted_count, 3);

        rt.clear_kv_cache();
        for (pos, &tok) in prompt.iter().enumerate() {
            rt.forward_token(tok, pos, pos + 1 == prompt.len()).unwrap();
        }
        let lora_seq_logits = rt.last_logits().to_vec();
        let shift_vs_base = base_logits
            .iter()
            .zip(lora_seq_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            shift_vs_base > 0.05,
            "LoRA scale=1.5 failed to alter forward pass logits (shift={shift_vs_base})"
        );

        // 4. Batched prefill with LoRA active must match sequential token-by-token forward pass!
        rt.clear_kv_cache();
        rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        let lora_batch_logits = rt.last_logits().to_vec();
        let parity_diff = lora_seq_logits
            .iter()
            .zip(lora_batch_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            parity_diff < 1e-4,
            "LoRA batched prefill vs sequential decode parity mismatch: max_diff={parity_diff}"
        );

        drop(rt);
        let _ = fs::remove_file(&model_path);
        let _ = fs::remove_file(&lora_path);
    }

    #[test]
    fn governance_enforces_daily_token_budget_and_records_real_audit_telemetry() {
        let model_path = temp_gguf_path("zp_gov_model");
        write_synthetic_model(&model_path, false, false);

        let base_dir = std::env::temp_dir().join(format!(
            "cipanion_zp_gov_{}_{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&base_dir).unwrap();
        let rbac_path = base_dir.join("rbac.json");
        let audit_path = base_dir.join("audit.jsonl");

        fs::write(
            &rbac_path,
            r#"{
              "keys": [
                {
                  "id": "tight-budget-user",
                  "key": "sk-tight-budget",
                  "role": "inference",
                  "daily_token_budget": 3
                },
                {
                  "id": "audit-admin",
                  "key": "sk-audit-admin",
                  "role": "admin"
                }
              ]
            }"#,
        )
        .unwrap();

        let runtime = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(32),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let srv_cfg = ServerConfig {
            rbac_file: Some(rbac_path.clone()),
            audit_log: Some(audit_path.clone()),
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(Some(runtime))),
                RuntimeProfile::Balanced,
                srv_cfg,
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(30));

        // 1. First request under tight-budget-user succeeds (consumes prompt + completion > 3 tokens).
        let req_body = r#"{"model":"default","prompt":"hello world","max_tokens":4,"temperature":0.0}"#;
        let resp1 = http_exchange(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-tight-budget\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                req_body.len(),
                req_body
            ),
        );
        assert!(resp1.starts_with("HTTP/1.1 200"), "expected 200 on req 1, got: {resp1}");

        // 2. Second request with the SAME key MUST be rejected with HTTP 429 (daily token budget enforced!).
        let resp2 = http_exchange(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-tight-budget\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                req_body.len(),
                req_body
            ),
        );
        assert!(
            resp2.starts_with("HTTP/1.1 429"),
            "expected HTTP 429 QuotaExceeded on req 2 after exceeding daily_token_budget, got: {resp2}"
        );

        // 3. Malformed request under admin key returns HTTP 400 — verify audit logs real status=400!
        let bad_body = "{not-valid-json";
        let resp3 = http_exchange(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-audit-admin\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                bad_body.len(),
                bad_body
            ),
        );
        assert!(resp3.starts_with("HTTP/1.1 400"), "expected 400 on malformed JSON, got: {resp3}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();

        // 4. Cryptographically verify the SHA-256 hash-chained audit log and assert real token/status fields!
        let verify = verify_audit_log_chain(&audit_path).unwrap();
        assert!(
            verify.valid,
            "audit hash chain invalid at line {:?}",
            verify.first_corrupt_line
        );
        assert!(
            verify.entries_checked >= 3,
            "expected >= 3 audit entries, got {}",
            verify.entries_checked
        );

        let lines: Vec<JsonValue> = fs::read_to_string(&audit_path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| parse_json(l).unwrap())
            .collect();

        let ok_entry = lines
            .iter()
            .find(|e| {
                e.get("key_id").and_then(JsonValue::as_str) == Some("tight-budget-user")
                    && e.get("status").and_then(JsonValue::as_u64) == Some(200)
            })
            .expect("expected 200 audit entry for tight-budget-user");
        let p_tok = ok_entry
            .get("prompt_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let c_tok = ok_entry
            .get("completion_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        assert!(
            p_tok > 0 && c_tok > 0,
            "audit entry must record real non-zero prompt_tokens ({p_tok}) and completion_tokens ({c_tok})"
        );
        assert!(
            !ok_entry
                .get("model")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .is_empty(),
            "audit entry must record resolved model name"
        );

        assert!(
            lines.iter().any(|e| {
                e.get("key_id").and_then(JsonValue::as_str) == Some("audit-admin")
                    && e.get("status").and_then(JsonValue::as_u64) == Some(400)
            }),
            "audit log must record real HTTP 400 status instead of hardcoded 200"
        );

        let _ = fs::remove_dir_all(&base_dir);
        let _ = fs::remove_file(&model_path);
    }

    #[test]
    fn multi_model_pool_coresidency_and_http_modelfile_alias() {
        let alpha_path = temp_gguf_path("zp_pool_alpha");
        let beta_path = temp_gguf_path("zp_pool_beta");
        write_synthetic_model(&alpha_path, false, false);
        write_synthetic_model(&beta_path, false, true);

        let alpha_stem = alpha_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap()
            .to_owned();
        let beta_stem = beta_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap()
            .to_owned();
        let alias_name = format!("zp-alias-{}", std::process::id());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let srv_cfg = ServerConfig {
            max_loaded_models: 2,
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                srv_cfg,
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(30));

        // 1. Load model Alpha, then load model Beta -> BOTH stay resident in RAM (`loaded_models == 2`).
        let load_a = format!(
            r#"{{"path":{},"profile":"balanced","keep_existing":true}}"#,
            json_string(&alpha_path.to_string_lossy())
        );
        let resp_a = http_exchange(
            addr,
            &format!(
                "POST /api/models/load HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                load_a.len(),
                load_a
            ),
        );
        assert!(resp_a.starts_with("HTTP/1.1 200"), "load alpha failed: {resp_a}");

        let load_b = format!(
            r#"{{"path":{},"profile":"balanced","keep_existing":true}}"#,
            json_string(&beta_path.to_string_lossy())
        );
        let resp_b = http_exchange(
            addr,
            &format!(
                "POST /api/models/load HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                load_b.len(),
                load_b
            ),
        );
        assert!(resp_b.starts_with("HTTP/1.1 200"), "load beta failed: {resp_b}");

        let gov_resp = http_exchange(
            addr,
            "GET /v1/admin/governance HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            gov_resp.contains(r#""loaded_models":2"#),
            "expected 2 co-resident loaded models in pool, got: {gov_resp}"
        );

        let ps_resp = http_exchange(
            addr,
            "GET /api/ps HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let ps_json = parse_json(ps_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let ps_models = ps_json
            .get("models")
            .and_then(JsonValue::as_array)
            .expect("GET /api/ps must return a models array");
        assert_eq!(
            ps_models.len(),
            2,
            "GET /api/ps must list both co-resident models, got: {ps_resp}"
        );
        assert!(
            ps_resp.contains(&alpha_stem),
            "GET /api/ps must include pooled model Alpha ({alpha_stem}), got: {ps_resp}"
        );
        let _ = &beta_stem;

        // 2. Serve inference directly against secondary pooled model Alpha without unloading Beta.
        let comp_a = format!(
            r#"{{"model":{},"prompt":"hello","max_tokens":3,"temperature":0.0}}"#,
            json_string(&alpha_stem)
        );
        let resp_comp_a = http_exchange(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                comp_a.len(),
                comp_a
            ),
        );
        assert!(
            resp_comp_a.starts_with("HTTP/1.1 200"),
            "pooled model Alpha completion failed: {resp_comp_a}"
        );

        let gov_after = http_exchange(
            addr,
            "GET /v1/admin/governance HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            gov_after.contains(r#""loaded_models":2"#),
            "serving pooled model Alpha must NOT evict Beta: {gov_after}"
        );

        // 3. Create an Ollama-compatible Modelfile alias via POST /api/create and invoke it over HTTP!
        let mf_text = format!(
            "FROM {}\nSYSTEM Respond concisely.\nPARAMETER temperature 0.0\nPARAMETER num_predict 2\n",
            alpha_path.to_string_lossy()
        );
        let create_body = format!(
            r#"{{"name":{},"modelfile":{},"stream":false}}"#,
            json_string(&alias_name),
            json_string(&mf_text)
        );
        let create_resp = http_exchange(
            addr,
            &format!(
                "POST /api/create HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                create_body.len(),
                create_body
            ),
        );
        assert!(
            create_resp.starts_with("HTTP/1.1 200"),
            "POST /api/create failed: {create_resp}"
        );

        let alias_chat_body = format!(
            r#"{{"model":{},"messages":[{{"role":"user","content":"hello"}}],"stream":false}}"#,
            json_string(&alias_name)
        );
        let alias_chat_resp = http_exchange(
            addr,
            &format!(
                "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                alias_chat_body.len(),
                alias_chat_body
            ),
        );
        assert!(
            alias_chat_resp.starts_with("HTTP/1.1 200"),
            "POST /api/chat with Modelfile alias failed: {alias_chat_resp}"
        );
        let alias_json = parse_json(alias_chat_resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let eval_count = alias_json
            .get("eval_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(99);
        assert!(
            eval_count <= 2,
            "Modelfile PARAMETER num_predict 2 must cap generated tokens, got eval_count={eval_count}"
        );

        shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
        let _ = delete_model_alias(&alias_name);
        let _ = fs::remove_file(&alpha_path);
        let _ = fs::remove_file(&beta_path);
    }

    #[test]
    fn multi_slot_continuous_batching_matches_single_slot_and_reuses_radix_prefix() {
        let model_path = temp_gguf_path("zp_batch_slots");
        write_synthetic_model(&model_path, false, false);

        let greedy = GenerationParams {
            max_tokens: 6,
            sampling: SamplingParams::greedy(),
            ..GenerationParams::default()
        };

        // Two distinct prompts sharing an 18-token common prefix (> KV_PAGE_TOKENS = 16).
        let p1 = [
            1u32, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 3, 4, 5, 6, 7, 8, 9,
        ];
        let p2 = [
            1u32, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 3, 4, 5, 6, 7, 8, 10,
        ];

        // Single-slot reference runs on a fresh runtime.
        let mut rt_ref = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        rt_ref.clear_kv_cache();
        let ref1 = rt_ref.generate_from_tokens(&p1, &greedy, |_| true).unwrap();
        rt_ref.clear_kv_cache();
        let ref2 = rt_ref.generate_from_tokens(&p2, &greedy, |_| true).unwrap();
        drop(rt_ref);

        // Concurrent lock-step multi-slot run on a fresh runtime (empty radix tree at start).
        let mut rt_batch = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        let reqs: Vec<(&[u32], GenerationParams)> = vec![(&p1, greedy.clone()), (&p2, greedy)];
        let results = rt_batch.generate_batch_concurrent(&reqs).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].text, ref1.text,
            "slot 0 output diverged from single-slot reference"
        );
        assert_eq!(
            results[1].text, ref2.text,
            "slot 1 output diverged from single-slot reference"
        );
        assert_eq!(results[0].generated_tokens, ref1.generated_tokens);
        assert_eq!(results[1].generated_tokens, ref2.generated_tokens);
        assert!(
            results[1].prefix_cache_tokens >= 16,
            "slot 1 must reuse >= 16 shared prefix tokens (1 Radix KV page) populated by slot 0, got {}",
            results[1].prefix_cache_tokens
        );

        drop(rt_batch);
        let _ = fs::remove_file(&model_path);
    }

    #[test]
    fn neural_systemone_logits_embedding_hybrid_and_standby_guard() {
        let model_path = temp_gguf_path("zp_sys1_neural_llm");
        write_synthetic_model(&model_path, false, false);

        // 1. Standby server: `engine: "neural"` MUST return honest HTTP 400, while `hybrid` falls back cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                ServerConfig::default(),
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(25));

        let neural_body = r#"{
            "engine": "neural",
            "state": "Customer reports database outage on production server.",
            "questions": {
                "urgent": { "type": "noul", "instructions": "Is this urgent?" },
                "dept": {
                    "type": "choice",
                    "instructions": "Select department.",
                    "criteria": {
                        "infra": "Server or database outage",
                        "billing": "Invoice or payment"
                    }
                },
                "severity": {
                    "type": "score",
                    "instructions": "Rate severity.",
                    "criteria": ["Low", "Medium", "Critical"]
                }
            }
        }"#;
        let standby_neural = http_exchange(
            addr,
            &format!(
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                neural_body.len(),
                neural_body
            ),
        );
        assert!(
            standby_neural.starts_with("HTTP/1.1 400"),
            "standby neural System-1 must honestly reject with 400 when no model is loaded, got: {standby_neural}"
        );

        let hybrid_body = neural_body.replace(r#""engine": "neural""#, r#""engine": "hybrid""#);
        let standby_hybrid = http_exchange(
            addr,
            &format!(
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                hybrid_body.len(),
                hybrid_body
            ),
        );
        assert!(
            standby_hybrid.starts_with("HTTP/1.1 200")
                && standby_hybrid.contains("cipanion-tap-bitnet-1.58"),
            "standby hybrid System-1 must fall back cleanly to BitNet TAP, got: {standby_hybrid}"
        );

        // 2. Load the GGUF LLM into the live server and verify real single-pass neural logit scoring!
        let load_body = format!(
            r#"{{"path":{},"profile":"balanced"}}"#,
            json_string(&model_path.to_string_lossy())
        );
        let load_resp = http_exchange(
            addr,
            &format!(
                "POST /api/models/load HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                load_body.len(),
                load_body
            ),
        );
        assert!(load_resp.starts_with("HTTP/1.1 200"), "load failed: {load_resp}");

        let live_neural = http_exchange(
            addr,
            &format!(
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                neural_body.len(),
                neural_body
            ),
        );
        assert!(
            live_neural.starts_with("HTTP/1.1 200"),
            "live neural System-1 failed: {live_neural}"
        );
        let neural_json = parse_json(live_neural.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(
            neural_json.get("engine").and_then(JsonValue::as_str),
            Some("cipanion-neural-logits")
        );
        let in_toks = neural_json
            .get("usage")
            .and_then(|u| u.get("input_tokens"))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        assert!(in_toks > 0, "neural logit scoring must consume real prompt tokens");
        let dept_probs = neural_json
            .get("answers")
            .and_then(|a| a.get("dept"))
            .and_then(|d| d.get("probabilities"))
            .and_then(JsonValue::as_object)
            .expect("dept choice probabilities missing");
        let prob_sum: f64 = dept_probs
            .values()
            .filter_map(JsonValue::as_f64)
            .sum();
        assert!(
            (prob_sum - 1.0).abs() < 0.01,
            "choice probabilities must sum to 1.0, got {prob_sum}"
        );

        // 3. Hybrid mode with loaded GGUF LLM blends neural + TAP signals.
        let live_hybrid = http_exchange(
            addr,
            &format!(
                "POST /v1/systemone HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                hybrid_body.len(),
                hybrid_body
            ),
        );
        assert!(
            live_hybrid.starts_with("HTTP/1.1 200")
                && live_hybrid.contains(r#""engine":"cipanion-hybrid-tap-neural""#),
            "expected hybrid neural+TAP engine label, got: {live_hybrid}"
        );

        // 4. Neural Dual-System Router (`POST /v1/tap/route` with `"engine":"neural"`).
        let route_body = r#"{"prompt":"Classify this urgent outage","engine":"neural"}"#;
        let route_resp = http_exchange(
            addr,
            &format!(
                "POST /v1/tap/route HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                route_body.len(),
                route_body
            ),
        );
        assert!(
            route_resp.starts_with("HTTP/1.1 200")
                && route_resp.contains(r#""engine":"cipanion-neural-logits""#),
            "expected neural route response, got: {route_resp}"
        );

        shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();

        // 5. Embedding-only GGUF model exercises the `cipanion-neural-embedding` cosine path!
        let emb_path = temp_gguf_path("embeddinggemma_zp_sys1");
        write_synthetic_model(&emb_path, false, false);
        let mut emb_rt = CipanionRuntime::open(
            &emb_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();
        assert!(
            emb_rt.is_embedding_only(),
            "filename containing embeddinggemma must be detected as embedding-only"
        );
        let tap = TapSystemOneEngine::default();
        let req = tap.parse_request_json(neural_body).unwrap();
        let emb_resp = tap.evaluate_with_neural(&req, &mut emb_rt, None).unwrap();
        assert_eq!(emb_resp.engine, "cipanion-neural-embedding");
        assert!(emb_resp.usage.input_tokens > 0);
        assert!(emb_resp.answers.contains_key("dept"));
        assert!(emb_resp.answers.contains_key("urgent"));
        assert!(emb_resp.answers.contains_key("severity"));

        drop(emb_rt);
        let _ = fs::remove_file(&model_path);
        let _ = fs::remove_file(&emb_path);
    }

    #[test]
    fn http_micro_batcher_and_runtime_lora_api_work_end_to_end() {
        let model_path = temp_gguf_path("http_batcher_lora_model");
        let lora_path = temp_gguf_path("http_batcher_lora_adapter");
        write_synthetic_model(&model_path, false, false);

        let hidden = 128usize;
        let vocab = 14usize;
        let rank = 4usize;
        let lora_tensors = vec![
            (
                "blk.0.attn_q.weight.lora_a".to_owned(),
                vec![hidden as u64, rank as u64],
                GgmlType::F32,
                f32_matrix(rank, hidden, 0.23),
            ),
            (
                "blk.0.attn_q.weight.lora_b".to_owned(),
                vec![rank as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, rank, 0.61),
            ),
            (
                "output.weight.lora_a".to_owned(),
                vec![hidden as u64, rank as u64],
                GgmlType::F32,
                f32_matrix(rank, hidden, 0.47),
            ),
            (
                "output.weight.lora_b".to_owned(),
                vec![rank as u64, vocab as u64],
                GgmlType::F32,
                f32_matrix(vocab, rank, 0.83),
            ),
        ];
        build_custom_gguf(
            &lora_path,
            "llama",
            1,
            |buf| {
                write_kv_f32(buf, "adapter.lora.alpha", 8.0);
            },
            &lora_tensors,
        );

        let runtime = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let srv_cfg = ServerConfig {
            num_parallel: 4,
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(Some(runtime))),
                RuntimeProfile::Balanced,
                srv_cfg,
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(30));

        // 1. Verify Runtime LoRA HTTP endpoints (`GET/POST /api/models/lora`, `/api/models/lora/clear`).
        let empty_lora = http_exchange(
            addr,
            "GET /api/models/lora HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(empty_lora.contains(r#""adapters":[]"#), "got: {empty_lora}");

        let attach_body = format!(
            r#"{{"path":{},"scale":1.5}}"#,
            json_string(&lora_path.to_string_lossy())
        );
        let attach_resp = http_exchange(
            addr,
            &format!(
                "POST /api/models/lora HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                attach_body.len(),
                attach_body
            ),
        );
        assert!(
            attach_resp.starts_with("HTTP/1.1 200")
                && attach_resp.contains(r#""adapted_tensors":2"#)
                && attach_resp.contains(r#""total_adapters":1"#),
            "POST /api/models/lora failed: {attach_resp}"
        );

        let list_lora = http_exchange(
            addr,
            "GET /api/models/lora HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            list_lora.contains(r#""adapted_tensors":2"#),
            "GET /api/models/lora must list attached adapter: {list_lora}"
        );

        let clear_lora = http_exchange(
            addr,
            "POST /api/models/lora/clear HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        assert!(
            clear_lora.starts_with("HTTP/1.1 200") && clear_lora.contains(r#""cleared":true"#),
            "POST /api/models/lora/clear failed: {clear_lora}"
        );

        // 2. Concurrent HTTP burst across 4 simultaneous client threads hitting `/v1/completions`
        //    and `/v1/chat/completions` on the SAME loaded model via `HttpMicroBatcher`.
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut workers = Vec::new();
        for idx in 0..4usize {
            let b = Arc::clone(&barrier);
            workers.push(thread::spawn(move || {
                let body = if idx % 2 == 0 {
                    format!(
                        r#"{{"model":"default","prompt":"hello world cipanion rust {}","max_tokens":10,"temperature":0.0}}"#,
                        idx
                    )
                } else {
                    format!(
                        r#"{{"model":"default","messages":[{{"role":"user","content":"hello world {}"}}],"max_tokens":10,"temperature":0.0}}"#,
                        idx
                    )
                };
                let endpoint = if idx % 2 == 0 {
                    "/v1/completions"
                } else {
                    "/v1/chat/completions"
                };
                let raw = format!(
                    "POST {endpoint} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                b.wait();
                http_exchange(addr, &raw)
            }));
        }
        for (idx, w) in workers.into_iter().enumerate() {
            let resp = w.join().expect("client worker thread joined");
            assert!(
                resp.starts_with("HTTP/1.1 200"),
                "concurrent request {idx} failed: {resp}"
            );
            assert!(
                resp.contains(r#""choices""#) && resp.contains(r#""usage""#),
                "concurrent request {idx} malformed JSON: {resp}"
            );
        }

        let gov = http_exchange(
            addr,
            "GET /v1/admin/governance HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            gov.contains(r#""batcher_runs""#) && gov.contains(r#""batcher_requests""#),
            "governance telemetry must expose batcher counters: {gov}"
        );

        // 3. Verify Studio WebUI includes the new TAP Engine Mode selector, Co-Resident Pool, and LoRA controls.
        assert!(INDEX_HTML.contains("tapEngineSel"));
        assert!(INDEX_HTML.contains("chkKeepExisting"));
        assert!(INDEX_HTML.contains("hubResidentList"));
        assert!(INDEX_HTML.contains("btnAttachLora"));

        shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
        let _ = fs::remove_file(&model_path);
        let _ = fs::remove_file(&lora_path);
    }

    #[test]
    fn ollama_lmstudio_autoimport_keepalive_responses_fim_mcp_and_ckv_end_to_end() {
        let base_dir = std::env::temp_dir().join(format!(
            "cipanion_mega_e2e_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let ollama_root = base_dir.join("ollama_models");
        let lms_root = base_dir.join("lmstudio_models");
        let manifests_dir = ollama_root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("qwen3");
        let blobs_dir = ollama_root.join("blobs");
        fs::create_dir_all(&manifests_dir).unwrap();
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::create_dir_all(lms_root.join("vendor").join("demo")).unwrap();

        // 1. Build a real synthetic GGUF blob inside Ollama blobs + manifest + LM Studio GGUF.
        let ollama_blob = blobs_dir.join("sha256-deadbeef12345678");
        write_synthetic_model(&ollama_blob, false, false);
        let manifest_json = r#"{"schemaVersion":2,"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:deadbeef12345678","size":1024}]}"#;
        fs::write(manifests_dir.join("8b"), manifest_json).unwrap();

        let lms_model = lms_root
            .join("vendor")
            .join("demo")
            .join("demo-coder-q4.gguf");
        fs::copy(&ollama_blob, &lms_model).unwrap();

        // Verify zero-copy scanners discover both Ollama & LM Studio models cleanly.
        let ollama_found = scan_ollama_models_in_dir(&ollama_root);
        assert_eq!(ollama_found.len(), 1);
        assert_eq!(ollama_found[0].display_name, "qwen3:8b");
        assert_eq!(ollama_found[0].source, "ollama");
        assert_eq!(ollama_found[0].path, ollama_blob);

        let lms_found = scan_lmstudio_models_in_dir(&lms_root);
        assert_eq!(lms_found.len(), 1);
        assert_eq!(lms_found[0].display_name, "demo-coder-q4");
        assert_eq!(lms_found[0].source, "lmstudio");

        // 2. Persistent Disk KV-Cache (.ckv) direct roundtrip + corruption & fingerprint checks.
        let mut rt = CipanionRuntime::open(&lms_model, RuntimeConfig::default()).unwrap();
        let gen_p = GenerationParams {
            max_tokens: 4,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            ..GenerationParams::default()
        };
        let first_run = rt.generate("hello world", &gen_p, |_| true).unwrap();
        assert!(rt.cached_token_count() >= first_run.prompt_tokens);
        let ckv_path = base_dir.join("prefix_state.ckv");
        let saved_bytes = rt.save_kv_snapshot(&ckv_path).unwrap();
        assert!(saved_bytes > 48);

        let saved_count = rt.cached_token_count();
        rt.clear_kv_cache();
        assert_eq!(rt.cached_token_count(), 0);
        let restored = rt.load_kv_snapshot(&ckv_path).unwrap();
        assert_eq!(restored, saved_count);
        assert_eq!(rt.cached_token_count(), saved_count);

        // Tampering a single byte must fail checksum verification.
        let mut corrupt = fs::read(&ckv_path).unwrap();
        corrupt[10] ^= 0x55;
        let bad_ckv = base_dir.join("corrupt.ckv");
        fs::write(&bad_ckv, &corrupt).unwrap();
        assert!(rt.load_kv_snapshot(&bad_ckv).is_err());

        // 3. Spin up standby HTTP server (no model loaded) and test:
        //    - On-demand auto-load by path
        //    - OpenAI POST /v1/responses (JSON & SSE)
        //    - FIM `suffix` on /v1/completions and /api/generate
        //    - Native MCP POST /mcp (initialize, tools/list, tools/call) + stdio loop
        //    - keep_alive: 0 auto-unload freeing the runtime slot
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = ServerConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            read_timeout: Some(std::time::Duration::from_secs(10)),
            api_key: None,
            rbac_file: None,
            audit_log: None,
            max_loaded_models: 2,
            num_parallel: 2,
            ..ServerConfig::default()
        };
        let handle = std::thread::spawn(move || {
            let _ = serve_on_listener_optional(
                listener,
                Arc::new(Mutex::new(None)),
                RuntimeProfile::Balanced,
                cfg,
                shutdown_srv,
            );
        });

        let post_json = |path: &str, body: &str| -> String {
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            http_exchange(addr, &req)
        };

        // 3a. OpenAI /v1/responses auto-loads model from standby and returns completed response.
        let model_json_str = json_string(&lms_model.to_string_lossy());
        let resp_body = format!(
            r#"{{"model":{model_json_str},"instructions":"Be brief.","input":"hello","max_output_tokens":3,"temperature":0.0}}"#
        );
        let r_resp = post_json("/v1/responses", &resp_body);
        assert!(
            r_resp.starts_with("HTTP/1.1 200 OK"),
            "/v1/responses failed: {r_resp}"
        );
        assert!(
            r_resp.contains(r#""object":"response""#) && r_resp.contains(r#""output_text""#),
            "/v1/responses payload unexpected: {r_resp}"
        );

        // 3b. OpenAI /v1/responses SSE streaming emits response.created + delta + completed.
        let resp_sse_body = format!(
            r#"{{"model":{model_json_str},"input":"hello","max_output_tokens":2,"temperature":0.0,"stream":true}}"#
        );
        let r_sse = post_json("/v1/responses", &resp_sse_body);
        assert!(
            r_sse.contains("event: response.created")
                && r_sse.contains("event: response.completed"),
            "/v1/responses SSE missing lifecycle events: {r_sse}"
        );

        // 3c. FIM suffix completion on /v1/completions and /api/generate.
        let fim_body = format!(
            r#"{{"model":{model_json_str},"prompt":"fn add(a: i32, b: i32) -> i32 {{\n    ","suffix":"\n}}","max_tokens":3,"temperature":0.0,"stream":false}}"#
        );
        let r_fim1 = post_json("/v1/completions", &fim_body);
        assert!(r_fim1.starts_with("HTTP/1.1 200 OK"), "FIM /v1/completions failed: {r_fim1}");
        let r_fim2 = post_json("/api/generate", &fim_body);
        assert!(r_fim2.starts_with("HTTP/1.1 200 OK"), "FIM /api/generate failed: {r_fim2}");

        // 3d. Native MCP JSON-RPC 2.0 over HTTP POST /mcp.
        let mcp_init = post_json(
            "/mcp",
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        );
        assert!(
            mcp_init.contains("protocolVersion") && mcp_init.contains("\"cipanion\""),
            "MCP initialize failed: {mcp_init}"
        );
        let mcp_tools = post_json("/mcp", r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
        assert!(
            mcp_tools.contains("cipanion_generate")
                && mcp_tools.contains("cipanion_systemone_decide")
                && mcp_tools.contains("cipanion_memory_recall"),
            "MCP tools/list missing core tools: {mcp_tools}"
        );
        let mcp_call = post_json(
            "/mcp",
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"cipanion_systemone_decide","arguments":{"state":"Database server down urgent","questions":{"urgent":{"type":"noul","instructions":"Is this urgent?"}}}}}"#,
        );
        assert!(
            mcp_call.contains("\"isError\":false") && mcp_call.contains("urgent"),
            "MCP tools/call failed: {mcp_call}"
        );

        // 3e. `keep_alive: 0` unloads the model immediately so `/api/ps` becomes empty.
        let ka_body = format!(
            r#"{{"model":{model_json_str},"prompt":"hi","max_tokens":1,"temperature":0.0,"stream":false,"keep_alive":0}}"#
        );
        let r_ka = post_json("/api/generate", &ka_body);
        assert!(r_ka.starts_with("HTTP/1.1 200 OK"), "keep_alive=0 request failed: {r_ka}");
        let ps = http_exchange(
            addr,
            "GET /api/ps HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            ps.contains(r#""models":[]"#),
            "keep_alive: 0 must unload model immediately, got: {ps}"
        );

        shutdown.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn physical_decode_threads_streaming_kv_shift_and_ngram_speculative_work_end_to_end() {
        use cipanion_compute::{ComputeConfig, ComputeEngine};
        use cipanion_scheduler::HardwareProfile;

        let path = temp_gguf_path("v031_three_upgrades");
        write_synthetic_model(&path, false, false);

        // 1. Physical-core prefill vs decode thread separation.
        let hw = HardwareProfile::detect();
        assert!(hw.physical_cpu_cores >= 1);
        assert!(hw.physical_cpu_cores <= hw.cpu_cores);
        assert_eq!(hw.recommended_prefill_threads(), hw.cpu_cores.max(1));
        assert_eq!(
            hw.recommended_decode_threads(),
            hw.physical_cpu_cores.max(1).min(hw.cpu_cores.max(1))
        );
        let auto_engine = ComputeEngine::new(ComputeConfig {
            num_threads: 0,
            decode_threads: 0,
            use_gpu: false,
            ..ComputeConfig::default()
        });
        assert!(auto_engine.decode_threads() >= 1);
        assert!(auto_engine.decode_threads() <= auto_engine.num_threads());
        let custom_engine = ComputeEngine::new(ComputeConfig {
            num_threads: 4,
            decode_threads: 2,
            use_gpu: false,
            ..ComputeConfig::default()
        });
        assert_eq!(custom_engine.num_threads(), 4);
        assert_eq!(custom_engine.decode_threads(), 2);

        // 2. StreamingLLM KV-cache Context Shift: generate 36 tokens inside a tiny `max_seq_len = 24` window!
        //    Without KV shift (`kv_shift_sinks = 0`), generation stops at ContextLimit (< 24 tokens).
        //    With KV shift (`kv_shift_sinks = 4`), generation seamlessly shifts KV in-place and produces all 36 tokens!
        let mut no_shift_cfg = RuntimeConfig {
            context_len: Some(24),
            kv_precision: KvCachePrecision::F16,
            num_threads: 2,
            decode_threads: 1,
            use_gpu: false,
            ngram_speculative: false,
            kv_shift_sinks: 0,
            ..RuntimeConfig::default()
        };
        let mut rt_no_shift = CipanionRuntime::open(&path, no_shift_cfg.clone()).unwrap();
        assert_eq!(rt_no_shift.decode_threads(), 1);
        let long_params = GenerationParams {
            max_tokens: 36,
            sampling: SamplingParams::greedy(),
            stop_sequences: Vec::new(),
            add_bos: Some(true),
            ..GenerationParams::default()
        };
        let stats_capped = rt_no_shift.generate("hello", &long_params, |_| true).unwrap();
        assert_eq!(stats_capped.stop_reason, StopReason::ContextLimit);
        assert_eq!(stats_capped.kv_context_shifts, 0);
        assert!(stats_capped.generated_tokens < 24);

        no_shift_cfg.kv_shift_sinks = 4;
        let mut rt_shift = CipanionRuntime::open(&path, no_shift_cfg).unwrap();
        let stats_shifted = rt_shift.generate("hello", &long_params, |_| true).unwrap();
        assert_eq!(stats_shifted.stop_reason, StopReason::MaxTokens);
        assert_eq!(stats_shifted.generated_tokens, 36);
        assert!(
            stats_shifted.kv_context_shifts >= 2,
            "expected >= 2 in-place StreamingLLM KV shifts for 36 tokens in 24-ctx window, got {}",
            stats_shifted.kv_context_shifts
        );

        // 3. Zero-RAM N-Gram / Prompt-Lookup Speculative Decoding + Adaptive K:
        //    Must be 100% bit-exact with non-speculative greedy baseline AND reduce NVMe streaming reads!
        let base_cfg = RuntimeConfig {
            context_len: Some(64),
            kv_precision: KvCachePrecision::F32,
            num_threads: 1,
            decode_threads: 1,
            use_gpu: false,
            ring_slots: Some(1),
            io_workers: 1,
            ngram_speculative: false,
            kv_shift_sinks: 4,
            ..RuntimeConfig::default()
        };
        let mut base_rt = CipanionRuntime::open(&path, base_cfg.clone()).unwrap();
        let spec_params = GenerationParams {
            max_tokens: 20,
            sampling: SamplingParams::greedy(),
            stop_sequences: Vec::new(),
            add_bos: Some(true),
            ..GenerationParams::default()
        };
        let base_stats = base_rt
            .generate("hello world hello world hello world", &spec_params, |_| true)
            .unwrap();
        assert_eq!(base_stats.speculative_rounds, 0);

        let mut ngram_cfg = base_cfg;
        ngram_cfg.ngram_speculative = true;
        ngram_cfg.draft_tokens = 4;
        let mut ngram_rt = CipanionRuntime::open(&path, ngram_cfg).unwrap();
        let ngram_stats = ngram_rt
            .generate("hello world hello world hello world", &spec_params, |_| true)
            .unwrap();

        // Bit-exact greedy parity!
        assert_eq!(ngram_stats.text, base_stats.text);
        assert_eq!(ngram_stats.generated_tokens, base_stats.generated_tokens);
        assert!(
            ngram_stats.speculative_rounds > 0,
            "expected N-gram speculative rounds > 0 on repetitive prompt/output"
        );
        assert!(
            ngram_stats.speculative_accepted > 0,
            "expected N-gram speculative accepted tokens > 0"
        );
        assert!(
            ngram_stats.nvme_bytes_read < base_stats.nvme_bytes_read,
            "expected N-gram speculative NVMe I/O ({}) < baseline ({})",
            ngram_stats.nvme_bytes_read,
            base_stats.nvme_bytes_read
        );

        // 4. Stochastic temperature > 0 N-gram delta-distribution rejection sampling runs cleanly.
        let stoch_params = GenerationParams {
            max_tokens: 14,
            sampling: SamplingParams {
                temperature: 0.7,
                top_k: 4,
                top_p: 0.95,
                repeat_penalty: 1.0,
                seed: 2026,
                ..SamplingParams::default()
            },
            stop_sequences: Vec::new(),
            add_bos: Some(true),
            ..GenerationParams::default()
        };
        ngram_rt.clear_kv_cache();
        let stoch_stats = ngram_rt
            .generate("hello world hello world hello world", &stoch_params, |_| true)
            .unwrap();
        assert!(stoch_stats.generated_tokens >= 1 && stoch_stats.generated_tokens <= 14);
        assert!(matches!(
            stoch_stats.stop_reason,
            StopReason::MaxTokens | StopReason::EndOfSequence
        ));

        // 5. Sliding-window Perplexity evaluation (`cipanion bench-ppl` core engine).
        let ppl_tokens = ngram_rt
            .tokenizer()
            .encode("hello world hello world hello world hello world", Some(true));
        let ppl = ngram_rt.evaluate_perplexity(&ppl_tokens, 4).unwrap();
        assert!(ppl.perplexity.is_finite() && ppl.perplexity >= 1.0);
        assert!(ppl.mean_nll.is_finite() && ppl.mean_nll >= 0.0);
        assert_eq!(ppl.evaluated_tokens, ppl_tokens.len() - 1);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn native_mtp_multi_token_prediction_is_bit_exact_and_drafts_losslessly() {
        let base_path = temp_gguf_path("native_mtp_base");
        let mtp_path = temp_gguf_path("native_mtp_head");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let vocab = 12usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let build_backbone = || {
            let mut tensors = vec![(
                "token_embd.weight".to_owned(),
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                f32_matrix(vocab, hidden, 0.15),
            )];
            for l in 0..2usize {
                let s = (l + 1) as f32 * 0.25;
                tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
                tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s)));
                tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.1)));
                tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.2)));
                tensors.push((format!("blk.{l}.attn_output.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.3)));
                tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
                tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.4)));
                tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.5)));
                tensors.push((format!("blk.{l}.ffn_down.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.6)));
            }
            tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors
        };

        let base_tensors = build_backbone();
        let mut mtp_tensors = build_backbone();
        // Append a Native MTP / NextN draft block (`blk.2.nextn.{enorm,hnorm,eh_proj}`).
        mtp_tensors.push(("blk.2.nextn.enorm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        mtp_tensors.push(("blk.2.nextn.hnorm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
        mtp_tensors.push(("blk.2.nextn.eh_proj.weight".to_owned(), vec![(2 * hidden) as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, 2 * hidden, 0.33)));

        let write_meta = |buf: &mut Vec<u8>, nextn: u32| {
            write_kv_u32(buf, "llama.block_count", 2);
            write_kv_u32(buf, "llama.context_length", 64);
            write_kv_u32(buf, "llama.embedding_length", hidden as u32);
            write_kv_u32(buf, "llama.attention.head_count", n_heads as u32);
            write_kv_u32(buf, "llama.attention.head_count_kv", n_kv as u32);
            write_kv_u32(buf, "llama.feed_forward_length", ffn as u32);
            write_kv_f32(buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
            if nextn > 0 {
                write_kv_u32(buf, "llama.nextn_predict_layers", nextn);
            }
        };

        build_custom_gguf(&base_path, "llama", 7, |b| write_meta(b, 0), &base_tensors);
        build_custom_gguf(&mtp_path, "llama", 8, |b| write_meta(b, 1), &mtp_tensors);

        let cfg = RuntimeConfig {
            use_gpu: false,
            ngram_speculative: false,
            context_len: Some(64),
            ..Default::default()
        };
        let mut base_rt = CipanionRuntime::open(&base_path, cfg.clone()).unwrap();
        let mut mtp_rt = CipanionRuntime::open(&mtp_path, cfg).unwrap();

        assert!(!base_rt.has_native_mtp());
        assert!(mtp_rt.has_native_mtp());
        assert_eq!(mtp_rt.mtp_block_count(), 1);

        let gen_params = GenerationParams {
            max_tokens: 10,
            sampling: SamplingParams::greedy(),
            ..GenerationParams::default()
        };
        let mut base_ids = Vec::new();
        let base_stats = base_rt
            .generate_from_tokens(&[1, 2, 3], &gen_params, |ev| {
                base_ids.push(ev.id);
                true
            })
            .unwrap();
        let mut mtp_ids = Vec::new();
        let mtp_stats = mtp_rt
            .generate_from_tokens(&[1, 2, 3], &gen_params, |ev| {
                mtp_ids.push(ev.id);
                true
            })
            .unwrap();

        assert_eq!(base_stats.speculative_rounds, 0);
        assert!(
            mtp_stats.speculative_rounds > 0,
            "expected Native MTP speculative rounds > 0"
        );
        assert!(mtp_stats.speculative_drafted > 0);
        // Lossless speculative verification MUST be 100% bit-exact with standard greedy decoding!
        assert_eq!(mtp_ids, base_ids);
        assert_eq!(mtp_stats.generated_tokens, base_stats.generated_tokens);

        let _ = fs::remove_file(&base_path);
        let _ = fs::remove_file(&mtp_path);
    }

    #[test]
    fn inkling2_loop_expands_logical_layers_and_runs_end_to_end() {
        let path = temp_gguf_path("inkling2_loop_e2e");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let vocab = 12usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.12),
        )];
        // 4 physical layers: Prelude [0], Looped Core [1, 2] x 3, Coda [3] => 8 logical steps!
        for l in 0..4usize {
            let s = (l + 1) as f32 * 0.2;
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s)));
            tensors.push((format!("blk.{l}.attn_k.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.1)));
            tensors.push((format!("blk.{l}.attn_v.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.2)));
            tensors.push((format!("blk.{l}.attn_output.weight"), vec![hidden as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, hidden, s + 0.3)));
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![hidden as u64], GgmlType::F32, ones_h.clone()));
            tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.4)));
            tensors.push((format!("blk.{l}.ffn_up.weight"), vec![hidden as u64, ffn as u64], GgmlType::F32, f32_matrix(ffn, hidden, s + 0.5)));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![ffn as u64, hidden as u64], GgmlType::F32, f32_matrix(hidden, ffn, s + 0.6)));
            if l == 1 || l == 2 {
                tensors.push((format!("blk.{l}.loop_attn_gain.weight"), vec![hidden as u64], GgmlType::F32, f32_bytes(&vec![0.5f32; hidden])));
                tensors.push((format!("blk.{l}.loop_mlp_gain.weight"), vec![hidden as u64], GgmlType::F32, f32_bytes(&vec![0.5f32; hidden])));
            }
        }
        tensors.push(("output_norm.weight".to_owned(), vec![hidden as u64], GgmlType::F32, ones_h));

        build_custom_gguf(
            &path,
            "inkling2_loop",
            10,
            |buf| {
                write_kv_u32(buf, "inkling2_loop.block_count", 4);
                write_kv_u32(buf, "inkling2_loop.context_length", 64);
                write_kv_u32(buf, "inkling2_loop.embedding_length", hidden as u32);
                write_kv_u32(buf, "inkling2_loop.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "inkling2_loop.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "inkling2_loop.feed_forward_length", ffn as u32);
                write_kv_f32(buf, "inkling2_loop.attention.layer_norm_rms_epsilon", 1e-5);
                write_kv_u32(buf, "inkling2_loop.loop.count", 3);
                write_kv_u32(buf, "inkling2_loop.loop.start", 1);
                write_kv_u32(buf, "inkling2_loop.loop.end", 3);
            },
            &tensors,
        );

        let cfg = RuntimeConfig {
            use_gpu: false,
            context_len: Some(64),
            ..Default::default()
        };
        let mut rt = CipanionRuntime::open(&path, cfg).unwrap();
        assert!(rt.is_looped_arch());
        // 1 prelude + (2 core * 3 loops) + 1 coda = 8 logical layers!
        assert_eq!(rt.logical_layer_count(), 8);

        let gen_params = GenerationParams {
            max_tokens: 6,
            sampling: SamplingParams::greedy(),
            ..GenerationParams::default()
        };
        let stats = rt.generate_from_tokens(&[1, 2, 3], &gen_params, |_| true).unwrap();
        assert!(stats.generated_tokens >= 1 && stats.generated_tokens <= 6);
        assert!(rt.last_logits().iter().all(|v| v.is_finite()));

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn smolvlm_template_and_dry_dedup_sampler_prevent_small_model_loops() {
        // 1. Verify SmolVLM2 `<end_of_utterance>` chat template detection & stop token handling.
        let vocab = vec![
            "<|endoftext|>".to_owned(),
            "<|im_start|>".to_owned(),
            "<|im_end|>".to_owned(),
            "hello".to_owned(),
            "world".to_owned(),
            "<end_of_utterance>".to_owned(),
        ];
        let types = vec![3, 3, 3, 1, 1, 3];
        let tok = Tokenizer::from_parts(
            TokenizerKind::Bpe,
            vocab,
            vec![0.0; 6],
            types,
            Vec::new(),
            Some(1),
            Some(5),
            None,
            Some(0),
            false,
            false,
            Some("<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}: {{message['content']}}<end_of_utterance>\n{% endfor %}Assistant:".to_owned()),
        )
        .unwrap();
        assert!(tok.is_stop_token(5));
        let formatted = tok.format_chat_prompt(
            "llama",
            &[ChatMessage {
                role: ChatRole::User,
                content: "hello".to_owned(),
            }],
        );
        assert_eq!(formatted, "<|im_start|>User: hello<end_of_utterance>\nAssistant:");

        // 2. Verify repeat_penalty is deduplicated (does NOT compound across multiple occurrences).
        let mut s_rep = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_k: 1,
            repeat_penalty: 1.2,
            repeat_last_n: 64,
            dry_multiplier: 0.0,
            ..SamplingParams::default()
        });
        // Token 3 appears 15 times in history; with deduplicated penalty (10.0 / 1.2 = 8.33),
        // it must STILL beat token 4 (logit 7.5), whereas compounded 1.2^15 would crush it!
        let history = vec![3u32; 15];
        let logits = vec![0.0, 0.0, 0.0, 10.0, 7.5, 0.0];
        assert_eq!(s_rep.sample(&logits, &history), 3);

        // 3. Verify DRY sequence penalty breaks an exact repeating multi-token cycle `[1, 2, 3, 4]`.
        let mut s_dry = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_k: 1,
            repeat_penalty: 1.0,
            repeat_last_n: 128,
            dry_multiplier: 1.0,
            dry_base: 2.0,
            dry_allowed_length: 2,
            ..SamplingParams::default()
        });
        // History ends with `[1, 2, 3]`, which previously was followed by `4`.
        // Even though `4` has higher raw logit (9.0 vs 7.5), DRY penalizes `4` by `-2.0` -> `7.0 < 7.5`!
        let cycle_hist = vec![1, 2, 3, 4, 5, 1, 2, 3];
        let cycle_logits = vec![0.0, 0.0, 0.0, 0.0, 9.0, 7.5];
        assert_eq!(s_dry.sample(&cycle_logits, &cycle_hist), 5);
    }

    #[test]
    fn continuous_batch_streams_concurrent_sse_with_mid_decode_join() {
        let model_path = temp_gguf_path("cbatch_sse_join");
        write_synthetic_model(&model_path, false, true);
        let runtime = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let srv_cfg = ServerConfig {
            num_parallel: 4,
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(Some(runtime))),
                RuntimeProfile::Balanced,
                srv_cfg,
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(30));

        // Client A starts immediately; Clients B and C stagger by a few ms to join mid-decode!
        let mut workers = Vec::new();
        for idx in 0..3usize {
            workers.push(thread::spawn(move || {
                if idx > 0 {
                    thread::sleep(std::time::Duration::from_millis((idx as u64) * 8));
                }
                let body = r#"{"model":"cipanion","messages":[{"role":"user","content":"hello world"}],"max_tokens":10,"temperature":0.0,"stream":true}"#;
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                http_exchange(addr, &req)
            }));
        }

        for (idx, w) in workers.into_iter().enumerate() {
            let resp = w.join().unwrap();
            assert!(
                resp.contains("text/event-stream")
                    && resp.contains("chat.completion.chunk")
                    && resp.contains("data: [DONE]"),
                "SSE client {idx} missing streaming chunks or DONE: {resp}"
            );
        }

        let gov = http_exchange(
            addr,
            "GET /v1/admin/governance HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            gov.contains(r#""continuous_batch""#) && !gov.contains(r#""total_requests":0"#),
            "governance must report continuous_batch activity: {gov}"
        );

        let metrics = http_exchange(
            addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            metrics.contains("cipanion_continuous_batch_requests_total "),
            "metrics missing continuous batch counter: {metrics}"
        );

        shutdown.store(true, Ordering::SeqCst);
        let _ = handle.join();
        let _ = fs::remove_file(&model_path);
    }

    #[test]
    fn continuous_batch_per_request_cancel_preserves_siblings() {
        let model_path = temp_gguf_path("cbatch_cancel");
        write_synthetic_model(&model_path, false, true);
        let runtime = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let srv_cfg = ServerConfig {
            num_parallel: 4,
            ..ServerConfig::default()
        };
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(Some(runtime))),
                RuntimeProfile::Balanced,
                srv_cfg,
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(30));

        // Client A opens a streaming request and disconnects early mid-stream.
        let mut s_a = TcpStream::connect(addr).unwrap();
        let body_a = r#"{"prompt":"hello world","max_tokens":32,"temperature":0.0,"stream":true}"#;
        let req_a = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_a.len(),
            body_a
        );
        s_a.write_all(req_a.as_bytes()).unwrap();
        s_a.flush().unwrap();

        // Concurrently Client B runs a normal streaming request to completion.
        let b_worker = thread::spawn(move || {
            let body_b = r#"{"prompt":"hello world cipanion","max_tokens":8,"temperature":0.0,"stream":true}"#;
            let req_b = format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_b.len(),
                body_b
            );
            http_exchange(addr, &req_b)
        });

        let mut tmp = [0u8; 256];
        let _ = s_a.read(&mut tmp);
        drop(s_a); // Disconnect Client A immediately!

        let resp_b = b_worker.join().unwrap();
        assert!(
            resp_b.contains("data: [DONE]") && resp_b.contains("\"finish_reason\":\"length\""),
            "Sibling client B must finish cleanly after client A dropped: {resp_b}"
        );

        shutdown.store(true, Ordering::SeqCst);
        let _ = handle.join();
        let _ = fs::remove_file(&model_path);
    }

    #[test]
    fn http_connect_info_reports_edition_profile_and_lan_urls() {
        let model_path = temp_gguf_path("connect_info");
        write_synthetic_model(&model_path, false, true);
        let runtime = CipanionRuntime::open(
            &model_path,
            RuntimeConfig {
                use_gpu: false,
                context_len: Some(64),
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_on_listener_optional_with_backends(
                listener,
                Arc::new(Mutex::new(Some(runtime))),
                RuntimeProfile::Balanced,
                ServerConfig::default(),
                shutdown_srv,
                None,
                None,
            );
        });
        thread::sleep(std::time::Duration::from_millis(30));

        let resp = http_exchange(
            addr,
            "GET /api/system/connect-info HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(resp.starts_with("HTTP/1.1 200"), "unexpected status: {resp}");
        assert!(
            resp.contains(r#""local_url":"#)
                && resp.contains(r#""edition":"#)
                && resp.contains(r#""profile":"#)
                && resp.contains(r#""lan_command":"#),
            "connect-info JSON missing required fields: {resp}"
        );

        let health = http_exchange(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(health.contains(r#""edition":"#), "health missing edition: {health}");

        shutdown.store(true, Ordering::SeqCst);
        let _ = handle.join();
        let _ = fs::remove_file(&model_path);
    }

    fn http_exchange(addr: std::net::SocketAddr, raw_request: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(raw_request.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap_or_else(|e| {
            panic!(
                "http_exchange read failed for `{}`: {e}",
                raw_request.lines().next().unwrap_or("")
            )
        });
        resp
    }

    #[test]
    fn auto_hardware_profile_protects_4gb_no_gpu_devices() {
        use cipanion_scheduler::{GpuInfo, GpuVendor, HardwareProfile};
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let tiny_4gb = HardwareProfile::custom(4, 4 * GIB, 2800 * MIB, vec![]);
        assert_eq!(
            RuntimeProfile::recommended_for_hardware(&tiny_4gb),
            RuntimeProfile::Edge
        );
        let cfg_4gb = RuntimeConfig::auto_for_hardware(&tiny_4gb);
        assert_eq!(cfg_4gb.profile, RuntimeProfile::Edge);
        assert_eq!(cfg_4gb.kv_precision, KvCachePrecision::Q4_0);
        assert_eq!(cfg_4gb.context_len, Some(1024));
        assert!(cfg_4gb.moe_cache_bytes.unwrap() <= 512 * MIB);

        let laptop_8gb = HardwareProfile::custom(8, 8 * GIB, 5 * GIB, vec![]);
        assert_eq!(
            RuntimeProfile::recommended_for_hardware(&laptop_8gb),
            RuntimeProfile::Eco
        );

        let gpu_4gb_ram = HardwareProfile::custom(
            4,
            4 * GIB,
            3 * GIB,
            vec![GpuInfo {
                name: "Test GPU".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 4 * GIB,
                vram_free_bytes: 3 * GIB,
                unified_memory: false,
            }],
        );
        assert_eq!(
            RuntimeProfile::recommended_for_hardware(&gpu_4gb_ram),
            RuntimeProfile::Eco
        );

        let desktop_16gb_8vram = HardwareProfile::custom(
            12,
            16 * GIB,
            12 * GIB,
            vec![GpuInfo {
                name: "RTX Test".to_owned(),
                vendor: GpuVendor::Nvidia,
                vram_total_bytes: 8 * GIB,
                vram_free_bytes: 7 * GIB,
                unified_memory: false,
            }],
        );
        assert_eq!(
            RuntimeProfile::recommended_for_hardware(&desktop_16gb_8vram),
            RuntimeProfile::Balanced
        );
    }

    #[test]
    fn gemma2_gemma3_gpu_resident_geglu_softcap_4norm_matches_cpu_parity() {
        let path = temp_gguf_path("gemma2_gpu_resident_parity");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 16usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let vocab = 12usize;

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.08),
        )];
        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.11;
            let norm_w: Vec<f32> = (0..hidden)
                .map(|i| 0.85 + ((i * 7 + l * 3) % 11) as f32 * 0.03)
                .collect();
            let post_a_w: Vec<f32> = (0..hidden)
                .map(|i| 0.90 + ((i * 5 + l * 2) % 9) as f32 * 0.025)
                .collect();
            let ffn_n_w: Vec<f32> = (0..hidden)
                .map(|i| 0.88 + ((i * 3 + l * 5) % 7) as f32 * 0.03)
                .collect();
            let post_f_w: Vec<f32> = (0..hidden)
                .map(|i| 0.92 + ((i * 11 + l) % 8) as f32 * 0.02)
                .collect();
            tensors.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                f32_bytes(&norm_w),
            ));
            tensors.push((
                format!("blk.{l}.attn_post_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                f32_bytes(&post_a_w),
            ));
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![hidden as u64, q_dim as u64],
                GgmlType::F32,
                f32_matrix(q_dim, hidden, s),
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_matrix(kv_dim, hidden, s + 0.04),
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_matrix(kv_dim, hidden, s + 0.08),
            ));
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![q_dim as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, q_dim, s + 0.12),
            ));
            tensors.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                f32_bytes(&ffn_n_w),
            ));
            tensors.push((
                format!("blk.{l}.ffn_post_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                f32_bytes(&post_f_w),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::F32,
                f32_matrix(ffn, hidden, s + 0.15),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::F32,
                f32_matrix(ffn, hidden, s + 0.19),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![ffn as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, ffn, s + 0.23),
            ));
        }
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; hidden]),
        ));

        build_custom_gguf(
            &path,
            "gemma2",
            11,
            |buf| {
                write_kv_u32(buf, "gemma2.block_count", 2);
                write_kv_u32(buf, "gemma2.context_length", 64);
                write_kv_u32(buf, "gemma2.embedding_length", hidden as u32);
                write_kv_u32(buf, "gemma2.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "gemma2.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "gemma2.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "gemma2.attention.sliding_window", 4);
                write_kv_f32(buf, "gemma2.attention.scale", 0.2);
                write_kv_f32(buf, "gemma2.attn_logit_softcapping", 3.5);
                write_kv_f32(buf, "gemma2.final_logit_softcapping", 4.0);
                write_kv_f32(buf, "gemma2.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut gpu_rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        if gpu_rt.gpu_resident_status() == "no-cuda" {
            let _ = fs::remove_file(&path);
            return;
        }
        assert_eq!(
            gpu_rt.gpu_resident_status(),
            "active",
            "Gemma 2/3 GeGLU + 4-Norm + softcap should activate GPU-resident mode"
        );
        assert!(gpu_rt.prefers_direct_gpu_resident());

        let mut cpu_rt = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let prompt = [1u32, 3, 5, 7, 2, 4]; // Exceeds sliding window=4 to verify sliding mask!
        gpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        cpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();

        let check_parity = |label: &str, gpu: &[f32], cpu: &[f32]| {
            let (mut dot, mut ng, mut nc, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&g, &c) in gpu.iter().zip(cpu.iter()) {
                assert!(g.is_finite() && c.is_finite(), "{label}: non-finite");
                dot += (g as f64) * (c as f64);
                ng += (g as f64) * (g as f64);
                nc += (c as f64) * (c as f64);
                max_abs = max_abs.max((g - c).abs());
            }
            let cos = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
            assert!(
                cos > 0.9999 && max_abs < 5e-3,
                "{label}: Gemma GPU parity failed: cos={cos:.6} max_abs={max_abs:.6}"
            );
        };
        check_parity("gemma2_prefill6", gpu_rt.last_logits(), cpu_rt.last_logits());

        for (step, &tok) in [6u32, 8, 9].iter().enumerate() {
            let pos = prompt.len() + step;
            gpu_rt.forward_token(tok, pos, true).unwrap();
            cpu_rt.forward_token(tok, pos, true).unwrap();
            check_parity(
                &format!("gemma2_decode_{step}"),
                gpu_rt.last_logits(),
                cpu_rt.last_logits(),
            );
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn qwen35moe_gpu_resident_deltanet_moe_shexp_matches_cpu_parity() {
        let path = temp_gguf_path("qwen35moe_gpu_resident_parity");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 1usize;
        let head_dim = 16usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let ssm_state = 8usize;
        let ssm_k_heads = 2usize;
        let ssm_v_heads = 4usize;
        let ssm_key_dim = ssm_state * ssm_k_heads;
        let ssm_val_dim = ssm_state * ssm_v_heads;
        let conv_dim = 2 * ssm_key_dim + ssm_val_dim;
        let d_conv = 4usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 12usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.08),
        )];
        // Layer 0: Gated DeltaNet + Sparse MoE + Shared Expert + FfnGateInpShexp
        tensors.push((
            "blk.0.attn_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.0.attn_post_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.0.attn_qkv_gate.weight".to_owned(),
            vec![hidden as u64, (conv_dim + ssm_val_dim) as u64],
            GgmlType::F32,
            f32_matrix(conv_dim + ssm_val_dim, hidden, 0.12),
        ));
        tensors.push((
            "blk.0.ssm_conv1d.weight".to_owned(),
            vec![d_conv as u64, conv_dim as u64],
            GgmlType::F32,
            f32_matrix(conv_dim, d_conv, 0.18),
        ));
        tensors.push((
            "blk.0.ssm_dt.bias".to_owned(),
            vec![ssm_v_heads as u64],
            GgmlType::F32,
            f32_bytes(&vec![0.1f32; ssm_v_heads]),
        ));
        tensors.push((
            "blk.0.ssm_a".to_owned(),
            vec![ssm_v_heads as u64],
            GgmlType::F32,
            f32_bytes(&vec![-0.45f32; ssm_v_heads]),
        ));
        tensors.push((
            "blk.0.ssm_beta_alpha.weight".to_owned(),
            vec![hidden as u64, (2 * ssm_v_heads) as u64],
            GgmlType::F32,
            f32_matrix(2 * ssm_v_heads, hidden, 0.25),
        ));
        tensors.push((
            "blk.0.ssm_norm.weight".to_owned(),
            vec![ssm_state as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; ssm_state]),
        ));
        tensors.push((
            "blk.0.ssm_out.weight".to_owned(),
            vec![ssm_val_dim as u64, hidden as u64],
            GgmlType::F32,
            f32_matrix(hidden, ssm_val_dim, 0.22),
        ));

        // Layer 1: Gated Full Attention + Sparse MoE + Shared Expert + FfnGateInpShexp
        tensors.push((
            "blk.1.attn_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.1.attn_post_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h.clone(),
        ));
        tensors.push((
            "blk.1.attn_q.weight".to_owned(),
            vec![hidden as u64, (2 * q_dim) as u64],
            GgmlType::F32,
            f32_matrix(2 * q_dim, hidden, 0.16),
        ));
        tensors.push((
            "blk.1.attn_k.weight".to_owned(),
            vec![hidden as u64, kv_dim as u64],
            GgmlType::F32,
            f32_matrix(kv_dim, hidden, 0.21),
        ));
        tensors.push((
            "blk.1.attn_v.weight".to_owned(),
            vec![hidden as u64, kv_dim as u64],
            GgmlType::F32,
            f32_matrix(kv_dim, hidden, 0.27),
        ));
        tensors.push((
            "blk.1.attn_q_norm.weight".to_owned(),
            vec![head_dim as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; head_dim]),
        ));
        tensors.push((
            "blk.1.attn_k_norm.weight".to_owned(),
            vec![head_dim as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; head_dim]),
        ));
        tensors.push((
            "blk.1.attn_output.weight".to_owned(),
            vec![q_dim as u64, hidden as u64],
            GgmlType::F32,
            f32_matrix(hidden, q_dim, 0.31),
        ));

        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.14;
            tensors.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts, hidden, s + 0.03),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts * ffn, hidden, s + 0.06),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts * ffn, hidden, s + 0.09),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![ffn as u64, hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(hidden * n_experts, ffn, s + 0.12),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_shexp.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::F32,
                f32_matrix(ffn, hidden, s + 0.15),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up_shexp.weight"),
                vec![hidden as u64, ffn as u64],
                GgmlType::F32,
                f32_matrix(ffn, hidden, s + 0.18),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down_shexp.weight"),
                vec![ffn as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, ffn, s + 0.21),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                f32_matrix(1, hidden, s + 0.24),
            ));
        }
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h,
        ));

        build_custom_gguf(
            &path,
            "qwen35moe",
            15,
            |buf| {
                write_kv_u32(buf, "qwen35moe.block_count", 2);
                write_kv_u32(buf, "qwen35moe.context_length", 64);
                write_kv_u32(buf, "qwen35moe.embedding_length", hidden as u32);
                write_kv_u32(buf, "qwen35moe.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "qwen35moe.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "qwen35moe.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "qwen35moe.full_attention_interval", 2);
                write_kv_u32(buf, "qwen35moe.ssm.conv_kernel", d_conv as u32);
                write_kv_u32(buf, "qwen35moe.ssm.inner_size", ssm_val_dim as u32);
                write_kv_u32(buf, "qwen35moe.ssm.state_size", ssm_state as u32);
                write_kv_u32(buf, "qwen35moe.ssm.time_step_rank", ssm_v_heads as u32);
                write_kv_u32(buf, "qwen35moe.ssm.group_count", ssm_k_heads as u32);
                write_kv_u32(buf, "qwen35moe.expert_count", n_experts as u32);
                write_kv_u32(buf, "qwen35moe.expert_used_count", top_k as u32);
                write_kv_f32(buf, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
            },
            &tensors,
        );

        preflight_validate_gguf(&path).unwrap();
        let mut gpu_rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        if gpu_rt.gpu_resident_status() == "no-cuda" {
            let _ = fs::remove_file(&path);
            return;
        }
        assert_eq!(
            gpu_rt.gpu_resident_status(),
            "active",
            "Qwen 3.5 MoE (DeltaNet + MoE + Shexp) should activate GPU-resident mode"
        );
        assert!(gpu_rt.prefers_direct_gpu_resident());
        assert_eq!(gpu_rt.kv_cache_bytes(), 4096);

        let mut cpu_rt = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let prompt = [1u32, 3, 5, 7];
        gpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        cpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();

        let check_parity = |label: &str, gpu: &[f32], cpu: &[f32]| {
            let (mut dot, mut ng, mut nc, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&g, &c) in gpu.iter().zip(cpu.iter()) {
                assert!(g.is_finite() && c.is_finite(), "{label}: non-finite");
                dot += (g as f64) * (c as f64);
                ng += (g as f64) * (g as f64);
                nc += (c as f64) * (c as f64);
                max_abs = max_abs.max((g - c).abs());
            }
            let cos = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
            assert!(
                cos > 0.9995 && max_abs < 5e-3,
                "{label}: qwen35moe GPU parity failed: cos={cos:.6} max_abs={max_abs:.6}"
            );
        };
        check_parity("qwen35moe_prefill4", gpu_rt.last_logits(), cpu_rt.last_logits());

        for (step, &tok) in [2u32, 6, 9].iter().enumerate() {
            let pos = prompt.len() + step;
            gpu_rt.forward_token(tok, pos, true).unwrap();
            cpu_rt.forward_token(tok, pos, true).unwrap();
            check_parity(
                &format!("qwen35moe_decode_{step}"),
                gpu_rt.last_logits(),
                cpu_rt.last_logits(),
            );
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn olmoe_gpu_resident_full_dim_qk_norm_matches_cpu_parity() {
        let path = temp_gguf_path("olmoe_full_dim_qk_norm");
        let hidden = 32usize;
        let ffn = 48usize;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let head_dim = 16usize;
        let q_dim = n_heads * head_dim; // 32
        let kv_dim = n_kv * head_dim; // 32
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab = 12usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        let non_uniform_qn = f32_bytes(
            &(0..q_dim)
                .map(|i| 0.6 + 0.04 * (i as f32))
                .collect::<Vec<_>>(),
        );
        let non_uniform_kn = f32_bytes(
            &(0..kv_dim)
                .map(|i| 1.4 - 0.03 * (i as f32))
                .collect::<Vec<_>>(),
        );

        let mut tensors = vec![(
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab as u64],
            GgmlType::F32,
            f32_matrix(vocab, hidden, 0.09),
        )];
        for l in 0..2usize {
            let s = (l + 1) as f32 * 0.13;
            tensors.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                ones_h.clone(),
            ));
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![hidden as u64, q_dim as u64],
                GgmlType::F32,
                f32_matrix(q_dim, hidden, s),
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_matrix(kv_dim, hidden, s + 0.05),
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::F32,
                f32_matrix(kv_dim, hidden, s + 0.09),
            ));
            // Real OLMoE stores full concatenated vector QK-Norm weights (`q_dim`, `kv_dim`) rather than `head_dim`.
            tensors.push((
                format!("blk.{l}.attn_q_norm.weight"),
                vec![q_dim as u64],
                GgmlType::F32,
                non_uniform_qn.clone(),
            ));
            tensors.push((
                format!("blk.{l}.attn_k_norm.weight"),
                vec![kv_dim as u64],
                GgmlType::F32,
                non_uniform_kn.clone(),
            ));
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![q_dim as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, q_dim, s + 0.12),
            ));
            tensors.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                ones_h.clone(),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts, hidden, s + 0.16),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts * ffn, hidden, s + 0.21),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![hidden as u64, ffn as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(n_experts * ffn, hidden, s + 0.27),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![ffn as u64, hidden as u64, n_experts as u64],
                GgmlType::F32,
                f32_matrix(hidden * n_experts, ffn, s + 0.31),
            ));
        }
        tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            ones_h,
        ));

        build_custom_gguf(
            &path,
            "olmoe",
            10,
            |buf| {
                write_kv_u32(buf, "olmoe.block_count", 2);
                write_kv_u32(buf, "olmoe.context_length", 64);
                write_kv_u32(buf, "olmoe.embedding_length", hidden as u32);
                write_kv_u32(buf, "olmoe.attention.head_count", n_heads as u32);
                write_kv_u32(buf, "olmoe.attention.head_count_kv", n_kv as u32);
                write_kv_u32(buf, "olmoe.attention.key_length", head_dim as u32);
                write_kv_u32(buf, "olmoe.expert_count", n_experts as u32);
                write_kv_u32(buf, "olmoe.expert_used_count", top_k as u32);
                write_kv_f32(buf, "olmoe.attention.layer_norm_rms_epsilon", 1e-6);
                write_kv_f32(buf, "olmoe.rope.freq_base", 10000.0);
            },
            &tensors,
        );

        let mut gpu_rt = CipanionRuntime::open(&path, RuntimeConfig::default()).unwrap();
        if gpu_rt.gpu_resident_status() == "no-cuda" {
            let _ = fs::remove_file(&path);
            return;
        }
        assert_eq!(gpu_rt.gpu_resident_status(), "active");
        let mut cpu_rt = CipanionRuntime::open(
            &path,
            RuntimeConfig {
                use_gpu: false,
                ..RuntimeConfig::default()
            },
        )
        .unwrap();

        let check_parity = |label: &str, gpu: &[f32], cpu: &[f32]| {
            let mut dot = 0.0f64;
            let mut ng = 0.0f64;
            let mut nc = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&g, &c) in gpu.iter().zip(cpu.iter()) {
                dot += (g as f64) * (c as f64);
                ng += (g as f64) * (g as f64);
                nc += (c as f64) * (c as f64);
                max_abs = max_abs.max((g - c).abs());
            }
            let cos = dot / (ng.sqrt() * nc.sqrt()).max(1e-12);
            assert!(
                cos > 0.9995 && max_abs < 5e-3,
                "{label}: OLMoE full-dim QK-Norm GPU parity failed: cos={cos:.6} max_abs={max_abs:.6}"
            );
        };

        let prompt = [1u32, 3, 5, 7];
        gpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        cpu_rt.forward_tokens_batch(&prompt, 0, true).unwrap();
        check_parity("olmoe_fulldim_prefill4", gpu_rt.last_logits(), cpu_rt.last_logits());

        for (step, &tok) in [2u32, 6, 9].iter().enumerate() {
            let pos = prompt.len() + step;
            gpu_rt.forward_token(tok, pos, true).unwrap();
            cpu_rt.forward_token(tok, pos, true).unwrap();
            check_parity(
                &format!("olmoe_fulldim_decode_{step}"),
                gpu_rt.last_logits(),
                cpu_rt.last_logits(),
            );
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn universal_chat_templates_cover_tulu_olmoe_zephyr_commandr_granite_and_stop_sequences() {
        let mk_tok = |specials: &[&str], eos_idx: u32, hint: Option<&str>| {
            let mut vocab = vec!["<unk>".to_owned(), "<s>".to_owned()];
            let mut ttypes = vec![2i32, 3];
            vocab.extend(specials.iter().map(|s| (*s).to_owned()));
            ttypes.extend(std::iter::repeat_n(3i32, specials.len()));
            Tokenizer::from_parts(
                TokenizerKind::Bpe,
                vocab,
                vec![0.0; 2 + specials.len()],
                ttypes,
                Vec::new(),
                Some(1),
                Some(eos_idx),
                None,
                Some(0),
                false,
                false,
                hint.map(str::to_owned),
            )
            .unwrap()
        };

        // 1. Tulu / OLMoE (<|user|>, <|assistant|>, <|endoftext|>)
        let olmoe_tok = mk_tok(&["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>"], 2, None);
        let msgs = vec![
            ChatMessage { role: ChatRole::System, content: "Ringkas.".to_owned() },
            ChatMessage { role: ChatRole::User, content: "Hai".to_owned() },
            ChatMessage { role: ChatRole::Assistant, content: "Hai!".to_owned() },
            ChatMessage { role: ChatRole::User, content: "Apa khabar?".to_owned() },
        ];
        let p_olmoe = olmoe_tok.format_chat_prompt("olmoe", &msgs);
        assert!(p_olmoe.starts_with("<|system|>\nRingkas.\n<|user|>\nHai\n<|assistant|>\nHai!<|endoftext|>\n<|user|>\nApa khabar?\n<|assistant|>\n"));
        assert!(!p_olmoe.contains("[INST]"));
        assert_eq!(olmoe_tok.format_branch_turn("olmoe", "Sihat", false), "<|endoftext|>\n<|user|>\nSihat\n<|assistant|>\n");
        assert!(olmoe_tok.default_chat_stop_sequences("olmoe").contains(&"<|user|>"));
        assert!(olmoe_tok.default_chat_stop_sequences("olmoe").contains(&"</s>"));

        // 2. Zephyr (<|user|> + </s>)
        let zephyr_tok = mk_tok(&["</s>", "<|system|>", "<|user|>", "<|assistant|>"], 2, None);
        let p_zeph = zephyr_tok.format_chat_prompt("mistral", &msgs[..2]);
        assert_eq!(p_zeph, "<|system|>\nRingkas.</s>\n<|user|>\nHai</s>\n<|assistant|>\n");
        assert_eq!(zephyr_tok.format_branch_turn("mistral", "Next", false), "</s>\n<|user|>\nNext</s>\n<|assistant|>\n");

        // 3. Command-R (<|START_OF_TURN_TOKEN|>, <|END_OF_TURN_TOKEN|>)
        let cmdr_tok = mk_tok(&["<|END_OF_TURN_TOKEN|>", "<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>", "<|CHATBOT_TOKEN|>"], 2, None);
        assert!(cmdr_tok.is_stop_token(2));
        let p_cmdr = cmdr_tok.format_chat_prompt("command-r", &msgs[1..2]);
        assert_eq!(p_cmdr, "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>Hai<|END_OF_TURN_TOKEN|><|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
        assert!(cmdr_tok.default_chat_stop_sequences("command-r").contains(&"<|END_OF_TURN_TOKEN|>"));

        // 4. IBM Granite (<|start_of_role|>, <|end_of_role|>, <|end_of_text|>)
        let granite_tok = mk_tok(&["<|end_of_text|>", "<|start_of_role|>", "<|end_of_role|>"], 2, None);
        let p_granite = granite_tok.format_chat_prompt("granite", &msgs[1..2]);
        assert_eq!(p_granite, "<|start_of_role|>user<|end_of_role|>Hai<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>");
        assert!(granite_tok.default_chat_stop_sequences("granite").contains(&"<|end_of_text|>"));
    }

    #[test]
    fn dflash_auxiliary_draft_fails_preflight_with_base_hint_and_hub_marks_not_standalone() {
        let path = temp_gguf_path("dflash_NVIDIA_Nemotron_guard");
        let hidden = 16usize;
        let ones_h = f32_bytes(&vec![1.0f32; hidden]);
        let tensors = vec![
            (
                "fc.weight".to_owned(),
                vec![(hidden * 5) as u64, hidden as u64],
                GgmlType::F32,
                f32_matrix(hidden, hidden * 5, 0.05),
            ),
            (
                "output_norm.weight".to_owned(),
                vec![hidden as u64],
                GgmlType::F32,
                ones_h.clone(),
            ),
            (
                "blk.0.attn_norm.weight".to_owned(),
                vec![hidden as u64],
                GgmlType::F32,
                ones_h,
            ),
        ];

        build_custom_gguf(
            &path,
            "dflash",
            6,
            |buf| {
                write_kv_u32(buf, "dflash.block_count", 1);
                write_kv_u32(buf, "dflash.context_length", 128);
                write_kv_u32(buf, "dflash.embedding_length", hidden as u32);
                write_kv_u32(buf, "dflash.attention.head_count", 2);
                write_kv_bool(buf, "dflash.attention.causal", false);
                write_kv_str(buf, "general.base_model.0.name", "NVIDIA Nemotron 3.5 Bolt E4B");
            },
            &tensors,
        );

        let err = preflight_validate_gguf(&path).unwrap_err();
        let msg = err.to_string();
        assert!(
            matches!(err, RuntimeError::UnsupportedModel(_)),
            "expected UnsupportedModel, got: {msg}"
        );
        assert!(
            msg.contains("auxiliary speculative draft head")
                && msg.contains("NVIDIA Nemotron 3.5 Bolt E4B")
                && !msg.contains("missing required global tensor"),
            "unexpected preflight error message: {msg}"
        );

        let hw = cipanion_scheduler::HardwareProfile::custom(
            8,
            16 * 1024 * 1024 * 1024,
            12 * 1024 * 1024 * 1024,
            vec![],
        );
        let info = crate::model_hub::inspect_model_candidate(&path, None, None, true, "local", &hw)
            .expect("dflash GGUF should still appear in local models so user can offload it");
        assert!(info.is_auxiliary_draft);
        assert!(!info.is_embedding_only);
        assert_eq!(info.strategy, "Draft Adapter");
        assert_eq!(
            info.base_model_name.as_deref(),
            Some("NVIDIA Nemotron 3.5 Bolt E4B")
        );

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn universal_thinking_control_covers_qwen3_qwen35_and_deepseek_without_no_think_leakage() {
        let mk_tok = |specials: &[&str]| {
            let mut vocab = vec!["<unk>".to_owned(), "<s>".to_owned()];
            let mut ttypes = vec![2i32, 3];
            vocab.extend(specials.iter().map(|s| (*s).to_owned()));
            ttypes.extend(std::iter::repeat_n(3i32, specials.len()));
            Tokenizer::from_parts(
                TokenizerKind::Bpe,
                vocab,
                vec![0.0; 2 + specials.len()],
                ttypes,
                Vec::new(),
                Some(1),
                Some(2),
                None,
                Some(0),
                false,
                false,
                None,
            )
            .unwrap()
        };

        let qwen_tok = mk_tok(&["<|im_end|>", "<|im_start|>", "<think>", "</think>"]);
        let clean_msgs = vec![ChatMessage {
            role: ChatRole::User,
            content: "salam".to_owned(),
        }];

        // 1. Qwen 3.5 (`qwen35`, `qwen35moe`) & Qwen 3 with `enable_thinking = Some(false)` emit empty `<think>` prefill.
        for arch in ["qwen35", "qwen35moe", "qwen3", "qwen3next"] {
            let off_prompt =
                qwen_tok.format_chat_prompt_with_options(arch, &clean_msgs, Some(false));
            assert!(
                off_prompt.ends_with(
                    "<|im_start|>user\nsalam<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                ),
                "{arch} enable_thinking=false got: {off_prompt}"
            );
            assert!(!off_prompt.contains("/no_think"));

            let on_prompt =
                qwen_tok.format_chat_prompt_with_options(arch, &clean_msgs, Some(true));
            assert!(
                on_prompt.ends_with("<|im_start|>user\nsalam<|im_end|>\n<|im_start|>assistant\n"),
                "{arch} enable_thinking=true got: {on_prompt}"
            );

            let branch = qwen_tok.format_branch_turn(arch, "salam", true);
            assert!(
                branch.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                "{arch} branch disable_thinking=true got: {branch}"
            );
        }

        // 2. Legacy `"salam /no_think"` in prior or current turn is stripped cleanly while suppressing thinking.
        let legacy_msgs = vec![
            ChatMessage {
                role: ChatRole::User,
                content: "hai /no_think".to_owned(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "Hai!".to_owned(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "salam /no_think".to_owned(),
            },
        ];
        let legacy_prompt =
            qwen_tok.format_chat_prompt_with_options("qwen35", &legacy_msgs, None);
        assert!(!legacy_prompt.contains("/no_think"), "got: {legacy_prompt}");
        assert!(legacy_prompt.contains("<|im_start|>user\nhai<|im_end|>\n"));
        assert!(legacy_prompt.ends_with(
            "<|im_start|>user\nsalam<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));

        // 3. Paths containing `/think/` must never be stripped.
        let path_msgs = vec![ChatMessage {
            role: ChatRole::User,
            content: "semak foo/think/bar".to_owned(),
        }];
        let path_prompt = qwen_tok.format_chat_prompt_with_options("qwen35", &path_msgs, Some(true));
        assert!(path_prompt.contains("foo/think/bar"), "got: {path_prompt}");

        // 4. DeepSeek with `<think>` / `</think>` tokens respects `enable_thinking = Some(false)`.
        let ds_tok = mk_tok(&[
            "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
            "<\u{ff5c}User\u{ff5c}>",
            "<\u{ff5c}Assistant\u{ff5c}>",
            "<think>",
            "</think>",
        ]);
        let ds_off = ds_tok.format_chat_prompt_with_options("deepseek2", &clean_msgs, Some(false));
        assert!(
            ds_off.ends_with("<\u{ff5c}User\u{ff5c}>salam<\u{ff5c}Assistant\u{ff5c}><think>\n</think>\n"),
            "deepseek off got: {ds_off}"
        );
    }
}
