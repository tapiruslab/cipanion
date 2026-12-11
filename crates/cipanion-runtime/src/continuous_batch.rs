//! Iteration-level Continuous Batching Scheduler supporting real-time SSE streaming,
//! dynamic mid-decode admission, chunked prefill (`PREFILL_CHUNK = 128`), per-request
//! cancellation, and VRAM PagedAttention CoW prefix sharing.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use cipanion_compute::{
    ForwardLayerContext, GpuLmHeadParams, GpuMatrixRef, GpuVectorRef, KV_PAGE_TOKENS, KvCache,
    KvCacheConfig, PagedKvBlockManager, RecurrentStateCache, can_use_multi_slot_dense_batch,
    dequantize_embedding_row, dequantize_row, forward_layer_batch_ex, forward_layer_ex,
    forward_layer_gpu_resident_paged, forward_layer_multi_slot_batch, forward_lm_head_with_softcap,
    rms_norm, softcap_logits_inplace,
};

use crate::error::{Result, RuntimeError};
use crate::grammar::{JsonSchemaConstraint, StructuredOutputConstraint};
use crate::sampler::{JsonConstraint, Sampler};
use crate::session::{CipanionRuntime, GenerationParams, GenerationStats, StopReason};
use crate::tokenizer::{ChatMessage, Utf8StreamDecoder};

/// Maximum prompt tokens processed per prefill iteration so new requests do not stall active decode users.
const PREFILL_CHUNK: usize = 128;

/// Live token or terminal event emitted from the continuous batching loop to an HTTP/SSE worker.
#[derive(Debug, Clone)]
pub enum BatchStreamEvent {
    Token { text: String, token_id: u32 },
    Done(GenerationStats),
    Error(String),
}

/// Request queued into the iteration-level continuous batcher.
pub struct ContinuousBatchRequest {
    pub prompt_text: Option<String>,
    pub chat_messages: Option<Vec<ChatMessage>>,
    pub params: GenerationParams,
    pub tx: mpsc::Sender<BatchStreamEvent>,
    pub cancel: Arc<AtomicBool>,
}

/// Point-in-time snapshot of [`ContinuousBatchTelemetry`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ContinuousBatchTelemetrySnapshot {
    pub active_slots: usize,
    pub waiting_requests: usize,
    pub total_batches: u64,
    pub total_requests: u64,
    pub paged_kv_blocks_used: usize,
    pub paged_kv_blocks_total: usize,
    pub paged_kv_prefix_hits: u64,
    pub rejected_requests: u64,
}

/// Shared atomic telemetry updated across every iteration of the continuous batcher.
#[derive(Debug, Default)]
pub struct ContinuousBatchTelemetry {
    pub active_slots: AtomicUsize,
    pub waiting_requests: AtomicUsize,
    pub total_batches: AtomicU64,
    pub total_requests: AtomicU64,
    pub paged_kv_blocks_used: AtomicUsize,
    pub paged_kv_blocks_total: AtomicUsize,
    pub paged_kv_prefix_hits: AtomicU64,
    pub rejected_requests: AtomicU64,
}

impl ContinuousBatchTelemetry {
    pub fn snapshot(&self) -> ContinuousBatchTelemetrySnapshot {
        ContinuousBatchTelemetrySnapshot {
            active_slots: self.active_slots.load(Ordering::Relaxed),
            waiting_requests: self.waiting_requests.load(Ordering::Relaxed),
            total_batches: self.total_batches.load(Ordering::Relaxed),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            paged_kv_blocks_used: self.paged_kv_blocks_used.load(Ordering::Relaxed),
            paged_kv_blocks_total: self.paged_kv_blocks_total.load(Ordering::Relaxed),
            paged_kv_prefix_hits: self.paged_kv_prefix_hits.load(Ordering::Relaxed),
            rejected_requests: self.rejected_requests.load(Ordering::Relaxed),
        }
    }
}

/// Thread-safe FIFO ingress queue enabling mid-decode admission into a running batch loop.
pub struct ContinuousBatchQueue {
    waiting: Mutex<VecDeque<ContinuousBatchRequest>>,
    max_queue_depth: usize,
    pub telemetry: Arc<ContinuousBatchTelemetry>,
}

impl Default for ContinuousBatchQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl ContinuousBatchQueue {
    pub fn new() -> Self {
        Self::with_telemetry(Arc::new(ContinuousBatchTelemetry::default()))
    }

    pub fn with_telemetry(telemetry: Arc<ContinuousBatchTelemetry>) -> Self {
        Self::with_telemetry_and_limit(telemetry, 0)
    }

    pub fn with_telemetry_and_limit(
        telemetry: Arc<ContinuousBatchTelemetry>,
        max_queue_depth: usize,
    ) -> Self {
        Self {
            waiting: Mutex::new(VecDeque::new()),
            max_queue_depth,
            telemetry,
        }
    }

    pub fn push(&self, req: ContinuousBatchRequest) {
        let mut q = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(req);
        self.telemetry.waiting_requests.store(q.len(), Ordering::Relaxed);
    }

    /// Attempts to enqueue `req`, enforcing `max_queue_depth` when non-zero for 503 backpressure.
    pub fn try_push(
        &self,
        req: ContinuousBatchRequest,
    ) -> std::result::Result<(), Box<ContinuousBatchRequest>> {
        let mut q = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        if self.max_queue_depth > 0 && q.len() >= self.max_queue_depth {
            self.telemetry.rejected_requests.fetch_add(1, Ordering::Relaxed);
            return Err(Box::new(req));
        }
        q.push_back(req);
        self.telemetry.waiting_requests.store(q.len(), Ordering::Relaxed);
        Ok(())
    }

    pub fn pop_up_to(&self, limit: usize) -> Vec<ContinuousBatchRequest> {
        if limit == 0 {
            return Vec::new();
        }
        let mut q = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(limit.min(q.len()));
        for _ in 0..limit {
            if let Some(req) = q.pop_front() {
                out.push(req);
            } else {
                break;
            }
        }
        self.telemetry.waiting_requests.store(q.len(), Ordering::Relaxed);
        out
    }

    pub fn is_empty(&self) -> bool {
        let q = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        q.is_empty()
    }

    pub fn len(&self) -> usize {
        let q = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        q.len()
    }
}

struct ActiveContinuousSlot {
    seq_id: u64,
    tx: mpsc::Sender<BatchStreamEvent>,
    cancel: Arc<AtomicBool>,
    params: GenerationParams,
    sampler: Sampler,
    decoder: Utf8StreamDecoder,
    json_constraint: Option<StructuredOutputConstraint>,
    prompt_slice: Vec<u32>,
    all_tokens: Vec<u32>,
    prefix_reuse: usize,
    prefill_offset: usize,
    pos: usize,
    has_logits: bool,
    pending_embed_tok: Option<u32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    text: String,
    generated_tokens: usize,
    stop_reason: StopReason,
    start_time: Instant,
    prefill_done_at: Option<Instant>,
    prefill_duration: Duration,
    decode_duration: Duration,
    last_cached_block: usize,
    last_block_hash: u64,
    // CPU / hybrid fallback per-slot buffers (None when using GPU-resident PagedAttention).
    cpu_kv: Option<KvCache>,
    cpu_rec: Option<RecurrentStateCache>,
}

impl ActiveContinuousSlot {
    fn build_stats(&mut self, nvme_bytes: u64) -> GenerationStats {
        let tail = self.decoder.flush();
        if !tail.is_empty() {
            let _ = self.tx.send(BatchStreamEvent::Token {
                text: tail.clone(),
                token_id: 0,
            });
            self.text.push_str(&tail);
        }
        GenerationStats {
            text: std::mem::take(&mut self.text),
            prompt_tokens: self.prompt_slice.len(),
            prefix_cache_tokens: self.prefix_reuse,
            generated_tokens: self.generated_tokens,
            stop_reason: self.stop_reason,
            prefill_duration: self.prefill_duration,
            decode_duration: self.decode_duration,
            total_duration: self.start_time.elapsed(),
            nvme_bytes_read: nvme_bytes,
            moe_cache_hits: 0,
            moe_cache_misses: 0,
            speculative_drafted: 0,
            speculative_accepted: 0,
            speculative_rounds: 0,
            kv_context_shifts: 0,
        }
    }
}

impl CipanionRuntime {
    /// Runs an iteration-level continuous batch scheduler draining `queue` up to `max_batch`
    /// active slots, admitting new requests between token steps and streaming live tokens over `tx`.
    pub fn run_continuous_batch_queue(
        &mut self,
        queue: &ContinuousBatchQueue,
        max_batch: usize,
    ) -> Result<()> {
        let max_batch = max_batch.max(1);
        let hidden_dim = self.globals.hidden_dim;
        let vocab_size = self.globals.vocab_size;
        let scales_embd = self.layout.arch.scales_embeddings();
        let final_softcap = self.layout.arch.final_logit_softcapping;
        let has_recurrent = self
            .layer_ids
            .iter()
            .any(|&l| self.layout.arch.is_recurrent_layer(l));

        let use_gpu_paged = self.gpu_resident_active
            && self.lora_adapters.is_empty()
            && !self.is_looped_arch
            && !has_recurrent
            && self.moe_store.is_none()
            && !matches!(
                self.layout.arch.architecture.as_str(),
                "qwen35" | "qwen3next"
            )
            && self.layer_ids.len() == self.logical_steps.len()
            && (self.engine.gpu_resident_kv_max_seq_len() / KV_PAGE_TOKENS) >= 2;

        let mut paged_mgr = if use_gpu_paged {
            let num_blocks = self.engine.gpu_resident_kv_max_seq_len() / KV_PAGE_TOKENS;
            queue
                .telemetry
                .paged_kv_blocks_total
                .store(num_blocks, Ordering::Relaxed);
            // Reset single-user contiguous tracker because physical VRAM KV blocks are managed here.
            self.clear_kv_cache();
            Some(PagedKvBlockManager::new(num_blocks))
        } else {
            queue.telemetry.paged_kv_blocks_total.store(0, Ordering::Relaxed);
            None
        };

        let mut slots: Vec<ActiveContinuousSlot> = Vec::with_capacity(max_batch);
        let mut next_seq_id = 1u64;
        let mut masked_logits = Vec::new();
        let mut batch_recorded = false;
        let mut retired_count = 0usize;

        loop {
            if self.is_cancelled() {
                for mut slot in slots.drain(..) {
                    slot.stop_reason = StopReason::Cancelled;
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(slot.seq_id);
                    }
                    let stats = slot.build_stats(0);
                    let _ = slot.tx.send(BatchStreamEvent::Done(stats));
                }
                while let Some(req) = queue.pop_up_to(1).pop() {
                    let _ = req
                        .tx
                        .send(BatchStreamEvent::Error("generation cancelled".to_owned()));
                }
                break;
            }

            // 1. Dynamic Admission: admit waiting requests whenever slots < max_batch.
            let room = max_batch.saturating_sub(slots.len());
            if room > 0 {
                let incoming = queue.pop_up_to(room);
                for req in incoming {
                    if req.cancel.load(Ordering::Relaxed) {
                        continue;
                    }
                    if req.chat_messages.is_some() && self.is_embedding_only() {
                        let _ = req.tx.send(BatchStreamEvent::Error(format!(
                            "Active model `{}` is an Embedding-Only model, not a Chat/Instruct LLM.",
                            self.model_id
                        )));
                        continue;
                    }
                    let (full_text, mut slot_params) = if let Some(ref msgs) = req.chat_messages {
                        let p = self.tokenizer.format_chat_prompt_with_options(
                            &self.layout.arch.architecture,
                            msgs,
                            req.params.enable_thinking,
                        );
                        let mut sp = req.params;
                        self.tokenizer
                            .merge_default_chat_stops(&self.layout.arch.architecture, &mut sp.stop_sequences);
                        (p, sp)
                    } else {
                        (req.prompt_text.clone().unwrap_or_default(), req.params)
                    };
                    let mut raw_tokens = self.tokenizer.encode(&full_text, None);
                    if raw_tokens.is_empty() {
                        raw_tokens.push(self.tokenizer.bos_token_id().unwrap_or(1));
                    }

                    let cap_limit = if let Some(ref mgr) = paged_mgr {
                        (mgr.num_blocks() * KV_PAGE_TOKENS)
                            .min(self.max_seq_len)
                            .saturating_sub(1)
                            .max(1)
                    } else {
                        self.max_seq_len.saturating_sub(1).max(1)
                    };
                    let prompt_len = raw_tokens.len().min(cap_limit);
                    let prompt_slice = raw_tokens[raw_tokens.len() - prompt_len..].to_vec();
                    let seq_id = next_seq_id;
                    next_seq_id += 1;

                    let (prefix_reuse, cpu_kv, cpu_rec, adm_err) =
                        if let Some(ref mut mgr) = paged_mgr {
                            match mgr.allocate_sequence(seq_id, &prompt_slice) {
                                Ok(alloc) => (alloc.cached_prefix_tokens, None, None, None),
                                Err(_) => (
                                    0,
                                    None,
                                    None,
                                    Some("GPU Paged KV capacity temporarily exhausted".to_owned()),
                                ),
                            }
                        } else {
                            let base_kv_cfg = self.kv_cache.config();
                            let slot_max_seq = (prompt_len + slot_params.max_tokens + 1)
                                .min(self.max_seq_len)
                                .max(prompt_len + 1);
                            match KvCache::new(KvCacheConfig {
                                max_seq_len: slot_max_seq,
                                ..base_kv_cfg
                            }) {
                                Ok(mut kv) => {
                                    let max_reusable = prompt_slice.len().saturating_sub(1);
                                    let mut pr = 0usize;
                                    if max_reusable > 0 && !has_recurrent {
                                        let r_match = self
                                            .radix_kv
                                            .match_prefix_len(&prompt_slice)
                                            .min(max_reusable);
                                        if r_match > 0 {
                                            pr = self.radix_kv.restore_prefix_into_kv(
                                                &prompt_slice,
                                                r_match,
                                                &mut kv,
                                            );
                                        }
                                    }
                                    (pr, Some(kv), Some(RecurrentStateCache::new()), None)
                                }
                                Err(e) => (0, None, None, Some(e.to_string())),
                            }
                        };

                    if let Some(err_msg) = adm_err {
                        let _ = req.tx.send(BatchStreamEvent::Error(err_msg));
                        continue;
                    }

                    let json_constraint = if let Some(ref schema) = slot_params.json_schema {
                        Some(StructuredOutputConstraint::JsonSchema(Box::new(
                            JsonSchemaConstraint::from_schema(
                                schema,
                                slot_params.allow_thinking_in_schema,
                            ),
                        )))
                    } else if slot_params.json_mode {
                        Some(StructuredOutputConstraint::JsonObject(JsonConstraint::new()))
                    } else {
                        None
                    };

                    // Ensure request params preserve any dynamically merged stop sequences.
                    slot_params.stop_sequences.dedup();
                    queue.telemetry.total_requests.fetch_add(1, Ordering::Relaxed);
                    slots.push(ActiveContinuousSlot {
                        seq_id,
                        tx: req.tx,
                        cancel: req.cancel,
                        sampler: Sampler::new(slot_params.sampling),
                        params: slot_params,
                        decoder: Utf8StreamDecoder::new(),
                        json_constraint,
                        all_tokens: prompt_slice.clone(),
                        prefix_reuse,
                        prefill_offset: prefix_reuse,
                        pos: prompt_slice.len(),
                        has_logits: false,
                        pending_embed_tok: None,
                        hidden: vec![0.0f32; hidden_dim],
                        logits: vec![0.0f32; vocab_size],
                        text: String::new(),
                        generated_tokens: 0,
                        stop_reason: StopReason::MaxTokens,
                        start_time: Instant::now(),
                        prefill_done_at: None,
                        prefill_duration: Duration::ZERO,
                        decode_duration: Duration::ZERO,
                        last_cached_block: prefix_reuse / KV_PAGE_TOKENS,
                        last_block_hash: 0,
                        cpu_kv,
                        cpu_rec,
                        prompt_slice,
                    });
                }
            }

            if !batch_recorded && slots.len() >= 2 {
                queue.telemetry.total_batches.fetch_add(1, Ordering::Relaxed);
                batch_recorded = true;
            } else if slots.len() < 2 {
                batch_recorded = false;
            }

            // 2. Sample & stream tokens for any slot with ready logits; retire finished/cancelled slots.
            let mut si = 0usize;
            while si < slots.len() {
                if slots[si].cancel.load(Ordering::Relaxed) {
                    let slot = slots.remove(si);
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(slot.seq_id);
                    }
                    retired_count += 1;
                    continue;
                }
                if !slots[si].has_logits {
                    si += 1;
                    continue;
                }

                let slot = &mut slots[si];
                if slot.generated_tokens >= slot.params.max_tokens {
                    slot.stop_reason = StopReason::MaxTokens;
                    slot.decode_duration = slot
                        .prefill_done_at
                        .map_or(Duration::ZERO, |t| t.elapsed());
                    let mut done_slot = slots.remove(si);
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(done_slot.seq_id);
                    }
                    let stats = done_slot.build_stats(0);
                    let _ = done_slot.tx.send(BatchStreamEvent::Done(stats));
                    retired_count += 1;
                    continue;
                }

                let max_slot_cap = if let Some(ref mgr) = paged_mgr {
                    mgr.num_blocks() * KV_PAGE_TOKENS
                } else {
                    slot.cpu_kv
                        .as_ref()
                        .map_or(self.max_seq_len, |kv| kv.config().max_seq_len)
                };
                if slot.pos >= max_slot_cap {
                    slot.stop_reason = StopReason::ContextLimit;
                    slot.decode_duration = slot
                        .prefill_done_at
                        .map_or(Duration::ZERO, |t| t.elapsed());
                    let mut done_slot = slots.remove(si);
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(done_slot.seq_id);
                    }
                    let stats = done_slot.build_stats(0);
                    let _ = done_slot.tx.send(BatchStreamEvent::Done(stats));
                    retired_count += 1;
                    continue;
                }

                let next_tok = if let Some(ref jc) = slot.json_constraint {
                    if jc.is_complete() {
                        slot.stop_reason = StopReason::EndOfSequence;
                        slot.decode_duration = slot
                            .prefill_done_at
                            .map_or(Duration::ZERO, |t| t.elapsed());
                        let mut done_slot = slots.remove(si);
                        if let Some(ref mut mgr) = paged_mgr {
                            mgr.free_sequence(done_slot.seq_id);
                        }
                        let stats = done_slot.build_stats(0);
                        let _ = done_slot.tx.send(BatchStreamEvent::Done(stats));
                        retired_count += 1;
                        continue;
                    }
                    masked_logits.resize(slot.logits.len(), f32::NEG_INFINITY);
                    let mut any_valid = false;
                    for (tid, (&l, dst)) in slot.logits.iter().zip(masked_logits.iter_mut()).enumerate()
                    {
                        let tid_u32 = tid as u32;
                        if self.tokenizer.is_stop_token(tid_u32) {
                            *dst = if jc.is_complete() { l } else { f32::NEG_INFINITY };
                        } else {
                            let bytes = self.tokenizer.token_to_bytes(tid_u32, true);
                            if !bytes.is_empty() && jc.accepts_bytes(&bytes) {
                                *dst = l;
                                any_valid = true;
                            } else {
                                *dst = f32::NEG_INFINITY;
                            }
                        }
                    }
                    if any_valid {
                        slot.sampler.sample(&masked_logits, &slot.all_tokens)
                    } else {
                        slot.sampler.sample(&slot.logits, &slot.all_tokens)
                    }
                } else {
                    slot.sampler.sample(&slot.logits, &slot.all_tokens)
                };

                if self.tokenizer.is_stop_token(next_tok) {
                    slot.stop_reason = StopReason::EndOfSequence;
                    slot.decode_duration = slot
                        .prefill_done_at
                        .map_or(Duration::ZERO, |t| t.elapsed());
                    let mut done_slot = slots.remove(si);
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(done_slot.seq_id);
                    }
                    let stats = done_slot.build_stats(0);
                    let _ = done_slot.tx.send(BatchStreamEvent::Done(stats));
                    retired_count += 1;
                    continue;
                }

                let raw_bytes = self.tokenizer.token_to_bytes(next_tok, true);
                if let Some(ref mut jc) = slot.json_constraint {
                    jc.advance(&raw_bytes);
                }
                let mut delta = slot.decoder.push_bytes(&raw_bytes);
                let mut matched_stop = false;
                if !slot.params.stop_sequences.is_empty() && !delta.is_empty() {
                    let cand = format!("{}{delta}", slot.text);
                    for stop in &slot.params.stop_sequences {
                        if !stop.is_empty() && cand.ends_with(stop.as_str()) {
                            let keep = cand.len().saturating_sub(stop.len());
                            delta = if keep >= slot.text.len() {
                                cand[slot.text.len()..keep].to_owned()
                            } else {
                                String::new()
                            };
                            matched_stop = true;
                            break;
                        }
                    }
                }
                slot.text.push_str(&delta);
                slot.all_tokens.push(next_tok);
                slot.generated_tokens += 1;

                // Register complete 16-token blocks for zero-copy prefix reuse by subsequent requests.
                if let Some(ref mut mgr) = paged_mgr {
                    let completed_blks = slot.all_tokens.len().saturating_sub(1) / KV_PAGE_TOKENS;
                    while slot.last_cached_block < completed_blks {
                        let b_idx = slot.last_cached_block;
                        let st = b_idx * KV_PAGE_TOKENS;
                        let chunk: &[u32; KV_PAGE_TOKENS] = slot.all_tokens[st..st + KV_PAGE_TOKENS]
                            .try_into()
                            .expect("chunk is KV_PAGE_TOKENS");
                        slot.last_block_hash =
                            mgr.register_completed_block(slot.seq_id, b_idx, chunk, slot.last_block_hash);
                        slot.last_cached_block += 1;
                    }
                }

                let send_ok = if !delta.is_empty() {
                    slot.tx
                        .send(BatchStreamEvent::Token {
                            text: delta,
                            token_id: next_tok,
                        })
                        .is_ok()
                } else {
                    true
                };
                if !send_ok {
                    // Client disconnected mid-stream: retire only this slot!
                    let dropped = slots.remove(si);
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(dropped.seq_id);
                    }
                    retired_count += 1;
                    continue;
                }

                if matched_stop
                    || slot.json_constraint.as_ref().is_some_and(|jc| jc.is_complete())
                    || slot.generated_tokens >= slot.params.max_tokens
                {
                    slot.stop_reason = if matched_stop {
                        StopReason::StopSequence
                    } else if slot.generated_tokens >= slot.params.max_tokens {
                        StopReason::MaxTokens
                    } else {
                        StopReason::EndOfSequence
                    };
                    slot.decode_duration = slot
                        .prefill_done_at
                        .map_or(Duration::ZERO, |t| t.elapsed());
                    let mut done_slot = slots.remove(si);
                    if let Some(ref mut mgr) = paged_mgr {
                        mgr.free_sequence(done_slot.seq_id);
                    }
                    let stats = done_slot.build_stats(0);
                    let _ = done_slot.tx.send(BatchStreamEvent::Done(stats));
                    retired_count += 1;
                    continue;
                }

                slot.has_logits = false;
                slot.pending_embed_tok = Some(next_tok);
                si += 1;
            }

            if slots.is_empty() {
                if queue.is_empty() {
                    break;
                }
                continue;
            }

            queue.telemetry.active_slots.store(slots.len(), Ordering::Relaxed);
            if let Some(ref mgr) = paged_mgr {
                queue
                    .telemetry
                    .paged_kv_blocks_used
                    .store(mgr.used_blocks(), Ordering::Relaxed);
                queue
                    .telemetry
                    .paged_kv_prefix_hits
                    .store(mgr.prefix_cache_hits(), Ordering::Relaxed);
            }

            // 3. Execute forward pass (GPU-resident PagedAttention OR CPU/Hybrid fallback).
            if let Some(ref mut mgr) = paged_mgr {
                self.step_gpu_paged_iteration(&mut slots, mgr, final_softcap)?;
            } else {
                self.step_cpu_iteration(&mut slots, final_softcap, has_recurrent, scales_embd)?;
            }
        }

        queue.telemetry.active_slots.store(0, Ordering::Relaxed);
        if let Some(ref mgr) = paged_mgr {
            queue
                .telemetry
                .paged_kv_blocks_used
                .store(mgr.used_blocks(), Ordering::Relaxed);
        }
        let _ = retired_count;
        Ok(())
    }

    fn step_gpu_paged_iteration(
        &mut self,
        slots: &mut [ActiveContinuousSlot],
        paged_mgr: &mut PagedKvBlockManager,
        final_softcap: Option<f32>,
    ) -> Result<()> {
        let hidden_dim = self.globals.hidden_dim;
        let vocab_size = self.globals.vocab_size;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        let scales_embd = self.layout.arch.scales_embeddings();

        enum ScheduledKind {
            Prefill { is_last_chunk: bool },
            Decode,
        }
        struct ScheduledItem {
            slot_idx: usize,
            seq_id: u64,
            start_pos: usize,
            tok_count: usize,
            kind: ScheduledKind,
        }

        let mut plan = Vec::with_capacity(slots.len());
        let mut multi_hidden = Vec::new();
        let mut all_single_decode = true;

        for (si, slot) in slots.iter_mut().enumerate() {
            if slot.prefill_offset < slot.prompt_slice.len() {
                all_single_decode = false;
                let start = slot.prefill_offset;
                let end = (start + PREFILL_CHUNK).min(slot.prompt_slice.len());
                let chunk = &slot.prompt_slice[start..end];
                let cb = chunk.len();
                let mut h_buf = vec![0.0f32; cb * hidden_dim];
                self.embed_tokens_into(chunk, &mut h_buf)?;
                multi_hidden.extend_from_slice(&h_buf);
                for p in start..end {
                    if let Some(cow) = paged_mgr.ensure_capacity_for_pos(slot.seq_id, p)? {
                        self.engine.gpu_copy_kv_block(cow.src_block, cow.dst_block)?;
                    }
                }
                let is_last_chunk = end == slot.prompt_slice.len();
                slot.prefill_offset = end;
                plan.push(ScheduledItem {
                    slot_idx: si,
                    seq_id: slot.seq_id,
                    start_pos: start,
                    tok_count: cb,
                    kind: ScheduledKind::Prefill { is_last_chunk },
                });
            } else if let Some(tok) = slot.pending_embed_tok.take() {
                let clamped = (tok as usize).min(vocab_size.saturating_sub(1));
                dequantize_embedding_row(
                    &self.globals.token_embd_bytes,
                    self.globals.token_embd_type,
                    hidden_dim,
                    clamped,
                    &mut slot.hidden,
                )?;
                if scales_embd {
                    let s = (hidden_dim as f32).sqrt();
                    for v in &mut slot.hidden {
                        *v *= s;
                    }
                }
                multi_hidden.extend_from_slice(&slot.hidden);
                if let Some(cow) = paged_mgr.ensure_capacity_for_pos(slot.seq_id, slot.pos)? {
                    self.engine.gpu_copy_kv_block(cow.src_block, cow.dst_block)?;
                }
                plan.push(ScheduledItem {
                    slot_idx: si,
                    seq_id: slot.seq_id,
                    start_pos: slot.pos,
                    tok_count: 1,
                    kind: ScheduledKind::Decode,
                });
            }
        }

        if plan.is_empty() {
            return Ok(());
        }

        let total_tokens: usize = plan.iter().map(|it| it.tok_count).sum();
        let mut owned_bts: Vec<Vec<u32>> = Vec::with_capacity(plan.len());
        let mut start_positions = Vec::with_capacity(plan.len());
        let mut token_counts = Vec::with_capacity(plan.len());
        for it in &plan {
            let bt = paged_mgr
                .block_table(it.seq_id)
                .ok_or(RuntimeError::InvalidConfig("missing paged block table for active slot"))?;
            owned_bts.push(bt.to_vec());
            start_positions.push(it.start_pos);
            token_counts.push(it.tok_count);
        }
        let bt_slices: Vec<&[u32]> = owned_bts.iter().map(Vec::as_slice).collect();

        self.engine
            .gpu_begin_forward(&multi_hidden, total_tokens, hidden_dim)?;
        if let Some(&first_l) = self.layer_ids.first() {
            let _ = self.prefetcher.prefetch_layer(first_l)?;
        }
        for (step, &layer_id) in self.layer_ids.iter().enumerate() {
            if self.is_cancelled() {
                return Err(RuntimeError::Http("generation cancelled".to_owned()));
            }
            let loaded = self.prefetcher.take_layer(layer_id)?;
            if let Some(&next_id) = self.layer_ids.get(step + 1) {
                let _ = self.prefetcher.prefetch_layer(next_id)?;
            }
            let res = forward_layer_gpu_resident_paged(
                &self.engine,
                &self.index,
                &self.layout.arch,
                &loaded,
                &bt_slices,
                &start_positions,
                &token_counts,
            );
            let keep_warm = self.keep_layers_warm || step < self.pinned_resident_layers;
            let rel = self.prefetcher.release_layer(loaded, keep_warm);
            res?;
            rel?;
        }

        if all_single_decode && final_softcap.is_none() {
            let m = plan.len();
            let mut multi_logits = vec![0.0f32; m * vocab_size];
            let lm_head = GpuLmHeadParams {
                output_norm: GpuVectorRef {
                    bytes: &self.globals.output_norm_bytes,
                    ggml_type: self.globals.output_norm_type,
                    len: hidden_dim,
                },
                lm_head: GpuMatrixRef {
                    bytes: self.globals.lm_head_bytes(),
                    ggml_type: self.globals.output_type,
                    n_rows: vocab_size,
                    n_cols: hidden_dim,
                },
                eps,
                final_logit_softcap: final_softcap,
                logits_out: &mut multi_logits,
            };
            self.engine
                .gpu_finish_forward_multi_lm(m, hidden_dim, &mut multi_hidden, lm_head)?;
            for (ai, it) in plan.iter().enumerate() {
                let slot = &mut slots[it.slot_idx];
                slot.hidden
                    .copy_from_slice(&multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]);
                slot.logits
                    .copy_from_slice(&multi_logits[ai * vocab_size..(ai + 1) * vocab_size]);
                slot.has_logits = true;
                slot.pos += 1;
            }
        } else {
            self.engine
                .gpu_finish_forward(total_tokens, hidden_dim, &mut multi_hidden, None)?;
            let mut tok_cursor = 0usize;
            for it in &plan {
                let last_off = (tok_cursor + it.tok_count - 1) * hidden_dim;
                tok_cursor += it.tok_count;
                let slot = &mut slots[it.slot_idx];
                let need_logits = match it.kind {
                    ScheduledKind::Prefill { is_last_chunk } => {
                        if is_last_chunk {
                            slot.prefill_duration = slot.start_time.elapsed();
                            slot.prefill_done_at = Some(Instant::now());
                        }
                        is_last_chunk
                    }
                    ScheduledKind::Decode => {
                        slot.pos += 1;
                        true
                    }
                };
                if need_logits {
                    slot.hidden
                        .copy_from_slice(&multi_hidden[last_off..last_off + hidden_dim]);
                    forward_lm_head_with_softcap(
                        &self.engine,
                        &slot.hidden,
                        &self.globals.output_norm_bytes,
                        self.globals.output_norm_type,
                        self.globals.lm_head_bytes(),
                        self.globals.output_type,
                        vocab_size,
                        eps,
                        final_softcap,
                        &mut self.scratch,
                        &mut slot.logits,
                    )?;
                    slot.has_logits = true;
                }
            }
        }

        self.total_tokens_processed = self
            .total_tokens_processed
            .saturating_add(total_tokens as u64);
        Ok(())
    }

    fn step_cpu_iteration(
        &mut self,
        slots: &mut [ActiveContinuousSlot],
        final_softcap: Option<f32>,
        has_recurrent: bool,
        scales_embd: bool,
    ) -> Result<()> {
        let hidden_dim = self.globals.hidden_dim;
        let vocab_size = self.globals.vocab_size;
        let eps = self.layout.arch.rms_norm_eps.unwrap_or(1e-5);
        let mut total_processed = 0u64;

        // 3a. Chunked prefill (up to PREFILL_CHUNK = 128 tokens) for any prefilling slots.
        for slot in slots.iter_mut() {
            if slot.prefill_offset < slot.prompt_slice.len() {
                let start = slot.prefill_offset;
                let end = (start + PREFILL_CHUNK).min(slot.prompt_slice.len());
                let chunk_toks = &slot.prompt_slice[start..end];
                let cb = chunk_toks.len();
                let mut chunk_hidden = vec![0.0f32; cb * hidden_dim];
                self.embed_tokens_into(chunk_toks, &mut chunk_hidden)?;
                let ple = self.compute_ple_inputs(&chunk_hidden, Some(chunk_toks), cb)?;
                if let Some(&first_l) = self.layer_ids.first() {
                    let _ = self.prefetcher.prefetch_layer(first_l)?;
                }
                let kv = slot
                    .cpu_kv
                    .as_mut()
                    .ok_or(RuntimeError::InvalidConfig("missing CPU KvCache"))?;
                let rec = slot
                    .cpu_rec
                    .as_mut()
                    .ok_or(RuntimeError::InvalidConfig("missing CPU RecurrentStateCache"))?;
                for (step, &(layer_id, loop_pass)) in self.logical_steps.iter().enumerate() {
                    if self.is_cancelled() {
                        return Err(RuntimeError::Http("generation cancelled".to_owned()));
                    }
                    let loaded = self.prefetcher.take_layer(layer_id)?;
                    if let Some(&(next_id, _)) = self.logical_steps.get(step + 1)
                        && next_id != layer_id
                    {
                        let _ = self.prefetcher.prefetch_layer(next_id)?;
                    }
                    let mut ctx = ForwardLayerContext {
                        recurrent: Some(rec),
                        ple_input: ple
                            .as_ref()
                            .and_then(|p| p.get(layer_id as usize))
                            .map(Vec::as_slice),
                        lora: (!self.lora_adapters.is_empty()).then_some(&self.lora_adapters),
                        kv_layer_override: self.is_looped_arch.then_some(step),
                        loop_pass,
                        ..Default::default()
                    };
                    let res = forward_layer_batch_ex(
                        &self.engine,
                        &self.index,
                        &self.layout.arch,
                        &loaded,
                        start,
                        cb,
                        &mut chunk_hidden,
                        kv,
                        self.moe_store.as_mut(),
                        &mut ctx,
                        &mut self.scratch,
                    );
                    let keep_warm = self.keep_layers_warm
                        || self.is_looped_arch
                        || (layer_id as usize) < self.pinned_resident_layers;
                    let rel = self.prefetcher.release_layer(loaded, keep_warm);
                    res?;
                    rel?;
                }
                slot.prefill_offset = end;
                total_processed += cb as u64;
                if end == slot.prompt_slice.len() {
                    slot.hidden
                        .copy_from_slice(&chunk_hidden[(cb - 1) * hidden_dim..]);
                    if !has_recurrent {
                        self.radix_kv.commit_from_kv(&slot.prompt_slice, kv);
                    }
                    forward_lm_head_with_softcap(
                        &self.engine,
                        &slot.hidden,
                        &self.globals.output_norm_bytes,
                        self.globals.output_norm_type,
                        self.globals.lm_head_bytes(),
                        self.globals.output_type,
                        vocab_size,
                        eps,
                        final_softcap,
                        &mut self.scratch,
                        &mut slot.logits,
                    )?;
                    if !self.lora_adapters.is_empty() {
                        self.lora_adapters.apply_all(
                            "output.weight",
                            &self.scratch.normed,
                            &mut slot.logits,
                            &mut self.scratch.aux_f,
                        );
                    }
                    slot.prefill_duration = slot.start_time.elapsed();
                    slot.prefill_done_at = Some(Instant::now());
                    slot.has_logits = true;
                }
            }
        }

        // 3b. Batched single-token decode across all active decode slots in lock-step.
        let mut decode_indices = Vec::new();
        let mut active_ple = Vec::new();
        for (si, slot) in slots.iter_mut().enumerate() {
            if let Some(tok) = slot.pending_embed_tok.take() {
                let clamped = (tok as usize).min(vocab_size.saturating_sub(1));
                dequantize_embedding_row(
                    &self.globals.token_embd_bytes,
                    self.globals.token_embd_type,
                    hidden_dim,
                    clamped,
                    &mut slot.hidden,
                )?;
                if scales_embd {
                    let s = (hidden_dim as f32).sqrt();
                    for v in &mut slot.hidden {
                        *v *= s;
                    }
                }
                let ple = self.compute_ple_inputs(&slot.hidden, Some(&[clamped as u32]), 1)?;
                decode_indices.push(si);
                active_ple.push(ple);
            }
        }

        let m_active = decode_indices.len();
        if m_active > 0 {
            if let Some(&first_l) = self.layer_ids.first() {
                let _ = self.prefetcher.prefetch_layer(first_l)?;
            }
            let mut multi_hidden = if m_active >= 2 {
                let mut buf = vec![0.0f32; m_active * hidden_dim];
                for (ai, &si) in decode_indices.iter().enumerate() {
                    buf[ai * hidden_dim..(ai + 1) * hidden_dim]
                        .copy_from_slice(&slots[si].hidden);
                }
                buf
            } else {
                Vec::new()
            };
            let slot_positions: Vec<usize> =
                decode_indices.iter().map(|&si| slots[si].pos).collect();
            let lora_ref = (!self.lora_adapters.is_empty()).then_some(&self.lora_adapters);

            for (step, &(layer_id, loop_pass)) in self.logical_steps.iter().enumerate() {
                if self.is_cancelled() {
                    return Err(RuntimeError::Http("generation cancelled".to_owned()));
                }
                let loaded = self.prefetcher.take_layer(layer_id)?;
                if let Some(&(next_id, _)) = self.logical_steps.get(step + 1)
                    && next_id != layer_id
                {
                    let _ = self.prefetcher.prefetch_layer(next_id)?;
                }
                let mut step_err: Option<RuntimeError> = None;
                let use_multi_batched = m_active >= 2
                    && loop_pass == 0
                    && can_use_multi_slot_dense_batch(&self.index, &self.layout.arch, &loaded);
                if use_multi_batched {
                    let mut slot_kvs: Vec<&mut KvCache> = Vec::with_capacity(m_active);
                    for (idx, s) in slots.iter_mut().enumerate() {
                        if decode_indices.contains(&idx)
                            && let Some(ref mut kv) = s.cpu_kv
                        {
                            slot_kvs.push(kv);
                        }
                    }
                    if let Err(e) = forward_layer_multi_slot_batch(
                        &self.engine,
                        &self.index,
                        &self.layout.arch,
                        &loaded,
                        &slot_positions,
                        &mut multi_hidden,
                        &mut slot_kvs,
                        lora_ref,
                        self.is_looped_arch.then_some(step),
                        &mut self.scratch,
                    ) {
                        step_err = Some(e.into());
                    }
                } else {
                    if m_active >= 2 {
                        for (ai, &si) in decode_indices.iter().enumerate() {
                            slots[si].hidden.copy_from_slice(
                                &multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim],
                            );
                        }
                    }
                    for (ai, &si) in decode_indices.iter().enumerate() {
                        let slot = &mut slots[si];
                        let kv = slot
                            .cpu_kv
                            .as_mut()
                            .ok_or(RuntimeError::InvalidConfig("missing CPU KvCache"))?;
                        let rec = slot
                            .cpu_rec
                            .as_mut()
                            .ok_or(RuntimeError::InvalidConfig("missing CPU RecurrentStateCache"))?;
                        let mut ctx = ForwardLayerContext {
                            recurrent: Some(rec),
                            ple_input: active_ple[ai]
                                .as_ref()
                                .and_then(|p| p.get(layer_id as usize))
                                .map(Vec::as_slice),
                            lora: lora_ref,
                            kv_layer_override: self.is_looped_arch.then_some(step),
                            loop_pass,
                            ..Default::default()
                        };
                        if let Err(e) = forward_layer_ex(
                            &self.engine,
                            &self.index,
                            &self.layout.arch,
                            &loaded,
                            slot.pos,
                            &mut slot.hidden,
                            kv,
                            self.moe_store.as_mut(),
                            &mut ctx,
                            &mut self.scratch,
                        ) {
                            step_err = Some(e.into());
                            break;
                        }
                    }
                    if m_active >= 2 && step_err.is_none() {
                        for (ai, &si) in decode_indices.iter().enumerate() {
                            multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim]
                                .copy_from_slice(&slots[si].hidden);
                        }
                    }
                }
                let keep_warm = self.keep_layers_warm
                    || self.is_looped_arch
                    || (layer_id as usize) < self.pinned_resident_layers;
                let rel = self.prefetcher.release_layer(loaded, keep_warm);
                if let Some(e) = step_err {
                    return Err(e);
                }
                rel?;
            }

            if m_active >= 2 {
                for (ai, &si) in decode_indices.iter().enumerate() {
                    slots[si].hidden.copy_from_slice(
                        &multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim],
                    );
                }
                self.scratch.tmp_1d.resize(hidden_dim, 0.0);
                dequantize_row(
                    &self.globals.output_norm_bytes,
                    self.globals.output_norm_type,
                    &mut self.scratch.tmp_1d,
                )?;
                let mut batch_normed = vec![0.0f32; m_active * hidden_dim];
                for ai in 0..m_active {
                    rms_norm(
                        &mut batch_normed[ai * hidden_dim..(ai + 1) * hidden_dim],
                        &multi_hidden[ai * hidden_dim..(ai + 1) * hidden_dim],
                        &self.scratch.tmp_1d,
                        eps,
                    )?;
                }
                let mut batch_logits = vec![0.0f32; m_active * vocab_size];
                self.engine.matmul(
                    self.globals.lm_head_bytes(),
                    self.globals.output_type,
                    vocab_size,
                    hidden_dim,
                    &batch_normed,
                    m_active,
                    &mut batch_logits,
                )?;
                for (ai, &si) in decode_indices.iter().enumerate() {
                    let slot = &mut slots[si];
                    slot.logits
                        .copy_from_slice(&batch_logits[ai * vocab_size..(ai + 1) * vocab_size]);
                    if let Some(cap) = final_softcap {
                        softcap_logits_inplace(&mut slot.logits, cap);
                    }
                    if !self.lora_adapters.is_empty() {
                        self.lora_adapters.apply_all(
                            "output.weight",
                            &batch_normed[ai * hidden_dim..(ai + 1) * hidden_dim],
                            &mut slot.logits,
                            &mut self.scratch.aux_f,
                        );
                    }
                    slot.has_logits = true;
                    slot.pos += 1;
                }
            } else {
                for &si in &decode_indices {
                    let slot = &mut slots[si];
                    forward_lm_head_with_softcap(
                        &self.engine,
                        &slot.hidden,
                        &self.globals.output_norm_bytes,
                        self.globals.output_norm_type,
                        self.globals.lm_head_bytes(),
                        self.globals.output_type,
                        vocab_size,
                        eps,
                        final_softcap,
                        &mut self.scratch,
                        &mut slot.logits,
                    )?;
                    if !self.lora_adapters.is_empty() {
                        self.lora_adapters.apply_all(
                            "output.weight",
                            &self.scratch.normed,
                            &mut slot.logits,
                            &mut self.scratch.aux_f,
                        );
                    }
                    slot.has_logits = true;
                    slot.pos += 1;
                }
            }
            total_processed += m_active as u64;
        }

        self.total_tokens_processed = self.total_tokens_processed.saturating_add(total_processed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_batch_queue_enforces_limit_and_tracks_rejections() {
        let tel = Arc::new(ContinuousBatchTelemetry::default());
        let q = ContinuousBatchQueue::with_telemetry_and_limit(Arc::clone(&tel), 2);
        let mk_req = || {
            let (tx, _rx) = mpsc::channel();
            ContinuousBatchRequest {
                prompt_text: Some("hi".to_owned()),
                chat_messages: None,
                params: GenerationParams::default(),
                tx,
                cancel: Arc::new(AtomicBool::new(false)),
            }
        };
        assert!(q.try_push(mk_req()).is_ok());
        assert!(q.try_push(mk_req()).is_ok());
        assert!(q.try_push(mk_req()).is_err());
        assert_eq!(q.len(), 2);
        let snap = tel.snapshot();
        assert_eq!(snap.waiting_requests, 2);
        assert_eq!(snap.rejected_requests, 1);
    }
}
