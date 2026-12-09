//! Persistent Hot-Expert Usage Profiles (`CIPHOT01`) and online Cross-Layer Lookahead
//! MoE Router Predictor for 3-Tier VRAM/RAM/NVMe streaming.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use cipanion_core::ModelLayout;
use cipanion_scheduler::ExpertKey;

/// 8-byte binary header magic for persistent Cipanion hot-expert usage profiles.
pub const HOT_PROFILE_MAGIC: [u8; 8] = *b"CIPHOT01";

/// Maximum entries persisted per model profile (64 KiB max payload on disk).
pub const MAX_PROFILE_ENTRIES: usize = 4096;

/// Header size: 8B magic + 8B fingerprint + 8B total_tokens + 4B entry_count.
const HEADER_LEN: usize = 28;
/// Entry size: 4B layer_index + 4B expert_id + 8B hit_count.
const ENTRY_LEN: usize = 16;

/// A single learned expert usage record persisted across sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotExpertRecord {
    pub key: ExpertKey,
    pub hit_count: u64,
}

/// Persistent hot-expert usage profile (`*.cipanion_hot`) learned from MoE routing history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HotExpertProfile {
    pub model_fingerprint: u64,
    pub total_tokens: u64,
    pub entries: Vec<HotExpertRecord>,
}

impl HotExpertProfile {
    /// Computes a stable 64-bit FNV-1a fingerprint identifying a MoE model layout.
    pub fn model_fingerprint(layout: &ModelLayout) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |hash: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *hash ^= b as u64;
                *hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, layout.arch.architecture.as_bytes());
        if let Some(ref name) = layout.arch.model_name {
            mix(&mut h, name.as_bytes());
        }
        mix(&mut h, &(layout.layers.len() as u32).to_le_bytes());
        mix(
            &mut h,
            &layout.arch.block_count.unwrap_or(0).to_le_bytes(),
        );
        mix(
            &mut h,
            &layout.arch.expert_count.unwrap_or(0).to_le_bytes(),
        );
        mix(
            &mut h,
            &layout.arch.expert_used_count.unwrap_or(0).to_le_bytes(),
        );
        mix(&mut h, &layout.total_weight_bytes.to_le_bytes());
        h
    }

    /// Returns the default profile path under `~/.cipanion/profiles/moe_<fp>.cipanion_hot`.
    pub fn default_path_for_layout(layout: &ModelLayout) -> Option<PathBuf> {
        let home = std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .map(PathBuf::from)?;
        let fp = Self::model_fingerprint(layout);
        Some(
            home.join(".cipanion")
                .join("profiles")
                .join(format!("moe_{fp:016x}.cipanion_hot")),
        )
    }

    /// Constructs a sorted, bounded profile from cumulative expert hit counts.
    pub fn from_counts(
        model_fingerprint: u64,
        total_tokens: u64,
        counts: &HashMap<ExpertKey, u64>,
    ) -> Self {
        let mut entries: Vec<HotExpertRecord> = counts
            .iter()
            .filter(|&(_, &hits)| hits > 0)
            .map(|(&key, &hit_count)| HotExpertRecord { key, hit_count })
            .collect();
        entries.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then_with(|| a.key.cmp(&b.key))
        });
        entries.truncate(MAX_PROFILE_ENTRIES);
        Self {
            model_fingerprint,
            total_tokens,
            entries,
        }
    }

    /// Serializes this profile into the compact little-endian `CIPHOT01` binary wire format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.entries.len().min(MAX_PROFILE_ENTRIES);
        let mut out = Vec::with_capacity(HEADER_LEN + count * ENTRY_LEN);
        out.extend_from_slice(&HOT_PROFILE_MAGIC);
        out.extend_from_slice(&self.model_fingerprint.to_le_bytes());
        out.extend_from_slice(&self.total_tokens.to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        for rec in self.entries.iter().take(count) {
            out.extend_from_slice(&rec.key.layer_index.to_le_bytes());
            out.extend_from_slice(&rec.key.expert_id.to_le_bytes());
            out.extend_from_slice(&rec.hit_count.to_le_bytes());
        }
        out
    }

    /// Parses a `CIPHOT01` binary buffer, verifying magic, fingerprint, and payload length.
    pub fn from_bytes(bytes: &[u8], expected_fingerprint: u64) -> Option<Self> {
        if bytes.len() < HEADER_LEN || bytes[..8] != HOT_PROFILE_MAGIC {
            return None;
        }
        let fp = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        if expected_fingerprint != 0 && fp != expected_fingerprint {
            return None;
        }
        let total_tokens = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
        let entry_count = u32::from_le_bytes(bytes[24..28].try_into().ok()?) as usize;
        if entry_count > MAX_PROFILE_ENTRIES {
            return None;
        }
        let expected_len = HEADER_LEN.checked_add(entry_count.checked_mul(ENTRY_LEN)?)?;
        if bytes.len() < expected_len {
            return None;
        }

        let mut entries = Vec::with_capacity(entry_count);
        let mut off = HEADER_LEN;
        for _ in 0..entry_count {
            let layer_index = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
            let expert_id = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?);
            let hit_count = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().ok()?);
            entries.push(HotExpertRecord {
                key: ExpertKey::new(layer_index, expert_id),
                hit_count,
            });
            off += ENTRY_LEN;
        }
        entries.sort_by(|a, b| {
            b.hit_count
                .cmp(&a.hit_count)
                .then_with(|| a.key.cmp(&b.key))
        });

        Some(Self {
            model_fingerprint: fp,
            total_tokens,
            entries,
        })
    }

    /// Loads and validates a saved hot-expert profile from `path`.
    pub fn load(path: &Path, expected_fingerprint: u64) -> Option<Self> {
        let mut f = File::open(path).ok()?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).ok()?;
        Self::from_bytes(&buf, expected_fingerprint)
    }

    /// Atomically persists the profile (`write .tmp` + `rename`) so crashes never corrupt it.
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&self.to_bytes())?;
            f.sync_all()?;
        }
        // Windows `fs::rename` can fail if destination already exists; fall back cleanly.
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(path);
            if let Err(e) = fs::rename(&tmp, path) {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
        }
        Ok(())
    }
}

/// Maximum next-layer transition targets tracked per `(layer, top_expert)` state.
const MAX_TRANSITION_TARGETS: usize = 16;

/// Online cross-layer Markov + 2-hop (`L+1` and `L+2`) + temporal locality predictor (`CACHE_ROUTE`)
/// for predictive MoE expert prefetching and hit-rate tracking.
#[derive(Debug, Default)]
pub struct LookaheadExpertPredictor {
    /// Last active expert IDs observed per layer.
    last_active: HashMap<u32, Vec<u32>>,
    /// 1-hop transition counts `(layer_l, src_expert_l) -> Vec<(next_expert_id, weight)>`.
    transitions: HashMap<(u32, u32), Vec<(u32, u32)>>,
    /// 2-hop transition counts `(layer_l, src_expert_l) -> Vec<(next_next_expert_id, weight)>`.
    two_hop_transitions: HashMap<(u32, u32), Vec<(u32, u32)>>,
    /// Most recent `(layer_index, active_experts)` observed in the current forward pass.
    prev_step: Option<(u32, Vec<u32>)>,
    /// Two-step-prior `(layer_index, active_experts)` for 2-hop transition reinforcement.
    prev_prev_step: Option<(u32, Vec<u32>)>,
    /// Predictions issued for upcoming layers awaiting verification when that layer routes.
    pending_predictions: HashMap<u32, Vec<u32>>,
    predictions_total: u64,
    predictions_hit: u64,
}

impl LookaheadExpertPredictor {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn prediction_stats(&self) -> (u64, u64) {
        (self.predictions_hit, self.predictions_total)
    }

    fn reinforce_bucket(table: &mut HashMap<(u32, u32), Vec<(u32, u32)>>, src_layer: u32, src_experts: &[u32], dst_experts: &[u32]) {
        for (src_rank, &src_id) in src_experts.iter().take(4).enumerate() {
            let src_weight = 4u32.saturating_sub(src_rank as u32).max(1);
            let entry = table.entry((src_layer, src_id)).or_default();
            for (dst_rank, &dst_id) in dst_experts.iter().enumerate() {
                let delta = src_weight.saturating_add(if dst_rank == 0 { 2 } else { 0 });
                if let Some(pair) = entry.iter_mut().find(|(id, _)| *id == dst_id) {
                    pair.1 = pair.1.saturating_add(delta);
                } else if entry.len() < MAX_TRANSITION_TARGETS {
                    entry.push((dst_id, delta));
                } else if let Some(min_slot) = entry.iter_mut().min_by_key(|(_, c)| *c)
                    && min_slot.1 <= delta
                {
                    *min_slot = (dst_id, delta);
                }
            }
            if entry.iter().any(|(_, c)| *c > 2048) {
                for (_, c) in entry.iter_mut() {
                    *c = (*c >> 1).max(1);
                }
            }
        }
    }

    fn score_layer_candidates(
        &self,
        cur_layer: u32,
        cur_experts: &[u32],
        target_layer: u32,
        two_hop_bonus_from_prev: bool,
        max_predict: usize,
    ) -> Vec<ExpertKey> {
        if max_predict == 0 {
            return Vec::new();
        }
        let mut scores: Vec<(u32, u64)> = Vec::new();
        let mut add_score = |eid: u32, pts: u64| {
            if let Some(s) = scores.iter_mut().find(|(id, _)| *id == eid) {
                s.1 = s.1.saturating_add(pts);
            } else {
                scores.push((eid, pts));
            }
        };

        for (rank, &src_id) in cur_experts.iter().take(4).enumerate() {
            let rank_w = 4u64.saturating_sub(rank as u64).max(1);
            if let Some(trans) = self.transitions.get(&(cur_layer, src_id)) {
                for &(eid, count) in trans {
                    add_score(eid, (count as u64) * rank_w);
                }
            }
            if two_hop_bonus_from_prev
                && let Some(trans2) = self.two_hop_transitions.get(&(cur_layer, src_id))
            {
                for &(eid, count) in trans2 {
                    add_score(eid, (count as u64) * rank_w);
                }
            }
        }
        if let Some(recent) = self.last_active.get(&target_layer) {
            for (rank, &eid) in recent.iter().enumerate() {
                let bonus = (recent.len().saturating_sub(rank) as u64) * 2;
                add_score(eid, bonus);
            }
        }

        scores.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(max_predict);
        scores
            .into_iter()
            .map(|(eid, _)| ExpertKey::new(target_layer, eid))
            .collect()
    }

    /// Records `selected_ids` for `layer_index`, updates hit-rate metrics, and predicts lookahead
    /// experts for `next_layer_index`.
    pub fn observe_and_predict(
        &mut self,
        layer_index: u32,
        selected_ids: &[u32],
        next_layer_index: Option<u32>,
        max_predict: usize,
    ) -> Vec<ExpertKey> {
        self.observe_and_predict_two_hop(
            layer_index,
            selected_ids,
            next_layer_index,
            None,
            max_predict,
        )
    }

    /// Records `selected_ids` for `layer_index` and predicts experts across both 1-hop
    /// (`next_layer_index`) and 2-hop (`next_next_layer_index`) lookahead layers.
    pub fn observe_and_predict_two_hop(
        &mut self,
        layer_index: u32,
        selected_ids: &[u32],
        next_layer_index: Option<u32>,
        next_next_layer_index: Option<u32>,
        max_predict: usize,
    ) -> Vec<ExpertKey> {
        if selected_ids.is_empty() {
            return Vec::new();
        }

        // Verify any prior prediction issued for `layer_index`.
        if let Some(predicted) = self.pending_predictions.remove(&layer_index) {
            let hits = selected_ids
                .iter()
                .filter(|eid| predicted.contains(eid))
                .count() as u64;
            self.predictions_total = self
                .predictions_total
                .saturating_add(selected_ids.len() as u64);
            self.predictions_hit = self.predictions_hit.saturating_add(hits);
        }

        if let Some((prev_layer, ref prev_experts)) = self.prev_step {
            if layer_index > prev_layer {
                Self::reinforce_bucket(&mut self.transitions, prev_layer, prev_experts, selected_ids);
            } else {
                // Wrapped around to a new token pass: reset 2-step chain cleanly.
                self.prev_prev_step = None;
            }
        }
        if let Some((pp_layer, ref pp_experts)) = self.prev_prev_step
            && layer_index > pp_layer
        {
            Self::reinforce_bucket(&mut self.two_hop_transitions, pp_layer, pp_experts, selected_ids);
        }

        // Advance step chain & update temporal state.
        self.last_active
            .insert(layer_index, selected_ids.to_vec());
        self.prev_prev_step = self.prev_step.take();
        self.prev_step = Some((layer_index, selected_ids.to_vec()));

        if max_predict == 0 {
            return Vec::new();
        }

        let mut out = Vec::new();
        if let Some(next_layer) = next_layer_index {
            let hop1 = self.score_layer_candidates(
                layer_index,
                selected_ids,
                next_layer,
                false,
                max_predict,
            );
            if !hop1.is_empty() {
                self.pending_predictions.insert(
                    next_layer,
                    hop1.iter().map(|k| k.expert_id).collect(),
                );
                out.extend(hop1);
            }
        }
        if let Some(nn_layer) = next_next_layer_index {
            let hop2 = self.score_layer_candidates(
                layer_index,
                selected_ids,
                nn_layer,
                true,
                (max_predict / 2).max(1),
            );
            out.extend(hop2);
        }
        out
    }
}
