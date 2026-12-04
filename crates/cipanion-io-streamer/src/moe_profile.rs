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

/// Online cross-layer Markov + temporal locality predictor for MoE expert prefetching.
///
/// Exploits two properties of sparse MoE decoding:
/// 1. **Cross-layer routing correlation**: knowing the top-selected expert at layer `L`
///    strongly predicts the active experts at layer `L + 1`.
/// 2. **Temporal locality**: adjacent decode tokens frequently reactivate the same experts
///    at a given layer.
#[derive(Debug, Default)]
pub struct LookaheadExpertPredictor {
    /// Last active expert IDs observed per layer.
    last_active: HashMap<u32, Vec<u32>>,
    /// Transition counts `(layer_l, primary_expert_l) -> Vec<(next_expert_id, count)>`.
    transitions: HashMap<(u32, u32), Vec<(u32, u32)>>,
    /// Most recent `(layer_index, primary_expert_id)` observed in the current forward pass.
    prev_step: Option<(u32, u32)>,
}

impl LookaheadExpertPredictor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the experts selected at `layer_index` and predicts up to `max_predict`
    /// most-likely experts for `next_layer_index`.
    pub fn observe_and_predict(
        &mut self,
        layer_index: u32,
        selected_ids: &[u32],
        next_layer_index: Option<u32>,
        max_predict: usize,
    ) -> Vec<ExpertKey> {
        if selected_ids.is_empty() {
            return Vec::new();
        }
        let primary = selected_ids[0];

        // Reinforce Markov transition when moving forward across layers (`prev_layer < layer_index`).
        if let Some((prev_layer, prev_expert)) = self.prev_step
            && layer_index > prev_layer
        {
            let entry = self
                .transitions
                .entry((prev_layer, prev_expert))
                .or_default();
            for &eid in selected_ids {
                if let Some(pair) = entry.iter_mut().find(|(id, _)| *id == eid) {
                    pair.1 = pair.1.saturating_add(1);
                } else if entry.len() < MAX_TRANSITION_TARGETS {
                    entry.push((eid, 1));
                } else if let Some(min_slot) = entry.iter_mut().min_by_key(|(_, c)| *c)
                    && min_slot.1 <= 1
                {
                    *min_slot = (eid, 1);
                }
            }
        }

        // Update temporal state for current layer.
        self.last_active
            .insert(layer_index, selected_ids.to_vec());
        self.prev_step = Some((layer_index, primary));

        let Some(next_layer) = next_layer_index else {
            return Vec::new();
        };
        if max_predict == 0 {
            return Vec::new();
        }

        // Combine Markov transition scores with temporal locality bonus from `last_active[next_layer]`.
        let mut scores: Vec<(u32, u64)> = Vec::new();
        if let Some(trans) = self.transitions.get(&(layer_index, primary)) {
            for &(eid, count) in trans {
                scores.push((eid, (count as u64) * 3));
            }
        }
        if let Some(recent) = self.last_active.get(&next_layer) {
            for (rank, &eid) in recent.iter().enumerate() {
                let bonus = (recent.len().saturating_sub(rank) as u64) * 2;
                if let Some(s) = scores.iter_mut().find(|(id, _)| *id == eid) {
                    s.1 = s.1.saturating_add(bonus);
                } else {
                    scores.push((eid, bonus));
                }
            }
        }

        scores.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(max_predict);
        scores
            .into_iter()
            .map(|(eid, _)| ExpertKey::new(next_layer, eid))
            .collect()
    }
}
