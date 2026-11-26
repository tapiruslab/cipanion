//! Zero-dependency Runtime GGUF LoRA Adapter Engine (`ΔW = (scale * alpha / rank) · B · A`).
//!
//! Loads standard llama.cpp / HuggingFace `.gguf` LoRA adapter files (`*.lora_a`, `*.lora_b`,
//! `adapter.lora.alpha`) and applies low-rank updates directly on top of base model projections
//! with `< 1%` compute overhead and full runtime hot-swap / multi-adapter composition.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use cipanion_core::{GgufIndex, ParseOptions};
use cipanion_io_streamer::{AccessPattern, GgufFileReader};

use crate::error::{ComputeError, Result};
use crate::quant::{dequantize_row, dot_f32};

/// A single adapted linear projection pair (`lora_a` `[in_dim, rank]` and `lora_b` `[rank, out_dim]`).
#[derive(Debug, Clone)]
pub struct LoraLayerPair {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    /// Effective multiplier `user_scale * (alpha / rank)`.
    pub eff_scale: f32,
    /// Row-major `[rank, in_dim]` matrix `A`.
    pub a: Vec<f32>,
    /// Row-major `[out_dim, rank]` matrix `B`.
    pub b: Vec<f32>,
}

/// Loaded runtime GGUF LoRA adapter.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub name: String,
    pub path: PathBuf,
    pub alpha: f32,
    pub scale: f32,
    pub pairs: HashMap<String, LoraLayerPair>,
}

impl LoraAdapter {
    /// Opens and validates a `.gguf` LoRA adapter file, dequantizing its compact low-rank factors
    /// into resident F32 matrices for zero-I/O per-token delta application.
    pub fn open<P: AsRef<Path>>(path: P, scale: f32) -> Result<Self> {
        let pb = path.as_ref().to_path_buf();
        let index = GgufIndex::from_file(&pb, &ParseOptions::default())
            .map_err(|_| ComputeError::InvalidConfig("failed to parse GGUF LoRA adapter header"))?;
        let reader = GgufFileReader::open(&pb, AccessPattern::Sequential)
            .map_err(|_| ComputeError::InvalidConfig("failed to open GGUF LoRA adapter file"))?;

        let alpha_meta = index.get_f32("adapter.lora.alpha");
        let name = index
            .get_str("general.name")
            .map(str::to_owned)
            .unwrap_or_else(|| {
                pb.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("lora")
                    .to_owned()
            });

        let mut pairs = HashMap::new();
        for t in &index.tensors {
            let Some(base_name) = t.name.strip_suffix(".lora_a") else {
                continue;
            };
            let b_name = format!("{base_name}.lora_b");
            let Some(tb) = index.tensor(&b_name) else {
                continue;
            };
            let sa = t.shape();
            let sb = tb.shape();
            if sa.len() < 2 || sb.len() < 2 {
                continue;
            }
            // GGUF ne[0] = inner dim: lora_a is [in_dim, rank], lora_b is [rank, out_dim].
            let in_dim = sa[0] as usize;
            let rank = sa[1] as usize;
            let b_rank = sb[0] as usize;
            let out_dim = sb[1] as usize;
            if rank == 0 || in_dim == 0 || out_dim == 0 || b_rank != rank {
                continue;
            }

            let mut a_raw = vec![0u8; t.byte_size as usize];
            let mut b_raw = vec![0u8; tb.byte_size as usize];
            reader
                .read_tensor(t, &mut a_raw)
                .map_err(|_| ComputeError::InvalidConfig("failed reading lora_a tensor"))?;
            reader
                .read_tensor(tb, &mut b_raw)
                .map_err(|_| ComputeError::InvalidConfig("failed reading lora_b tensor"))?;

            let mut a = vec![0.0f32; rank * in_dim];
            let mut b = vec![0.0f32; out_dim * rank];
            dequantize_row(&a_raw, t.dtype, &mut a)?;
            dequantize_row(&b_raw, tb.dtype, &mut b)?;

            let alpha = alpha_meta.unwrap_or(rank as f32);
            let eff_scale = scale * (alpha / (rank as f32));
            pairs.insert(
                base_name.to_owned(),
                LoraLayerPair {
                    in_dim,
                    out_dim,
                    rank,
                    eff_scale,
                    a,
                    b,
                },
            );
        }

        let alpha = alpha_meta.unwrap_or_else(|| {
            pairs
                .values()
                .next()
                .map(|p| p.rank as f32)
                .unwrap_or(1.0)
        });

        Ok(Self {
            name,
            path: pb,
            alpha,
            scale,
            pairs,
        })
    }

    pub fn num_adapted_tensors(&self) -> usize {
        self.pairs.len()
    }

    /// Accumulates `out += eff_scale * (B * (A * x))` when `tensor_name` is adapted by this LoRA.
    pub fn apply_delta(
        &self,
        tensor_name: &str,
        x: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        let Some(pair) = self.pairs.get(tensor_name) else {
            return;
        };
        if x.len() != pair.in_dim || out.len() != pair.out_dim || pair.eff_scale == 0.0 {
            return;
        }
        scratch.resize(pair.rank, 0.0);
        for (r, slot) in scratch.iter_mut().enumerate() {
            let a_row = &pair.a[r * pair.in_dim..(r + 1) * pair.in_dim];
            *slot = dot_f32(a_row, x);
        }
        let s = pair.eff_scale;
        for (o, dst) in out.iter_mut().enumerate() {
            let b_row = &pair.b[o * pair.rank..(o + 1) * pair.rank];
            *dst += s * dot_f32(b_row, scratch);
        }
    }
}

/// Composable stack of one or more hot-swappable [`LoraAdapter`]s.
#[derive(Debug, Default, Clone)]
pub struct LoraAdapterStack {
    adapters: Vec<LoraAdapter>,
}

impl LoraAdapterStack {
    pub fn new() -> Self {
        Self {
            adapters: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn push(&mut self, adapter: LoraAdapter) {
        self.adapters.push(adapter);
    }

    pub fn clear(&mut self) {
        self.adapters.clear();
    }

    pub fn adapters(&self) -> &[LoraAdapter] {
        &self.adapters
    }

    /// Applies all active LoRA deltas for `tensor_name` in-place onto `out`.
    pub fn apply_all(
        &self,
        tensor_name: &str,
        x: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        for adapter in &self.adapters {
            adapter.apply_delta(tensor_name, x, out, scratch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static LORA_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn gguf_lora_adapter_loads_and_applies_exact_low_rank_delta() {
        // Build synthetic GGUF LoRA with in_dim=4, rank=2, out_dim=3, alpha=4.0, user_scale=0.5
        // eff_scale = 0.5 * (4.0 / 2.0) = 1.0
        let a_vals: [f32; 8] = [
            1.0, 2.0, 0.0, -1.0, // row 0 (rank 0)
            0.5, 0.0, 1.0, 2.0, // row 1 (rank 1)
        ];
        let b_vals: [f32; 6] = [
            2.0, -1.0, // out 0
            0.0, 3.0, // out 1
            1.0, 1.0, // out 2
        ];

        let mut a_bytes = Vec::new();
        for v in a_vals {
            a_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_bytes = Vec::new();
        for v in b_vals {
            b_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.extend_from_slice(&3u32.to_le_bytes());
        g.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        g.extend_from_slice(&2u64.to_le_bytes()); // 2 KV pairs

        // KV 1: adapter.type = "lora"
        write_str(&mut g, "adapter.type");
        g.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut g, "lora");
        // KV 2: adapter.lora.alpha = 4.0
        write_str(&mut g, "adapter.lora.alpha");
        g.extend_from_slice(&6u32.to_le_bytes());
        g.extend_from_slice(&4.0f32.to_le_bytes());

        // Tensor 1: blk.0.attn_q.weight.lora_a [4, 2]
        write_str(&mut g, "blk.0.attn_q.weight.lora_a");
        g.extend_from_slice(&2u32.to_le_bytes());
        g.extend_from_slice(&4u64.to_le_bytes());
        g.extend_from_slice(&2u64.to_le_bytes());
        g.extend_from_slice(&0u32.to_le_bytes()); // F32
        g.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        let b_off = a_bytes.len().next_multiple_of(32) as u64;
        // Tensor 2: blk.0.attn_q.weight.lora_b [2, 3]
        write_str(&mut g, "blk.0.attn_q.weight.lora_b");
        g.extend_from_slice(&2u32.to_le_bytes());
        g.extend_from_slice(&2u64.to_le_bytes());
        g.extend_from_slice(&3u64.to_le_bytes());
        g.extend_from_slice(&0u32.to_le_bytes()); // F32
        g.extend_from_slice(&b_off.to_le_bytes());

        while g.len() % 32 != 0 {
            g.push(0);
        }
        g.extend_from_slice(&a_bytes);
        while g.len() % 32 != 0 {
            g.push(0);
        }
        g.extend_from_slice(&b_bytes);

        let p = std::env::temp_dir().join(format!(
            "cipanion_lora_test_{}_{}.gguf",
            std::process::id(),
            LORA_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&p, &g).unwrap();

        let adapter = LoraAdapter::open(&p, 0.5).expect("LoRA open succeeds");
        assert_eq!(adapter.num_adapted_tensors(), 1);

        let x = [1.0f32, 2.0, 3.0, 4.0];
        // A*x = [1+4+0-4, 0.5+0+3+8] = [1.0, 11.5]
        // B*(A*x) = [2 - 11.5, 34.5, 12.5] = [-9.5, 34.5, 12.5]
        let mut out = [10.0f32, 20.0, 30.0];
        let mut scratch = Vec::new();
        adapter.apply_delta("blk.0.attn_q.weight", &x, &mut out, &mut scratch);
        assert!((out[0] - 0.5).abs() < 1e-5);
        assert!((out[1] - 54.5).abs() < 1e-5);
        assert!((out[2] - 42.5).abs() < 1e-5);

        let _ = fs::remove_file(&p);
    }
}
