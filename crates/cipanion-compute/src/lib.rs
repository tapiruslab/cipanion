//! Cross-platform `wgpu`/WGSL compute shaders and multi-threaded CPU SIMD engine (`Phase 4`).
//!
//! Executes fused GGML quantized dot products (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`,
//! `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), allocation-free Transformer primitives (`RMSNorm`, `RoPE`,
//! `SwiGLU`, `Softmax`), multi-precision GQA [`KvCache`] (`F32`/`F16`/`Q8_0`), MoE Top-K
//! routing, and full decoder-block forward passes directly on streamed [`LoadedLayer`] and
//! [`MoeExpertStore`] buffers from `cipanion-io-streamer`.

pub mod autotune;
pub mod backend;
pub mod cuda;
mod cuda_deltanet_ptx;
mod cuda_hpc_ptx;
mod cuda_lowbit_ptx;
mod cuda_quant_fast_ptx;
pub mod distributed;
pub mod engines;
pub mod error;
pub mod executor;
pub mod float16;
mod iq_quants;
mod iq_tables;
pub mod kv_cache;
pub mod lora;
pub mod metal;
pub mod moe;
pub mod nextgen;
pub mod ops;
pub mod paged_kv;
pub mod quant;
pub mod recurrent;
pub mod rocm;
pub mod spirv;
pub mod vulkan;
pub mod wgsl;

pub use autotune::{
    AutoTuneCandidate, AutoTuneProfile, compute_hardware_fingerprint, default_autotune_path,
    load_cached_autotune, load_or_run_autotune, run_quick_autotune, save_cached_autotune,
};
pub use backend::{
    ComputeConfig, ComputeEngine, ComputeTelemetry, SimdIsa, detect_physical_cpu_cores,
};
pub use cipanion_core::GgmlType;
pub use cuda::{
    CIPANION_CUDA_PTX, CudaAccelerator, CudaDeviceInfo, CudaDispatchConfig, CudaHpcStats,
    CudaMultiGpuPool, GpuDeltaNetLayerParams, GpuDeltaNetMoeRouterParams, GpuDenseLayerParams,
    GpuKvMode, GpuLmHeadParams, GpuMatrixRef, GpuMoeAttnRouterParams, GpuVectorRef,
    MultiGpuLayerPartition, PinnedHostRamGuard, compute_self_healing_vram_budget,
    compute_vram_layer_splits,
};
pub use distributed::{
    CublasLtHandle, CublasLtMatmulAlgo, CublasLtMatmulHeuristicResult, CublasLtProbe,
    DistributedCapabilities, NcclCommunicator, NcclHandle, NcclProbe, RankSlice,
    TensorParallelConfig, TpShardPlan, all_reduce_sum_f32, can_tp_shard_quant,
    slice_quantized_cols, slice_quantized_rows, tp_column_parallel_matmul_f32,
    tp_row_parallel_matmul_allreduce_f32, tp_swiglu_ffn_f32,
};
pub use engines::{
    forward_bidirectional_layer, forward_bidirectional_layer_packed, rope_scaling_for_arch,
};
pub use error::{ComputeError, Result};
pub use executor::{
    ForwardLayerContext, LayerForwardReport, TransformerScratch, can_use_gpu_resident_layer,
    can_use_multi_slot_dense_batch, can_use_tensor_parallel_layer, forward_layer,
    forward_layer_batch, forward_layer_batch_ex, forward_layer_ex, forward_layer_gpu_resident,
    forward_layer_gpu_resident_at_kv_base, forward_layer_gpu_resident_moe,
    forward_layer_gpu_resident_multi_slot, forward_layer_gpu_resident_paged,
    forward_layer_multi_slot_batch, forward_layer_tensor_parallel, forward_lm_head,
    forward_lm_head_with_softcap,
};
pub use paged_kv::{CowCopyOp, PagedKvBlockManager, PagedSequenceAlloc};
pub use float16::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
pub use kv_cache::{
    KV_PAGE_TOKENS, KvCache, KvCacheConfig, KvCachePrecision, KvPage, KvShiftRopeParams,
    RadixCacheStats, RadixPrefixKvCache, f32_to_fp8_e4m3, fp8_e4m3_to_f32, kv_head_byte_size,
};
pub use lora::{LoraAdapter, LoraAdapterStack, LoraLayerPair};
pub use moe::{
    ExpertFfnWeights, ExpertGatingFunc, ExpertMatrixView, ExpertVectorView, SelectedExpert,
    apply_cache_route_affinity, cache_route_bias, resolve_expert_ffn_weights, route_top_k,
    route_top_k_ex,
};
pub use nextgen::{
    HcMixOutput, HcSubblock, SparseIndexerCache, apply_qwen4_ple_layer,
    compute_ple_ngram_row_indices, dsa_select_positions, hc_apply_head_low_rank,
    hc_apply_head_sinkhorn, hc_post_combine_layer, hc_pre_mix_layer, qsa_select_positions,
};
pub use ops::{
    RopeScalingCfg, RopeStyle, add_assign, add_scaled_assign, apply_rope_delta_inplace,
    apply_rope_inplace, apply_rope_scaled_inplace, apply_rope_yarn_inplace,
    dequantize_embedding_row, geglu_inplace, gelu_tanh, l2_norm_heads_inplace, layer_norm,
    relu_sqr_inplace, rms_norm, rms_norm_heads_inplace, rms_norm_heads_unweighted_inplace,
    rms_norm_unweighted_inplace, sigmoid, silu, softcap_logits_inplace, softmax_inplace, softplus,
    swiglu_inplace, swiglu_oai_inplace,
};
pub use quant::{
    KVALUES_IQ4NL, MXFP4_E2M1_LUT, QuantizedActivationQ8, dequantize_row, dot_f32,
    is_supported_quant, quantize_f32_to_f16, quantize_f32_to_iq4_xs, quantize_f32_to_q4_0,
    quantize_f32_to_q4_k, quantize_f32_to_q5_k, quantize_f32_to_q6_k, quantize_f32_to_q8_0,
    quantize_row, row_byte_size, vec_dot_q8_activated, vec_dot_row,
};
pub use recurrent::{
    LayerRecurrentState, RECURRENT_PREFILL_CHUNK_SIZE, RecurrentStateCache,
    chunked_gated_delta_net_prefill, chunked_mamba2_ssd_prefill, step_causal_conv1d_silu,
    step_gated_delta_net, step_mamba2_scan,
};
pub use metal::{CIPANION_METAL_MSL, MetalAccelerator, MetalDeviceInfo, MetalDispatchConfig};
pub use rocm::{CIPANION_ROCM_HIP_SOURCE, RocmAccelerator, RocmDeviceInfo};
pub use spirv::{build_spirv_matvec_f32, build_spirv_matvec_q8_0};
pub use vulkan::{VulkanAccelerator, VulkanDeviceInfo};
pub use wgsl::{WGSL_KERNEL_CATALOG, WgslKernelSpec, find_wgsl_kernel};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use cipanion_core::{GgmlType, GgufIndex, ModelLayout, ParseOptions};
    use cipanion_io_streamer::{LayerPrefetcher, LayerReadFilter, MoeExpertStore, PrefetchConfig};

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_gguf_path(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "cipanion_compute_test_{}_{}_{}.gguf",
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

    fn build_gguf_bytes(
        arch: &str,
        kvs_u32: &[(&str, u32)],
        kvs_f32: &[(&str, f32)],
        tensors: &[(&str, &[u64], GgmlType, Vec<u8>)],
    ) -> Vec<u8> {
        let alignment = 32usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kv_count = 1 + kvs_u32.len() + kvs_f32.len();
        buf.extend_from_slice(&(kv_count as u64).to_le_bytes());

        write_kv_str(&mut buf, "general.architecture", arch);
        for &(k, v) in kvs_u32 {
            write_kv_u32(&mut buf, k, v);
        }
        for &(k, v) in kvs_f32 {
            write_kv_f32(&mut buf, k, v);
        }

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
            for &d in *dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*ty as u32).to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }

        let aligned_hdr = buf.len().next_multiple_of(alignment);
        buf.resize(aligned_hdr, 0);
        buf.extend_from_slice(&data_section);
        buf
    }

    fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn deterministic_f32_matrix(rows: usize, cols: usize, seed: u32) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        for _ in 0..(rows * cols) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((state >> 8) as f32) / ((1u32 << 24) as f32);
            out.push((u - 0.5) * 0.4);
        }
        out
    }

    #[test]
    fn float16_and_bf16_conversions_match_ieee754() {
        let samples = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            3.25,
            -65504.0,
            6.1035156e-5, // smallest normal f16
            5.9604645e-8, // smallest subnormal f16 (2^-24)
        ];
        for &v in &samples {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (back - v).abs() <= 1e-6,
                "f16 mismatch for {v}: got {back} (bits={h:#06x})"
            );
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

        for &v in &[0.0f32, 1.0, -2.5, 128.0, -0.0078125] {
            let b = f32_to_bf16(v);
            let back = bf16_to_f32(b);
            assert!((back - v).abs() <= 1e-6, "bf16 mismatch for {v}: got {back}");
        }
    }

    #[test]
    fn fused_quantized_dot_matches_dequantized_reference_across_all_types() {
        // Use 256 elements (1 super-block for Q4_K/Q5_K/Q6_K, 8 blocks for Q4_0/Q8_0/etc.).
        let n = 256usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();

        // Build deterministic synthetic valid block bytes for every supported GgmlType.
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q8_1,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q8_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::TQ1_0,
            GgmlType::TQ2_0,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::MXFP4,
        ];

        for ty in types {
            let byte_len = row_byte_size(ty, n).unwrap();
            let mut raw = vec![0u8; byte_len];

            match ty {
                GgmlType::F32 => {
                    for (i, chunk) in raw.chunks_exact_mut(4).enumerate() {
                        let v = ((i as f32) * 0.07).cos();
                        chunk.copy_from_slice(&v.to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for (i, chunk) in raw.chunks_exact_mut(2).enumerate() {
                        let v = ((i as f32) * 0.07).cos();
                        chunk.copy_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                }
                GgmlType::BF16 => {
                    for (i, chunk) in raw.chunks_exact_mut(2).enumerate() {
                        let v = ((i as f32) * 0.07).cos();
                        chunk.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                }
                GgmlType::Q4_0 => {
                    let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.09).cos()).collect();
                    quantize_f32_to_q4_0(&src, &mut raw).unwrap();
                }
                GgmlType::Q8_0 => {
                    let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.09).cos()).collect();
                    quantize_f32_to_q8_0(&src, &mut raw).unwrap();
                }
                GgmlType::Q4_1 => {
                    for (b, blk) in raw.chunks_exact_mut(20).enumerate() {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.125 + b as f32 * 0.01).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(-0.5).to_le_bytes());
                        for j in 0..16 {
                            blk[4 + j] = (((b * 7 + j * 3) & 0x0F) as u8)
                                | ((((b * 5 + j * 11) & 0x0F) as u8) << 4);
                        }
                    }
                }
                GgmlType::Q5_0 => {
                    for (b, blk) in raw.chunks_exact_mut(22).enumerate() {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.0625 + b as f32 * 0.01).to_le_bytes());
                        blk[2..6].copy_from_slice(&0xA55A_3C96u32.rotate_left(b as u32).to_le_bytes());
                        for j in 0..16 {
                            blk[6 + j] = ((j * 13 + b * 5) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::Q5_1 => {
                    for (b, blk) in raw.chunks_exact_mut(24).enumerate() {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(-0.25).to_le_bytes());
                        blk[4..8].copy_from_slice(&0x5AA5_C369u32.rotate_left(b as u32).to_le_bytes());
                        for j in 0..16 {
                            blk[8 + j] = ((j * 17 + b * 3) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::Q8_1 => {
                    for (b, blk) in raw.chunks_exact_mut(36).enumerate() {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(0.0).to_le_bytes());
                        for j in 0..32 {
                            blk[4 + j] = (((j * 11 + b * 7) % 100) as i32 - 50) as i8 as u8;
                        }
                    }
                }
                GgmlType::Q2_K => {
                    for (i, b) in raw[..80].iter_mut().enumerate() {
                        *b = ((i * 23 + 5) & 0x3F) as u8;
                    }
                    raw[80..82].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
                    raw[82..84].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                }
                GgmlType::Q3_K => {
                    for (i, b) in raw[..108].iter_mut().enumerate() {
                        *b = ((i * 29 + 9) & 0x7F) as u8;
                    }
                    raw[108..110].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
                }
                GgmlType::Q4_K => {
                    raw[0..2].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
                    raw[2..4].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                    for i in 0..12 {
                        raw[4 + i] = ((i * 19 + 7) & 0xFF) as u8;
                    }
                    for i in 0..128 {
                        raw[16 + i] = ((i * 29 + 11) & 0xFF) as u8;
                    }
                }
                GgmlType::Q5_K => {
                    raw[0..2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
                    raw[2..4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                    for i in 0..12 {
                        raw[4 + i] = ((i * 23 + 3) & 0xFF) as u8;
                    }
                    for i in 0..32 {
                        raw[16 + i] = ((i * 37 + 9) & 0xFF) as u8;
                    }
                    for i in 0..128 {
                        raw[48 + i] = ((i * 31 + 13) & 0xFF) as u8;
                    }
                }
                GgmlType::Q6_K => {
                    for (i, b) in raw.iter_mut().take(128).enumerate() {
                        *b = ((i * 17 + 5) & 0xFF) as u8;
                    }
                    for (i, b) in raw[128..192].iter_mut().enumerate() {
                        *b = ((i * 41 + 3) & 0xFF) as u8;
                    }
                    for (i, b) in raw[192..208].iter_mut().enumerate() {
                        *b = ((i as i8) - 8) as u8;
                    }
                    raw[208..210].copy_from_slice(&f32_to_f16(0.025).to_le_bytes());
                }
                GgmlType::Q8_K => {
                    raw[0..4].copy_from_slice(&0.02f32.to_le_bytes());
                    for i in 0..256 {
                        raw[4 + i] = (((i * 13 + 7) % 100) as i8 - 50) as u8;
                    }
                }
                GgmlType::IQ4_NL => {
                    for (b, blk) in raw.chunks_exact_mut(18).enumerate() {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                        for j in 0..16 {
                            blk[2 + j] = ((j * 19 + b * 7) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::IQ4_XS => {
                    raw[0..2].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
                    raw[2..4].copy_from_slice(&0x5A3Cu16.to_le_bytes());
                    for (i, b) in raw[4..136].iter_mut().enumerate() {
                        *b = ((i * 31 + 5) & 0xFF) as u8;
                    }
                }
                GgmlType::MXFP4 => {
                    for (b, blk) in raw.chunks_exact_mut(17).enumerate() {
                        blk[0] = 124; // 2^-3 scale in E8M0
                        for j in 0..16 {
                            blk[1 + j] = ((j * 11 + b * 5) & 0xFF) as u8;
                        }
                    }
                }
                GgmlType::TQ1_0 | GgmlType::TQ2_0 => {
                    for (i, b) in raw.iter_mut().enumerate() {
                        *b = (((i * 73 + 19) ^ (5 * 37)) & 0xFF) as u8;
                    }
                    let tail = raw.len() - 2;
                    raw[tail..].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
                }
                GgmlType::IQ2_XXS
                | GgmlType::IQ2_XS
                | GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ1_S => {
                    let name_len = ty.as_str().len();
                    for (i, b) in raw.iter_mut().enumerate() {
                        *b = (((i * 73 + 19) ^ (name_len * 37)) & 0xFF) as u8;
                    }
                    raw[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
                }
                GgmlType::IQ1_M => {
                    for (i, b) in raw.iter_mut().enumerate() {
                        *b = (((i * 73 + 19) ^ (5 * 37)) & 0xFF) as u8;
                    }
                    raw[48..56].copy_from_slice(&[73, 2, 90, 3, 107, 68, 124, 53]);
                }
                _ => unreachable!(),
            }

            let mut deq = vec![0.0f32; n];
            dequantize_row(&raw, ty, &mut deq).unwrap();
            let ref_dot = quant::dot_f32_scalar(&deq, &x);
            let fused_dot = vec_dot_row(&raw, ty, &x).unwrap();

            assert!(
                (ref_dot - fused_dot).abs() < 1e-3,
                "fused dot mismatch for {ty}: ref={ref_dot}, fused={fused_dot}"
            );

            // Verify SIMD quantized kernel matches explicit scalar quantized kernel.
            let scalar_quant_dot = match ty {
                GgmlType::F16 => Some(quant::dot_f16_scalar(&raw, &x)),
                GgmlType::BF16 => Some(quant::dot_bf16_scalar(&raw, &x)),
                GgmlType::Q4_0 => Some(quant::dot_q4_0_scalar(&raw, &x)),
                GgmlType::Q4_1 => Some(quant::dot_q4_1_scalar(&raw, &x)),
                GgmlType::Q5_0 => Some(quant::dot_q5_0_scalar(&raw, &x)),
                GgmlType::Q8_0 => Some(quant::dot_q8_0_scalar(&raw, &x)),
                GgmlType::Q8_1 => Some(quant::dot_q8_1_scalar(&raw, &x)),
                GgmlType::Q2_K => Some(quant::dot_q2_k_scalar(&raw, &x)),
                GgmlType::Q3_K => Some(quant::dot_q3_k_scalar(&raw, &x)),
                GgmlType::Q4_K => Some(quant::dot_q4_k_scalar(&raw, &x)),
                GgmlType::Q5_K => Some(quant::dot_q5_k_scalar(&raw, &x)),
                GgmlType::Q6_K => Some(quant::dot_q6_k_scalar(&raw, &x)),
                GgmlType::Q8_K => Some(quant::dot_q8_k_scalar(&raw, &x)),
                GgmlType::IQ4_NL => Some(quant::dot_iq4_nl_scalar(&raw, &x)),
                GgmlType::IQ4_XS => Some(quant::dot_iq4_xs_scalar(&raw, &x)),
                GgmlType::MXFP4 => Some(quant::dot_mxfp4_scalar(&raw, &x)),
                _ => None,
            };
            if let Some(sq) = scalar_quant_dot {
                assert!(
                    (sq - fused_dot).abs() < 1e-3,
                    "SIMD vs scalar quant dot mismatch for {ty}: scalar={sq}, simd={fused_dot}"
                );
            }
        }

        // Verify AVX2+FMA `dot_f32` matches scalar path on non-multiple-of-16 lengths too.
        let a: Vec<f32> = (0..137).map(|i| (i as f32 * 0.11).sin()).collect();
        let b: Vec<f32> = (0..137).map(|i| (i as f32 * 0.17).cos()).collect();
        let simd = dot_f32(&a, &b);
        let scalar = quant::dot_f32_scalar(&a, &b);
        assert!((simd - scalar).abs() < 1e-4, "simd={simd}, scalar={scalar}");
    }

    #[test]
    fn iq_and_ternary_quants_match_ggml_reference_vectors() {
        let n = 256usize;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
        let cases: [(GgmlType, [f32; 4], f32); 9] = [
            (GgmlType::TQ1_0, [0.0, 0.5, -0.5, 0.0], -1.6363587),
            (GgmlType::TQ2_0, [0.5, 0.0, -0.5, 1.0], 3.636746),
            (GgmlType::IQ2_XXS, [5.25, -5.25, 5.25, -16.40625], -229.75206),
            (GgmlType::IQ2_XS, [5.75, 17.96875, 5.75, -5.75], 8.494106),
            (GgmlType::IQ2_S, [2.25, 12.09375, -2.25, -12.09375], -146.67984),
            (GgmlType::IQ3_XXS, [81.25, -6.25, -68.75, 43.75], 89.867775),
            (GgmlType::IQ3_S, [20.25, 2.25, -6.75, 2.25], 85.52793),
            (GgmlType::IQ1_S, [-1.96875, 1.53125, -0.21875, 1.53125], -19.584774),
            (GgmlType::IQ1_M, [0.65625, -0.09375, -0.09375, -0.84375], 9.736426),
        ];

        for (ty, expected_first4, expected_dot) in cases {
            let byte_len = row_byte_size(ty, n).unwrap();
            let name_len = ty.as_str().len();
            let mut raw: Vec<u8> = (0..byte_len)
                .map(|i| (((i * 73 + 19) ^ (name_len * 37)) & 0xFF) as u8)
                .collect();
            match ty {
                GgmlType::TQ1_0 | GgmlType::TQ2_0 => {
                    let tail = raw.len() - 2;
                    raw[tail..].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
                }
                GgmlType::IQ1_M => {
                    raw[48..56].copy_from_slice(&[73, 2, 90, 3, 107, 68, 124, 53]);
                }
                _ => raw[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes()),
            }

            let mut deq = vec![0.0f32; n];
            dequantize_row(&raw, ty, &mut deq).unwrap();
            for j in 0..4 {
                assert!(
                    (deq[j] - expected_first4[j]).abs() < 1e-4,
                    "{ty} deq[{j}] mismatch: expected={}, got={}",
                    expected_first4[j],
                    deq[j]
                );
            }
            let dot = vec_dot_row(&raw, ty, &x).unwrap();
            assert!(
                (dot - expected_dot).abs() < 1e-3,
                "{ty} dot mismatch vs ggml reference: expected={expected_dot}, got={dot}"
            );
        }
    }

    #[test]
    fn transformer_ops_and_rope_preserve_mathematical_invariants() {
        // RMSNorm: unit weights -> output RMS should be ~1.0.
        let x = [3.0f32, -4.0, 0.0, 5.0];
        let w = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        rms_norm(&mut out, &x, &w, 1e-6).unwrap();
        let mean_sq = dot_f32(&out, &out) / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-5);

        // Softmax: sums to 1.0 even with large logits.
        let mut logits = [1000.0f32, 1001.0, 999.0];
        softmax_inplace(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[1] > logits[0] && logits[0] > logits[2]);

        // RoPE preserves L2 norm for both Interleaved and NeoX conventions.
        for style in [RopeStyle::Interleaved, RopeStyle::NeoX] {
            let orig = vec![0.5f32, -1.2, 0.8, 0.3, -0.4, 0.9, 1.1, -0.7];
            let norm_before = dot_f32(&orig, &orig);
            let mut rotated = orig.clone();
            apply_rope_inplace(&mut rotated, 2, 4, 17, 10_000.0, style).unwrap();
            let norm_after = dot_f32(&rotated, &rotated);
            assert!(
                (norm_before - norm_after).abs() < 1e-5,
                "RoPE {style:?} changed norm: {norm_before} -> {norm_after}"
            );
            assert_ne!(orig, rotated);
        }

        // YaRN NTK-by-parts RoPE scales vector norm by exact `mscale = attn_factor * (1 + 0.1 * ln(scale))`
        // when `ext_factor = 1.0`, while keeping rotated values finite and distinct from linear scaling.
        let yarn_cfg = RopeScalingCfg {
            freq_scale: 4.0,
            is_yarn: true,
            orig_ctx_len: 8192,
            ext_factor: 1.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let orig_yarn = vec![0.4f32, -0.9, 1.1, -0.3, 0.7, 0.2, -0.8, 0.5];
        let norm_orig = dot_f32(&orig_yarn, &orig_yarn);
        let mut yarn_rot = orig_yarn.clone();
        apply_rope_yarn_inplace(&mut yarn_rot, 2, 4, 4, 25, 10_000.0, yarn_cfg, RopeStyle::NeoX)
            .unwrap();
        let expected_mscale = 1.0 + 0.1 * 4.0f32.ln();
        let norm_yarn = dot_f32(&yarn_rot, &yarn_rot);
        assert!(
            (norm_yarn - norm_orig * expected_mscale * expected_mscale).abs() < 1e-4,
            "YaRN mscale norm mismatch: expected={}, got={norm_yarn}",
            norm_orig * expected_mscale * expected_mscale
        );

        let mut linear_rot = orig_yarn;
        apply_rope_scaled_inplace(&mut linear_rot, 2, 4, 4, 25, 10_000.0, 4.0, RopeStyle::NeoX)
            .unwrap();
        assert_ne!(yarn_rot, linear_rot);
        assert_eq!(RopeStyle::for_architecture("gemma-embedding"), RopeStyle::NeoX);
        assert_eq!(RopeStyle::for_architecture("qwen3"), RopeStyle::NeoX);
    }

    #[test]
    fn gqa_kv_cache_f16_and_q8_0_match_f32_reference_with_memory_savings() {
        let head_dim = 32;
        let n_heads = 4;
        let n_kv_heads = 2;

        let mut kv_f32 = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            max_seq_len: 8,
            precision: KvCachePrecision::F32,
        })
        .unwrap();
        let mut kv_f16 = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            max_seq_len: 8,
            precision: KvCachePrecision::F16,
        })
        .unwrap();
        let mut kv_q8 = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            max_seq_len: 8,
            precision: KvCachePrecision::Q8_0,
        })
        .unwrap();

        assert!(kv_f16.memory_bytes() * 2 == kv_f32.memory_bytes());
        assert!(kv_q8.memory_bytes() < kv_f16.memory_bytes());

        for pos in 0..4 {
            let k: Vec<f32> = (0..n_kv_heads * head_dim)
                .map(|i| (((pos * 31 + i) as f32) * 0.13).sin())
                .collect();
            let v: Vec<f32> = (0..n_kv_heads * head_dim)
                .map(|i| (((pos * 19 + i) as f32) * 0.17).cos())
                .collect();
            kv_f32.append(0, pos, &k, &v).unwrap();
            kv_f16.append(0, pos, &k, &v).unwrap();
            kv_q8.append(0, pos, &k, &v).unwrap();
        }

        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i as f32) * 0.21).sin())
            .collect();
        let mut out_f32 = vec![0.0; n_heads * head_dim];
        let mut out_f16 = vec![0.0; n_heads * head_dim];
        let mut out_q8 = vec![0.0; n_heads * head_dim];
        let mut scratch = vec![0.0; 8];

        kv_f32
            .compute_gqa_attention(0, 3, &q, n_heads, &mut out_f32, &mut scratch)
            .unwrap();
        kv_f16
            .compute_gqa_attention(0, 3, &q, n_heads, &mut out_f16, &mut scratch)
            .unwrap();
        kv_q8
            .compute_gqa_attention(0, 3, &q, n_heads, &mut out_q8, &mut scratch)
            .unwrap();

        for i in 0..out_f32.len() {
            assert!(
                (out_f32[i] - out_f16[i]).abs() < 5e-3,
                "F16 KV mismatch at {i}: {} vs {}",
                out_f32[i],
                out_f16[i]
            );
            assert!(
                (out_f32[i] - out_q8[i]).abs() < 2e-2,
                "Q8_0 KV mismatch at {i}: {} vs {}",
                out_f32[i],
                out_q8[i]
            );
        }
    }

    #[test]
    fn parallel_matvec_matches_single_threaded_bit_for_bit() {
        let rows = 128;
        let cols = 256;
        let weights_f32 = deterministic_f32_matrix(rows, cols, 42);
        let mut q4_bytes = vec![0u8; rows * row_byte_size(GgmlType::Q4_0, cols).unwrap()];
        let row_stride = row_byte_size(GgmlType::Q4_0, cols).unwrap();
        for r in 0..rows {
            quantize_f32_to_q4_0(
                &weights_f32[r * cols..(r + 1) * cols],
                &mut q4_bytes[r * row_stride..(r + 1) * row_stride],
            )
            .unwrap();
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.05).sin()).collect();

        let single = ComputeEngine::new(ComputeConfig {
            num_threads: 1,
            parallel_min_ops: 1,
            ..ComputeConfig::default()
        });
        let multi = ComputeEngine::new(ComputeConfig {
            num_threads: 4,
            parallel_min_ops: 1,
            ..ComputeConfig::default()
        });

        let mut out_single = vec![0.0f32; rows];
        let mut out_multi = vec![0.0f32; rows];

        single
            .matvec(&q4_bytes, GgmlType::Q4_0, rows, cols, &x, &mut out_single)
            .unwrap();
        multi
            .matvec(&q4_bytes, GgmlType::Q4_0, rows, cols, &x, &mut out_multi)
            .unwrap();

        assert_eq!(out_single, out_multi);
        assert_eq!(multi.telemetry().matvec_calls, 1);
        assert_eq!(multi.telemetry().total_flops, (rows * cols * 2) as u64);
    }

    #[test]
    fn end_to_end_dense_transformer_streams_quantized_layers_and_produces_logits() {
        let hidden = 32usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = hidden / n_heads; // 8
        let kv_dim = n_kv_heads * head_dim; // 16
        let ffn_dim = 64usize;
        let vocab_size = 16usize;
        let n_layers = 2u32;

        let quant_mat_q8 = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let f = deterministic_f32_matrix(rows, cols, seed);
            let stride = row_byte_size(GgmlType::Q8_0, cols).unwrap();
            let mut out = vec![0u8; rows * stride];
            for r in 0..rows {
                quantize_f32_to_q8_0(
                    &f[r * cols..(r + 1) * cols],
                    &mut out[r * stride..(r + 1) * stride],
                )
                .unwrap();
            }
            out
        };

        let quant_mat_q4 = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let f = deterministic_f32_matrix(rows, cols, seed);
            let stride = row_byte_size(GgmlType::Q4_0, cols).unwrap();
            let mut out = vec![0u8; rows * stride];
            for r in 0..rows {
                quantize_f32_to_q4_0(
                    &f[r * cols..(r + 1) * cols],
                    &mut out[r * stride..(r + 1) * stride],
                )
                .unwrap();
            }
            out
        };

        let norm_ones = f32_slice_to_bytes(&vec![1.0f32; hidden]);
        let mut owned_tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();

        owned_tensors.push((
            "token_embd.weight".to_owned(),
            vec![hidden as u64, vocab_size as u64],
            GgmlType::Q8_0,
            quant_mat_q8(vocab_size, hidden, 1),
        ));

        for l in 0..n_layers {
            let base = (l + 1) * 100;
            owned_tensors.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                norm_ones.clone(),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![hidden as u64, hidden as u64],
                GgmlType::Q4_0,
                quant_mat_q4(hidden, hidden, base + 1),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q4_0,
                quant_mat_q4(kv_dim, hidden, base + 2),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q4_0,
                quant_mat_q4(kv_dim, hidden, base + 3),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![hidden as u64, hidden as u64],
                GgmlType::Q8_0,
                quant_mat_q8(hidden, hidden, base + 4),
            ));
            owned_tensors.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden as u64],
                GgmlType::F32,
                norm_ones.clone(),
            ));
            owned_tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden as u64, ffn_dim as u64],
                GgmlType::Q4_0,
                quant_mat_q4(ffn_dim, hidden, base + 5),
            ));
            owned_tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden as u64, ffn_dim as u64],
                GgmlType::Q4_0,
                quant_mat_q4(ffn_dim, hidden, base + 6),
            ));
            owned_tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![ffn_dim as u64, hidden as u64],
                GgmlType::Q4_0,
                quant_mat_q4(hidden, ffn_dim, base + 7),
            ));
        }

        owned_tensors.push((
            "output_norm.weight".to_owned(),
            vec![hidden as u64],
            GgmlType::F32,
            norm_ones.clone(),
        ));
        owned_tensors.push((
            "output.weight".to_owned(),
            vec![hidden as u64, vocab_size as u64],
            GgmlType::Q8_0,
            quant_mat_q8(vocab_size, hidden, 999),
        ));

        let tensor_refs: Vec<(&str, &[u64], GgmlType, Vec<u8>)> = owned_tensors
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.clone()))
            .collect();

        let bytes = build_gguf_bytes(
            "llama",
            &[
                ("llama.block_count", n_layers),
                ("llama.embedding_length", hidden as u32),
                ("llama.attention.head_count", n_heads as u32),
                ("llama.attention.head_count_kv", n_kv_heads as u32),
                ("llama.feed_forward_length", ffn_dim as u32),
                ("llama.context_length", 16),
            ],
            &[
                ("llama.rope.freq_base", 10_000.0),
                ("llama.attention.layer_norm_rms_epsilon", 1e-5),
            ],
            &tensor_refs,
        );

        let path = temp_gguf_path("dense_e2e");
        fs::write(&path, &bytes).unwrap();

        let index = GgufIndex::from_file(&path, &ParseOptions::default()).unwrap();
        let layout = ModelLayout::from_gguf(&index);

        let mut prefetcher = LayerPrefetcher::open(
            &path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 2,
                io_workers: 2,
                evict_os_page_cache: false,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();

        let engine = ComputeEngine::new(ComputeConfig::default());
        let mut kv_cache = KvCache::new(KvCacheConfig {
            n_layers: n_layers as usize,
            n_kv_heads,
            head_dim,
            max_seq_len: 16,
            precision: KvCachePrecision::F16,
        })
        .unwrap();
        let mut scratch = TransformerScratch::for_arch(&layout.arch, 16);

        let embd_bytes = &owned_tensors[0].3;
        let out_norm_bytes = &owned_tensors[owned_tensors.len() - 2].3;
        let lm_head_bytes = &owned_tensors[owned_tensors.len() - 1].3;

        let mut logits = vec![0.0f32; vocab_size];
        for (pos, &token_id) in [3usize, 7, 11].iter().enumerate() {
            let mut hidden_vec = vec![0.0f32; hidden];
            dequantize_embedding_row(embd_bytes, GgmlType::Q8_0, hidden, token_id, &mut hidden_vec)
                .unwrap();

            prefetcher.prefetch_layer(0).unwrap();
            for l in 0..n_layers {
                let loaded = prefetcher.take_layer(l).unwrap();
                if l + 1 < n_layers {
                    let _ = prefetcher.prefetch_layer(l + 1).unwrap();
                }
                let report = forward_layer(
                    &engine,
                    &index,
                    &layout.arch,
                    &loaded,
                    pos,
                    &mut hidden_vec,
                    &mut kv_cache,
                    None,
                    &mut scratch,
                )
                .unwrap();
                assert!(!report.used_moe);
                prefetcher.release_layer(loaded, false).unwrap();
            }

            forward_lm_head(
                &engine,
                &hidden_vec,
                out_norm_bytes,
                GgmlType::F32,
                lm_head_bytes,
                GgmlType::Q8_0,
                vocab_size,
                1e-5,
                &mut scratch,
                &mut logits,
            )
            .unwrap();

            assert!(logits.iter().all(|v| v.is_finite()));
            assert!(logits.iter().any(|&v| v.abs() > 1e-6));
        }

        assert_eq!(kv_cache.seq_len(), 3);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn end_to_end_moe_transformer_routes_top_k_and_reuses_lru_expert_cache() {
        let hidden = 32usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = hidden / n_heads;
        let kv_dim = n_kv_heads * head_dim;
        let ffn_dim = 32usize;
        let n_experts = 4usize;
        let top_k = 2usize;

        let quant_mat_q8 = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let f = deterministic_f32_matrix(rows, cols, seed);
            let stride = row_byte_size(GgmlType::Q8_0, cols).unwrap();
            let mut out = vec![0u8; rows * stride];
            for r in 0..rows {
                quantize_f32_to_q8_0(
                    &f[r * cols..(r + 1) * cols],
                    &mut out[r * stride..(r + 1) * stride],
                )
                .unwrap();
            }
            out
        };

        // Construct stacked 3D expert tensors `[in, out, n_experts]` in Q8_0.
        let mut gate_exps = Vec::new();
        let mut up_exps = Vec::new();
        let mut down_exps = Vec::new();
        for e in 0..n_experts {
            gate_exps.extend_from_slice(&quant_mat_q8(ffn_dim, hidden, 500 + e as u32));
            up_exps.extend_from_slice(&quant_mat_q8(ffn_dim, hidden, 600 + e as u32));
            down_exps.extend_from_slice(&quant_mat_q8(hidden, ffn_dim, 700 + e as u32));
        }

        // Router matrix `[hidden, n_experts]` in F32 biased strongly toward experts 1 and 3.
        let mut router = vec![0.0f32; n_experts * hidden];
        for c in 0..hidden {
            router[c] = -1.0; // expert 0
            router[hidden + c] = 3.0; // expert 1
            router[2 * hidden + c] = -0.5; // expert 2
            router[3 * hidden + c] = 2.0; // expert 3
        }

        let norm_ones = f32_slice_to_bytes(&vec![1.0f32; hidden]);
        let tensors: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
            ("blk.0.attn_norm.weight", vec![hidden as u64], GgmlType::F32, norm_ones.clone()),
            ("blk.0.attn_q.weight", vec![hidden as u64, hidden as u64], GgmlType::Q8_0, quant_mat_q8(hidden, hidden, 10)),
            ("blk.0.attn_k.weight", vec![hidden as u64, kv_dim as u64], GgmlType::Q8_0, quant_mat_q8(kv_dim, hidden, 11)),
            ("blk.0.attn_v.weight", vec![hidden as u64, kv_dim as u64], GgmlType::Q8_0, quant_mat_q8(kv_dim, hidden, 12)),
            ("blk.0.attn_output.weight", vec![hidden as u64, hidden as u64], GgmlType::Q8_0, quant_mat_q8(hidden, hidden, 13)),
            ("blk.0.ffn_norm.weight", vec![hidden as u64], GgmlType::F32, norm_ones),
            ("blk.0.ffn_gate_inp.weight", vec![hidden as u64, n_experts as u64], GgmlType::F32, f32_slice_to_bytes(&router)),
            ("blk.0.ffn_gate_exps.weight", vec![hidden as u64, ffn_dim as u64, n_experts as u64], GgmlType::Q8_0, gate_exps),
            ("blk.0.ffn_up_exps.weight", vec![hidden as u64, ffn_dim as u64, n_experts as u64], GgmlType::Q8_0, up_exps),
            ("blk.0.ffn_down_exps.weight", vec![ffn_dim as u64, hidden as u64, n_experts as u64], GgmlType::Q8_0, down_exps),
        ];

        let tensor_refs: Vec<(&str, &[u64], GgmlType, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, t, b)| (*n, d.as_slice(), *t, b.clone()))
            .collect();

        let bytes = build_gguf_bytes(
            "qwen2moe",
            &[
                ("qwen2moe.block_count", 1),
                ("qwen2moe.embedding_length", hidden as u32),
                ("qwen2moe.attention.head_count", n_heads as u32),
                ("qwen2moe.attention.head_count_kv", n_kv_heads as u32),
                ("qwen2moe.feed_forward_length", ffn_dim as u32),
                ("qwen2moe.expert_count", n_experts as u32),
                ("qwen2moe.expert_used_count", top_k as u32),
            ],
            &[("qwen2moe.rope.freq_base", 1_000_000.0)],
            &tensor_refs,
        );

        let path = temp_gguf_path("moe_e2e");
        fs::write(&path, &bytes).unwrap();

        let index = Arc::new(GgufIndex::from_file(&path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));

        // Stream ONLY attention + norms + router into the ring buffer; experts come from MoeExpertStore!
        let mut prefetcher = LayerPrefetcher::open(
            &path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 1,
                io_workers: 1,
                read_filter: LayerReadFilter::NonExpertOnly,
                evict_os_page_cache: false,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();

        let mut moe_store = MoeExpertStore::open(
            &path,
            Arc::clone(&index),
            Arc::clone(&layout),
            1024 * 1024, // 1 MiB RAM LRU cache (easily holds active experts)
        )
        .unwrap();

        let engine = ComputeEngine::new(ComputeConfig::default());
        let mut kv_cache = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            max_seq_len: 8,
            precision: KvCachePrecision::F32,
        })
        .unwrap();
        let mut scratch = TransformerScratch::for_arch(&layout.arch, 8);

        // Positive hidden vector so router picks experts 1 and 3 deterministically.
        let mut h0 = vec![0.5f32; hidden];
        let loaded = prefetcher.take_layer(0).unwrap();
        let r0 = forward_layer(
            &engine,
            &index,
            &layout.arch,
            &loaded,
            0,
            &mut h0,
            &mut kv_cache,
            Some(&mut moe_store),
            &mut scratch,
        )
        .unwrap();
        assert!(r0.used_moe);
        assert_eq!(r0.selected_experts.len(), 2);
        assert_eq!(r0.selected_experts[0].expert_id, 1);
        assert_eq!(r0.selected_experts[1].expert_id, 3);
        let w_sum: f32 = r0.selected_experts.iter().map(|e| e.weight).sum();
        assert!((w_sum - 1.0).abs() < 1e-5);
        assert_eq!(r0.moe_cache_hits + r0.moe_cache_misses, 2);
        assert!(r0.moe_cache_misses >= 1);
        assert_eq!(moe_store.io_stats().disk_reads, 2);

        // Second token with same positive polarity -> hits RAM LRU cache with ZERO extra disk reads!
        let mut h1 = vec![0.6f32; hidden];
        let r1 = forward_layer(
            &engine,
            &index,
            &layout.arch,
            &loaded,
            1,
            &mut h1,
            &mut kv_cache,
            Some(&mut moe_store),
            &mut scratch,
        )
        .unwrap();
        assert_eq!(r1.moe_cache_hits, 2);
        assert_eq!(r1.moe_cache_misses, 0);
        assert_eq!(moe_store.io_stats().disk_reads, 2);
        assert!(h1.iter().all(|v| v.is_finite()));

        // Verify batched grouped MoE execution across `[h0_init, h1_init]` matches sequential parity
        // and loads each active expert only once across the whole token batch.
        let mut seq_expected = Vec::with_capacity(hidden * 2);
        seq_expected.extend_from_slice(&h0);
        seq_expected.extend_from_slice(&h1);

        let mut kv_batch = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            max_seq_len: 8,
            precision: KvCachePrecision::F32,
        })
        .unwrap();
        let mut h_batch = Vec::with_capacity(hidden * 2);
        h_batch.extend_from_slice(&vec![0.5f32; hidden]);
        h_batch.extend_from_slice(&vec![0.6f32; hidden]);
        let rb = forward_layer_batch(
            &engine,
            &index,
            &layout.arch,
            &loaded,
            0,
            2,
            &mut h_batch,
            &mut kv_batch,
            Some(&mut moe_store),
            &mut scratch,
        )
        .unwrap();
        assert!(rb.used_moe);
        assert_eq!(rb.moe_cache_hits + rb.moe_cache_misses, 2);
        let max_diff = h_batch
            .iter()
            .zip(seq_expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "grouped MoE batch parity diff too high: {max_diff}");

        prefetcher.release_layer(loaded, false).unwrap();
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn wgsl_kernel_catalog_contains_core_transformer_shaders() {
        assert_eq!(WGSL_KERNEL_CATALOG.len(), 8);
        for spec in WGSL_KERNEL_CATALOG {
            assert!(!spec.source.trim().is_empty());
            assert!(spec.source.contains("@compute"));
            assert!(spec.source.contains(spec.entry_point));
        }
        let matmul_spec = find_wgsl_kernel("matmul_f32").unwrap();
        assert_eq!(matmul_spec.dispatch_grid([128, 8, 1]), [8, 2, 1]);

        // Also verify batched `matmul` matches sequential `matvec` bit-for-bit across 4 threads.
        let rows = 64usize;
        let cols = 128usize;
        let batch = 5usize;
        let weights_f32 = deterministic_f32_matrix(rows, cols, 77);
        let row_stride = row_byte_size(GgmlType::Q8_0, cols).unwrap();
        let mut q8_bytes = vec![0u8; rows * row_stride];
        for r in 0..rows {
            quantize_f32_to_q8_0(
                &weights_f32[r * cols..(r + 1) * cols],
                &mut q8_bytes[r * row_stride..(r + 1) * row_stride],
            )
            .unwrap();
        }
        let x_batch: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.031).sin())
            .collect();
        let engine = ComputeEngine::new(ComputeConfig {
            num_threads: 4,
            parallel_min_ops: 1,
            ..ComputeConfig::default()
        });
        let mut out_batch = vec![0.0f32; batch * rows];
        engine
            .matmul(&q8_bytes, GgmlType::Q8_0, rows, cols, &x_batch, batch, &mut out_batch)
            .unwrap();

        for b in 0..batch {
            let mut single_out = vec![0.0f32; rows];
            engine
                .matvec(
                    &q8_bytes,
                    GgmlType::Q8_0,
                    rows,
                    cols,
                    &x_batch[b * cols..(b + 1) * cols],
                    &mut single_out,
                )
                .unwrap();
            assert_eq!(&out_batch[b * rows..(b + 1) * rows], single_out.as_slice());
        }

        // Verify hardware integer SIMD (`vpmaddubsw` `Q8_0` activated) and live NVIDIA CUDA PTX GPU execution.
        let mut out_int8 = vec![0.0f32; rows];
        let x0 = &x_batch[..cols];
        let mut out_f32_ref = vec![0.0f32; rows];
        engine
            .matvec(&q8_bytes, GgmlType::Q8_0, rows, cols, x0, &mut out_f32_ref)
            .unwrap();
        engine
            .matvec_int8(&q8_bytes, GgmlType::Q8_0, rows, cols, x0, &mut out_int8)
            .unwrap();
        for (a, b) in out_f32_ref.iter().zip(out_int8.iter()) {
            assert!(
                (a - b).abs() < 2e-2,
                "int8 vpmaddubsw mismatch: ref={a}, int8={b}"
            );
        }

        if engine.has_cuda_gpu() {
            let mut out_gpu = vec![0.0f32; rows];
            engine
                .matvec_gpu(&q8_bytes, GgmlType::Q8_0, rows, cols, x0, &mut out_gpu)
                .unwrap();
            for (a, g) in out_f32_ref.iter().zip(out_gpu.iter()) {
                assert!(
                    (a - g).abs() < 1e-3,
                    "CUDA PTX GPU Q8_0 matvec mismatch: cpu={a}, gpu={g}"
                );
            }

            // Verify Q4_K (256 cols, 144 bytes/row) and Q6_K (256 cols, 210 bytes/row) on CUDA PTX GPU.
            let k_cols = 256usize;
            let k_rows = 8usize;
            let xk: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.07).cos()).collect();

            let mut q4k_w = vec![0u8; k_rows * 144];
            for r in 0..k_rows {
                let blk = &mut q4k_w[r * 144..(r + 1) * 144];
                // Include subnormal IEEE-754 float16 scales (< 6.1e-5, raw u16 < 1024) as found in Qwen2.5 GGUFs.
                let d_scale = if r % 2 == 0 { 0.05 } else { 2.5e-5 };
                let dmin_scale = if r % 2 == 0 { 0.02 } else { 1.2e-5 };
                blk[0..2].copy_from_slice(&f32_to_f16(d_scale).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(dmin_scale).to_le_bytes());
                for (i, b) in blk[4..].iter_mut().enumerate() {
                    *b = ((r * 13 + i * 19 + 7) & 0xFF) as u8;
                }
            }
            let mut q4k_cpu = vec![0.0f32; k_rows];
            let mut q4k_gpu = vec![0.0f32; k_rows];
            engine
                .matvec(&q4k_w, GgmlType::Q4_K, k_rows, k_cols, &xk, &mut q4k_cpu)
                .unwrap();
            engine
                .matvec_gpu(&q4k_w, GgmlType::Q4_K, k_rows, k_cols, &xk, &mut q4k_gpu)
                .unwrap();
            for (c, g) in q4k_cpu.iter().zip(q4k_gpu.iter()) {
                assert!(
                    (c - g).abs() < 1e-2,
                    "CUDA PTX GPU Q4_K mismatch: cpu={c}, gpu={g}"
                );
            }

            let mut q6k_w = vec![0u8; k_rows * 210];
            for r in 0..k_rows {
                let blk = &mut q6k_w[r * 210..(r + 1) * 210];
                for (i, b) in blk[..192].iter_mut().enumerate() {
                    *b = ((r * 11 + i * 29 + 3) & 0xFF) as u8;
                }
                for (i, b) in blk[192..208].iter_mut().enumerate() {
                    *b = ((i as i8) - 8) as u8;
                }
                blk[208..210].copy_from_slice(&f32_to_f16(0.025).to_le_bytes());
            }
            let mut q6k_cpu = vec![0.0f32; k_rows];
            let mut q6k_gpu = vec![0.0f32; k_rows];
            engine
                .matvec(&q6k_w, GgmlType::Q6_K, k_rows, k_cols, &xk, &mut q6k_cpu)
                .unwrap();
            engine
                .matvec_gpu(&q6k_w, GgmlType::Q6_K, k_rows, k_cols, &xk, &mut q6k_gpu)
                .unwrap();
            for (c, g) in q6k_cpu.iter().zip(q6k_gpu.iter()) {
                assert!(
                    (c - g).abs() < 1e-2,
                    "CUDA PTX GPU Q6_K mismatch: cpu={c}, gpu={g}"
                );
            }

            // Verify Q5_0 (22 B/block), Q5_1 (24 B/block), Q5_K (176 B/block), and F16 on CUDA PTX GPU.
            let mut q5_0_w = vec![0u8; k_rows * (k_cols / 32) * 22];
            for (b, blk) in q5_0_w.chunks_exact_mut(22).enumerate() {
                let d_scale = if b % 3 == 0 { 1.8e-5 } else { 0.0625 };
                blk[0..2].copy_from_slice(&f32_to_f16(d_scale).to_le_bytes());
                blk[2..6].copy_from_slice(&0xA55A_3C96u32.rotate_left(b as u32).to_le_bytes());
                for j in 0..16 {
                    blk[6 + j] = ((j * 13 + b * 5) & 0xFF) as u8;
                }
            }
            let mut q5_0_cpu = vec![0.0f32; k_rows];
            let mut q5_0_gpu = vec![0.0f32; k_rows];
            for r in 0..k_rows {
                let row = &q5_0_w[r * (k_cols / 32) * 22..(r + 1) * (k_cols / 32) * 22];
                q5_0_cpu[r] = quant::dot_q5_0_scalar(row, &xk);
            }
            engine
                .matvec_gpu(&q5_0_w, GgmlType::Q5_0, k_rows, k_cols, &xk, &mut q5_0_gpu)
                .unwrap();
            for (c, g) in q5_0_cpu.iter().zip(q5_0_gpu.iter()) {
                assert!(
                    (c - g).abs() < 1e-2,
                    "CUDA PTX GPU Q5_0 mismatch: cpu={c}, gpu={g}"
                );
            }

            let mut q5k_w = vec![0u8; k_rows * 176];
            for r in 0..k_rows {
                let blk = &mut q5k_w[r * 176..(r + 1) * 176];
                blk[0..2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                for (i, b) in blk[4..].iter_mut().enumerate() {
                    *b = ((r * 17 + i * 23 + 3) & 0xFF) as u8;
                }
            }
            let mut q5k_cpu = vec![0.0f32; k_rows];
            let mut q5k_gpu = vec![0.0f32; k_rows];
            for r in 0..k_rows {
                q5k_cpu[r] = quant::dot_q5_k_scalar(&q5k_w[r * 176..(r + 1) * 176], &xk);
            }
            engine
                .matvec_gpu(&q5k_w, GgmlType::Q5_K, k_rows, k_cols, &xk, &mut q5k_gpu)
                .unwrap();
            for (c, g) in q5k_cpu.iter().zip(q5k_gpu.iter()) {
                assert!(
                    (c - g).abs() < 1e-2,
                    "CUDA PTX GPU Q5_K mismatch: cpu={c}, gpu={g}"
                );
            }
        }
    }

    #[test]
    fn flash_attention_online_softmax_matches_naive_across_multiple_kv_tiles_and_cuda() {
        // Sequence length 192 spans 3 full Bc=64 FlashAttention tiles; GQA 4 heads / 2 kv_heads, hd=64.
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let hd = 64usize;
        let seq_len = 192usize;

        let mut kv = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim: hd,
            max_seq_len: seq_len,
            precision: KvCachePrecision::F32,
        })
        .unwrap();

        let mut all_k = Vec::with_capacity(seq_len);
        let mut all_v = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let k = deterministic_f32_matrix(1, n_kv_heads * hd, 100 + t as u32);
            let v = deterministic_f32_matrix(1, n_kv_heads * hd, 500 + t as u32);
            kv.append(0, t, &k, &v).unwrap();
            all_k.push(k);
            all_v.push(v);
        }
        let q = deterministic_f32_matrix(1, n_heads * hd, 999);

        // Compute exact naive full-sequence reference.
        let pos = seq_len - 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut expected = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let kv_h = h / (n_heads / n_kv_heads);
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = vec![0.0f32; seq_len];
            for t in 0..seq_len {
                let kh = &all_k[t][kv_h * hd..(kv_h + 1) * hd];
                scores[t] = dot_f32(qh, kh) * scale;
            }
            softmax_inplace(&mut scores);
            let out_h = &mut expected[h * hd..(h + 1) * hd];
            for t in 0..seq_len {
                let vh = &all_v[t][kv_h * hd..(kv_h + 1) * hd];
                for d in 0..hd {
                    out_h[d] += scores[t] * vh[d];
                }
            }
        }

        // 1. Verify CPU Multi-Threaded Online-Softmax Tiled FlashAttention (`Bc = 64`).
        let mut out_cpu = vec![0.0f32; n_heads * hd];
        kv.compute_flash_attention_gqa(0, pos, &q, n_heads, None, None, 2, &mut out_cpu)
            .unwrap();
        for (a, b) in expected.iter().zip(out_cpu.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "CPU FlashAttention mismatch: expected={a}, got={b}"
            );
        }

        // 2. Verify Sliding Window Attention (w = 32) matches naive last-32-token reference.
        let mut out_win = vec![0.0f32; n_heads * hd];
        kv.compute_flash_attention_gqa(0, pos, &q, n_heads, None, Some(32), 1, &mut out_win)
            .unwrap();
        let mut expected_win = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let kv_h = h / (n_heads / n_kv_heads);
            let qh = &q[h * hd..(h + 1) * hd];
            let start_t = seq_len - 32;
            let mut scores = vec![0.0f32; 32];
            for j in 0..32 {
                let kh = &all_k[start_t + j][kv_h * hd..(kv_h + 1) * hd];
                scores[j] = dot_f32(qh, kh) * scale;
            }
            softmax_inplace(&mut scores);
            let out_h = &mut expected_win[h * hd..(h + 1) * hd];
            for j in 0..32 {
                let vh = &all_v[start_t + j][kv_h * hd..(kv_h + 1) * hd];
                for d in 0..hd {
                    out_h[d] += scores[j] * vh[d];
                }
            }
        }
        for (a, b) in expected_win.iter().zip(out_win.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Sliding-window FlashAttention mismatch: expected={a}, got={b}"
            );
        }

        // 3. Verify ComputeEngine dispatch (includes live CUDA PTX `cipanion_flash_attn_f32` when GPU present!).
        let engine = ComputeEngine::new(ComputeConfig::default());
        let mut out_engine = vec![0.0f32; n_heads * hd];
        engine
            .flash_attention_gqa(&kv, 0, pos, &q, n_heads, None, None, &mut out_engine)
            .unwrap();
        assert_eq!(engine.telemetry().flash_attn_calls, 1);
        for (a, b) in expected.iter().zip(out_engine.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "Engine/CUDA FlashAttention F32 mismatch: expected={a}, got={b}"
            );
        }

        // 4. Verify F16 KV-cache (default Balanced/HPC profile) through ComputeEngine + CUDA PTX `cipanion_flash_attn_f16`!
        let mut kv_f16 = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim: hd,
            max_seq_len: seq_len,
            precision: KvCachePrecision::F16,
        })
        .unwrap();
        for t in 0..seq_len {
            kv_f16.append(0, t, &all_k[t], &all_v[t]).unwrap();
        }
        let mut out_f16 = vec![0.0f32; n_heads * hd];
        engine
            .flash_attention_gqa(&kv_f16, 0, pos, &q, n_heads, None, None, &mut out_f16)
            .unwrap();
        assert_eq!(engine.telemetry().flash_attn_calls, 2);
        for (a, b) in expected.iter().zip(out_f16.iter()) {
            assert!(
                (a - b).abs() < 5e-3,
                "Engine/CUDA FlashAttention F16 mismatch: expected={a}, got={b}"
            );
        }

        // 5. Verify custom `{arch}.attention.scale` override (e.g., Gemma-2 27B scalar).
        let custom_scale = 0.08838835f32;
        let mut expected_custom = vec![0.0f32; n_heads * hd];
        for h in 0..n_heads {
            let kv_h = h / (n_heads / n_kv_heads);
            let qh = &q[h * hd..(h + 1) * hd];
            let mut scores = vec![0.0f32; seq_len];
            for t in 0..seq_len {
                let kh = &all_k[t][kv_h * hd..(kv_h + 1) * hd];
                scores[t] = dot_f32(qh, kh) * custom_scale;
            }
            softmax_inplace(&mut scores);
            let out_h = &mut expected_custom[h * hd..(h + 1) * hd];
            for t in 0..seq_len {
                let vh = &all_v[t][kv_h * hd..(kv_h + 1) * hd];
                for d in 0..hd {
                    out_h[d] += scores[t] * vh[d];
                }
            }
        }
        let mut out_custom = vec![0.0f32; n_heads * hd];
        engine
            .flash_attention_gqa_with_scale(
                &kv,
                0,
                pos,
                &q,
                n_heads,
                None,
                None,
                Some(custom_scale),
                &mut out_custom,
            )
            .unwrap();
        for (a, b) in expected_custom.iter().zip(out_custom.iter()) {
            assert!(
                (a - b).abs() < 1e-4,
                "Custom attn_scale FlashAttention mismatch: expected={a}, got={b}"
            );
        }
    }

    #[test]
    fn cuda_batched_matmul_q4_k_and_q6_k_match_cpu_reference() {
        let cuda = match CudaAccelerator::try_init_diagnostic() {
            Ok(c) => c,
            Err(e) if e.contains("load_cuda_library") || e.contains("cuInit") => return,
            Err(e) => panic!("CUDA driver present but PTX JIT init failed: {e}"),
        };
        let n_rows = 80usize;
        let n_cols = 512usize;
        let batch_size = 25usize; // 1x b16 + 1x b8 + 1x single-vector tail
        let x_batch: Vec<f32> = (0..batch_size * n_cols)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
            .collect();

        for ty in [GgmlType::Q4_K, GgmlType::Q6_K] {
            let stride = row_byte_size(ty, n_cols).unwrap();
            let mut weights = vec![0u8; n_rows * stride];
            let block_bytes = if ty == GgmlType::Q4_K { 144 } else { 210 };
            for r in 0..n_rows {
                let row = &mut weights[r * stride..(r + 1) * stride];
                for (b, blk) in row.chunks_exact_mut(block_bytes).enumerate() {
                    if ty == GgmlType::Q4_K {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.03 + 0.002 * r as f32).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(0.01 + 0.001 * b as f32).to_le_bytes());
                        for (i, byte) in blk[4..16].iter_mut().enumerate() {
                            *byte = ((i * 17 + r * 9 + b * 5 + 11) & 0xFF) as u8;
                        }
                        for (i, byte) in blk[16..144].iter_mut().enumerate() {
                            *byte = ((i * 29 + r * 13 + b * 7) & 0xFF) as u8;
                        }
                    } else {
                        for (i, byte) in blk[0..128].iter_mut().enumerate() {
                            *byte = ((i * 19 + r * 11 + b * 3) & 0xFF) as u8;
                        }
                        for (i, byte) in blk[128..192].iter_mut().enumerate() {
                            *byte = ((i * 23 + r * 7 + b * 5) & 0xFF) as u8;
                        }
                        for (i, byte) in blk[192..208].iter_mut().enumerate() {
                            *byte = (((i as i8) - 8) ^ (r as i8 & 3)) as u8;
                        }
                        blk[208..210].copy_from_slice(&f32_to_f16(0.025 + 0.001 * r as f32).to_le_bytes());
                    }
                }
            }

            let mut gpu_out = vec![0.0f32; batch_size * n_rows];
            cuda.matmul(&weights, ty, n_rows, n_cols, &x_batch, batch_size, &mut gpu_out)
                .unwrap();

            for b in 0..batch_size {
                let x = &x_batch[b * n_cols..(b + 1) * n_cols];
                for r in 0..n_rows {
                    let w_row = &weights[r * stride..(r + 1) * stride];
                    let cpu_val = vec_dot_row(w_row, ty, x).unwrap();
                    let gpu_val = gpu_out[b * n_rows + r];
                    assert!(
                        (cpu_val - gpu_val).abs() < 2e-3,
                        "CUDA batched b8 mismatch for {ty} at b={b}, r={r}: cpu={cpu_val}, gpu={gpu_val}"
                    );
                }
            }

            // Also verify hardware Tensor Core WMMA 64x64 4-warp prefill path (85x80 exercises full 64x64 + partial boundary tiles + 5-row tail).
            let tc_batch = 85usize;
            let tc_x_batch: Vec<f32> = (0..tc_batch * n_cols)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
                .collect();
            let mut tc_out = vec![0.0f32; tc_batch * n_rows];
            cuda.test_tc_quantized_matmul(
                &weights,
                ty,
                n_rows,
                n_cols,
                &tc_x_batch,
                tc_batch,
                &mut tc_out,
            )
            .unwrap();
            let mut w_deq = vec![0.0f32; n_cols];
            for b in 0..tc_batch {
                let x = &tc_x_batch[b * n_cols..(b + 1) * n_cols];
                for r in 0..n_rows {
                    let w_row = &weights[r * stride..(r + 1) * stride];
                    dequantize_row(w_row, ty, &mut w_deq).unwrap();
                    let (cpu_ref, dot_l1): (f32, f32) = if b < (tc_batch & !15) {
                        w_deq.iter().zip(x.iter()).fold((0.0f32, 0.0f32), |(s, l1), (&w, &xv)| {
                            let p = f16_to_f32(f32_to_f16(w)) * f16_to_f32(f32_to_f16(xv));
                            (s + p, l1 + p.abs())
                        })
                    } else {
                        let v = vec_dot_row(w_row, ty, x).unwrap();
                        (v, v.abs())
                    };
                    let gpu_val = tc_out[b * n_rows + r];
                    let abs_err = (cpu_ref - gpu_val).abs();
                    let scale = dot_l1.max(cpu_ref.abs()).max(1.0);
                    let rel = abs_err / scale;
                    assert!(
                        rel < 2e-3,
                        "CUDA TC WMMA vs exact FP16 reference mismatch for {ty} at b={b}, r={r}: cpu_ref={cpu_ref}, gpu={gpu_val}, abs={abs_err}, dot_l1={dot_l1}, rel={rel}"
                    );
                }
            }
        }
    }

    #[test]
    fn cuda_gpu_resident_dense_layer_matches_cpu_reference() {
        let gpu_engine = ComputeEngine::new(ComputeConfig {
            num_threads: 2,
            use_gpu: true,
            gpu_min_ops: 1,
            ..ComputeConfig::default()
        });
        if !gpu_engine.has_cuda_gpu() {
            if let Err(ref msg) = CudaAccelerator::try_init_diagnostic()
                && !msg.contains("load_cuda_library")
                && !msg.contains("cuDeviceGetCount")
            {
                panic!("CUDA driver present but PTX JIT init failed: {msg}");
            }
            return;
        }
        let cpu_engine = ComputeEngine::new(ComputeConfig {
            num_threads: 2,
            use_gpu: false,
            ..ComputeConfig::default()
        });

        // Build a realistic synthetic Qwen3-like dense layer:
        // hidden=256 (multiple of 256 for Q4_K/Q6_K), n_heads=4, n_kv_heads=2, head_dim=64,
        // ffn_dim=256, vocab=64, NeoX RoPE, QK-Norm, QKV biases, Q4_K + Q6_K weights.
        let hidden = 256usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let ffn_dim = 256usize;
        let vocab = 64usize;
        let max_seq = 32usize;

        let make_q4k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let stride = row_byte_size(GgmlType::Q4_K, cols).unwrap();
            let mut out = vec![0u8; rows * stride];
            for r in 0..rows {
                let row = &mut out[r * stride..(r + 1) * stride];
                for (b, blk) in row.chunks_exact_mut(144).enumerate() {
                    blk[0..2].copy_from_slice(&f32_to_f16(0.0004 + 0.00002 * ((r + seed) % 13) as f32).to_le_bytes());
                    blk[2..4].copy_from_slice(&f32_to_f16(0.003 + 0.00012 * ((b + seed) % 7) as f32).to_le_bytes());
                    for (i, byte) in blk[4..16].iter_mut().enumerate() {
                        *byte = ((i * 11 + r * 5 + b * 3 + seed * 7) & 0x3F) as u8;
                    }
                    for (i, byte) in blk[16..144].iter_mut().enumerate() {
                        *byte = ((i * 23 + r * 7 + b * 11 + seed * 13) & 0xFF) as u8;
                    }
                }
            }
            out
        };
        let make_q6k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let stride = row_byte_size(GgmlType::Q6_K, cols).unwrap();
            let mut out = vec![0u8; rows * stride];
            for r in 0..rows {
                let row = &mut out[r * stride..(r + 1) * stride];
                for (b, blk) in row.chunks_exact_mut(210).enumerate() {
                    for (i, byte) in blk[0..128].iter_mut().enumerate() {
                        *byte = ((i * 17 + r * 9 + b * 5 + seed * 11) & 0xFF) as u8;
                    }
                    for (i, byte) in blk[128..192].iter_mut().enumerate() {
                        *byte = ((i * 19 + r * 5 + b * 7 + seed * 3) & 0xFF) as u8;
                    }
                    for (i, byte) in blk[192..208].iter_mut().enumerate() {
                        *byte = (((i as i8) - 8) ^ ((r + seed) as i8 & 3)) as u8;
                    }
                    blk[208..210].copy_from_slice(&f32_to_f16(0.0008 + 0.00004 * ((r + seed) % 9) as f32).to_le_bytes());
                }
            }
            out
        };

        let attn_norm: Vec<f32> = (0..hidden).map(|i| 0.8 + 0.001 * i as f32).collect();
        let ffn_norm: Vec<f32> = (0..hidden).map(|i| 0.9 + 0.0008 * i as f32).collect();
        let q_norm: Vec<f32> = (0..head_dim).map(|i| 1.0 + 0.005 * i as f32).collect();
        let k_norm: Vec<f32> = (0..head_dim).map(|i| 0.95 + 0.004 * i as f32).collect();
        let bq: Vec<f32> = (0..q_dim).map(|i| ((i as f32) * 0.11).sin() * 0.05).collect();
        let bk: Vec<f32> = (0..kv_dim).map(|i| ((i as f32) * 0.17).cos() * 0.05).collect();
        let bv: Vec<f32> = (0..kv_dim).map(|i| ((i as f32) * 0.23).sin() * 0.05).collect();
        let bo: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).cos() * 0.03).collect();
        let out_norm: Vec<f32> = (0..hidden).map(|i| 1.05 - 0.0005 * i as f32).collect();
        let lm_head_bytes = make_q6k(vocab, hidden, 99);

        let gguf_bytes = build_gguf_bytes(
            "qwen3",
            &[
                ("qwen3.block_count", 1),
                ("qwen3.context_length", max_seq as u32),
                ("qwen3.embedding_length", hidden as u32),
                ("qwen3.attention.head_count", n_heads as u32),
                ("qwen3.attention.head_count_kv", n_kv_heads as u32),
                ("qwen3.feed_forward_length", ffn_dim as u32),
            ],
            &[
                ("qwen3.rope.freq_base", 1_000_000.0),
                ("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
            ],
            &[
                ("blk.0.attn_norm.weight", &[hidden as u64], GgmlType::F32, f32_slice_to_bytes(&attn_norm)),
                ("blk.0.attn_q.weight", &[hidden as u64, q_dim as u64], GgmlType::Q4_K, make_q4k(q_dim, hidden, 1)),
                ("blk.0.attn_k.weight", &[hidden as u64, kv_dim as u64], GgmlType::Q4_K, make_q4k(kv_dim, hidden, 2)),
                ("blk.0.attn_v.weight", &[hidden as u64, kv_dim as u64], GgmlType::Q6_K, make_q6k(kv_dim, hidden, 3)),
                ("blk.0.attn_q.bias", &[q_dim as u64], GgmlType::F32, f32_slice_to_bytes(&bq)),
                ("blk.0.attn_k.bias", &[kv_dim as u64], GgmlType::F32, f32_slice_to_bytes(&bk)),
                ("blk.0.attn_v.bias", &[kv_dim as u64], GgmlType::F32, f32_slice_to_bytes(&bv)),
                ("blk.0.attn_q_norm.weight", &[head_dim as u64], GgmlType::F32, f32_slice_to_bytes(&q_norm)),
                ("blk.0.attn_k_norm.weight", &[head_dim as u64], GgmlType::F32, f32_slice_to_bytes(&k_norm)),
                ("blk.0.attn_output.weight", &[q_dim as u64, hidden as u64], GgmlType::Q4_K, make_q4k(hidden, q_dim, 4)),
                ("blk.0.attn_output.bias", &[hidden as u64], GgmlType::F32, f32_slice_to_bytes(&bo)),
                ("blk.0.ffn_norm.weight", &[hidden as u64], GgmlType::F32, f32_slice_to_bytes(&ffn_norm)),
                ("blk.0.ffn_gate.weight", &[hidden as u64, ffn_dim as u64], GgmlType::Q4_K, make_q4k(ffn_dim, hidden, 5)),
                ("blk.0.ffn_up.weight", &[hidden as u64, ffn_dim as u64], GgmlType::Q4_K, make_q4k(ffn_dim, hidden, 6)),
                ("blk.0.ffn_down.weight", &[ffn_dim as u64, hidden as u64], GgmlType::Q6_K, make_q6k(hidden, ffn_dim, 7)),
            ],
        );

        let path = temp_gguf_path("gpu_resident_dense");
        fs::write(&path, &gguf_bytes).unwrap();
        let index = Arc::new(GgufIndex::from_file(&path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));
        let mut prefetcher = LayerPrefetcher::open(
            &path,
            &index,
            &layout,
            PrefetchConfig {
                ring_slots: 1,
                io_workers: 1,
                read_filter: LayerReadFilter::All,
                ..PrefetchConfig::default()
            },
        )
        .unwrap();
        prefetcher.prefetch_layer(0).unwrap();
        let loaded = prefetcher.take_layer(0).unwrap();

        assert!(can_use_gpu_resident_layer(&gpu_engine, &index, &layout.arch, &loaded));
        assert!(gpu_engine.init_gpu_resident_kv(1, n_kv_heads, head_dim, max_seq));
        assert!(gpu_engine.has_gpu_resident_kv());

        // 1. Batched prefill (batch_size = 25 -> exercises b16 + b8 + b1 tail kernels + causal FlashAttn)
        let prefill_b = 25usize;
        let prefill_in = deterministic_f32_matrix(prefill_b, hidden, 42);
        let mut cpu_prefill = prefill_in.clone();
        let mut cpu_kv = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            max_seq_len: max_seq,
            precision: KvCachePrecision::Q8_0,
        })
        .unwrap();
        let mut cpu_scratch = TransformerScratch::for_arch(&layout.arch, max_seq);
        forward_layer_batch(
            &cpu_engine,
            &index,
            &layout.arch,
            &loaded,
            0,
            prefill_b,
            &mut cpu_prefill,
            &mut cpu_kv,
            None,
            &mut cpu_scratch,
        )
        .unwrap();

        let mut gpu_prefill_all = vec![0.0f32; prefill_b * hidden];
        gpu_engine.gpu_begin_forward(&prefill_in, prefill_b, hidden).unwrap();
        forward_layer_gpu_resident(&gpu_engine, &index, &layout.arch, &loaded, 0, prefill_b).unwrap();
        gpu_engine
            .gpu_finish_forward(prefill_b, hidden, &mut gpu_prefill_all, None)
            .unwrap();

        let (mut dot, mut na, mut nb, mut max_abs, mut max_val) = (0.0f64, 0.0f64, 0.0f64, 0.0f32, 0.0f32);
        for (&a, &b) in cpu_prefill.iter().zip(gpu_prefill_all.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
            max_abs = max_abs.max((a - b).abs());
            max_val = max_val.max(a.abs()).max(b.abs());
        }
        let cos_prefill = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let max_prefill_rel = max_abs / max_val.max(1.0);
        assert!(
            cos_prefill > 0.99999 && max_prefill_rel < 2e-3,
            "GPU-resident prefill hidden mismatch vs CPU: cos={cos_prefill:.6}, norm_rel_err={max_prefill_rel:.6}"
        );

        // 2. Subsequent single-token decode (pos = 10) attending to all 11 FP16 KV positions + on-GPU LM head!
        let decode_in = deterministic_f32_matrix(1, hidden, 777);
        let mut cpu_decode = decode_in.clone();
        forward_layer(
            &cpu_engine,
            &index,
            &layout.arch,
            &loaded,
            prefill_b,
            &mut cpu_decode,
            &mut cpu_kv,
            None,
            &mut cpu_scratch,
        )
        .unwrap();
        let mut cpu_logits = vec![0.0f32; vocab];
        let out_norm_bytes = f32_slice_to_bytes(&out_norm);
        forward_lm_head(
            &cpu_engine,
            &cpu_decode,
            &out_norm_bytes,
            GgmlType::F32,
            &lm_head_bytes,
            GgmlType::Q6_K,
            vocab,
            1e-6,
            &mut cpu_scratch,
            &mut cpu_logits,
        )
        .unwrap();

        let mut gpu_decode = vec![0.0f32; hidden];
        let mut gpu_logits = vec![0.0f32; vocab];
        gpu_engine.gpu_begin_forward(&decode_in, 1, hidden).unwrap();
        forward_layer_gpu_resident(&gpu_engine, &index, &layout.arch, &loaded, prefill_b, 1).unwrap();
        gpu_engine
            .gpu_finish_forward(
                1,
                hidden,
                &mut gpu_decode,
                Some(GpuLmHeadParams {
                    output_norm: GpuVectorRef {
                        bytes: &out_norm_bytes,
                        ggml_type: GgmlType::F32,
                        len: hidden,
                    },
                    lm_head: GpuMatrixRef {
                        bytes: &lm_head_bytes,
                        ggml_type: GgmlType::Q6_K,
                        n_rows: vocab,
                        n_cols: hidden,
                    },
                    eps: 1e-6,
                    final_logit_softcap: None,
                    logits_out: &mut gpu_logits,
                }),
            )
            .unwrap();

        let vec_metrics = |a: &[f32], b: &[f32]| -> (f64, f32, f32) {
            let (mut dot, mut na, mut nb, mut max_abs, mut max_val) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f32, 0.0f32);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                max_abs = max_abs.max((x - y).abs());
                max_val = max_val.max(x.abs()).max(y.abs());
            }
            (
                dot / (na.sqrt() * nb.sqrt()).max(1e-12),
                max_abs,
                max_abs / max_val.max(1.0),
            )
        };
        let (cos_dec, abs_dec, rel_dec) = vec_metrics(&cpu_decode, &gpu_decode);
        let (cos_log, abs_log, rel_log) = vec_metrics(&cpu_logits, &gpu_logits);
        assert!(
            cos_dec > 0.9999 && rel_dec < 2e-2,
            "GPU-resident decode hidden mismatch vs CPU: cos={cos_dec:.6} max_abs={abs_dec:.6} norm_rel={rel_dec:.6}"
        );
        assert!(
            cos_log > 0.9999 && rel_log < 2e-2,
            "GPU-resident LM head logits mismatch vs CPU: cos={cos_log:.6} max_abs={abs_log:.6} norm_rel={rel_log:.6}"
        );

        // 3. Full-Model Single CUDA Graph capture (pos = prefill_b + 1) + multi-pos replay (pos = prefill_b + 2, +3)!
        for step_off in 1..=3usize {
            let cur_pos = prefill_b + step_off;
            let step_in = deterministic_f32_matrix(1, hidden, (900 + step_off) as u32);
            let mut cpu_step = step_in.clone();
            forward_layer(
                &cpu_engine,
                &index,
                &layout.arch,
                &loaded,
                cur_pos,
                &mut cpu_step,
                &mut cpu_kv,
                None,
                &mut cpu_scratch,
            )
            .unwrap();
            let mut cpu_step_logits = vec![0.0f32; vocab];
            forward_lm_head(
                &cpu_engine,
                &cpu_step,
                &out_norm_bytes,
                GgmlType::F32,
                &lm_head_bytes,
                GgmlType::Q6_K,
                vocab,
                1e-6,
                &mut cpu_scratch,
                &mut cpu_step_logits,
            )
            .unwrap();

            let mut gpu_step = step_in.clone();
            let mut gpu_step_logits = vec![0.0f32; vocab];
            if step_off == 1 {
                assert!(
                    gpu_engine
                        .gpu_begin_decode_graph_capture(
                            &gpu_step,
                            cur_pos,
                            hidden,
                            q_dim,
                            kv_dim,
                            ffn_dim,
                            vocab,
                        )
                        .unwrap(),
                    "expected full-model CUDA Graph capture to start"
                );
                forward_layer_gpu_resident(&gpu_engine, &index, &layout.arch, &loaded, cur_pos, 1)
                    .unwrap();
                assert!(
                    gpu_engine
                        .gpu_finish_decode_graph_capture(
                            hidden,
                            &mut gpu_step,
                            GpuLmHeadParams {
                                output_norm: GpuVectorRef {
                                    bytes: &out_norm_bytes,
                                    ggml_type: GgmlType::F32,
                                    len: hidden,
                                },
                                lm_head: GpuMatrixRef {
                                    bytes: &lm_head_bytes,
                                    ggml_type: GgmlType::Q6_K,
                                    n_rows: vocab,
                                    n_cols: hidden,
                                },
                                eps: 1e-6,
                                final_logit_softcap: None,
                                logits_out: &mut gpu_step_logits,
                            },
                        )
                        .unwrap(),
                    "expected full-model CUDA Graph capture to commit and execute"
                );
            } else {
                assert!(
                    gpu_engine
                        .gpu_try_replay_decode_graph(&mut gpu_step, cur_pos, &mut gpu_step_logits)
                        .unwrap(),
                    "expected full-model CUDA Graph replay hit at pos={cur_pos}"
                );
            }

            // Compare Full CUDA Graph directly against non-graph GPU-resident execution (must match ~1e-4!).
            let mut gpu_nongraph = step_in.clone();
            let mut gpu_nongraph_logits = vec![0.0f32; vocab];
            gpu_engine.gpu_begin_forward(&step_in, 1, hidden).unwrap();
            forward_layer_gpu_resident(&gpu_engine, &index, &layout.arch, &loaded, cur_pos, 1)
                .unwrap();
            gpu_engine
                .gpu_finish_forward(
                    1,
                    hidden,
                    &mut gpu_nongraph,
                    Some(GpuLmHeadParams {
                        output_norm: GpuVectorRef {
                            bytes: &out_norm_bytes,
                            ggml_type: GgmlType::F32,
                            len: hidden,
                        },
                        lm_head: GpuMatrixRef {
                            bytes: &lm_head_bytes,
                            ggml_type: GgmlType::Q6_K,
                            n_rows: vocab,
                            n_cols: hidden,
                        },
                        eps: 1e-6,
                        final_logit_softcap: None,
                        logits_out: &mut gpu_nongraph_logits,
                    }),
                )
                .unwrap();
            let (cos_gg, abs_gg, _) = vec_metrics(&gpu_nongraph, &gpu_step);
            assert!(
                cos_gg > 0.999999 && abs_gg < 1e-3,
                "Full CUDA Graph diverged from non-graph GPU at step={step_off} pos={cur_pos}: cos={cos_gg:.6} max_abs={abs_gg:.6}"
            );

            let (cos_sh, abs_sh, rel_sh) = vec_metrics(&cpu_step, &gpu_step);
            let (cos_sl, abs_sl, rel_sl) = vec_metrics(&cpu_step_logits, &gpu_step_logits);
            assert!(
                cos_sh > 0.998 && rel_sh < 8e-2,
                "Full CUDA Graph hidden mismatch at step={step_off} pos={cur_pos}: cos={cos_sh:.6} max_abs={abs_sh:.6} norm_rel={rel_sh:.6}"
            );
            assert!(
                cos_sl > 0.998 && rel_sl < 8e-2,
                "Full CUDA Graph logits mismatch at step={step_off} pos={cur_pos}: cos={cos_sl:.6} max_abs={abs_sl:.6} norm_rel={rel_sl:.6}"
            );
        }

        let _ = prefetcher.release_layer(loaded, false);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn cuda_cross_backend_ops_parity_suite() {
        let gpu_engine = ComputeEngine::new(ComputeConfig {
            use_gpu: true,
            gpu_min_ops: 1,
            ..ComputeConfig::default()
        });
        let Some(cuda) = gpu_engine.cuda_accelerator() else {
            return;
        };
        let cpu_engine = ComputeEngine::new(ComputeConfig {
            use_gpu: false,
            num_threads: 2,
            decode_threads: 2,
            ..ComputeConfig::default()
        });

        let cosine_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            if na == 0.0 || nb == 0.0 {
                1.0
            } else {
                dot / (na.sqrt() * nb.sqrt())
            }
        };

        // 1. Test ALL native CUDA quantized matvec kernels against CPU ground truth.
        let n_rows = 64usize;
        let n_cols = 256usize;
        let x = deterministic_f32_matrix(1, n_cols, 1337);
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
        ];
        for (idx, ty) in types.into_iter().enumerate() {
            assert!(cuda.supports_type(ty), "CUDA missing support for {ty:?}");
            let stride = row_byte_size(ty, n_cols).unwrap();
            let mut weights = vec![0u8; n_rows * stride];
            // Fill deterministic well-formed blocks for every GGML type.
            for r in 0..n_rows {
                let row = &mut weights[r * stride..(r + 1) * stride];
                match ty {
                    GgmlType::F32 => {
                        for c in 0..n_cols {
                            let v = (((r * 13 + c * 7 + idx) % 101) as f32 - 50.0) * 0.01;
                            row[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgmlType::F16 => {
                        for c in 0..n_cols {
                            let v = (((r * 13 + c * 7 + idx) % 101) as f32 - 50.0) * 0.01;
                            row[c * 2..c * 2 + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                        }
                    }
                    GgmlType::BF16 => {
                        for c in 0..n_cols {
                            let v = (((r * 13 + c * 7 + idx) % 101) as f32 - 50.0) * 0.01;
                            row[c * 2..c * 2 + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                        }
                    }
                    GgmlType::Q4_0 => {
                        for (b, blk) in row.chunks_exact_mut(18).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.02 + 0.001 * ((r + b) % 7) as f32).to_le_bytes());
                            for (i, byte) in blk[2..18].iter_mut().enumerate() {
                                *byte = ((r * 7 + b * 11 + i * 19) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q5_0 => {
                        for (b, blk) in row.chunks_exact_mut(22).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.015 + 0.001 * ((r + b) % 5) as f32).to_le_bytes());
                            for (i, byte) in blk[2..22].iter_mut().enumerate() {
                                *byte = ((r * 11 + b * 13 + i * 23) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q5_1 => {
                        for (b, blk) in row.chunks_exact_mut(24).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(-0.22).to_le_bytes());
                            for (i, byte) in blk[4..24].iter_mut().enumerate() {
                                *byte = ((r * 5 + b * 17 + i * 29) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q8_0 => {
                        for (b, blk) in row.chunks_exact_mut(34).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.005 + 0.0005 * ((r + b) % 9) as f32).to_le_bytes());
                            for (i, byte) in blk[2..34].iter_mut().enumerate() {
                                *byte = ((((r * 9 + b * 7 + i * 13) % 200) as i32) - 100) as i8 as u8;
                            }
                        }
                    }
                    GgmlType::Q4_K => {
                        for (b, blk) in row.chunks_exact_mut(144).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.002).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                            for (i, byte) in blk[4..16].iter_mut().enumerate() {
                                *byte = ((i * 11 + r * 5 + b * 3) & 0x3F) as u8;
                            }
                            for (i, byte) in blk[16..144].iter_mut().enumerate() {
                                *byte = ((i * 23 + r * 7 + b * 11) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q5_K => {
                        for (b, blk) in row.chunks_exact_mut(176).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.0015).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.022).to_le_bytes());
                            for (i, byte) in blk[4..16].iter_mut().enumerate() {
                                *byte = ((i * 7 + r * 9 + b * 5) & 0x3F) as u8;
                            }
                            for (i, byte) in blk[16..176].iter_mut().enumerate() {
                                *byte = ((i * 19 + r * 11 + b * 7) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q6_K => {
                        for (b, blk) in row.chunks_exact_mut(210).enumerate() {
                            for (i, byte) in blk[0..192].iter_mut().enumerate() {
                                *byte = ((i * 17 + r * 9 + b * 5) & 0xFF) as u8;
                            }
                            for (i, byte) in blk[192..208].iter_mut().enumerate() {
                                *byte = (((i as i8) - 8) ^ ((r + b) as i8 & 3)) as u8;
                            }
                            blk[208..210].copy_from_slice(&f32_to_f16(0.001).to_le_bytes());
                        }
                    }
                    GgmlType::IQ4_NL => {
                        for (b, blk) in row.chunks_exact_mut(18).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.002).to_le_bytes());
                            for (i, byte) in blk[2..18].iter_mut().enumerate() {
                                *byte = ((i * 31 + r * 13 + b * 7) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::IQ4_XS => {
                        for (b, blk) in row.chunks_exact_mut(136).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.001).to_le_bytes());
                            for (i, byte) in blk[2..136].iter_mut().enumerate() {
                                *byte = ((i * 29 + r * 11 + b * 5) & 0xFF) as u8;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let mut cpu_out = vec![0.0f32; n_rows];
            let mut gpu_out = vec![0.0f32; n_rows];
            cpu_engine.matvec(&weights, ty, n_rows, n_cols, &x, &mut cpu_out).unwrap();
            gpu_engine.matvec(&weights, ty, n_rows, n_cols, &x, &mut gpu_out).unwrap();
            let cos = cosine_sim(&cpu_out, &gpu_out);
            let max_rel = cpu_out
                .iter()
                .zip(gpu_out.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                cos > 0.9999 && max_rel < 2e-3,
                "CUDA matvec parity failed for {ty:?}: cos={cos:.6}, max_rel={max_rel:.6}"
            );

            // 2. Also verify Tensor Core WMMA `tc_gemm_f16_smem` prefill for F16 / Q8_0 / Q4_K / Q6_K!
            if matches!(ty, GgmlType::F16 | GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q6_K) {
                let batch = 64usize;
                let x_batch = deterministic_f32_matrix(batch, n_cols, (4242 + idx) as u32);
                let mut cpu_b = vec![0.0f32; batch * n_rows];
                let mut gpu_b = vec![0.0f32; batch * n_rows];
                cpu_engine
                    .matmul(&weights, ty, n_rows, n_cols, &x_batch, batch, &mut cpu_b)
                    .unwrap();
                cuda.test_tc_quantized_matmul(
                    &weights,
                    ty,
                    n_rows,
                    n_cols,
                    &x_batch,
                    batch,
                    &mut gpu_b,
                )
                .unwrap();
                let cos_tc = cosine_sim(&cpu_b, &gpu_b);
                let max_rel_tc = cpu_b
                    .iter()
                    .zip(gpu_b.iter())
                    .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
                    .fold(0.0f32, f32::max);
                assert!(
                    cos_tc > 0.9998 && max_rel_tc < 5e-3,
                    "CUDA WMMA TC prefill parity failed for {ty:?}: cos={cos_tc:.6}, max_rel={max_rel_tc:.6}"
                );
            }
        }
    }

    #[test]
    fn cuda_nextgen_flash_attention_ptx_matches_cpu_mla_softcap_and_sinks() {
        assert!(
            CIPANION_CUDA_PTX.contains("cipanion_flash_attn_nextgen_f16"),
            "expected fused next-gen FlashAttention-2 PTX entry point"
        );
        let engine = ComputeEngine::new(ComputeConfig {
            use_gpu: true,
            ..ComputeConfig::default()
        });
        let Some(cuda) = engine.cuda_accelerator() else {
            return;
        };

        // DeepSeek V3/R1 Absorbed MLA shape (`n_kv_heads=1, k_head_dim=576, v_head_dim=512`)
        // combined with Gemma 4 soft-capping (`30.0`) AND `gpt-oss` attention sinks!
        let n_heads = 4usize;
        let n_kv_heads = 1usize;
        let k_hd = 576usize;
        let v_hd = 512usize;
        let attend_len = 24usize;
        let start_t = 4usize;
        let scale = 1.0 / (k_hd as f32).sqrt();
        let softcap = Some(30.0f32);
        let sinks = [0.4f32, -0.2, 0.8, 0.1];

        let mut kv = KvCache::new(KvCacheConfig {
            n_layers: 1,
            n_kv_heads: 1,
            head_dim: k_hd,
            max_seq_len: attend_len,
            precision: KvCachePrecision::F16,
        })
        .unwrap();
        for t in 0..attend_len {
            let k: Vec<f32> = (0..k_hd)
                .map(|i| (((t * 17 + i) as f32) * 0.031).sin() * 0.4)
                .collect();
            let v: Vec<f32> = (0..v_hd)
                .map(|i| (((t * 13 + i) as f32) * 0.029).cos() * 0.4)
                .collect();
            kv.append_variable(0, t, &k, &v, n_kv_heads, k_hd, v_hd)
                .unwrap();
        }
        let q: Vec<f32> = (0..n_heads * k_hd)
            .map(|i| ((i as f32) * 0.043).sin() * 0.5)
            .collect();
        let mut cpu_out = vec![0.0f32; n_heads * v_hd];
        let mut gpu_out = vec![0.0f32; n_heads * v_hd];

        kv.compute_flash_attention_gqa_ext(
            0,
            attend_len - 1,
            &q,
            n_heads,
            n_kv_heads,
            k_hd,
            v_hd,
            softcap,
            Some(attend_len - start_t),
            Some(scale),
            Some(&sinks),
            1,
            &mut cpu_out,
        )
        .unwrap();

        cuda.flash_attention_nextgen_f16(
            &q,
            kv.layer_k_bytes(0, attend_len).unwrap(),
            kv.layer_v_bytes(0, attend_len).unwrap(),
            n_heads,
            n_kv_heads,
            k_hd,
            v_hd,
            k_hd,
            k_hd,
            start_t,
            attend_len,
            scale,
            softcap,
            Some(&sinks),
            &mut gpu_out,
        )
        .unwrap();

        let max_diff = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-3,
            "CUDA next-gen FlashAttention-2 PTX mismatch vs CPU: max_diff={max_diff}"
        );
    }

    #[test]
    fn cuda_flash_attn_prefill_tc_matches_reference() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        for &(head_dim, batch_size, start_pos, scale_in) in &[
            (64usize, 25usize, 0usize, 1.0f32),
            (64, 25, 0, 10.0),
            (128, 70, 13, 1.0),
        ] {
            let n_heads = 4usize;
            let n_kv_heads = 2usize;
            let total_seq = start_pos + batch_size;
            let q: Vec<f32> = deterministic_f32_matrix(batch_size, n_heads * head_dim, 11)
                .into_iter()
                .map(|x| x * scale_in)
                .collect();
            let k: Vec<f32> = deterministic_f32_matrix(total_seq, n_kv_heads * head_dim, 22)
                .into_iter()
                .map(|x| x * scale_in)
                .collect();
            let v: Vec<f32> = deterministic_f32_matrix(total_seq, n_kv_heads * head_dim, 33)
                .into_iter()
                .map(|x| x * scale_in)
                .collect();
            let (out_ref, out_tc) = cuda
                .test_flash_attn_prefill_tc_parity(
                    n_heads, n_kv_heads, head_dim, batch_size, start_pos, &q, &k, &v,
                )
                .unwrap();
            let mut max_abs = 0.0f32;
            let mut worst = (0usize, 0usize, 0usize, 0.0f32, 0.0f32);
            for b in 0..batch_size {
                for h in 0..n_heads {
                    for d in 0..head_dim {
                        let idx = (b * n_heads + h) * head_dim + d;
                        let diff = (out_ref[idx] - out_tc[idx]).abs();
                        if diff > max_abs {
                            max_abs = diff;
                            worst = (b, h, d, out_ref[idx], out_tc[idx]);
                        }
                    }
                }
            }
            eprintln!(
                "TC FlashAttn parity (hd={head_dim} b={batch_size} sp={start_pos}): max_abs={max_abs:.6} at b={} h={} d={} ref={} tc={}",
                worst.0, worst.1, worst.2, worst.3, worst.4
            );
            assert!(
                max_abs < 5e-3,
                "TC FlashAttn mismatch (hd={head_dim} b={batch_size} sp={start_pos}): max_abs={max_abs} at b={} h={} d={} ref={} tc={}",
                worst.0, worst.1, worst.2, worst.3, worst.4
            );
        }
    }

    #[test]
    fn cuda_tensor_core_wmma_bf16_and_iq4_kernels_match_cpu() {
        // Always verify multi-GPU VRAM layer partitioning math regardless of GPU count.
        let splits = compute_vram_layer_splits(&[24_000, 12_000, 12_000], 32);
        assert_eq!(splits, vec![(0, 16), (16, 24), (24, 32)]);

        let cuda = match CudaAccelerator::try_init_diagnostic() {
            Ok(c) => c,
            Err(e) if e.contains("load_cuda_library") || e.contains("cuInit") => return,
            Err(e) => panic!("CUDA driver present but PTX JIT init failed: {e}"),
        };

        // 1. Hardware Tensor Core WMMA m16n16k16 GEMM parity vs CPU
        let m = 32usize;
        let n = 48usize;
        let k = 64usize;
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.057).cos() * 0.5).collect();
        let mut w_f16 = Vec::with_capacity(n * k * 2);
        for &v in &w_f32 {
            w_f16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        let mut cpu_tc = vec![0.0f32; m * n];
        for bi in 0..m {
            for r in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    let xf = f16_to_f32(f32_to_f16(x[bi * k + c]));
                    let wf = f16_to_f32(f32_to_f16(w_f32[r * k + c]));
                    acc += xf * wf;
                }
                cpu_tc[bi * n + r] = acc;
            }
        }
        let mut gpu_tc = vec![0.0f32; m * n];
        cuda.tensor_core_gemm_f16(&w_f16, n, k, &x, m, &mut gpu_tc)
            .expect("Tensor Core WMMA GEMM succeeds");
        let tc_diff = cpu_tc
            .iter()
            .zip(gpu_tc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(tc_diff < 2e-2, "TC WMMA GEMM mismatch: {tc_diff}");

        // 2. BF16 GPU matvec parity vs CPU
        let rows = 16usize;
        let cols = 256usize;
        let xv: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();
        let mut w_bf16 = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            w_bf16.extend_from_slice(&f32_to_bf16(((i as f32) * 0.11).cos() * 0.4).to_le_bytes());
        }
        let mut cpu_bf16 = vec![0.0f32; rows];
        let mut gpu_bf16 = vec![0.0f32; rows];
        let row_bytes_bf16 = row_byte_size(GgmlType::BF16, cols).unwrap();
        for r in 0..rows {
            cpu_bf16[r] = vec_dot_row(
                &w_bf16[r * row_bytes_bf16..(r + 1) * row_bytes_bf16],
                GgmlType::BF16,
                &xv,
            )
            .unwrap();
        }
        cuda.matvec(&w_bf16, GgmlType::BF16, rows, cols, &xv, &mut gpu_bf16)
            .expect("BF16 CUDA matvec succeeds");
        let bf16_diff = cpu_bf16
            .iter()
            .zip(gpu_bf16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(bf16_diff < 1e-4, "BF16 CUDA mismatch: {bf16_diff}");

        // 3. IQ4_NL GPU matvec parity vs CPU
        let row_bytes_nl = row_byte_size(GgmlType::IQ4_NL, cols).unwrap();
        let mut w_nl = vec![0u8; rows * row_bytes_nl];
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let off = r * row_bytes_nl + b * 18;
                let d_h = f32_to_f16(0.01 * ((r + b + 1) as f32)).to_le_bytes();
                w_nl[off] = d_h[0];
                w_nl[off + 1] = d_h[1];
                for j in 0..16 {
                    w_nl[off + 2 + j] = (((r * 7 + b * 3 + j) & 0x0F) as u8)
                        | ((((r * 5 + b + j * 3) & 0x0F) as u8) << 4);
                }
            }
        }
        let mut cpu_nl = vec![0.0f32; rows];
        let mut gpu_nl = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_nl[r] = vec_dot_row(
                &w_nl[r * row_bytes_nl..(r + 1) * row_bytes_nl],
                GgmlType::IQ4_NL,
                &xv,
            )
            .unwrap();
        }
        cuda.matvec(&w_nl, GgmlType::IQ4_NL, rows, cols, &xv, &mut gpu_nl)
            .expect("IQ4_NL CUDA matvec succeeds");
        let nl_diff = cpu_nl
            .iter()
            .zip(gpu_nl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(nl_diff < 1e-3, "IQ4_NL CUDA mismatch: {nl_diff}");

        // 4. IQ4_XS GPU matvec parity vs CPU
        let row_bytes_xs = row_byte_size(GgmlType::IQ4_XS, cols).unwrap();
        let mut w_xs = vec![0u8; rows * row_bytes_xs];
        for r in 0..rows {
            let off = r * row_bytes_xs;
            let d_h = f32_to_f16(0.002 * ((r + 1) as f32)).to_le_bytes();
            w_xs[off] = d_h[0];
            w_xs[off + 1] = d_h[1];
            let sh = (0x5A3Cu16.wrapping_add(r as u16)).to_le_bytes();
            w_xs[off + 2] = sh[0];
            w_xs[off + 3] = sh[1];
            for k_i in 0..4 {
                w_xs[off + 4 + k_i] = ((r * 11 + k_i * 19) & 0xFF) as u8;
            }
            for j in 0..128 {
                w_xs[off + 8 + j] = ((r * 13 + j * 7) & 0xFF) as u8;
            }
        }
        let mut cpu_xs = vec![0.0f32; rows];
        let mut gpu_xs = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_xs[r] = vec_dot_row(
                &w_xs[r * row_bytes_xs..(r + 1) * row_bytes_xs],
                GgmlType::IQ4_XS,
                &xv,
            )
            .unwrap();
        }
        cuda.matvec(&w_xs, GgmlType::IQ4_XS, rows, cols, &xv, &mut gpu_xs)
            .expect("IQ4_XS CUDA matvec succeeds");
        let xs_diff = cpu_xs
            .iter()
            .zip(gpu_xs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(xs_diff < 2e-3, "IQ4_XS CUDA mismatch: {xs_diff}");
    }

    #[test]
    fn vulkan_spirv_compute_f32_and_q8_0_match_cpu() {
        let Some(vk) = VulkanAccelerator::try_init() else {
            return;
        };
        if !vk.has_compute_pipeline() {
            return;
        }

        let rows = 32usize;
        let cols = 128usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.09).sin()).collect();
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.037).cos() * 0.5)
            .collect();
        let mut w_f32_bytes = Vec::with_capacity(w_f32.len() * 4);
        for &v in &w_f32 {
            w_f32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut cpu_f32 = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_f32[r] = dot_f32(&w_f32[r * cols..(r + 1) * cols], &x);
        }
        let mut vk_f32 = vec![0.0f32; rows];
        vk.matvec(&w_f32_bytes, GgmlType::F32, rows, cols, &x, &mut vk_f32)
            .expect("Vulkan SPIR-V F32 matvec succeeds");
        let diff_f32 = cpu_f32
            .iter()
            .zip(vk_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_f32 < 1e-4, "Vulkan F32 mismatch: {diff_f32}");

        // Q8_0 SPIR-V matvec parity vs CPU
        let row_q8 = row_byte_size(GgmlType::Q8_0, cols).unwrap();
        let mut w_q8 = vec![0u8; rows * row_q8];
        quantize_f32_to_q8_0(&w_f32, &mut w_q8).unwrap();
        let mut cpu_q8 = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_q8[r] = vec_dot_row(&w_q8[r * row_q8..(r + 1) * row_q8], GgmlType::Q8_0, &x)
                .unwrap();
        }
        let mut vk_q8 = vec![0.0f32; rows];
        vk.matvec(&w_q8, GgmlType::Q8_0, rows, cols, &x, &mut vk_q8)
            .expect("Vulkan SPIR-V Q8_0 matvec succeeds");
        let diff_q8 = cpu_q8
            .iter()
            .zip(vk_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q8 < 1e-3, "Vulkan Q8_0 mismatch: {diff_q8}");

        // Q4_0 SPIR-V matvec parity vs CPU
        let row_q4 = row_byte_size(GgmlType::Q4_0, cols).unwrap();
        let mut w_q4 = vec![0u8; rows * row_q4];
        quantize_f32_to_q4_0(&w_f32, &mut w_q4).unwrap();
        let mut cpu_q4 = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_q4[r] = vec_dot_row(&w_q4[r * row_q4..(r + 1) * row_q4], GgmlType::Q4_0, &x)
                .unwrap();
        }
        let mut vk_q4 = vec![0.0f32; rows];
        vk.matvec(&w_q4, GgmlType::Q4_0, rows, cols, &x, &mut vk_q4)
            .expect("Vulkan SPIR-V Q4_0 matvec succeeds");
        let diff_q4 = cpu_q4
            .iter()
            .zip(vk_q4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q4 < 1e-3, "Vulkan Q4_0 mismatch: {diff_q4}");

        // Q4_K SPIR-V matvec parity vs CPU (256-col super-block)
        let cols_k = 256usize;
        let x_k: Vec<f32> = (0..cols_k).map(|i| ((i as f32) * 0.05).sin()).collect();
        let row_q4k = row_byte_size(GgmlType::Q4_K, cols_k).unwrap();
        let mut w_q4k = vec![0u8; rows * row_q4k];
        for r in 0..rows {
            let off = r * row_q4k;
            let d = f32_to_f16(0.015 * ((r % 5 + 1) as f32)).to_le_bytes();
            let dmin = f32_to_f16(0.008 * ((r % 3 + 1) as f32)).to_le_bytes();
            w_q4k[off] = d[0];
            w_q4k[off + 1] = d[1];
            w_q4k[off + 2] = dmin[0];
            w_q4k[off + 3] = dmin[1];
            for s in 0..12 {
                w_q4k[off + 4 + s] = (((r * 17 + s * 29 + 5) & 0xFF) as u8).max(1);
            }
            for q in 0..128 {
                w_q4k[off + 16 + q] = ((r * 13 + q * 7) & 0xFF) as u8;
            }
        }
        let mut cpu_q4k = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_q4k[r] = vec_dot_row(
                &w_q4k[r * row_q4k..(r + 1) * row_q4k],
                GgmlType::Q4_K,
                &x_k,
            )
            .unwrap();
        }
        let mut vk_q4k = vec![0.0f32; rows];
        vk.matvec(&w_q4k, GgmlType::Q4_K, rows, cols_k, &x_k, &mut vk_q4k)
            .expect("Vulkan SPIR-V Q4_K matvec succeeds");
        let diff_q4k = cpu_q4k
            .iter()
            .zip(vk_q4k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q4k < 5e-3, "Vulkan Q4_K mismatch: {diff_q4k}");

        // F16 SPIR-V matvec parity vs CPU (including negative, zero, and subnormal f16 values)
        let mut w_f16 = Vec::with_capacity(rows * cols * 2);
        for (idx, &v) in w_f32.iter().enumerate() {
            let bits = if idx % 17 == 0 {
                0x0001u16 // smallest positive f16 subnormal (2^-24)
            } else if idx % 19 == 0 {
                0x8003u16 // negative f16 subnormal
            } else if idx % 23 == 0 {
                0x0000u16 // +0.0
            } else {
                f32_to_f16(v)
            };
            w_f16.extend_from_slice(&bits.to_le_bytes());
        }
        let mut cpu_f16 = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_f16[r] = vec_dot_row(
                &w_f16[r * cols * 2..(r + 1) * cols * 2],
                GgmlType::F16,
                &x,
            )
            .unwrap();
        }
        let mut vk_f16 = vec![0.0f32; rows];
        vk.matvec(&w_f16, GgmlType::F16, rows, cols, &x, &mut vk_f16)
            .expect("Vulkan SPIR-V F16 matvec succeeds");
        let diff_f16 = cpu_f16
            .iter()
            .zip(vk_f16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_f16 < 1e-3, "Vulkan F16 mismatch: {diff_f16}");

        // Q5_K SPIR-V matvec parity vs CPU (2 super-blocks = 512 cols to test multi-block indexing)
        let cols_k2 = 512usize;
        let x_k2: Vec<f32> = (0..cols_k2).map(|i| ((i as f32) * 0.037).sin()).collect();
        let row_q5k = row_byte_size(GgmlType::Q5_K, cols_k2).unwrap();
        let mut w_q5k = vec![0u8; rows * row_q5k];
        for r in 0..rows {
            for blk in 0..2 {
                let off = r * row_q5k + blk * 176;
                let d = f32_to_f16(0.012 * (((r + blk) % 5 + 1) as f32)).to_le_bytes();
                let dmin = f32_to_f16(0.007 * (((r + blk) % 3 + 1) as f32)).to_le_bytes();
                w_q5k[off] = d[0];
                w_q5k[off + 1] = d[1];
                w_q5k[off + 2] = dmin[0];
                w_q5k[off + 3] = dmin[1];
                for s in 0..12 {
                    w_q5k[off + 4 + s] = (((r * 19 + blk * 11 + s * 31 + 3) & 0xFF) as u8).max(1);
                }
                for h in 0..32 {
                    w_q5k[off + 16 + h] = ((r * 23 + blk * 37 + h * 13) & 0xFF) as u8;
                }
                for q in 0..128 {
                    w_q5k[off + 48 + q] = ((r * 11 + blk * 7 + q * 5) & 0xFF) as u8;
                }
            }
        }
        let mut cpu_q5k = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_q5k[r] = vec_dot_row(
                &w_q5k[r * row_q5k..(r + 1) * row_q5k],
                GgmlType::Q5_K,
                &x_k2,
            )
            .unwrap();
        }
        let mut vk_q5k = vec![0.0f32; rows];
        vk.matvec(&w_q5k, GgmlType::Q5_K, rows, cols_k2, &x_k2, &mut vk_q5k)
            .expect("Vulkan SPIR-V Q5_K matvec succeeds");
        let diff_q5k = cpu_q5k
            .iter()
            .zip(vk_q5k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q5k < 5e-3, "Vulkan Q5_K mismatch: {diff_q5k}");

        // Q6_K SPIR-V matvec parity vs CPU (2 super-blocks = 512 cols, signed i8 scales, 210B stride)
        let row_q6k = row_byte_size(GgmlType::Q6_K, cols_k2).unwrap();
        let mut w_q6k = vec![0u8; rows * row_q6k];
        for r in 0..rows {
            for blk in 0..2 {
                let off = r * row_q6k + blk * 210;
                for i in 0..128 {
                    w_q6k[off + i] = ((r * 17 + blk * 29 + i * 9) & 0xFF) as u8;
                }
                for i in 0..64 {
                    w_q6k[off + 128 + i] = ((r * 31 + blk * 13 + i * 7) & 0xFF) as u8;
                }
                for i in 0..16 {
                    // Mix positive and negative signed i8 scales
                    let sc = ((r * 13 + blk * 7 + i * 19) % 63) as i8 - 31;
                    w_q6k[off + 192 + i] = sc as u8;
                }
                let d = f32_to_f16(0.005 * (((r + blk) % 4 + 1) as f32)).to_le_bytes();
                w_q6k[off + 208] = d[0];
                w_q6k[off + 209] = d[1];
            }
        }
        let mut cpu_q6k = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_q6k[r] = vec_dot_row(
                &w_q6k[r * row_q6k..(r + 1) * row_q6k],
                GgmlType::Q6_K,
                &x_k2,
            )
            .unwrap();
        }
        let mut vk_q6k = vec![0.0f32; rows];
        vk.matvec(&w_q6k, GgmlType::Q6_K, rows, cols_k2, &x_k2, &mut vk_q6k)
            .expect("Vulkan SPIR-V Q6_K matvec succeeds");
        let diff_q6k = cpu_q6k
            .iter()
            .zip(vk_q6k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_q6k < 5e-3, "Vulkan Q6_K mismatch: {diff_q6k}");

        // IQ4_NL SPIR-V matvec parity vs CPU (non-linear KVALUES_IQ4NL LUT, 18B blocks)
        let row_iq4 = row_byte_size(GgmlType::IQ4_NL, cols).unwrap();
        let mut w_iq4 = vec![0u8; rows * row_iq4];
        let blocks_per_row = cols / 32;
        for r in 0..rows {
            for blk in 0..blocks_per_row {
                let off = r * row_iq4 + blk * 18;
                let d = f32_to_f16(0.004 * (((r + blk) % 5 + 1) as f32)).to_le_bytes();
                w_iq4[off] = d[0];
                w_iq4[off + 1] = d[1];
                for j in 0..16 {
                    // Cover all 16 LUT entries across lo & hi nibbles
                    let lo = ((r + blk + j) & 0x0F) as u8;
                    let hi = ((r * 3 + blk * 5 + 15 - j) & 0x0F) as u8;
                    w_iq4[off + 2 + j] = lo | (hi << 4);
                }
            }
        }
        let mut cpu_iq4 = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_iq4[r] = vec_dot_row(
                &w_iq4[r * row_iq4..(r + 1) * row_iq4],
                GgmlType::IQ4_NL,
                &x,
            )
            .unwrap();
        }
        let mut vk_iq4 = vec![0.0f32; rows];
        vk.matvec(&w_iq4, GgmlType::IQ4_NL, rows, cols, &x, &mut vk_iq4)
            .expect("Vulkan SPIR-V IQ4_NL matvec succeeds");
        let diff_iq4 = cpu_iq4
            .iter()
            .zip(vk_iq4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_iq4 < 2e-3, "Vulkan IQ4_NL mismatch: {diff_iq4}");

        // Repeat Q6_K matvec with a different activation vector to verify persistent DEVICE_LOCAL
        // VRAM weight cache hit (zero re-upload) + bit-exact output parity.
        let x_k2_alt: Vec<f32> = (0..cols_k2).map(|i| ((i as f32) * 0.053).cos()).collect();
        let mut cpu_q6k_alt = vec![0.0f32; rows];
        for r in 0..rows {
            cpu_q6k_alt[r] = vec_dot_row(
                &w_q6k[r * row_q6k..(r + 1) * row_q6k],
                GgmlType::Q6_K,
                &x_k2_alt,
            )
            .unwrap();
        }
        let mut vk_q6k_alt = vec![0.0f32; rows];
        vk.matvec(&w_q6k, GgmlType::Q6_K, rows, cols_k2, &x_k2_alt, &mut vk_q6k_alt)
            .expect("Vulkan cached DEVICE_LOCAL Q6_K matvec succeeds");
        let diff_q6k_alt = cpu_q6k_alt
            .iter()
            .zip(vk_q6k_alt.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_q6k_alt < 5e-3,
            "Vulkan cached Q6_K mismatch: {diff_q6k_alt}"
        );
        let (vk_hits, vk_misses, vk_cached_bytes) = vk.vram_cache_stats();
        assert!(
            vk_hits >= 1 && vk_misses >= 1 && vk_cached_bytes > 0,
            "Vulkan DEVICE_LOCAL VRAM cache must record hits on repeat weights (hits={vk_hits}, misses={vk_misses}, bytes={vk_cached_bytes})"
        );
    }

    #[test]
    fn compute_engine_matmul_wmma_multi_gpu_and_vulkan_dispatch() {
        let gpu_engine = ComputeEngine::new(ComputeConfig {
            use_gpu: true,
            gpu_min_ops: 1,
            ..ComputeConfig::default()
        });
        let cpu_engine = ComputeEngine::new(ComputeConfig {
            use_gpu: false,
            ..ComputeConfig::default()
        });

        // 1. Multi-GPU pool sanity check when CUDA is available (no duplicate GPU 0 init).
        if let Some(cuda) = gpu_engine.cuda_accelerator() {
            let pool = gpu_engine
                .cuda_multi_gpu()
                .expect("cuda_multi_gpu pool must be wired whenever CUDA is active");
            assert!(pool.device_count() >= 1);
            assert_eq!(pool.devices()[0].device_name(), cuda.device_name());
        }

        // 2. ComputeEngine::matmul F16 with batch_size=20 (16 WMMA tile + 4 unaligned tail)
        // exercises live Tensor Core WMMA routing on CUDA hosts and clean CPU fallback otherwise.
        let rows = 32usize;
        let cols = 32usize;
        let batch = 20usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.041).sin() * 0.5)
            .collect();
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.067).cos() * 0.5)
            .collect();
        let mut w_f16 = Vec::with_capacity(rows * cols * 2);
        for &v in &w_f32 {
            w_f16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        let mut out_gpu_f16 = vec![0.0f32; batch * rows];
        let mut out_cpu_f16 = vec![0.0f32; batch * rows];
        gpu_engine
            .matmul(&w_f16, GgmlType::F16, rows, cols, &x, batch, &mut out_gpu_f16)
            .expect("ComputeEngine::matmul F16 GPU path succeeds");
        cpu_engine
            .matmul(&w_f16, GgmlType::F16, rows, cols, &x, batch, &mut out_cpu_f16)
            .expect("ComputeEngine::matmul F16 CPU path succeeds");
        let diff_f16 = out_gpu_f16
            .iter()
            .zip(out_cpu_f16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_f16 < 5e-3,
            "ComputeEngine::matmul F16 (16 WMMA + 4 tail) mismatch vs CPU: {diff_f16}"
        );

        // 3. ComputeEngine::matmul Q8_0 across batch=4 exercises CUDA/Metal/Vulkan dispatch cleanly.
        let batch_q8 = 4usize;
        let x_q8 = &x[..batch_q8 * cols];
        let row_q8 = row_byte_size(GgmlType::Q8_0, cols).unwrap();
        let mut w_q8 = vec![0u8; rows * row_q8];
        quantize_f32_to_q8_0(&w_f32, &mut w_q8).unwrap();
        let mut out_gpu_q8 = vec![0.0f32; batch_q8 * rows];
        let mut out_cpu_q8 = vec![0.0f32; batch_q8 * rows];
        gpu_engine
            .matmul(&w_q8, GgmlType::Q8_0, rows, cols, x_q8, batch_q8, &mut out_gpu_q8)
            .expect("ComputeEngine::matmul Q8_0 GPU path succeeds");
        cpu_engine
            .matmul(&w_q8, GgmlType::Q8_0, rows, cols, x_q8, batch_q8, &mut out_cpu_q8)
            .expect("ComputeEngine::matmul Q8_0 CPU path succeeds");
        let diff_q8_mm = out_gpu_q8
            .iter()
            .zip(out_cpu_q8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_q8_mm < 2e-3,
            "ComputeEngine::matmul Q8_0 mismatch vs CPU: {diff_q8_mm}"
        );
    }

    #[test]
    fn vulkan_spirv_flash_attention_f32_and_f16_match_cpu() {
        let Some(vk) = crate::vulkan::VulkanAccelerator::try_init() else {
            return;
        };
        if !vk.has_compute_pipeline() {
            return;
        }
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let seq_len = 24usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();

        for (prec, is_f16, tol) in [
            (KvCachePrecision::F32, false, 1e-4f32),
            (KvCachePrecision::F16, true, 5e-3f32),
        ] {
            let mut kv = KvCache::new(KvCacheConfig {
                n_layers: 1,
                n_kv_heads,
                head_dim,
                max_seq_len: seq_len,
                precision: prec,
            })
            .unwrap();
            for t in 0..seq_len {
                let k: Vec<f32> = (0..n_kv_heads * head_dim)
                    .map(|i| (((t * 17 + i) as f32) * 0.07).cos() * 0.5)
                    .collect();
                let v: Vec<f32> = (0..n_kv_heads * head_dim)
                    .map(|i| (((t * 11 + i) as f32) * 0.09).sin() * 0.6)
                    .collect();
                kv.append(0, t, &k, &v).unwrap();
            }

            let pos = seq_len - 1;
            let mut out_cpu = vec![0.0f32; n_heads * head_dim];
            let mut out_vk = vec![0.0f32; n_heads * head_dim];
            let softcap = Some(30.0f32);
            let window_size = 12usize;
            kv.compute_flash_attention_gqa_with_scale(
                0,
                pos,
                &q,
                n_heads,
                softcap,
                Some(window_size),
                Some(scale),
                1,
                &mut out_cpu,
            )
            .unwrap();

            let k_bytes = kv.layer_k_bytes(0, seq_len).unwrap();
            let v_bytes = kv.layer_v_bytes(0, seq_len).unwrap();
            let start_t = pos.saturating_sub(window_size - 1);
            vk.flash_attention(
                is_f16,
                &q,
                k_bytes,
                v_bytes,
                n_heads,
                n_kv_heads,
                head_dim,
                start_t,
                seq_len,
                scale,
                softcap,
                &mut out_vk,
            )
            .expect("Vulkan SPIR-V FlashAttention dispatch succeeds");

            let max_diff = out_vk
                .iter()
                .zip(out_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < tol,
                "Vulkan SPIR-V FlashAttention ({prec:?}) mismatch vs CPU: {max_diff} >= {tol}"
            );
        }
    }

    #[test]
    fn vulkan_spirv_all_13_quant_types_match_cpu() {
        let Some(vk) = VulkanAccelerator::try_init() else {
            return;
        };
        if !vk.has_compute_pipeline() {
            return;
        }
        let cpu = ComputeEngine::new(ComputeConfig {
            use_gpu: false,
            num_threads: 2,
            decode_threads: 2,
            ..ComputeConfig::default()
        });
        let n_rows = 32usize;
        let n_cols = 256usize;
        let x = deterministic_f32_matrix(1, n_cols, 7777);
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
        ];
        for (idx, ty) in types.into_iter().enumerate() {
            assert!(vk.supports_type(ty), "Vulkan missing support for {ty:?}");
            let stride = row_byte_size(ty, n_cols).unwrap();
            let mut weights = vec![0u8; n_rows * stride];
            for r in 0..n_rows {
                let row = &mut weights[r * stride..(r + 1) * stride];
                match ty {
                    GgmlType::F32 => {
                        for c in 0..n_cols {
                            let v = (((r * 13 + c * 7 + idx) % 101) as f32 - 50.0) * 0.01;
                            row[c * 4..c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgmlType::F16 => {
                        for c in 0..n_cols {
                            let v = (((r * 13 + c * 7 + idx) % 101) as f32 - 50.0) * 0.01;
                            row[c * 2..c * 2 + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
                        }
                    }
                    GgmlType::Q8_0 => {
                        for (b, blk) in row.chunks_exact_mut(34).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.005).to_le_bytes());
                            for (i, byte) in blk[2..34].iter_mut().enumerate() {
                                *byte = ((((r * 9 + b * 7 + i * 13) % 200) as i32) - 100) as i8 as u8;
                            }
                        }
                    }
                    GgmlType::Q4_0 => {
                        for (b, blk) in row.chunks_exact_mut(18).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                            for (i, byte) in blk[2..18].iter_mut().enumerate() {
                                *byte = ((r * 7 + b * 11 + i * 19) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q4_K => {
                        for (b, blk) in row.chunks_exact_mut(144).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.002).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                            for (i, byte) in blk[4..16].iter_mut().enumerate() {
                                *byte = ((i * 11 + r * 5 + b * 3) & 0x3F) as u8;
                            }
                            for (i, byte) in blk[16..144].iter_mut().enumerate() {
                                *byte = ((i * 23 + r * 7 + b * 11) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q5_K => {
                        for (b, blk) in row.chunks_exact_mut(176).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.0015).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.022).to_le_bytes());
                            for (i, byte) in blk[4..16].iter_mut().enumerate() {
                                *byte = ((i * 7 + r * 9 + b * 5) & 0x3F) as u8;
                            }
                            for (i, byte) in blk[16..176].iter_mut().enumerate() {
                                *byte = ((i * 19 + r * 11 + b * 7) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q6_K => {
                        for (b, blk) in row.chunks_exact_mut(210).enumerate() {
                            for (i, byte) in blk[0..192].iter_mut().enumerate() {
                                *byte = ((i * 17 + r * 9 + b * 5) & 0xFF) as u8;
                            }
                            for (i, byte) in blk[192..208].iter_mut().enumerate() {
                                *byte = (((i as i8) - 8) ^ ((r + b) as i8 & 3)) as u8;
                            }
                            blk[208..210].copy_from_slice(&f32_to_f16(0.001).to_le_bytes());
                        }
                    }
                    GgmlType::IQ4_NL => {
                        for (b, blk) in row.chunks_exact_mut(18).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.002).to_le_bytes());
                            for (i, byte) in blk[2..18].iter_mut().enumerate() {
                                *byte = ((i * 31 + r * 13 + b * 7) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q5_0 => {
                        for (b, blk) in row.chunks_exact_mut(22).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.012).to_le_bytes());
                            let qh = ((r as u32).wrapping_mul(0x1020_3041)
                                ^ (b as u32).wrapping_mul(0x55AA_33CC))
                            .to_le_bytes();
                            blk[2..6].copy_from_slice(&qh);
                            for (i, byte) in blk[6..22].iter_mut().enumerate() {
                                *byte = ((i * 29 + r * 17 + b * 5) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q5_1 => {
                        for (b, blk) in row.chunks_exact_mut(24).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.011).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(-0.15).to_le_bytes());
                            let qh = ((r as u32).wrapping_mul(0x2468_ACE1)
                                ^ (b as u32).wrapping_mul(0x9933_66AA))
                            .to_le_bytes();
                            blk[4..8].copy_from_slice(&qh);
                            for (i, byte) in blk[8..24].iter_mut().enumerate() {
                                *byte = ((i * 37 + r * 11 + b * 13) & 0xFF) as u8;
                            }
                        }
                    }
                    GgmlType::Q2_K => {
                        for (b, blk) in row.chunks_exact_mut(84).enumerate() {
                            for (i, byte) in blk[0..16].iter_mut().enumerate() {
                                *byte = ((i * 13 + r * 7 + b * 5) & 0xFF) as u8;
                            }
                            for (i, byte) in blk[16..80].iter_mut().enumerate() {
                                *byte = ((i * 29 + r * 19 + b * 3) & 0xFF) as u8;
                            }
                            blk[80..82].copy_from_slice(&f32_to_f16(0.008).to_le_bytes());
                            blk[82..84].copy_from_slice(&f32_to_f16(0.012).to_le_bytes());
                        }
                    }
                    GgmlType::Q3_K => {
                        for (b, blk) in row.chunks_exact_mut(110).enumerate() {
                            for (i, byte) in blk[0..32].iter_mut().enumerate() {
                                *byte = ((i * 41 + r * 23 + b * 11) & 0xFF) as u8;
                            }
                            for (i, byte) in blk[32..96].iter_mut().enumerate() {
                                *byte = ((i * 17 + r * 13 + b * 7) & 0xFF) as u8;
                            }
                            for (i, byte) in blk[96..108].iter_mut().enumerate() {
                                *byte = ((i * 31 + r * 5 + b * 19) & 0xFF) as u8;
                            }
                            blk[108..110].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                        }
                    }
                    GgmlType::IQ4_XS => {
                        for (b, blk) in row.chunks_exact_mut(136).enumerate() {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.0012).to_le_bytes());
                            let sh = ((r * 0x1357 + b * 0x2468) & 0xFFFF) as u16;
                            blk[2..4].copy_from_slice(&sh.to_le_bytes());
                            for (i, byte) in blk[4..8].iter_mut().enumerate() {
                                *byte = ((i * 37 + r * 11 + b * 7) & 0xFF) as u8;
                            }
                            for (i, byte) in blk[8..136].iter_mut().enumerate() {
                                *byte = ((i * 23 + r * 17 + b * 13) & 0xFF) as u8;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let mut cpu_out = vec![0.0f32; n_rows];
            let mut vk_out = vec![0.0f32; n_rows];
            cpu.matvec(&weights, ty, n_rows, n_cols, &x, &mut cpu_out).unwrap();
            vk.matvec(&weights, ty, n_rows, n_cols, &x, &mut vk_out)
                .unwrap_or_else(|e| panic!("Vulkan matvec failed for {ty:?}: {e}"));
            let max_rel = cpu_out
                .iter()
                .zip(vk_out.iter())
                .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
                .fold(0.0f32, f32::max);
            assert!(
                max_rel < 2e-3,
                "Vulkan SPIR-V matvec parity failed for {ty:?}: max_rel={max_rel:.6}"
            );
        }
    }

    #[test]
    fn cuda_paged_flash_attn_matches_contiguous_reference_on_live_gpu() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let seq_len = 73usize;
        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;

        let q: Vec<f32> = (0..seq_len * q_dim)
            .map(|i| ((i as f32) * 0.031).sin() * 0.4)
            .collect();
        let k: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i as f32) * 0.047).cos() * 0.4)
            .collect();
        let v: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i as f32) * 0.059).sin() * 0.4)
            .collect();

        // Scrambled non-contiguous physical block table across 5 pages (73 / 16 = 5).
        let block_table = [5u32, 1, 7, 2, 0];
        let (ref_out, paged_out) = cuda
            .test_paged_flash_attn_parity(
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len,
                &block_table,
                &q,
                &k,
                &v,
            )
            .expect("live CUDA paged FlashAttention test failed");

        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in ref_out.iter().zip(paged_out.iter()) {
            max_abs = max_abs.max((a - b).abs());
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            max_abs < 1e-3 && cosine > 0.9999,
            "Paged FlashAttention GPU mismatch: max_abs={max_abs:.6}, cosine={cosine:.6}"
        );
    }

    #[test]
    fn cuda_lowbit_all_13_quants_and_tc_prefill_match_cpu() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };
        let n_rows = 16usize;
        let n_cols = 256usize;
        let batch_prefill = 32usize;

        let x1: Vec<f32> = (0..n_cols)
            .map(|c| ((c as f32) * 0.043).sin() * 0.65)
            .collect();
        let x32: Vec<f32> = (0..batch_prefill * n_cols)
            .map(|i| ((i as f32) * 0.029).cos() * 0.25)
            .collect();

        let types = [
            GgmlType::Q4_1,
            GgmlType::MXFP4,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::TQ1_0,
            GgmlType::TQ2_0,
            GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
            GgmlType::IQ1_S,
            GgmlType::IQ1_M,
            GgmlType::IQ4_XS,
        ];

        for ty in types {
            assert!(
                cuda.supports_type(ty),
                "CudaAccelerator::supports_type({ty}) must be true"
            );
            let stride = row_byte_size(ty, n_cols).unwrap();
            let blk_bytes = ty.type_size() as usize;
            let mut weights = vec![0u8; n_rows * stride];
            for (r, row) in weights.chunks_exact_mut(stride).enumerate() {
                for (b, blk) in row.chunks_exact_mut(blk_bytes).enumerate() {
                    let seed = (r * 37 + b * 19) as u8;
                    for (i, byte) in blk.iter_mut().enumerate() {
                        *byte = (((i * 73 + 19) ^ ((seed as usize) * 13)) & 0xFF) as u8;
                    }
                    match ty {
                        GgmlType::Q4_1 => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.08 + r as f32 * 0.005).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(-0.15).to_le_bytes());
                        }
                        GgmlType::MXFP4 => {
                            blk[0] = (120 + ((r + b) % 4)) as u8;
                        }
                        GgmlType::Q2_K => {
                            blk[80..82].copy_from_slice(&f32_to_f16(0.006).to_le_bytes());
                            blk[82..84].copy_from_slice(&f32_to_f16(0.0025).to_le_bytes());
                        }
                        GgmlType::Q3_K => {
                            blk[108..110].copy_from_slice(&f32_to_f16(0.005).to_le_bytes());
                        }
                        GgmlType::TQ1_0 | GgmlType::TQ2_0 => {
                            let tail = blk.len() - 2;
                            blk[tail..].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
                        }
                        GgmlType::IQ2_XXS
                        | GgmlType::IQ2_XS
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::IQ1_S => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                        }
                        GgmlType::IQ1_M => {
                            blk[48..56].copy_from_slice(&[73, 0x02, 90, 0x03, 107, 0xC4, 124, 0x15]);
                        }
                        GgmlType::IQ4_XS => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.0008).to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
            }

            // 1. Decode MatVec (`batch_size = 1`).
            let mut gpu_y1 = vec![0.0f32; n_rows];
            cuda.matmul(&weights, ty, n_rows, n_cols, &x1, 1, &mut gpu_y1)
                .unwrap_or_else(|e| panic!("CUDA matvec failed for {ty}: {e}"));
            let mut max_rel1 = 0.0f32;
            for (r, &gy) in gpu_y1.iter().enumerate() {
                let row = &weights[r * stride..(r + 1) * stride];
                let cy = vec_dot_row(row, ty, &x1).unwrap();
                max_rel1 = max_rel1.max((cy - gy).abs() / cy.abs().max(gy.abs()).max(1.0));
            }
            assert!(
                max_rel1 < 2e-3,
                "CUDA low-bit matvec parity failed for {ty}: max_rel={max_rel1:.6}"
            );

            // 2. Tensor Core / Batched Prefill (`batch_size = 32`).
            let mut gpu_y32 = vec![0.0f32; batch_prefill * n_rows];
            cuda.matmul(
                &weights,
                ty,
                n_rows,
                n_cols,
                &x32,
                batch_prefill,
                &mut gpu_y32,
            )
            .unwrap_or_else(|e| panic!("CUDA prefill failed for {ty}: {e}"));
            let mut max_rel32 = 0.0f32;
            let mut dot32 = 0.0f64;
            let mut na32 = 0.0f64;
            let mut nb32 = 0.0f64;
            for bi in 0..batch_prefill {
                let xb = &x32[bi * n_cols..(bi + 1) * n_cols];
                for r in 0..n_rows {
                    let row = &weights[r * stride..(r + 1) * stride];
                    let cy = vec_dot_row(row, ty, xb).unwrap();
                    let gy = gpu_y32[bi * n_rows + r];
                    dot32 += (cy as f64) * (gy as f64);
                    na32 += (cy as f64) * (cy as f64);
                    nb32 += (gy as f64) * (gy as f64);
                    max_rel32 = max_rel32.max((cy - gy).abs() / cy.abs().max(gy.abs()).max(1.0));
                }
            }
            let cos32 = dot32 / (na32.sqrt() * nb32.sqrt()).max(1e-12);
            assert!(
                cos32 > 0.9998 && max_rel32 < 5e-3,
                "CUDA low-bit TC prefill parity failed for {ty}: cos={cos32:.6}, max_rel={max_rel32:.6}"
            );
        }
    }

    #[test]
    fn cuda_dp4a_and_wmma_quant_matrix_parity() {
        let Some(cuda) = CudaAccelerator::try_init() else {
            return;
        };

        fn fill_test_weights(ty: GgmlType, n_rows: usize, n_cols: usize) -> Vec<u8> {
            let stride = row_byte_size(ty, n_cols).unwrap();
            let blk_bytes = ty.type_size() as usize;
            let mut weights = vec![0u8; n_rows * stride];
            if ty == GgmlType::BF16 {
                for r in 0..n_rows {
                    let row = &mut weights[r * stride..(r + 1) * stride];
                    for c in 0..n_cols {
                        let v = ((r * 17 + c * 7) as f32 * 0.031).sin() * 0.15;
                        let bf = (v.to_bits() >> 16) as u16;
                        row[c * 2..c * 2 + 2].copy_from_slice(&bf.to_le_bytes());
                    }
                }
                return weights;
            }
            for (r, row) in weights.chunks_exact_mut(stride).enumerate() {
                for (b, blk) in row.chunks_exact_mut(blk_bytes).enumerate() {
                    let seed = (r * 41 + b * 23) as u8;
                    for (i, byte) in blk.iter_mut().enumerate() {
                        *byte = (((i * 67 + 29) ^ ((seed as usize) * 17)) & 0xFF) as u8;
                    }
                    match ty {
                        GgmlType::Q8_0 => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                        }
                        GgmlType::Q4_0 => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.03).to_le_bytes());
                        }
                        GgmlType::Q5_0 => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                        }
                        GgmlType::IQ4_NL => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                        }
                        GgmlType::Q4_K => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.008).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                        }
                        GgmlType::Q5_K => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.006).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.003).to_le_bytes());
                        }
                        GgmlType::Q6_K => {
                            blk[208..210].copy_from_slice(&f32_to_f16(0.0005).to_le_bytes());
                        }
                        GgmlType::IQ4_XS => {
                            blk[0..2].copy_from_slice(&f32_to_f16(0.0008).to_le_bytes());
                        }
                        GgmlType::MXFP4 => {
                            blk[0] = (120 + ((r + b) % 4)) as u8;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            weights
        }

        #[allow(clippy::too_many_arguments)]
        fn assert_matmul_parity(
            cuda: &CudaAccelerator,
            ty: GgmlType,
            n_rows: usize,
            n_cols: usize,
            batch_size: usize,
            min_cos: f64,
            max_rel_lim: f32,
            label: &str,
        ) {
            let weights = fill_test_weights(ty, n_rows, n_cols);
            let stride = row_byte_size(ty, n_cols).unwrap();
            let x: Vec<f32> = (0..batch_size * n_cols)
                .map(|i| ((i as f32) * 0.037).sin() * 0.6)
                .collect();
            let mut gpu_y = vec![0.0f32; batch_size * n_rows];
            cuda.matmul(&weights, ty, n_rows, n_cols, &x, batch_size, &mut gpu_y)
                .unwrap_or_else(|e| panic!("{label} failed for {ty}: {e}"));

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff2 = 0.0f64;
            let mut max_rel = 0.0f32;
            for bi in 0..batch_size {
                let xb = &x[bi * n_cols..(bi + 1) * n_cols];
                for r in 0..n_rows {
                    let row = &weights[r * stride..(r + 1) * stride];
                    let cy = vec_dot_row(row, ty, xb).unwrap();
                    let gy = gpu_y[bi * n_rows + r];
                    dot += (cy as f64) * (gy as f64);
                    na += (cy as f64) * (cy as f64);
                    nb += (gy as f64) * (gy as f64);
                    diff2 += ((cy - gy) as f64) * ((cy - gy) as f64);
                    max_rel = max_rel.max((cy - gy).abs() / cy.abs().max(gy.abs()).max(1.0));
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            let l2_rel = (diff2.sqrt() / na.sqrt().max(1e-12)) as f32;
            let mut q8_note = String::new();
            if batch_size == 1 && matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::IQ4_NL) {
                let x_q8 = QuantizedActivationQ8::from_f32_slice(&x).unwrap();
                let mut q_dot = 0.0f64;
                let mut q_na = 0.0f64;
                let mut q_nb = 0.0f64;
                let mut q_max = 0.0f32;
                for r in 0..n_rows {
                    let row = &weights[r * stride..(r + 1) * stride];
                    let qy = crate::quant::vec_dot_q8_activated(row, ty, &x_q8).unwrap();
                    let gy = gpu_y[r];
                    q_dot += (qy as f64) * (gy as f64);
                    q_na += (qy as f64) * (qy as f64);
                    q_nb += (gy as f64) * (gy as f64);
                    q_max = q_max.max((qy - gy).abs());
                }
                let q_cos = q_dot / (q_na.sqrt() * q_nb.sqrt()).max(1e-12);
                q8_note = format!(" | vs_cpu_q8: cos={q_cos:.6}, max_abs={q_max:.6}");
            }
            eprintln!("  [{label} {ty} {n_rows}x{n_cols} b={batch_size}] cos={cos:.6}, l2_rel={l2_rel:.6}, max_rel={max_rel:.6}{q8_note}");
            assert!(
                cos > min_cos && l2_rel < max_rel_lim,
                "{label} parity failed for {ty} ({n_rows}x{n_cols} b={batch_size}): cos={cos:.6}, l2_rel={l2_rel:.6}, max_rel={max_rel:.6}"
            );
        }

        // 1. Decode dp4a parity (256x1024 = 262,144 ops -> activates Q8_1 dp4a fast path)
        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::MXFP4,
        ] {
            assert_matmul_parity(&cuda, ty, 256, 1024, 1, 0.999, 0.025, "dp4a_decode");
        }

        // 2. 32-aligned (non-256) dp4a decode parity
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::IQ4_NL,
            GgmlType::MXFP4,
        ] {
            assert_matmul_parity(&cuda, ty, 256, 1056, 1, 0.999, 0.025, "dp4a_32aligned");
        }

        // 3. Tensor Core WMMA prefill parity across newly added dequantizers
        for ty in [
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::IQ4_NL,
            GgmlType::Q5_K,
            GgmlType::BF16,
        ] {
            assert_matmul_parity(&cuda, ty, 256, 1024, 16, 0.9998, 5e-3, "wmma_prefill");
        }
    }

    fn deterministic_quant_matrix(ty: GgmlType, n_rows: usize, n_cols: usize) -> Vec<u8> {
        let stride = row_byte_size(ty, n_cols).unwrap();
        let blk_bytes = ty.type_size() as usize;
        let mut weights = vec![0u8; n_rows * stride];
        for (r, row) in weights.chunks_exact_mut(stride).enumerate() {
            for (b, blk) in row.chunks_exact_mut(blk_bytes).enumerate() {
                let seed = (r * 43 + b * 29 + 7) as u8;
                for (i, byte) in blk.iter_mut().enumerate() {
                    *byte = (((i * 71 + 31) ^ ((seed as usize) * 19)) & 0xFF) as u8;
                }
                match ty {
                    GgmlType::Q8_0 => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
                    }
                    GgmlType::Q4_0 => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.03).to_le_bytes());
                    }
                    GgmlType::Q5_0 => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                    }
                    GgmlType::IQ4_NL => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                    }
                    GgmlType::Q4_K => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.008).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
                    }
                    GgmlType::Q5_K => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.006).to_le_bytes());
                        blk[2..4].copy_from_slice(&f32_to_f16(0.003).to_le_bytes());
                    }
                    GgmlType::Q6_K => {
                        blk[208..210].copy_from_slice(&f32_to_f16(0.0005).to_le_bytes());
                    }
                    GgmlType::IQ4_XS => {
                        blk[0..2].copy_from_slice(&f32_to_f16(0.0008).to_le_bytes());
                    }
                    GgmlType::MXFP4 => {
                        blk[0] = (120 + ((r + b) % 4)) as u8;
                    }
                    _ => unreachable!(),
                }
            }
        }
        weights
    }

    #[test]
    fn cpu_q8_activated_parity_all_supported_quants() {
        use crate::quant::{
            dot_iq4_nl_q8_scalar, dot_iq4_xs_q8_scalar, dot_mxfp4_q8_scalar, dot_q4_0_q8_scalar,
            dot_q4_k_q8_scalar, dot_q5_0_q8_scalar, dot_q5_k_q8_scalar, dot_q6_k_q8_scalar,
            dot_q8_0_q8_scalar, vec_dot_q8_activated,
        };

        let n_rows = 64usize;
        let n_cols = 512usize;
        let x: Vec<f32> = (0..n_cols)
            .map(|c| ((c as f32) * 0.041).sin() * 0.65)
            .collect();
        let x_q8 = QuantizedActivationQ8::from_f32_slice(&x).unwrap();

        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q5_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::MXFP4,
        ] {
            assert!(QuantizedActivationQ8::supports_q8_activated(ty, n_cols));
            let weights = deterministic_quant_matrix(ty, n_rows, n_cols);
            let stride = row_byte_size(ty, n_cols).unwrap();

            let mut dot_fp = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut diff2 = 0.0f64;
            let mut dot_sc = 0.0f64;
            let mut nsc = 0.0f64;
            let mut max_avx_vs_scalar = 0.0f32;

            for r in 0..n_rows {
                let row = &weights[r * stride..(r + 1) * stride];
                let fp = vec_dot_row(row, ty, &x).unwrap();
                let q8_v = vec_dot_q8_activated(row, ty, &x_q8).unwrap();
                let sc_v = match ty {
                    GgmlType::Q8_0 => dot_q8_0_q8_scalar(row, &x_q8),
                    GgmlType::Q4_0 => dot_q4_0_q8_scalar(row, &x_q8),
                    GgmlType::Q5_0 => dot_q5_0_q8_scalar(row, &x_q8),
                    GgmlType::Q4_K => dot_q4_k_q8_scalar(row, &x_q8),
                    GgmlType::Q5_K => dot_q5_k_q8_scalar(row, &x_q8),
                    GgmlType::Q6_K => dot_q6_k_q8_scalar(row, &x_q8),
                    GgmlType::IQ4_NL => dot_iq4_nl_q8_scalar(row, &x_q8),
                    GgmlType::IQ4_XS => dot_iq4_xs_q8_scalar(row, &x_q8),
                    GgmlType::MXFP4 => dot_mxfp4_q8_scalar(row, &x_q8),
                    _ => unreachable!(),
                };
                dot_fp += (fp as f64) * (q8_v as f64);
                na += (fp as f64) * (fp as f64);
                nb += (q8_v as f64) * (q8_v as f64);
                diff2 += ((fp - q8_v) as f64) * ((fp - q8_v) as f64);
                dot_sc += (sc_v as f64) * (q8_v as f64);
                nsc += (sc_v as f64) * (sc_v as f64);
                max_avx_vs_scalar = max_avx_vs_scalar.max((sc_v - q8_v).abs());
            }

            let cos_fp = dot_fp / (na.sqrt() * nb.sqrt()).max(1e-12);
            let l2_rel = (diff2.sqrt() / na.sqrt().max(1e-12)) as f32;
            let cos_sc = dot_sc / (nsc.sqrt() * nb.sqrt()).max(1e-12);
            eprintln!("  [cpu_q8 {ty}] cos_vs_fp32={cos_fp:.6}, l2_rel={l2_rel:.6}, cos_avx_vs_scalar={cos_sc:.6}, max_diff={max_avx_vs_scalar:.6}");
            assert!(
                cos_fp > 0.999 && l2_rel < 0.025,
                "CPU Q8 parity vs FP32 failed for {ty}: cos={cos_fp:.6}, l2_rel={l2_rel:.6}"
            );
            assert!(
                cos_sc > 0.99999 && max_avx_vs_scalar < 1e-3,
                "CPU Q8 AVX2 vs scalar mismatch for {ty}: cos={cos_sc:.6}, max_diff={max_avx_vs_scalar:.6}"
            );
        }
    }

    #[test]
    fn cpu_q8_batched_prefill_matches_fp32_reference() {
        let engine = ComputeEngine::new(ComputeConfig {
            use_gpu: false,
            ..ComputeConfig::default()
        });
        let n_rows = 128usize;
        let n_cols = 512usize; // >=512 cols & 65,536 ops -> triggers batched Q8 CPU prefill path!
        let batch_size = 4usize;
        let x: Vec<f32> = (0..batch_size * n_cols)
            .map(|i| ((i as f32) * 0.033).cos() * 0.5)
            .collect();

        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_XS,
            GgmlType::MXFP4,
        ] {
            let weights = deterministic_quant_matrix(ty, n_rows, n_cols);
            let stride = row_byte_size(ty, n_cols).unwrap();
            let mut out = vec![0.0f32; batch_size * n_rows];
            engine
                .matmul(&weights, ty, n_rows, n_cols, &x, batch_size, &mut out)
                .unwrap();

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for b in 0..batch_size {
                let xb = &x[b * n_cols..(b + 1) * n_cols];
                for r in 0..n_rows {
                    let row = &weights[r * stride..(r + 1) * stride];
                    let ref_y = vec_dot_row(row, ty, xb).unwrap();
                    let q8_y = out[b * n_rows + r];
                    dot += (ref_y as f64) * (q8_y as f64);
                    na += (ref_y as f64) * (ref_y as f64);
                    nb += (q8_y as f64) * (q8_y as f64);
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            eprintln!("  [cpu_q8_batch {ty}] cos={cos:.6}");
            assert!(cos > 0.999, "CPU Q8 batched prefill parity failed for {ty}: cos={cos:.6}");
        }
    }

    #[test]
    fn cuda_moe_topk_route_matches_cpu_reference() {
        let engine = ComputeEngine::new(ComputeConfig {
            use_gpu: true,
            ..ComputeConfig::default()
        });
        if !engine.has_cuda_gpu() {
            return;
        }
        for (n_experts, top_k, batch, gating_mode, norm_w, use_bias, wscale) in [
            (64usize, 8usize, 4usize, 0u32, true, false, 1.0f32),
            (128usize, 8usize, 3usize, 1u32, true, true, 1.75f32),
            (160usize, 6usize, 2usize, 0u32, false, false, 1.0f32),
        ] {
            let logits: Vec<f32> = (0..(batch * n_experts))
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.08)
                .collect();
            let bias: Option<Vec<f32>> = use_bias.then(|| {
                (0..n_experts)
                    .map(|e| (((e * 17 + 5) % 23) as f32 - 11.0) * 0.03)
                    .collect()
            });
            let (gpu_ids, gpu_weights) = engine
                .gpu_route_moe_topk(
                    &logits,
                    bias.as_deref(),
                    batch,
                    n_experts,
                    top_k,
                    gating_mode,
                    norm_w,
                    wscale,
                )
                .unwrap();

            let gating = if gating_mode == 1 {
                ExpertGatingFunc::Sigmoid
            } else {
                ExpertGatingFunc::Softmax
            };
            for b in 0..batch {
                let cpu_sel = route_top_k_ex(
                    &logits[b * n_experts..(b + 1) * n_experts],
                    bias.as_deref(),
                    top_k,
                    gating,
                    norm_w,
                    wscale,
                );
                for k in 0..top_k {
                    assert_eq!(
                        gpu_ids[b * top_k + k],
                        cpu_sel[k].expert_id,
                        "GPU Top-K id mismatch n_experts={n_experts} gm={gating_mode} b={b} k={k}"
                    );
                    let dw = (gpu_weights[b * top_k + k] - cpu_sel[k].weight).abs();
                    assert!(
                        dw < 1e-4,
                        "GPU Top-K weight mismatch n_experts={n_experts} gm={gating_mode} b={b} k={k}: dw={dw}"
                    );
                }
            }
        }
    }

    #[test]
    fn self_healing_vram_budget_does_not_permanently_collapse() {
        let gib = 1024 * 1024 * 1024;
        // Under sudden transient VRAM pressure (prev_budget 5 GiB, post-eviction 2 GiB cached,
        // 64 MiB free), the dynamic budget shrinks below prev_budget without collapsing permanently.
        let squeezed = compute_self_healing_vram_budget(2 * gib, 64 * 1024 * 1024, 5 * gib);
        assert!(
            (2 * gib..3 * gib).contains(&squeezed),
            "transient VRAM pressure should shrink budget below 5 GiB prev_budget: squeezed={squeezed}"
        );
        // Once another GPU workload exits and 4 GiB is free again while 1.5 GiB is cached,
        // the budget heals upward to free + cached minus safety reserve instead of staying stuck.
        let healed = compute_self_healing_vram_budget((3 * gib) / 2, 4 * gib, squeezed);
        assert!(
            healed > 5 * gib,
            "budget must recover upward after free VRAM rises instead of collapsing: healed={healed}"
        );
        assert_eq!(compute_self_healing_vram_budget(gib, 0, 3 * gib), 3 * gib);
    }

    #[test]
    fn tensor_parallel_layer_matches_single_rank_reference_for_tp2_and_tp4() {
        let hidden = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = hidden / n_heads; // 16
        let kv_dim = n_kv_heads * head_dim; // 32
        let ffn_dim = 128usize;

        let quant_mat_q8 = |rows: usize, cols: usize, seed: u32| -> Vec<u8> {
            let f = deterministic_f32_matrix(rows, cols, seed);
            let stride = row_byte_size(GgmlType::Q8_0, cols).unwrap();
            let mut out = vec![0u8; rows * stride];
            for r in 0..rows {
                quantize_f32_to_q8_0(
                    &f[r * cols..(r + 1) * cols],
                    &mut out[r * stride..(r + 1) * stride],
                )
                .unwrap();
            }
            out
        };

        let norm_ones = f32_slice_to_bytes(&vec![1.0f32; hidden]);
        let tensors: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
            ("blk.0.attn_norm.weight", vec![hidden as u64], GgmlType::F32, norm_ones.clone()),
            ("blk.0.attn_q.weight", vec![hidden as u64, hidden as u64], GgmlType::Q8_0, quant_mat_q8(hidden, hidden, 10)),
            ("blk.0.attn_k.weight", vec![hidden as u64, kv_dim as u64], GgmlType::Q8_0, quant_mat_q8(kv_dim, hidden, 11)),
            ("blk.0.attn_v.weight", vec![hidden as u64, kv_dim as u64], GgmlType::Q8_0, quant_mat_q8(kv_dim, hidden, 12)),
            ("blk.0.attn_output.weight", vec![hidden as u64, hidden as u64], GgmlType::Q8_0, quant_mat_q8(hidden, hidden, 13)),
            ("blk.0.ffn_norm.weight", vec![hidden as u64], GgmlType::F32, norm_ones),
            ("blk.0.ffn_gate.weight", vec![hidden as u64, ffn_dim as u64], GgmlType::Q8_0, quant_mat_q8(ffn_dim, hidden, 21)),
            ("blk.0.ffn_up.weight", vec![hidden as u64, ffn_dim as u64], GgmlType::Q8_0, quant_mat_q8(ffn_dim, hidden, 22)),
            ("blk.0.ffn_down.weight", vec![ffn_dim as u64, hidden as u64], GgmlType::Q8_0, quant_mat_q8(hidden, ffn_dim, 23)),
        ];
        let tensor_refs: Vec<(&str, &[u64], GgmlType, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, t, b)| (*n, d.as_slice(), *t, b.clone()))
            .collect();
        let bytes = build_gguf_bytes(
            "llama",
            &[
                ("llama.block_count", 1),
                ("llama.embedding_length", hidden as u32),
                ("llama.attention.head_count", n_heads as u32),
                ("llama.attention.head_count_kv", n_kv_heads as u32),
                ("llama.feed_forward_length", ffn_dim as u32),
            ],
            &[("llama.rope.freq_base", 10_000.0)],
            &tensor_refs,
        );
        let path = temp_gguf_path("tp_layer_parity");
        fs::write(&path, &bytes).unwrap();

        let index = Arc::new(GgufIndex::from_file(&path, &ParseOptions::default()).unwrap());
        let layout = Arc::new(ModelLayout::from_gguf(&index));
        let mut prefetcher =
            LayerPrefetcher::open(&path, &index, &layout, PrefetchConfig::default()).unwrap();
        let loaded = prefetcher.take_layer(0).unwrap();

        let run_for_tp = |tp_size: usize| -> (Vec<f32>, Vec<f32>) {
            let engine = ComputeEngine::new(ComputeConfig {
                use_gpu: false,
                tp_size,
                ..ComputeConfig::default()
            });
            assert_eq!(engine.tensor_parallel_size(), tp_size);
            let mut kv_single = KvCache::new(KvCacheConfig {
                n_layers: 1,
                n_kv_heads,
                head_dim,
                max_seq_len: 8,
                precision: KvCachePrecision::F32,
            })
            .unwrap();
            let mut scratch = TransformerScratch::for_arch(&layout.arch, 8);
            let mut h_tok: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.13).sin() * 0.7).collect();
            forward_layer(
                &engine,
                &index,
                &layout.arch,
                &loaded,
                0,
                &mut h_tok,
                &mut kv_single,
                None,
                &mut scratch,
            )
            .unwrap();

            let mut kv_batch = KvCache::new(KvCacheConfig {
                n_layers: 1,
                n_kv_heads,
                head_dim,
                max_seq_len: 8,
                precision: KvCachePrecision::F32,
            })
            .unwrap();
            let mut h_batch: Vec<f32> = (0..3 * hidden)
                .map(|i| ((i as f32) * 0.11).cos() * 0.6)
                .collect();
            forward_layer_batch(
                &engine,
                &index,
                &layout.arch,
                &loaded,
                0,
                3,
                &mut h_batch,
                &mut kv_batch,
                None,
                &mut scratch,
            )
            .unwrap();
            (h_tok, h_batch)
        };

        let (ref_tok, ref_batch) = run_for_tp(1);
        for tp in [2usize, 4usize] {
            let (tp_tok, tp_batch) = run_for_tp(tp);
            let diff_tok = ref_tok
                .iter()
                .zip(tp_tok.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let diff_batch = ref_batch
                .iter()
                .zip(tp_batch.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff_tok < 1e-4, "TP={tp} single-token parity diff={diff_tok}");
            assert!(diff_batch < 1e-4, "TP={tp} batched parity diff={diff_batch}");
        }

        prefetcher.release_layer(loaded, false).unwrap();
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn cuda_zero_copy_pinned_host_expert_bank_dma_parity() {
        let cuda = match CudaAccelerator::try_init_diagnostic() {
            Ok(c) => c,
            Err(e) if e.contains("load_cuda_library") || e.contains("cuInit") => return,
            Err(e) => panic!("CUDA driver present but PTX JIT init failed: {e}"),
        };

        let n_rows = 64usize;
        let n_cols = 512usize;
        let batch_size = 12usize;
        let stride = row_byte_size(GgmlType::Q4_K, n_cols).unwrap();
        let weight_bytes_len = n_rows * stride;

        let mut aligned = cipanion_io_streamer::AlignedBuffer::with_capacity_aligned(
            weight_bytes_len,
            cipanion_io_streamer::PAGE_ALIGN,
        );
        aligned.resize_len(weight_bytes_len);
        for r in 0..n_rows {
            let row = &mut aligned.as_mut_slice()[r * stride..(r + 1) * stride];
            for (b, blk) in row.chunks_exact_mut(144).enumerate() {
                blk[0..2].copy_from_slice(&f32_to_f16(0.02 + 0.001 * r as f32).to_le_bytes());
                blk[2..4].copy_from_slice(&f32_to_f16(0.01 + 0.0005 * b as f32).to_le_bytes());
                for (i, byte) in blk[4..16].iter_mut().enumerate() {
                    *byte = ((i * 17 + r * 9 + b * 5 + 11) & 0xFF) as u8;
                }
                for (i, byte) in blk[16..144].iter_mut().enumerate() {
                    *byte = ((i * 29 + r * 13 + b * 7) & 0xFF) as u8;
                }
            }
        }

        let x_batch: Vec<f32> = (0..batch_size * n_cols)
            .map(|i| (((i * 31) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let mut ref_out = vec![0.0f32; batch_size * n_rows];
        for b in 0..batch_size {
            let x = &x_batch[b * n_cols..(b + 1) * n_cols];
            for r in 0..n_rows {
                ref_out[b * n_rows + r] =
                    vec_dot_row(&aligned.as_slice()[r * stride..(r + 1) * stride], GgmlType::Q4_K, x)
                        .unwrap();
            }
        }

        let pinner = cuda.make_pinned_host_ram_pinner();
        let (ptr, cap) = (aligned.as_slice().as_ptr(), aligned.capacity());
        let guard = pinner(ptr, cap).expect("cuMemHostRegister should pin page-aligned DDR5 buffer");

        let stats_pinned = cuda.hpc_stats();
        assert_eq!(stats_pinned.pinned_host_bank_experts, 1);
        assert!(stats_pinned.pinned_host_bank_bytes >= weight_bytes_len);

        let mut gpu_out = vec![0.0f32; batch_size * n_rows];
        cuda.test_tc_quantized_matmul(
            aligned.as_slice(),
            GgmlType::Q4_K,
            n_rows,
            n_cols,
            &x_batch,
            batch_size,
            &mut gpu_out,
        )
        .unwrap();

        let max_diff = ref_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "Zero-copy DMA matmul parity diff={max_diff}");

        let stats_dma = cuda.hpc_stats();
        assert!(
            stats_dma.zero_copy_dma_hits >= 1,
            "expected zero_copy_dma_hits >= 1, got {}",
            stats_dma.zero_copy_dma_hits
        );
        assert!(
            stats_dma.zero_copy_dma_bytes >= weight_bytes_len as u64,
            "expected zero_copy_dma_bytes >= {}, got {}",
            weight_bytes_len,
            stats_dma.zero_copy_dma_bytes
        );

        drop(guard);
        let stats_unpinned = cuda.hpc_stats();
        assert_eq!(stats_unpinned.pinned_host_bank_experts, 0);
        assert_eq!(stats_unpinned.pinned_host_bank_bytes, 0);

        // Verify RAII drop safety if CudaAccelerator drops before PinnedHostRamGuard.
        let orphan_guard = pinner(ptr, cap).expect("re-pinning page-aligned buffer should succeed");
        drop(cuda);
        drop(orphan_guard);
    }
}
