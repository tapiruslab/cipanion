//! Zero-Dependency Dynamic AMD ROCm / HIP GPU Compute Backend (`amdhip64` + `hiprtc`).
//!
//! Dynamically probes AMD ROCm/HIP runtime libraries (`amdhip64.dll` / `amdhip64_6.dll` on Windows,
//! `libamdhip64.so` / `libamdhip64.so.6` / `libamdhip64.so.5` on Linux) and compiles all 13
//! quantized matrix-vector kernels + FlashAttention at runtime via `hiprtc` — with **zero**
//! compile-time ROCm SDK or external crate dependencies.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::Mutex;

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};

/// Complete HIP C++ kernel library compiled on-demand via `hiprtc` for AMD CDNA / RDNA GPUs.
///
/// Covers all 13 GGML quantization types (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`,
/// `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) plus GQA online-softmax
/// FlashAttention (`F32` & `F16` KV-cache). Uses 64-lane wavefront / shared-memory reductions.
pub const CIPANION_ROCM_HIP_SOURCE: &str = r#"
extern "C" {

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t em = h & 0x7FFFu;
    uint32_t bits;
    if (em < 0x0400u) {
        float sub = (float)em * 5.960464477539063e-8f;
        bits = __float_as_uint(sub);
    } else {
        bits = (em + 0x1C000u) << 13;
    }
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ float reduce_block64(float val) {
    __shared__ float smem[64];
    uint32_t tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    if (tid < 32) smem[tid] += smem[tid + 32];
    __syncthreads();
    if (tid < 16) smem[tid] += smem[tid + 16];
    __syncthreads();
    if (tid < 8)  smem[tid] += smem[tid + 8];
    __syncthreads();
    if (tid < 4)  smem[tid] += smem[tid + 4];
    __syncthreads();
    if (tid < 2)  smem[tid] += smem[tid + 2];
    __syncthreads();
    if (tid == 0) smem[0] += smem[1];
    __syncthreads();
    return smem[0];
}

__device__ __constant__ int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ void get_scale_min_k4(uint32_t j, const uint8_t* scales, uint32_t& sc, uint32_t& m) {
    if (j < 4u) {
        sc = scales[j] & 63u;
        m = scales[j + 4u] & 63u;
    } else {
        sc = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4);
        m = (scales[j + 4u] >> 4) | ((scales[j] >> 6) << 4);
    }
}

__global__ void cipanion_hip_matvec_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const float* wr = W + (uint64_t)row * (uint64_t)n_cols;
    float acc = 0.0f;
    for (uint32_t c = threadIdx.x; c < n_cols; c += 64u) {
        acc += wr[c] * X[c];
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_f16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const uint16_t* wr = W + (uint64_t)row * (uint64_t)n_cols;
    float acc = 0.0f;
    for (uint32_t c = threadIdx.x; c < n_cols; c += 64u) {
        acc += f16_bits_to_f32(wr[c]) * X[c];
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q8_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 34ull;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 34ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = X + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) s += (float)qs[j] * xb[j];
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q4_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 18ull;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 18ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        const float* xb = X + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint8_t qb = qs[j];
            s += (float)((int)(qb & 0x0Fu) - 8) * xb[j]
               + (float)((int)(qb >> 4) - 8) * xb[j + 16u];
        }
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q5_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 22ull;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 22ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        uint32_t qh = rd_u32(blk + 2);
        const uint8_t* qs = blk + 6;
        const float* xb = X + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint8_t qb = qs[j];
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            s += (float)((int)((qb & 0x0Fu) | xh0) - 16) * xb[j]
               + (float)((int)((qb >> 4) | xh1) - 16) * xb[j + 16u];
        }
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q5_1(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 24ull;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 24ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        float m = f16_bits_to_f32(rd_u16(blk + 2));
        uint32_t qh = rd_u32(blk + 4);
        const uint8_t* qs = blk + 8;
        const float* xb = X + (b << 5);
        float qs_sum = 0.0f;
        float xs_sum = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint8_t qb = qs[j];
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            float x0 = xb[j];
            float x1 = xb[j + 16u];
            qs_sum += (float)((qb & 0x0Fu) | xh0) * x0 + (float)((qb >> 4) | xh1) * x1;
            xs_sum += x0 + x1;
        }
        acc += d * qs_sum + m * xs_sum;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q2_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 84ull;
    uint32_t tid = threadIdx.x;
    uint32_t l = tid & 15u;
    uint32_t is_base = tid >> 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 84ull;
        float d = f16_bits_to_f32(rd_u16(blk + 80));
        float dmin = f16_bits_to_f32(rd_u16(blk + 82));
        const float* xb = X + (b << 8);
        for (uint32_t g = 0; g < 4u; ++g) {
            uint32_t is = g * 4u + is_base;
            uint8_t sc = blk[is];
            float dl = d * (float)(sc & 0x0Fu);
            float ml = dmin * (float)(sc >> 4);
            uint32_t n_half = is >> 3;
            uint32_t step = (is >> 1) & 3u;
            uint32_t half16 = is & 1u;
            uint8_t qb = blk[16u + n_half * 32u + half16 * 16u + l];
            float q2 = (float)((qb >> (step * 2u)) & 3u);
            acc += (dl * q2 - ml) * xb[is * 16u + l];
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q3_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 110ull;
    uint32_t tid = threadIdx.x;
    uint32_t l = tid & 15u;
    uint32_t is_base = tid >> 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 110ull;
        const uint8_t* hmask = blk;
        const uint8_t* qs = blk + 32;
        const uint8_t* scales = blk + 96;
        float d = f16_bits_to_f32(rd_u16(blk + 108));
        const float* xb = X + (b << 8);
        for (uint32_t g = 0; g < 4u; ++g) {
            uint32_t is = g * 4u + is_base;
            uint32_t n_half = is >> 3;
            uint32_t step = (is >> 1) & 3u;
            uint32_t half16 = is & 1u;
            uint32_t low4 = (scales[is & 7u] >> (n_half << 2)) & 0x0Fu;
            uint32_t hi2 = (scales[8u + (is & 3u)] >> ((is >> 2) << 1)) & 3u;
            float dl = d * (float)((int)(low4 | (hi2 << 4)) - 32);
            uint8_t qb = qs[n_half * 32u + half16 * 16u + l];
            uint8_t hm = hmask[half16 * 16u + l];
            uint32_t m_bit = 1u << (n_half * 4u + step);
            int q3 = (int)((qb >> (step * 2u)) & 3u) - ((hm & m_bit) != 0 ? 0 : 4);
            acc += dl * (float)q3 * xb[is * 16u + l];
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q4_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 144ull;
    uint32_t tid = threadIdx.x;
    uint32_t l = tid & 31u;
    uint32_t ch_half = tid >> 5;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 144ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        float dmin = f16_bits_to_f32(rd_u16(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = X + (b << 8);
        for (uint32_t g = 0; g < 2u; ++g) {
            uint32_t ch = g * 2u + ch_half;
            uint32_t sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2u, scales, sc1, m1);
            get_scale_min_k4(ch * 2u + 1u, scales, sc2, m2);
            uint8_t qb = qs[ch * 32u + l];
            acc += (d * (float)sc1 * (float)(qb & 0x0Fu) - dmin * (float)m1) * xb[ch * 64u + l]
                 + (d * (float)sc2 * (float)(qb >> 4) - dmin * (float)m2) * xb[ch * 64u + 32u + l];
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q5_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 176ull;
    uint32_t tid = threadIdx.x;
    uint32_t l = tid & 31u;
    uint32_t ch_half = tid >> 5;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 176ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        float dmin = f16_bits_to_f32(rd_u16(blk + 2));
        const uint8_t* scales = blk + 4;
        uint8_t qh_b = blk[16u + l];
        const uint8_t* qs = blk + 48;
        const float* xb = X + (b << 8);
        for (uint32_t g = 0; g < 2u; ++g) {
            uint32_t ch = g * 2u + ch_half;
            uint32_t sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2u, scales, sc1, m1);
            get_scale_min_k4(ch * 2u + 1u, scales, sc2, m2);
            uint8_t qb = qs[ch * 32u + l];
            uint32_t h1 = ((qh_b >> (2u * ch)) & 1u) << 4;
            uint32_t h2 = ((qh_b >> (2u * ch + 1u)) & 1u) << 4;
            acc += (d * (float)sc1 * (float)((qb & 0x0Fu) | h1) - dmin * (float)m1) * xb[ch * 64u + l]
                 + (d * (float)sc2 * (float)((qb >> 4) | h2) - dmin * (float)m2) * xb[ch * 64u + 32u + l];
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_q6_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 210ull;
    uint32_t tid = threadIdx.x;
    uint32_t l = tid & 31u;
    uint32_t half_idx = tid >> 5;
    uint32_t is = l >> 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 210ull;
        const uint8_t* ql_h = blk + half_idx * 64u;
        const uint8_t* qh_h = blk + 128u + half_idx * 32u;
        const int8_t* sc_h = (const int8_t*)(blk + 192u + half_idx * 8u);
        float d = f16_bits_to_f32(rd_u16(blk + 208));
        const float* yb = X + (b << 8) + half_idx * 128u;
        uint8_t qh_b = qh_h[l];
        uint8_t ql0 = ql_h[l];
        uint8_t ql1 = ql_h[l + 32u];
        int q1 = (int)((ql0 & 0x0Fu) | ((qh_b & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32;
        float s = (float)sc_h[is] * (float)q1 * yb[l]
                + (float)sc_h[is + 2u] * (float)q2 * yb[l + 32u]
                + (float)sc_h[is + 4u] * (float)q3 * yb[l + 64u]
                + (float)sc_h[is + 6u] * (float)q4 * yb[l + 96u];
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_iq4_nl(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 18ull;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 18ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        const float* xb = X + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint8_t qb = qs[j];
            s += (float)KVALUES_IQ4NL[qb & 0x0Fu] * xb[j]
               + (float)KVALUES_IQ4NL[qb >> 4] * xb[j + 16u];
        }
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[row] = total;
}

__global__ void cipanion_hip_matvec_iq4_xs(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols
) {
    uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 136ull;
    uint32_t tid = threadIdx.x;
    uint32_t j = tid & 15u;
    uint32_t ib_base = tid >> 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 136ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        uint16_t scales_h = rd_u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* xb = X + (b << 8);
        for (uint32_t g = 0; g < 2u; ++g) {
            uint32_t ib = g * 4u + ib_base;
            uint32_t ls = ((scales_l[ib >> 1] >> ((ib & 1u) << 2)) & 0x0Fu)
                        | (((scales_h >> (ib << 1)) & 3u) << 4);
            float dl = d * (float)((int)ls - 32);
            uint8_t qb = qs[ib * 16u + j];
            acc += dl * ((float)KVALUES_IQ4NL[qb & 0x0Fu] * xb[ib * 32u + j]
                       + (float)KVALUES_IQ4NL[qb >> 4] * xb[ib * 32u + 16u + j]);
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[row] = total;
}

__global__ void cipanion_hip_flash_attn_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ OUT,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t start_t,
    uint32_t attend_len,
    float scale,
    float softcap
) {
    uint32_t head = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (head >= n_heads || head_dim > 256u) return;
    uint32_t kv_h = (head * n_kv_heads) / n_heads;
    uint32_t kv_stride = n_kv_heads * head_dim;
    const float* q_ptr = Q + (uint64_t)head * (uint64_t)head_dim;
    float q_reg[4];
    float acc[4];
    uint32_t n_iters = (head_dim + 63u) >> 6;
    for (uint32_t j = 0; j < n_iters; ++j) {
        uint32_t d = tid + j * 64u;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    for (uint32_t t = start_t; t < attend_len; ++t) {
        uint64_t off = (uint64_t)t * (uint64_t)kv_stride + (uint64_t)kv_h * (uint64_t)head_dim;
        const float* k_ptr = K + off;
        const float* v_ptr = V + off;
        float partial = 0.0f;
        for (uint32_t j = 0; j < n_iters; ++j) {
            uint32_t d = tid + j * 64u;
            if (d < head_dim) partial += q_reg[j] * k_ptr[d];
        }
        float score = reduce_block64(partial) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i < -1e29f) ? 0.0f : expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;
        for (uint32_t j = 0; j < n_iters; ++j) {
            uint32_t d = tid + j * 64u;
            if (d < head_dim) acc[j] = acc[j] * alpha + beta * v_ptr[d];
        }
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* o_ptr = OUT + (uint64_t)head * (uint64_t)head_dim;
    for (uint32_t j = 0; j < n_iters; ++j) {
        uint32_t d = tid + j * 64u;
        if (d < head_dim) o_ptr[d] = acc[j] * inv_l;
    }
}

__global__ void cipanion_hip_flash_attn_f16(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    float* __restrict__ OUT,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t start_t,
    uint32_t attend_len,
    float scale,
    float softcap
) {
    uint32_t head = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (head >= n_heads || head_dim > 256u) return;
    uint32_t kv_h = (head * n_kv_heads) / n_heads;
    uint32_t kv_stride = n_kv_heads * head_dim;
    const float* q_ptr = Q + (uint64_t)head * (uint64_t)head_dim;
    float q_reg[4];
    float acc[4];
    uint32_t n_iters = (head_dim + 63u) >> 6;
    for (uint32_t j = 0; j < n_iters; ++j) {
        uint32_t d = tid + j * 64u;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }
    float m_i = -1e30f;
    float l_i = 0.0f;
    for (uint32_t t = start_t; t < attend_len; ++t) {
        uint64_t off = (uint64_t)t * (uint64_t)kv_stride + (uint64_t)kv_h * (uint64_t)head_dim;
        const uint16_t* k_ptr = K + off;
        const uint16_t* v_ptr = V + off;
        float partial = 0.0f;
        for (uint32_t j = 0; j < n_iters; ++j) {
            uint32_t d = tid + j * 64u;
            if (d < head_dim) partial += q_reg[j] * f16_bits_to_f32(k_ptr[d]);
        }
        float score = reduce_block64(partial) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i < -1e29f) ? 0.0f : expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;
        for (uint32_t j = 0; j < n_iters; ++j) {
            uint32_t d = tid + j * 64u;
            if (d < head_dim) acc[j] = acc[j] * alpha + beta * f16_bits_to_f32(v_ptr[d]);
        }
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* o_ptr = OUT + (uint64_t)head * (uint64_t)head_dim;
    for (uint32_t j = 0; j < n_iters; ++j) {
        uint32_t d = tid + j * 64u;
        if (d < head_dim) o_ptr[d] = acc[j] * inv_l;
    }
}

__global__ void cipanion_hip_matmul_f32(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    const float* wr = W + (uint64_t)row * (uint64_t)n_cols;
    const float* xb = X + (uint64_t)b_idx * (uint64_t)n_cols;
    float acc = 0.0f;
    for (uint32_t c = threadIdx.x; c < n_cols; c += 64u) acc += wr[c] * xb[c];
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_matmul_f16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    const uint16_t* wr = W + (uint64_t)row * (uint64_t)n_cols;
    const float* xb = X + (uint64_t)b_idx * (uint64_t)n_cols;
    float acc = 0.0f;
    for (uint32_t c = threadIdx.x; c < n_cols; c += 64u) acc += f16_bits_to_f32(wr[c]) * xb[c];
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_matmul_q8_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 34ull;
    const float* x_mat = X + (uint64_t)b_idx * (uint64_t)n_cols;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 34ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = x_mat + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) s += (float)qs[j] * xb[j];
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_matmul_q4_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    uint32_t nb = n_cols >> 5;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 18ull;
    const float* x_mat = X + (uint64_t)b_idx * (uint64_t)n_cols;
    float acc = 0.0f;
    for (uint32_t b = threadIdx.x; b < nb; b += 64u) {
        const uint8_t* blk = wr + (uint64_t)b * 18ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        const uint8_t* qs = blk + 2;
        const float* xb = x_mat + (b << 5);
        float s = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint8_t qb = qs[j];
            s += (float)((int)(qb & 0x0Fu) - 8) * xb[j]
               + (float)((int)(qb >> 4) - 8) * xb[j + 16u];
        }
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (threadIdx.x == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_matmul_q4_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 144ull;
    const float* x_mat = X + (uint64_t)b_idx * (uint64_t)n_cols;
    uint32_t tid = threadIdx.x;
    uint32_t l = tid & 31u;
    uint32_t ch_half = tid >> 5;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 144ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        float dmin = f16_bits_to_f32(rd_u16(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x_mat + (b << 8);
        for (uint32_t g = 0; g < 2u; ++g) {
            uint32_t ch = g * 2u + ch_half;
            uint32_t sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2u, scales, sc1, m1);
            get_scale_min_k4(ch * 2u + 1u, scales, sc2, m2);
            uint8_t qb = qs[ch * 32u + l];
            acc += (d * (float)sc1 * (float)(qb & 0x0Fu) - dmin * (float)m1) * xb[ch * 64u + l]
                 + (d * (float)sc2 * (float)(qb >> 4) - dmin * (float)m2) * xb[ch * 64u + 32u + l];
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_matmul_q6_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 210ull;
    const float* x_mat = X + (uint64_t)b_idx * (uint64_t)n_cols;
    uint32_t tid = threadIdx.x;
    uint32_t half_idx = tid >> 5;
    uint32_t l = tid & 31u;
    uint32_t is = l >> 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 210ull;
        const uint8_t* ql_h = blk + half_idx * 64u;
        const uint8_t* qh_h = blk + 128u + half_idx * 32u;
        const int8_t* sc_h = (const int8_t*)(blk + 192u + half_idx * 8u);
        float d = f16_bits_to_f32(rd_u16(blk + 208));
        const float* yb = x_mat + (b << 8) + half_idx * 128u;
        uint8_t qh_b = qh_h[l];
        uint8_t ql0 = ql_h[l];
        uint8_t ql1 = ql_h[l + 32u];
        int q1 = (int)((ql0 & 0x0Fu) | ((qh_b & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0x0Fu) | (((qh_b >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4) | (((qh_b >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4) | (((qh_b >> 6) & 3u) << 4)) - 32;
        float s = (float)sc_h[is] * (float)q1 * yb[l]
                + (float)sc_h[is + 2u] * (float)q2 * yb[l + 32u]
                + (float)sc_h[is + 4u] * (float)q3 * yb[l + 64u]
                + (float)sc_h[is + 6u] * (float)q4 * yb[l + 96u];
        acc += s * d;
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_matmul_iq4_xs(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t batch_size
) {
    uint32_t row = blockIdx.x;
    uint32_t b_idx = blockIdx.y;
    if (row >= n_rows || b_idx >= batch_size) return;
    uint32_t nb = n_cols >> 8;
    const uint8_t* wr = W + (uint64_t)row * (uint64_t)nb * 136ull;
    const float* x_mat = X + (uint64_t)b_idx * (uint64_t)n_cols;
    uint32_t tid = threadIdx.x;
    uint32_t j = tid & 15u;
    uint32_t ib_base = tid >> 4;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wr + (uint64_t)b * 136ull;
        float d = f16_bits_to_f32(rd_u16(blk));
        uint16_t scales_h = rd_u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* xb = x_mat + (b << 8);
        for (uint32_t g = 0; g < 2u; ++g) {
            uint32_t ib = g * 4u + ib_base;
            uint32_t ls = ((scales_l[ib >> 1] >> ((ib & 1u) << 2)) & 0x0Fu)
                        | (((scales_h >> (ib << 1)) & 3u) << 4);
            float dl = d * (float)((int)ls - 32);
            uint8_t qb = qs[ib * 16u + j];
            acc += dl * ((float)KVALUES_IQ4NL[qb & 0x0Fu] * xb[ib * 32u + j]
                       + (float)KVALUES_IQ4NL[qb >> 4] * xb[ib * 32u + 16u + j]);
        }
    }
    float total = reduce_block64(acc);
    if (tid == 0) Y[(uint64_t)b_idx * (uint64_t)n_rows + (uint64_t)row] = total;
}

__global__ void cipanion_hip_rms_norm_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ OUT,
    uint32_t dim,
    float eps
) {
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float* xr = X + (uint64_t)row * (uint64_t)dim;
    float* yr = OUT + (uint64_t)row * (uint64_t)dim;
    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += 64u) ss += xr[i] * xr[i];
    float total = reduce_block64(ss);
    float inv = rsqrtf(total / (float)dim + eps);
    for (uint32_t i = tid; i < dim; i += 64u) yr[i] = xr[i] * inv * W[i];
}

__global__ void cipanion_hip_silu_mul_f32(
    const float* __restrict__ GATE,
    const float* __restrict__ UP,
    float* __restrict__ OUT,
    uint32_t n
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = GATE[idx];
    OUT[idx] = (g / (1.0f + expf(-g))) * UP[idx];
}

__global__ void cipanion_hip_rope_f32(
    float* __restrict__ QK,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t pos,
    float theta
) {
    uint32_t h = blockIdx.y;
    uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t half_d = head_dim >> 1;
    if (h >= n_heads || pair >= half_d) return;
    float freq = powf(theta, -(float)(pair * 2u) / (float)head_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    uint64_t base = (uint64_t)h * (uint64_t)head_dim;
    float x0 = QK[base + pair];
    float x1 = QK[base + pair + half_d];
    QK[base + pair] = x0 * c - x1 * s;
    QK[base + pair + half_d] = x0 * s + x1 * c;
}

__global__ void cipanion_hip_add_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ OUT,
    uint32_t n
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    OUT[idx] = A[idx] + B[idx];
}

} // extern "C"
"#;

/// Discovered AMD ROCm / HIP GPU device metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmDeviceInfo {
    pub device_index: u32,
    pub device_name: String,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub runtime_version: i32,
    pub hiprtc_ready: bool,
}

type HipError = c_int;
type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipStream = *mut c_void;
type HiprtcProgram = *mut c_void;

const HIP_SUCCESS: HipError = 0;
const HIP_MEMCPY_H2D: c_int = 1;
const HIP_MEMCPY_D2H: c_int = 2;

#[allow(non_snake_case)]
struct HipFns {
    hipSetDevice: unsafe extern "C" fn(c_int) -> HipError,
    hipMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    hipFree: unsafe extern "C" fn(*mut c_void) -> HipError,
    hipMemcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    hipDeviceSynchronize: unsafe extern "C" fn() -> HipError,
    hipModuleUnload: unsafe extern "C" fn(HipModule) -> HipError,
    hipModuleLaunchKernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
}

struct RocmState {
    d_x: *mut c_void,
    d_x_cap: usize,
    d_y: *mut c_void,
    d_y_cap: usize,
    weight_cache: HashMap<(usize, u128), *mut c_void>,
    cached_weight_bytes: usize,
}

/// Dynamic AMD ROCm/HIP GPU accelerator with persistent VRAM weight cache and `hiprtc` JIT kernels.
pub struct RocmAccelerator {
    info: RocmDeviceInfo,
    fns: HipFns,
    module: HipModule,
    fn_f32: HipFunction,
    fn_f16: HipFunction,
    fn_q8_0: HipFunction,
    fn_q4_0: HipFunction,
    fn_q5_0: HipFunction,
    fn_q5_1: HipFunction,
    fn_q2_k: HipFunction,
    fn_q3_k: HipFunction,
    fn_q4_k: HipFunction,
    fn_q5_k: HipFunction,
    fn_q6_k: HipFunction,
    fn_iq4_nl: HipFunction,
    fn_iq4_xs: HipFunction,
    fn_matmul_f32: Option<HipFunction>,
    fn_matmul_f16: Option<HipFunction>,
    fn_matmul_q8_0: Option<HipFunction>,
    fn_matmul_q4_0: Option<HipFunction>,
    fn_matmul_q4_k: Option<HipFunction>,
    fn_matmul_q6_k: Option<HipFunction>,
    fn_matmul_iq4_xs: Option<HipFunction>,
    fn_flash_attn_f32: Option<HipFunction>,
    fn_flash_attn_f16: Option<HipFunction>,
    state: Mutex<RocmState>,
}

// SAFETY: All HIP state & mutable scratch buffers are serialized behind `Mutex<RocmState>`.
unsafe impl Send for RocmAccelerator {}
unsafe impl Sync for RocmAccelerator {}

impl Drop for RocmAccelerator {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            unsafe {
                let _ = (self.fns.hipSetDevice)(self.info.device_index as c_int);
                for (_, ptr) in st.weight_cache.drain() {
                    if !ptr.is_null() {
                        let _ = (self.fns.hipFree)(ptr);
                    }
                }
                if !st.d_x.is_null() {
                    let _ = (self.fns.hipFree)(st.d_x);
                }
                if !st.d_y.is_null() {
                    let _ = (self.fns.hipFree)(st.d_y);
                }
                if !self.module.is_null() {
                    let _ = (self.fns.hipModuleUnload)(self.module);
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
unsafe fn open_shared_lib(candidates: &[&[u8]]) -> Option<*mut c_void> {
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
    }
    for name in candidates {
        let h = unsafe { LoadLibraryA(name.as_ptr()) };
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

#[cfg(target_os = "windows")]
unsafe fn load_sym(lib: *mut c_void, sym: &[u8]) -> *mut c_void {
    unsafe extern "system" {
        fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
    }
    unsafe { GetProcAddress(lib, sym.as_ptr()) }
}

#[cfg(target_os = "linux")]
unsafe fn open_shared_lib(candidates: &[&[u8]]) -> Option<*mut c_void> {
    const RTLD_NOW: c_int = 2;
    unsafe extern "C" {
        fn dlopen(filename: *const u8, flags: c_int) -> *mut c_void;
    }
    for name in candidates {
        let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if !h.is_null() {
            return Some(h);
        }
    }
    None
}

#[cfg(target_os = "linux")]
unsafe fn load_sym(lib: *mut c_void, sym: &[u8]) -> *mut c_void {
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    }
    unsafe { dlsym(lib, sym.as_ptr()) }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
unsafe fn open_shared_lib(_candidates: &[&[u8]]) -> Option<*mut c_void> {
    None
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
unsafe fn load_sym(_lib: *mut c_void, _sym: &[u8]) -> *mut c_void {
    std::ptr::null_mut()
}

fn hip_lib_candidates() -> &'static [&'static [u8]] {
    #[cfg(target_os = "windows")]
    {
        &[b"amdhip64_6.dll\0", b"amdhip64.dll\0"]
    }
    #[cfg(target_os = "linux")]
    {
        &[b"libamdhip64.so.6\0", b"libamdhip64.so.5\0", b"libamdhip64.so\0"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &[]
    }
}

fn hiprtc_lib_candidates() -> &'static [&'static [u8]] {
    #[cfg(target_os = "windows")]
    {
        &[b"hiprtc0600.dll\0", b"hiprtc0507.dll\0", b"hiprtc.dll\0"]
    }
    #[cfg(target_os = "linux")]
    {
        &[b"libhiprtc.so.6\0", b"libhiprtc.so.5\0", b"libhiprtc.so\0"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &[]
    }
}

#[inline]
fn fingerprint_bytes(bytes: &[u8]) -> u128 {
    let mut h0: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut h1: u64 = 0x1000_0000_01b3u64.wrapping_mul(bytes.len() as u64 + 1);
    let step = (bytes.len() / 64).max(1);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i] as u64;
        h0 = (h0 ^ b).wrapping_mul(0x1000_0000_01b3);
        h1 = (h1.rotate_left(7) ^ b).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        i += step;
    }
    if let Some(&last) = bytes.last() {
        h0 ^= (last as u64) << 17;
    }
    ((h1 as u128) << 64) | (h0 as u128)
}

impl RocmAccelerator {
    /// Probes whether an AMD ROCm/HIP GPU is present without compiling kernels.
    pub fn probe() -> Option<RocmDeviceInfo> {
        unsafe {
            let lib = open_shared_lib(hip_lib_candidates())?;
            let p_count = load_sym(lib, b"hipGetDeviceCount\0");
            let p_set = load_sym(lib, b"hipSetDevice\0");
            let p_mem = load_sym(lib, b"hipMemGetInfo\0");
            let p_name = load_sym(lib, b"hipDeviceGetName\0");
            let p_ver = load_sym(lib, b"hipRuntimeGetVersion\0");
            if p_count.is_null() || p_set.is_null() || p_mem.is_null() {
                return None;
            }
            let hip_get_device_count: unsafe extern "C" fn(*mut c_int) -> HipError =
                std::mem::transmute(p_count);
            let hip_set_device: unsafe extern "C" fn(c_int) -> HipError =
                std::mem::transmute(p_set);
            let hip_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> HipError =
                std::mem::transmute(p_mem);

            let mut count: c_int = 0;
            if hip_get_device_count(&mut count) != HIP_SUCCESS || count <= 0 {
                return None;
            }
            if hip_set_device(0) != HIP_SUCCESS {
                return None;
            }
            let mut free_b: usize = 0;
            let mut total_b: usize = 0;
            if hip_mem_get_info(&mut free_b, &mut total_b) != HIP_SUCCESS {
                return None;
            }
            let mut name_buf = [0u8; 256];
            let device_name = if !p_name.is_null() {
                let hip_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError =
                    std::mem::transmute(p_name);
                if hip_device_get_name(name_buf.as_mut_ptr() as *mut c_char, 255, 0) == HIP_SUCCESS {
                    CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "AMD ROCm HIP GPU".to_string()
                }
            } else {
                "AMD ROCm HIP GPU".to_string()
            };
            let mut runtime_version: c_int = 0;
            if !p_ver.is_null() {
                let hip_runtime_get_version: unsafe extern "C" fn(*mut c_int) -> HipError =
                    std::mem::transmute(p_ver);
                let _ = hip_runtime_get_version(&mut runtime_version);
            }
            let hiprtc_ready = open_shared_lib(hiprtc_lib_candidates()).is_some();
            Some(RocmDeviceInfo {
                device_index: 0,
                device_name,
                total_vram_bytes: total_b as u64,
                free_vram_bytes: free_b as u64,
                runtime_version,
                hiprtc_ready,
            })
        }
    }

    /// Initializes the native AMD ROCm/HIP accelerator and JIT-compiles all 13 quantized kernels via `hiprtc`.
    pub fn try_init() -> Option<Self> {
        let info = Self::probe()?;
        if !info.hiprtc_ready {
            return None;
        }
        unsafe {
            let hip_lib = open_shared_lib(hip_lib_candidates())?;
            let rtc_lib = open_shared_lib(hiprtc_lib_candidates())?;

            macro_rules! sym {
                ($lib:expr, $name:literal, $ty:ty) => {{
                    let p = load_sym($lib, $name);
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }

            let hip_set_device = sym!(hip_lib, b"hipSetDevice\0", unsafe extern "C" fn(c_int) -> HipError);
            let hip_malloc = sym!(hip_lib, b"hipMalloc\0", unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError);
            let hip_free = sym!(hip_lib, b"hipFree\0", unsafe extern "C" fn(*mut c_void) -> HipError);
            let hip_memcpy = sym!(hip_lib, b"hipMemcpy\0", unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError);
            let hip_sync = sym!(hip_lib, b"hipDeviceSynchronize\0", unsafe extern "C" fn() -> HipError);
            let hip_mod_load = sym!(hip_lib, b"hipModuleLoadData\0", unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipError);
            let hip_mod_unload = sym!(hip_lib, b"hipModuleUnload\0", unsafe extern "C" fn(HipModule) -> HipError);
            let hip_mod_get_fn = sym!(hip_lib, b"hipModuleGetFunction\0", unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError);
            let hip_launch = sym!(
                hip_lib,
                b"hipModuleLaunchKernel\0",
                unsafe extern "C" fn(
                    HipFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
                    c_uint, HipStream, *mut *mut c_void, *mut *mut c_void
                ) -> HipError
            );

            let rtc_create = sym!(
                rtc_lib,
                b"hiprtcCreateProgram\0",
                unsafe extern "C" fn(*mut HiprtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> HipError
            );
            let rtc_compile = sym!(
                rtc_lib,
                b"hiprtcCompileProgram\0",
                unsafe extern "C" fn(HiprtcProgram, c_int, *const *const c_char) -> HipError
            );
            let rtc_code_size = sym!(
                rtc_lib,
                b"hiprtcGetCodeSize\0",
                unsafe extern "C" fn(HiprtcProgram, *mut usize) -> HipError
            );
            let rtc_get_code = sym!(
                rtc_lib,
                b"hiprtcGetCode\0",
                unsafe extern "C" fn(HiprtcProgram, *mut c_char) -> HipError
            );
            let rtc_destroy = sym!(
                rtc_lib,
                b"hiprtcDestroyProgram\0",
                unsafe extern "C" fn(*mut HiprtcProgram) -> HipError
            );

            if hip_set_device(info.device_index as c_int) != HIP_SUCCESS {
                return None;
            }
            let src_c = std::ffi::CString::new(CIPANION_ROCM_HIP_SOURCE).ok()?;
            let mut prog: HiprtcProgram = std::ptr::null_mut();
            if rtc_create(
                &mut prog,
                src_c.as_ptr(),
                c"cipanion_rocm.hip".as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            ) != HIP_SUCCESS
            {
                return None;
            }
            let opt_o3 = c"-O3".as_ptr();
            let opts = [opt_o3];
            let compile_rc = rtc_compile(prog, opts.len() as c_int, opts.as_ptr());
            if compile_rc != HIP_SUCCESS {
                let _ = rtc_destroy(&mut prog);
                return None;
            }
            let mut code_size: usize = 0;
            if rtc_code_size(prog, &mut code_size) != HIP_SUCCESS || code_size == 0 {
                let _ = rtc_destroy(&mut prog);
                return None;
            }
            let mut code = vec![0u8; code_size];
            if rtc_get_code(prog, code.as_mut_ptr() as *mut c_char) != HIP_SUCCESS {
                let _ = rtc_destroy(&mut prog);
                return None;
            }
            let _ = rtc_destroy(&mut prog);

            let mut module: HipModule = std::ptr::null_mut();
            if hip_mod_load(&mut module, code.as_ptr() as *const c_void) != HIP_SUCCESS
                || module.is_null()
            {
                return None;
            }

            let get_fn = |name: &[u8]| -> Option<HipFunction> {
                let mut f: HipFunction = std::ptr::null_mut();
                if hip_mod_get_fn(&mut f, module, name.as_ptr() as *const c_char) == HIP_SUCCESS
                    && !f.is_null()
                {
                    Some(f)
                } else {
                    None
                }
            };

            let (
                Some(fn_f32),
                Some(fn_f16),
                Some(fn_q8_0),
                Some(fn_q4_0),
                Some(fn_q5_0),
                Some(fn_q5_1),
                Some(fn_q2_k),
                Some(fn_q3_k),
                Some(fn_q4_k),
                Some(fn_q5_k),
                Some(fn_q6_k),
                Some(fn_iq4_nl),
                Some(fn_iq4_xs),
            ) = (
                get_fn(b"cipanion_hip_matvec_f32\0"),
                get_fn(b"cipanion_hip_matvec_f16\0"),
                get_fn(b"cipanion_hip_matvec_q8_0\0"),
                get_fn(b"cipanion_hip_matvec_q4_0\0"),
                get_fn(b"cipanion_hip_matvec_q5_0\0"),
                get_fn(b"cipanion_hip_matvec_q5_1\0"),
                get_fn(b"cipanion_hip_matvec_q2_k\0"),
                get_fn(b"cipanion_hip_matvec_q3_k\0"),
                get_fn(b"cipanion_hip_matvec_q4_k\0"),
                get_fn(b"cipanion_hip_matvec_q5_k\0"),
                get_fn(b"cipanion_hip_matvec_q6_k\0"),
                get_fn(b"cipanion_hip_matvec_iq4_nl\0"),
                get_fn(b"cipanion_hip_matvec_iq4_xs\0"),
            )
            else {
                let _ = hip_mod_unload(module);
                return None;
            };

            Some(Self {
                info,
                fns: HipFns {
                    hipSetDevice: hip_set_device,
                    hipMalloc: hip_malloc,
                    hipFree: hip_free,
                    hipMemcpy: hip_memcpy,
                    hipDeviceSynchronize: hip_sync,
                    hipModuleUnload: hip_mod_unload,
                    hipModuleLaunchKernel: hip_launch,
                },
                module,
                fn_f32,
                fn_f16,
                fn_q8_0,
                fn_q4_0,
                fn_q5_0,
                fn_q5_1,
                fn_q2_k,
                fn_q3_k,
                fn_q4_k,
                fn_q5_k,
                fn_q6_k,
                fn_iq4_nl,
                fn_iq4_xs,
                fn_matmul_f32: get_fn(b"cipanion_hip_matmul_f32\0"),
                fn_matmul_f16: get_fn(b"cipanion_hip_matmul_f16\0"),
                fn_matmul_q8_0: get_fn(b"cipanion_hip_matmul_q8_0\0"),
                fn_matmul_q4_0: get_fn(b"cipanion_hip_matmul_q4_0\0"),
                fn_matmul_q4_k: get_fn(b"cipanion_hip_matmul_q4_k\0"),
                fn_matmul_q6_k: get_fn(b"cipanion_hip_matmul_q6_k\0"),
                fn_matmul_iq4_xs: get_fn(b"cipanion_hip_matmul_iq4_xs\0"),
                fn_flash_attn_f32: get_fn(b"cipanion_hip_flash_attn_f32\0"),
                fn_flash_attn_f16: get_fn(b"cipanion_hip_flash_attn_f16\0"),
                state: Mutex::new(RocmState {
                    d_x: std::ptr::null_mut(),
                    d_x_cap: 0,
                    d_y: std::ptr::null_mut(),
                    d_y_cap: 0,
                    weight_cache: HashMap::new(),
                    cached_weight_bytes: 0,
                }),
            })
        }
    }

    pub fn device_info(&self) -> &RocmDeviceInfo {
        &self.info
    }

    /// Returns `true` for all 13 GGML quantization types accelerated natively on AMD ROCm/HIP.
    pub const fn supports_type(&self, ty: GgmlType) -> bool {
        matches!(
            ty,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Q8_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q5_1
                | GgmlType::Q2_K
                | GgmlType::Q3_K
                | GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::IQ4_NL
                | GgmlType::IQ4_XS
        )
    }

    /// Executes `out = W * x` on AMD ROCm/HIP using cached device-resident weight buffers.
    pub fn matvec(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if !self.supports_type(weight_type) {
            return Err(ComputeError::UnsupportedQuantType(weight_type));
        }
        if x.len() != n_cols || out.len() != n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "RocmAccelerator::matvec",
                expected: n_rows,
                actual: out.len(),
            });
        }
        let func = match weight_type {
            GgmlType::F32 => self.fn_f32,
            GgmlType::F16 => self.fn_f16,
            GgmlType::Q8_0 => self.fn_q8_0,
            GgmlType::Q4_0 => self.fn_q4_0,
            GgmlType::Q5_0 => self.fn_q5_0,
            GgmlType::Q5_1 => self.fn_q5_1,
            GgmlType::Q2_K => self.fn_q2_k,
            GgmlType::Q3_K => self.fn_q3_k,
            GgmlType::Q4_K => self.fn_q4_k,
            GgmlType::Q5_K => self.fn_q5_k,
            GgmlType::Q6_K => self.fn_q6_k,
            GgmlType::IQ4_NL => self.fn_iq4_nl,
            GgmlType::IQ4_XS => self.fn_iq4_xs,
            other => return Err(ComputeError::UnsupportedQuantType(other)),
        };

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.hipSetDevice)(self.info.device_index as c_int) != HIP_SUCCESS {
                return Err(ComputeError::InvalidConfig("hipSetDevice failed"));
            }
            let x_bytes = std::mem::size_of_val(x);
            if st.d_x_cap < x_bytes {
                if !st.d_x.is_null() {
                    let _ = (self.fns.hipFree)(st.d_x);
                    st.d_x = std::ptr::null_mut();
                    st.d_x_cap = 0;
                }
                if (self.fns.hipMalloc)(&mut st.d_x, x_bytes) != HIP_SUCCESS {
                    return Err(ComputeError::InvalidConfig("hipMalloc d_x failed"));
                }
                st.d_x_cap = x_bytes;
            }
            let y_bytes = std::mem::size_of_val(out);
            if st.d_y_cap < y_bytes {
                if !st.d_y.is_null() {
                    let _ = (self.fns.hipFree)(st.d_y);
                    st.d_y = std::ptr::null_mut();
                    st.d_y_cap = 0;
                }
                if (self.fns.hipMalloc)(&mut st.d_y, y_bytes) != HIP_SUCCESS {
                    return Err(ComputeError::InvalidConfig("hipMalloc d_y failed"));
                }
                st.d_y_cap = y_bytes;
            }

            let key = (weight_bytes.len(), fingerprint_bytes(weight_bytes));
            let d_w = if let Some(&cached) = st.weight_cache.get(&key) {
                cached
            } else {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                if (self.fns.hipMalloc)(&mut ptr, weight_bytes.len().max(4)) != HIP_SUCCESS {
                    return Err(ComputeError::InvalidConfig("hipMalloc d_w failed"));
                }
                if (self.fns.hipMemcpy)(
                    ptr,
                    weight_bytes.as_ptr() as *const c_void,
                    weight_bytes.len(),
                    HIP_MEMCPY_H2D,
                ) != HIP_SUCCESS
                {
                    let _ = (self.fns.hipFree)(ptr);
                    return Err(ComputeError::InvalidConfig("hipMemcpy d_w H2D failed"));
                }
                st.weight_cache.insert(key, ptr);
                st.cached_weight_bytes = st.cached_weight_bytes.saturating_add(weight_bytes.len());
                ptr
            };

            if (self.fns.hipMemcpy)(
                st.d_x,
                x.as_ptr() as *const c_void,
                x_bytes,
                HIP_MEMCPY_H2D,
            ) != HIP_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("hipMemcpy d_x H2D failed"));
            }

            let mut a_w = d_w;
            let mut a_x = st.d_x;
            let mut a_y = st.d_y;
            let mut a_rows = n_rows as u32;
            let mut a_cols = n_cols as u32;
            let mut params: [*mut c_void; 5] = [
                (&mut a_w as *mut *mut c_void) as *mut c_void,
                (&mut a_x as *mut *mut c_void) as *mut c_void,
                (&mut a_y as *mut *mut c_void) as *mut c_void,
                (&mut a_rows as *mut u32) as *mut c_void,
                (&mut a_cols as *mut u32) as *mut c_void,
            ];
            if (self.fns.hipModuleLaunchKernel)(
                func,
                n_rows as c_uint,
                1,
                1,
                64,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != HIP_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("hipModuleLaunchKernel failed"));
            }
            if (self.fns.hipDeviceSynchronize)() != HIP_SUCCESS {
                return Err(ComputeError::InvalidConfig("hipDeviceSynchronize failed"));
            }
            if (self.fns.hipMemcpy)(
                out.as_mut_ptr() as *mut c_void,
                st.d_y,
                y_bytes,
                HIP_MEMCPY_D2H,
            ) != HIP_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("hipMemcpy d_y D2H failed"));
            }
        }
        Ok(())
    }

    /// Executes batched `Y = W * X^T` across `batch_size` vectors using native 2D HIP kernels
    /// (`blockIdx.x = row`, `blockIdx.y = batch_idx`) when available, or per-vector fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &self,
        weight_bytes: &[u8],
        weight_type: GgmlType,
        n_rows: usize,
        n_cols: usize,
        x_batch: &[f32],
        batch_size: usize,
        out_batch: &mut [f32],
    ) -> Result<()> {
        if batch_size == 0 {
            return Ok(());
        }
        if batch_size == 1 {
            return self.matvec(weight_bytes, weight_type, n_rows, n_cols, x_batch, out_batch);
        }
        if !self.supports_type(weight_type) {
            return Err(ComputeError::UnsupportedQuantType(weight_type));
        }
        if x_batch.len() != batch_size * n_cols || out_batch.len() != batch_size * n_rows {
            return Err(ComputeError::DimensionMismatch {
                context: "RocmAccelerator::matmul",
                expected: batch_size * n_rows,
                actual: out_batch.len(),
            });
        }
        let batched_fn = match weight_type {
            GgmlType::F32 => self.fn_matmul_f32,
            GgmlType::F16 => self.fn_matmul_f16,
            GgmlType::Q8_0 => self.fn_matmul_q8_0,
            GgmlType::Q4_0 => self.fn_matmul_q4_0,
            GgmlType::Q4_K => self.fn_matmul_q4_k,
            GgmlType::Q6_K => self.fn_matmul_q6_k,
            GgmlType::IQ4_XS => self.fn_matmul_iq4_xs,
            _ => None,
        };
        let Some(func) = batched_fn else {
            for b in 0..batch_size {
                let xb = &x_batch[b * n_cols..(b + 1) * n_cols];
                let ob = &mut out_batch[b * n_rows..(b + 1) * n_rows];
                self.matvec(weight_bytes, weight_type, n_rows, n_cols, xb, ob)?;
            }
            return Ok(());
        };

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.hipSetDevice)(self.info.device_index as c_int) != HIP_SUCCESS {
                return Err(ComputeError::InvalidConfig("hipSetDevice failed"));
            }
            let x_bytes = std::mem::size_of_val(x_batch);
            if st.d_x_cap < x_bytes {
                if !st.d_x.is_null() {
                    let _ = (self.fns.hipFree)(st.d_x);
                    st.d_x = std::ptr::null_mut();
                    st.d_x_cap = 0;
                }
                if (self.fns.hipMalloc)(&mut st.d_x, x_bytes) != HIP_SUCCESS {
                    return Err(ComputeError::InvalidConfig("hipMalloc d_x failed"));
                }
                st.d_x_cap = x_bytes;
            }
            let y_bytes = std::mem::size_of_val(out_batch);
            if st.d_y_cap < y_bytes {
                if !st.d_y.is_null() {
                    let _ = (self.fns.hipFree)(st.d_y);
                    st.d_y = std::ptr::null_mut();
                    st.d_y_cap = 0;
                }
                if (self.fns.hipMalloc)(&mut st.d_y, y_bytes) != HIP_SUCCESS {
                    return Err(ComputeError::InvalidConfig("hipMalloc d_y failed"));
                }
                st.d_y_cap = y_bytes;
            }

            let key = (weight_bytes.len(), fingerprint_bytes(weight_bytes));
            let d_w = if let Some(&cached) = st.weight_cache.get(&key) {
                cached
            } else {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                if (self.fns.hipMalloc)(&mut ptr, weight_bytes.len().max(4)) != HIP_SUCCESS {
                    return Err(ComputeError::InvalidConfig("hipMalloc d_w failed"));
                }
                if (self.fns.hipMemcpy)(
                    ptr,
                    weight_bytes.as_ptr() as *const c_void,
                    weight_bytes.len(),
                    HIP_MEMCPY_H2D,
                ) != HIP_SUCCESS
                {
                    let _ = (self.fns.hipFree)(ptr);
                    return Err(ComputeError::InvalidConfig("hipMemcpy d_w H2D failed"));
                }
                st.weight_cache.insert(key, ptr);
                st.cached_weight_bytes = st.cached_weight_bytes.saturating_add(weight_bytes.len());
                ptr
            };

            if (self.fns.hipMemcpy)(
                st.d_x,
                x_batch.as_ptr() as *const c_void,
                x_bytes,
                HIP_MEMCPY_H2D,
            ) != HIP_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("hipMemcpy x_batch H2D failed"));
            }

            let mut a_w = d_w;
            let mut a_x = st.d_x;
            let mut a_y = st.d_y;
            let mut a_rows = n_rows as u32;
            let mut a_cols = n_cols as u32;
            let mut a_batch = batch_size as u32;
            let mut params: [*mut c_void; 6] = [
                (&mut a_w as *mut *mut c_void) as *mut c_void,
                (&mut a_x as *mut *mut c_void) as *mut c_void,
                (&mut a_y as *mut *mut c_void) as *mut c_void,
                (&mut a_rows as *mut u32) as *mut c_void,
                (&mut a_cols as *mut u32) as *mut c_void,
                (&mut a_batch as *mut u32) as *mut c_void,
            ];
            if (self.fns.hipModuleLaunchKernel)(
                func,
                n_rows as c_uint,
                batch_size as c_uint,
                1,
                64,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != HIP_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("hipModuleLaunchKernel matmul failed"));
            }
            if (self.fns.hipDeviceSynchronize)() != HIP_SUCCESS {
                return Err(ComputeError::InvalidConfig("hipDeviceSynchronize failed"));
            }
            if (self.fns.hipMemcpy)(
                out_batch.as_mut_ptr() as *mut c_void,
                st.d_y,
                y_bytes,
                HIP_MEMCPY_D2H,
            ) != HIP_SUCCESS
            {
                return Err(ComputeError::InvalidConfig("hipMemcpy out_batch D2H failed"));
            }
        }
        Ok(())
    }

    /// Executes GQA Online-Softmax FlashAttention directly on AMD ROCm/HIP (`F32` or `F16` KV cache).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention(
        &self,
        is_f16: bool,
        q: &[f32],
        k_bytes: &[u8],
        v_bytes: &[u8],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_t: usize,
        attend_len: usize,
        scale: f32,
        logit_softcap: Option<f32>,
        out: &mut [f32],
    ) -> Result<()> {
        if head_dim == 0 || head_dim > 256 || n_heads == 0 || n_kv_heads == 0 {
            return Err(ComputeError::InvalidConfig(
                "RocmAccelerator::flash_attention invalid geometry",
            ));
        }
        if q.len() != n_heads * head_dim || out.len() != n_heads * head_dim {
            return Err(ComputeError::DimensionMismatch {
                context: "RocmAccelerator::flash_attention",
                expected: n_heads * head_dim,
                actual: out.len(),
            });
        }
        let func = if is_f16 {
            self.fn_flash_attn_f16
        } else {
            self.fn_flash_attn_f32
        }
        .ok_or(ComputeError::InvalidConfig(
            "ROCm FlashAttention kernel unavailable",
        ))?;

        let _guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe {
            if (self.fns.hipSetDevice)(self.info.device_index as c_int) != HIP_SUCCESS {
                return Err(ComputeError::InvalidConfig("hipSetDevice failed"));
            }
            let mut d_q: *mut c_void = std::ptr::null_mut();
            let mut d_k: *mut c_void = std::ptr::null_mut();
            let mut d_v: *mut c_void = std::ptr::null_mut();
            let mut d_o: *mut c_void = std::ptr::null_mut();
            let q_b = std::mem::size_of_val(q).max(16);
            let k_b = k_bytes.len().max(16);
            let v_b = v_bytes.len().max(16);
            let o_b = std::mem::size_of_val(out).max(16);

            let cleanup = |ptrs: [*mut c_void; 4]| {
                for p in ptrs {
                    if !p.is_null() {
                        let _ = (self.fns.hipFree)(p);
                    }
                }
            };
            if (self.fns.hipMalloc)(&mut d_q, q_b) != HIP_SUCCESS
                || (self.fns.hipMalloc)(&mut d_k, k_b) != HIP_SUCCESS
                || (self.fns.hipMalloc)(&mut d_v, v_b) != HIP_SUCCESS
                || (self.fns.hipMalloc)(&mut d_o, o_b) != HIP_SUCCESS
            {
                cleanup([d_q, d_k, d_v, d_o]);
                return Err(ComputeError::InvalidConfig("hipMalloc flash_attention failed"));
            }
            if (!q.is_empty()
                && (self.fns.hipMemcpy)(d_q, q.as_ptr() as *const c_void, std::mem::size_of_val(q), HIP_MEMCPY_H2D)
                    != HIP_SUCCESS)
                || (!k_bytes.is_empty()
                    && (self.fns.hipMemcpy)(d_k, k_bytes.as_ptr() as *const c_void, k_bytes.len(), HIP_MEMCPY_H2D)
                        != HIP_SUCCESS)
                || (!v_bytes.is_empty()
                    && (self.fns.hipMemcpy)(d_v, v_bytes.as_ptr() as *const c_void, v_bytes.len(), HIP_MEMCPY_H2D)
                        != HIP_SUCCESS)
            {
                cleanup([d_q, d_k, d_v, d_o]);
                return Err(ComputeError::InvalidConfig("hipMemcpy flash_attention H2D failed"));
            }

            let mut a_q = d_q;
            let mut a_k = d_k;
            let mut a_v = d_v;
            let mut a_o = d_o;
            let mut a_nh = n_heads as u32;
            let mut a_nkvh = n_kv_heads as u32;
            let mut a_hd = head_dim as u32;
            let mut a_st = start_t as u32;
            let mut a_att = attend_len as u32;
            let mut a_sc = scale;
            let mut a_cap = logit_softcap.unwrap_or(0.0);
            let mut params: [*mut c_void; 11] = [
                (&mut a_q as *mut *mut c_void) as *mut c_void,
                (&mut a_k as *mut *mut c_void) as *mut c_void,
                (&mut a_v as *mut *mut c_void) as *mut c_void,
                (&mut a_o as *mut *mut c_void) as *mut c_void,
                (&mut a_nh as *mut u32) as *mut c_void,
                (&mut a_nkvh as *mut u32) as *mut c_void,
                (&mut a_hd as *mut u32) as *mut c_void,
                (&mut a_st as *mut u32) as *mut c_void,
                (&mut a_att as *mut u32) as *mut c_void,
                (&mut a_sc as *mut f32) as *mut c_void,
                (&mut a_cap as *mut f32) as *mut c_void,
            ];
            let rc = (self.fns.hipModuleLaunchKernel)(
                func,
                n_heads as c_uint,
                1,
                1,
                64,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if rc != HIP_SUCCESS || (self.fns.hipDeviceSynchronize)() != HIP_SUCCESS {
                cleanup([d_q, d_k, d_v, d_o]);
                return Err(ComputeError::InvalidConfig("ROCm flash_attention launch failed"));
            }
            let copy_rc = (self.fns.hipMemcpy)(
                out.as_mut_ptr() as *mut c_void,
                d_o,
                std::mem::size_of_val(out),
                HIP_MEMCPY_D2H,
            );
            cleanup([d_q, d_k, d_v, d_o]);
            if copy_rc != HIP_SUCCESS {
                return Err(ComputeError::InvalidConfig("hipMemcpy flash_attention D2H failed"));
            }
        }
        Ok(())
    }

    /// Pre-warms a quantized weight matrix into the persistent ROCm VRAM buffer cache.
    pub fn prewarm_weight(&self, weight_bytes: &[u8]) -> Result<bool> {
        if weight_bytes.is_empty() {
            return Ok(false);
        }
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = (weight_bytes.len(), fingerprint_bytes(weight_bytes));
        if st.weight_cache.contains_key(&key) {
            return Ok(true);
        }
        unsafe {
            if (self.fns.hipSetDevice)(self.info.device_index as c_int) != HIP_SUCCESS {
                return Ok(false);
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            if (self.fns.hipMalloc)(&mut ptr, weight_bytes.len().max(4)) != HIP_SUCCESS {
                return Ok(false);
            }
            if (self.fns.hipMemcpy)(
                ptr,
                weight_bytes.as_ptr() as *const c_void,
                weight_bytes.len(),
                HIP_MEMCPY_H2D,
            ) != HIP_SUCCESS
            {
                let _ = (self.fns.hipFree)(ptr);
                return Ok(false);
            }
            st.weight_cache.insert(key, ptr);
            st.cached_weight_bytes = st.cached_weight_bytes.saturating_add(weight_bytes.len());
            Ok(true)
        }
    }

    /// Returns `(cached_tensor_count, cached_bytes)` currently resident in ROCm VRAM cache.
    pub fn weight_cache_stats(&self) -> (usize, usize) {
        let st = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (st.weight_cache.len(), st.cached_weight_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocm_hip_source_declares_all_13_quant_and_flash_attn_kernels() {
        for sym in [
            "cipanion_hip_matvec_f32",
            "cipanion_hip_matvec_f16",
            "cipanion_hip_matvec_q8_0",
            "cipanion_hip_matvec_q4_0",
            "cipanion_hip_matvec_q5_0",
            "cipanion_hip_matvec_q5_1",
            "cipanion_hip_matvec_q2_k",
            "cipanion_hip_matvec_q3_k",
            "cipanion_hip_matvec_q4_k",
            "cipanion_hip_matvec_q5_k",
            "cipanion_hip_matvec_q6_k",
            "cipanion_hip_matvec_iq4_nl",
            "cipanion_hip_matvec_iq4_xs",
            "cipanion_hip_flash_attn_f32",
            "cipanion_hip_flash_attn_f16",
            "cipanion_hip_matmul_f32",
            "cipanion_hip_matmul_f16",
            "cipanion_hip_matmul_q8_0",
            "cipanion_hip_matmul_q4_0",
            "cipanion_hip_matmul_q4_k",
            "cipanion_hip_matmul_q6_k",
            "cipanion_hip_matmul_iq4_xs",
            "cipanion_hip_rms_norm_f32",
            "cipanion_hip_silu_mul_f32",
            "cipanion_hip_rope_f32",
            "cipanion_hip_add_f32",
            "reduce_block64",
        ] {
            assert!(
                CIPANION_ROCM_HIP_SOURCE.contains(sym),
                "missing ROCm/HIP kernel symbol: {sym}"
            );
        }
        // Probe must safely return None or Some without panicking on any host.
        let _ = RocmAccelerator::probe();
    }
}
