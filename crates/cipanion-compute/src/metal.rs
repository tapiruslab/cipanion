//! Zero-dependency dynamic Apple Silicon Metal Compute Backend (`Metal.framework` + `objc_msgSend`).
//!
//! On macOS (Apple M1/M2/M3/M4 & Intel Macs with Metal), dynamically loads `Metal.framework` and
//! `libobjc.A.dylib` at runtime with **zero external Cargo crates and zero Xcode SDK build deps**,
//! compiles [`CIPANION_METAL_MSL`] natively on the Apple GPU, and executes quantized matrix-vector
//! & FlashAttention kernels directly on zero-copy Apple Unified Memory (`MTLResourceStorageModeShared`).

use cipanion_core::GgmlType;

use crate::error::{ComputeError, Result};

/// Embedded Apple Metal Shading Language (MSL 2.4+) compute kernel library supporting
/// portable 32-thread threadgroup-parallel quantized inference across all Metal GPUs
/// (Apple Silicon, Intel, AMD, and paravirtual devices with any SIMD width: 8/16/32/64).
pub const CIPANION_METAL_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MatvecParams {
    uint rows;
    uint cols;
};

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float reduce_tg32(threadgroup float* smem, uint tid, float val) {
#if __METAL_VERSION__ >= 210
    (void)smem;
    (void)tid;
    return simd_sum(val);
#else
    smem[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) smem[tid] += smem[tid + 16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8)  smem[tid] += smem[tid + 8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4)  smem[tid] += smem[tid + 4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2)  smem[tid] += smem[tid + 2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0] + smem[1];
#endif
}

kernel void cipanion_metal_matvec_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    device const float* wr = W + (ulong)row * (ulong)P.cols;
    float acc = 0.0f;
    for (uint c = tid; c < P.cols; c += 32) {
        acc = fma(wr[c], X[c], acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_f16(
    device const half* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    device const half* wr = W + (ulong)row * (ulong)P.cols;
    float acc = 0.0f;
    for (uint c = tid; c < P.cols; c += 32) {
        acc = fma(float(wr[c]), X[c], acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ8_0 {
    half d;
    int8_t qs[32];
};

kernel void cipanion_metal_matvec_q8_0(
    device const BlockQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ8_0* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float q = float(wr[b].qs[tid]);
        acc = fma(q * X[(b << 5) + tid], d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ4_0 {
    half d;
    uint8_t qs[16];
};

kernel void cipanion_metal_matvec_q4_0(
    device const BlockQ4_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ4_0* wr = W + (ulong)row * (ulong)nb;
    uint byte_idx = tid & 15;
    uint shift = (tid >> 4) << 2;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        int q = int((wr[b].qs[byte_idx] >> shift) & 0x0F) - 8;
        acc = fma(float(q) * X[(b << 5) + tid], d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_iq4_nl(
    device const BlockQ4_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ4_0* wr = W + (ulong)row * (ulong)nb;
    uint byte_idx = tid & 15;
    uint shift = (tid >> 4) << 2;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint nib = (wr[b].qs[byte_idx] >> shift) & 0x0F;
        acc = fma(float(KVALUES_IQ4NL[nib]) * X[(b << 5) + tid], d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

inline void get_scale_min_k4(uint j, device const uint8_t* scales, thread uint& sc, thread uint& m) {
    if (j < 4) {
        sc = uint(scales[j] & 63);
        m = uint(scales[j + 4] & 63);
    } else {
        sc = uint((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4));
        m = uint((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

struct BlockQ4_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

kernel void cipanion_metal_matvec_q4_k(
    device const BlockQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ4_K* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float dmin = float(wr[b].dmin);
        uint x_base = b << 8;
        for (uint ch = 0; ch < 4; ++ch) {
            uint sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2, wr[b].scales, sc1, m1);
            get_scale_min_k4(ch * 2 + 1, wr[b].scales, sc2, m2);
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);
            uint8_t qbyte = wr[b].qs[ch * 32 + tid];
            float q_lo = float(qbyte & 0x0F);
            float q_hi = float(qbyte >> 4);
            float x1 = X[x_base + ch * 64 + tid];
            float x2 = X[x_base + ch * 64 + 32 + tid];
            acc += (d1 * q_lo - min1) * x1 + (d2 * q_hi - min2) * x2;
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ5_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

kernel void cipanion_metal_matvec_q5_k(
    device const BlockQ5_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ5_K* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float dmin = float(wr[b].dmin);
        uint x_base = b << 8;
        uint8_t qh_b = wr[b].qh[tid];
        for (uint ch = 0; ch < 4; ++ch) {
            uint sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2, wr[b].scales, sc1, m1);
            get_scale_min_k4(ch * 2 + 1, wr[b].scales, sc2, m2);
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);
            uint8_t qbyte = wr[b].qs[ch * 32 + tid];
            uint h1 = ((uint(qh_b) >> (2 * ch)) & 1u) << 4;
            uint h2 = ((uint(qh_b) >> (2 * ch + 1)) & 1u) << 4;
            float q_lo = float((uint(qbyte & 0x0F)) | h1);
            float q_hi = float((uint(qbyte >> 4)) | h2);
            float x1 = X[x_base + ch * 64 + tid];
            float x2 = X[x_base + ch * 64 + 32 + tid];
            acc += (d1 * q_lo - min1) * x1 + (d2 * q_hi - min2) * x2;
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

kernel void cipanion_metal_matvec_q6_k(
    device const BlockQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ6_K* wr = W + (ulong)row * (ulong)nb;
    uint is = tid >> 4;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint x_base = b << 8;
        float blk_sum = 0.0f;
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            device const uint8_t* ql_h = wr[b].ql + half_idx * 64;
            device const uint8_t* qh_h = wr[b].qh + half_idx * 32;
            device const int8_t* sc_h = wr[b].scales + half_idx * 8;
            uint y_base = x_base + half_idx * 128;
            uint8_t qh_b = qh_h[tid];
            uint8_t ql0 = ql_h[tid];
            uint8_t ql1 = ql_h[tid + 32];
            int q1 = int((ql0 & 0x0F) | ((qh_b & 3) << 4)) - 32;
            int q2 = int((ql1 & 0x0F) | (((qh_b >> 2) & 3) << 4)) - 32;
            int q3 = int((ql0 >> 4) | (((qh_b >> 4) & 3) << 4)) - 32;
            int q4 = int((ql1 >> 4) | (((qh_b >> 6) & 3) << 4)) - 32;
            blk_sum += float(sc_h[is]) * float(q1) * X[y_base + tid]
                     + float(sc_h[is + 2]) * float(q2) * X[y_base + tid + 32]
                     + float(sc_h[is + 4]) * float(q3) * X[y_base + tid + 64]
                     + float(sc_h[is + 6]) * float(q4) * X[y_base + tid + 96];
        }
        acc = fma(blk_sum, d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};

kernel void cipanion_metal_matvec_q5_0(
    device const BlockQ5_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ5_0* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = tid; b < nb; b += 32) {
        float d = float(wr[b].d);
        uint qh = uint(wr[b].qh[0]) | (uint(wr[b].qh[1]) << 8)
                | (uint(wr[b].qh[2]) << 16) | (uint(wr[b].qh[3]) << 24);
        uint x_base = b << 5;
        float s = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            uint8_t qb = wr[b].qs[j];
            uint xh0 = ((qh >> j) & 1u) << 4;
            uint xh1 = ((qh >> (j + 16)) & 1u) << 4;
            float q0 = float(int((uint(qb & 0x0F) | xh0)) - 16);
            float q1 = float(int((uint(qb >> 4) | xh1)) - 16);
            s += q0 * X[x_base + j] + q1 * X[x_base + 16 + j];
        }
        acc = fma(s, d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ5_1 {
    half d;
    half m;
    uint8_t qh[4];
    uint8_t qs[16];
};

kernel void cipanion_metal_matvec_q5_1(
    device const BlockQ5_1* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ5_1* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = tid; b < nb; b += 32) {
        float d = float(wr[b].d);
        float m = float(wr[b].m);
        uint qh = uint(wr[b].qh[0]) | (uint(wr[b].qh[1]) << 8)
                | (uint(wr[b].qh[2]) << 16) | (uint(wr[b].qh[3]) << 24);
        uint x_base = b << 5;
        float qs = 0.0f;
        float xs = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            uint8_t qb = wr[b].qs[j];
            uint xh0 = ((qh >> j) & 1u) << 4;
            uint xh1 = ((qh >> (j + 16)) & 1u) << 4;
            float x0 = X[x_base + j];
            float x1 = X[x_base + 16 + j];
            qs += float(uint(qb & 0x0F) | xh0) * x0 + float(uint(qb >> 4) | xh1) * x1;
            xs += x0 + x1;
        }
        acc += d * qs + m * xs;
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    half d;
    half dmin;
};

kernel void cipanion_metal_matvec_q2_k(
    device const BlockQ2_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ2_K* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    uint is_base = tid >> 4;
    uint l = tid & 15u;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float dmin = float(wr[b].dmin);
        uint x_base = b << 8;
        for (uint g = 0; g < 8; ++g) {
            uint is = g * 2 + is_base;
            uint8_t sc = wr[b].scales[is];
            float dl = d * float(sc & 0x0F);
            float ml = dmin * float(sc >> 4);
            uint n_half = is >> 3;
            uint step = (is >> 1) & 3u;
            uint half16 = is & 1u;
            uint8_t qb = wr[b].qs[n_half * 32 + half16 * 16 + l];
            float q2 = float((qb >> (step * 2)) & 3u);
            float xv = X[x_base + is * 16 + l];
            acc += (dl * q2 - ml) * xv;
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};

kernel void cipanion_metal_matvec_q3_k(
    device const BlockQ3_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ3_K* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    uint is_base = tid >> 4;
    uint l = tid & 15u;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint x_base = b << 8;
        for (uint g = 0; g < 8; ++g) {
            uint is = g * 2 + is_base;
            uint n_half = is >> 3;
            uint step = (is >> 1) & 3u;
            uint half16 = is & 1u;
            uint low4 = (wr[b].scales[is & 7u] >> (n_half << 2)) & 0x0Fu;
            uint hi2 = (wr[b].scales[8u + (is & 3u)] >> ((is >> 2) << 1)) & 3u;
            float dl = d * float(int(low4 | (hi2 << 4)) - 32);
            uint8_t qb = wr[b].qs[n_half * 32 + half16 * 16 + l];
            uint8_t hm = wr[b].hmask[half16 * 16 + l];
            uint m_bit = 1u << (n_half * 4 + step);
            int q3 = int((qb >> (step * 2)) & 3u) - ((hm & m_bit) != 0 ? 0 : 4);
            acc += dl * float(q3) * X[x_base + is * 16 + l];
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct BlockIQ4_XS {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};

kernel void cipanion_metal_matvec_iq4_xs(
    device const BlockIQ4_XS* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= P.rows) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockIQ4_XS* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    uint ib_base = tid >> 4;
    uint j = tid & 15u;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint sh = uint(wr[b].scales_h);
        uint x_base = b << 8;
        for (uint g = 0; g < 4; ++g) {
            uint ib = g * 2 + ib_base;
            uint ls = ((uint(wr[b].scales_l[ib >> 1]) >> ((ib & 1u) << 2)) & 0x0Fu)
                    | (((sh >> (ib << 1)) & 3u) << 4);
            float dl = d * float(int(ls) - 32);
            uint8_t qb = wr[b].qs[ib * 16 + j];
            float q0 = float(KVALUES_IQ4NL[qb & 0x0F]);
            float q1 = float(KVALUES_IQ4NL[qb >> 4]);
            acc += dl * (q0 * X[x_base + ib * 32 + j] + q1 * X[x_base + ib * 32 + 16 + j]);
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[row] = total;
}

struct FlashAttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_t;
    uint attend_len;
    float scale;
    float softcap;
};

kernel void cipanion_metal_flash_attn_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* OUT [[buffer(3)]],
    constant FlashAttnParams& P [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (head >= P.n_heads || P.head_dim > 256) return;
    threadgroup float smem[32];
    uint kv_h = (head * P.n_kv_heads) / P.n_heads;
    uint kv_stride = P.n_kv_heads * P.head_dim;
    device const float* q_ptr = Q + (ulong)head * (ulong)P.head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (P.head_dim + 31) >> 5;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = tid + j * 32;
        q_reg[j] = (d < P.head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = P.start_t; t < P.attend_len; ++t) {
        ulong kv_off = (ulong)t * (ulong)kv_stride + (ulong)kv_h * (ulong)P.head_dim;
        device const float* k_ptr = K + kv_off;
        device const float* v_ptr = V + kv_off;

        float partial = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = tid + j * 32;
            if (d < P.head_dim) partial = fma(q_reg[j], k_ptr[d], partial);
        }
        float score = reduce_tg32(smem, tid, partial) * P.scale;
        if (P.softcap > 0.0f) {
            score = P.softcap * tanh(score / P.softcap);
        }

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;

        for (uint j = 0; j < n_iters; ++j) {
            uint d = tid + j * 32;
            if (d < P.head_dim) acc[j] = fma(acc[j], alpha, beta * v_ptr[d]);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device float* o_ptr = OUT + (ulong)head * (ulong)P.head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = tid + j * 32;
        if (d < P.head_dim) o_ptr[d] = acc[j] * inv_l;
    }
}

kernel void cipanion_metal_flash_attn_f16(
    device const float* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device float* OUT [[buffer(3)]],
    constant FlashAttnParams& P [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (head >= P.n_heads || P.head_dim > 256) return;
    threadgroup float smem[32];
    uint kv_h = (head * P.n_kv_heads) / P.n_heads;
    uint kv_stride = P.n_kv_heads * P.head_dim;
    device const float* q_ptr = Q + (ulong)head * (ulong)P.head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (P.head_dim + 31) >> 5;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = tid + j * 32;
        q_reg[j] = (d < P.head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = P.start_t; t < P.attend_len; ++t) {
        ulong kv_off = (ulong)t * (ulong)kv_stride + (ulong)kv_h * (ulong)P.head_dim;
        device const half* k_ptr = K + kv_off;
        device const half* v_ptr = V + kv_off;

        float partial = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = tid + j * 32;
            if (d < P.head_dim) partial = fma(q_reg[j], float(k_ptr[d]), partial);
        }
        float score = reduce_tg32(smem, tid, partial) * P.scale;
        if (P.softcap > 0.0f) {
            score = P.softcap * tanh(score / P.softcap);
        }

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float beta = exp(score - m_new);
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;

        for (uint j = 0; j < n_iters; ++j) {
            uint d = tid + j * 32;
            if (d < P.head_dim) acc[j] = fma(acc[j], alpha, beta * float(v_ptr[d]));
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device float* o_ptr = OUT + (ulong)head * (ulong)P.head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = tid + j * 32;
        if (d < P.head_dim) o_ptr[d] = acc[j] * inv_l;
    }
}

// Multi-simdgroup (`128` threads = 4 rows/threadgroup) decode kernels for higher Apple GPU occupancy.
kernel void cipanion_metal_matvec_f16_sg4(
    device const half* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = (tg_id << 2) + (tid >> 5);
    uint lane = tid & 31;
    if (row >= P.rows) return;
    threadgroup float smem[4][32];
    device const half* wr = W + (ulong)row * (ulong)P.cols;
    float acc = 0.0f;
    for (uint c = lane; c < P.cols; c += 32) {
        acc = fma(float(wr[c]), X[c], acc);
    }
    float total = reduce_tg32(smem[tid >> 5], lane, acc);
    if (lane == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_q8_0_sg4(
    device const BlockQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = (tg_id << 2) + (tid >> 5);
    uint lane = tid & 31;
    if (row >= P.rows) return;
    threadgroup float smem[4][32];
    uint nb = P.cols >> 5;
    device const BlockQ8_0* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float q = float(wr[b].qs[lane]);
        acc = fma(q * X[(b << 5) + lane], d, acc);
    }
    float total = reduce_tg32(smem[tid >> 5], lane, acc);
    if (lane == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_q4_0_sg4(
    device const BlockQ4_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = (tg_id << 2) + (tid >> 5);
    uint lane = tid & 31;
    if (row >= P.rows) return;
    threadgroup float smem[4][32];
    uint nb = P.cols >> 5;
    device const BlockQ4_0* wr = W + (ulong)row * (ulong)nb;
    uint byte_idx = lane & 15;
    uint shift = (lane >> 4) << 2;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        int q = int((wr[b].qs[byte_idx] >> shift) & 0x0F) - 8;
        acc = fma(float(q) * X[(b << 5) + lane], d, acc);
    }
    float total = reduce_tg32(smem[tid >> 5], lane, acc);
    if (lane == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_q4_k_sg4(
    device const BlockQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = (tg_id << 2) + (tid >> 5);
    uint lane = tid & 31;
    if (row >= P.rows) return;
    threadgroup float smem[4][32];
    uint nb = P.cols >> 8;
    device const BlockQ4_K* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float dmin = float(wr[b].dmin);
        uint x_base = b << 8;
        for (uint ch = 0; ch < 4; ++ch) {
            uint sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2, wr[b].scales, sc1, m1);
            get_scale_min_k4(ch * 2 + 1, wr[b].scales, sc2, m2);
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);
            uint8_t qbyte = wr[b].qs[ch * 32 + lane];
            float q_lo = float(qbyte & 0x0F);
            float q_hi = float(qbyte >> 4);
            float x1 = X[x_base + ch * 64 + lane];
            float x2 = X[x_base + ch * 64 + 32 + lane];
            acc += (d1 * q_lo - min1) * x1 + (d2 * q_hi - min2) * x2;
        }
    }
    float total = reduce_tg32(smem[tid >> 5], lane, acc);
    if (lane == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_q6_k_sg4(
    device const BlockQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = (tg_id << 2) + (tid >> 5);
    uint lane = tid & 31;
    if (row >= P.rows) return;
    threadgroup float smem[4][32];
    uint nb = P.cols >> 8;
    device const BlockQ6_K* wr = W + (ulong)row * (ulong)nb;
    uint is = lane >> 4;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint x_base = b << 8;
        float blk_sum = 0.0f;
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            device const uint8_t* ql_h = wr[b].ql + half_idx * 64;
            device const uint8_t* qh_h = wr[b].qh + half_idx * 32;
            device const int8_t* sc_h = wr[b].scales + half_idx * 8;
            uint y_base = x_base + half_idx * 128;
            uint8_t qh_b = qh_h[lane];
            uint8_t ql0 = ql_h[lane];
            uint8_t ql1 = ql_h[lane + 32];
            int q1 = int((ql0 & 0x0F) | ((qh_b & 3) << 4)) - 32;
            int q2 = int((ql1 & 0x0F) | (((qh_b >> 2) & 3) << 4)) - 32;
            int q3 = int((ql0 >> 4) | (((qh_b >> 4) & 3) << 4)) - 32;
            int q4 = int((ql1 >> 4) | (((qh_b >> 6) & 3) << 4)) - 32;
            blk_sum += float(sc_h[is]) * float(q1) * X[y_base + lane]
                     + float(sc_h[is + 2]) * float(q2) * X[y_base + lane + 32]
                     + float(sc_h[is + 4]) * float(q3) * X[y_base + lane + 64]
                     + float(sc_h[is + 6]) * float(q4) * X[y_base + lane + 96];
        }
        acc = fma(blk_sum, d, acc);
    }
    float total = reduce_tg32(smem[tid >> 5], lane, acc);
    if (lane == 0) Y[row] = total;
}

kernel void cipanion_metal_matvec_iq4_xs_sg4(
    device const BlockIQ4_XS* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatvecParams& P [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = (tg_id << 2) + (tid >> 5);
    uint lane = tid & 31u;
    if (row >= P.rows) return;
    threadgroup float smem[4][32];
    uint nb = P.cols >> 8;
    device const BlockIQ4_XS* wr = W + (ulong)row * (ulong)nb;
    float acc = 0.0f;
    uint ib_base = lane >> 4;
    uint j = lane & 15u;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint sh = uint(wr[b].scales_h);
        uint x_base = b << 8;
        for (uint g = 0; g < 4; ++g) {
            uint ib = g * 2 + ib_base;
            uint ls = ((uint(wr[b].scales_l[ib >> 1]) >> ((ib & 1u) << 2)) & 0x0Fu)
                    | (((sh >> (ib << 1)) & 3u) << 4);
            float dl = d * float(int(ls) - 32);
            uint8_t qb = wr[b].qs[ib * 16 + j];
            float q0 = float(KVALUES_IQ4NL[qb & 0x0F]);
            float q1 = float(KVALUES_IQ4NL[qb >> 4]);
            acc += dl * (q0 * X[x_base + ib * 32 + j] + q1 * X[x_base + ib * 32 + 16 + j]);
        }
    }
    float total = reduce_tg32(smem[tid >> 5], lane, acc);
    if (lane == 0) Y[row] = total;
}

struct MatmulParams {
    uint rows;
    uint cols;
    uint batch_size;
};

kernel void cipanion_metal_matmul_f32(
    device const float* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    device const float* wr = W + (ulong)row * (ulong)P.cols;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    float acc = 0.0f;
    for (uint c = tid; c < P.cols; c += 32) {
        acc = fma(wr[c], xb[c], acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

kernel void cipanion_metal_matmul_f16(
    device const half* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    device const half* wr = W + (ulong)row * (ulong)P.cols;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    float acc = 0.0f;
    for (uint c = tid; c < P.cols; c += 32) {
        acc = fma(float(wr[c]), xb[c], acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

kernel void cipanion_metal_matmul_q8_0(
    device const BlockQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ8_0* wr = W + (ulong)row * (ulong)nb;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float q = float(wr[b].qs[tid]);
        acc = fma(q * xb[(b << 5) + tid], d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

kernel void cipanion_metal_matmul_q4_0(
    device const BlockQ4_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 5;
    device const BlockQ4_0* wr = W + (ulong)row * (ulong)nb;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    uint byte_idx = tid & 15;
    uint shift = (tid >> 4) << 2;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        int q = int((wr[b].qs[byte_idx] >> shift) & 0x0F) - 8;
        acc = fma(float(q) * xb[(b << 5) + tid], d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

kernel void cipanion_metal_matmul_q4_k(
    device const BlockQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ4_K* wr = W + (ulong)row * (ulong)nb;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        float dmin = float(wr[b].dmin);
        uint x_base = b << 8;
        for (uint ch = 0; ch < 4; ++ch) {
            uint sc1, m1, sc2, m2;
            get_scale_min_k4(ch * 2, wr[b].scales, sc1, m1);
            get_scale_min_k4(ch * 2 + 1, wr[b].scales, sc2, m2);
            float d1 = d * float(sc1);
            float min1 = dmin * float(m1);
            float d2 = d * float(sc2);
            float min2 = dmin * float(m2);
            uint8_t qbyte = wr[b].qs[ch * 32 + tid];
            acc += (d1 * float(qbyte & 0x0F) - min1) * xb[x_base + ch * 64 + tid]
                 + (d2 * float(qbyte >> 4) - min2) * xb[x_base + ch * 64 + 32 + tid];
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

kernel void cipanion_metal_matmul_q6_k(
    device const BlockQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockQ6_K* wr = W + (ulong)row * (ulong)nb;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    uint is = tid >> 4;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint x_base = b << 8;
        float blk_sum = 0.0f;
        for (uint half_idx = 0; half_idx < 2; ++half_idx) {
            device const uint8_t* ql_h = wr[b].ql + half_idx * 64;
            device const uint8_t* qh_h = wr[b].qh + half_idx * 32;
            device const int8_t* sc_h = wr[b].scales + half_idx * 8;
            uint y_base = x_base + half_idx * 128;
            uint8_t qh_b = qh_h[tid];
            uint8_t ql0 = ql_h[tid];
            uint8_t ql1 = ql_h[tid + 32];
            int q1 = int((ql0 & 0x0F) | ((qh_b & 3) << 4)) - 32;
            int q2 = int((ql1 & 0x0F) | (((qh_b >> 2) & 3) << 4)) - 32;
            int q3 = int((ql0 >> 4) | (((qh_b >> 4) & 3) << 4)) - 32;
            int q4 = int((ql1 >> 4) | (((qh_b >> 6) & 3) << 4)) - 32;
            blk_sum += float(sc_h[is]) * float(q1) * xb[y_base + tid]
                     + float(sc_h[is + 2]) * float(q2) * xb[y_base + tid + 32]
                     + float(sc_h[is + 4]) * float(q3) * xb[y_base + tid + 64]
                     + float(sc_h[is + 6]) * float(q4) * xb[y_base + tid + 96];
        }
        acc = fma(blk_sum, d, acc);
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

kernel void cipanion_metal_matmul_iq4_xs(
    device const BlockIQ4_XS* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = gid.x;
    uint b_idx = gid.y;
    if (row >= P.rows || b_idx >= P.batch_size) return;
    threadgroup float smem[32];
    uint nb = P.cols >> 8;
    device const BlockIQ4_XS* wr = W + (ulong)row * (ulong)nb;
    device const float* xb = X + (ulong)b_idx * (ulong)P.cols;
    float acc = 0.0f;
    uint ib_base = tid >> 4;
    uint j = tid & 15u;
    for (uint b = 0; b < nb; ++b) {
        float d = float(wr[b].d);
        uint sh = uint(wr[b].scales_h);
        uint x_base = b << 8;
        for (uint g = 0; g < 4; ++g) {
            uint ib = g * 2 + ib_base;
            uint ls = ((uint(wr[b].scales_l[ib >> 1]) >> ((ib & 1u) << 2)) & 0x0Fu)
                    | (((sh >> (ib << 1)) & 3u) << 4);
            float dl = d * float(int(ls) - 32);
            uint8_t qb = wr[b].qs[ib * 16 + j];
            float q0 = float(KVALUES_IQ4NL[qb & 0x0F]);
            float q1 = float(KVALUES_IQ4NL[qb >> 4]);
            acc += dl * (q0 * xb[x_base + ib * 32 + j] + q1 * xb[x_base + ib * 32 + 16 + j]);
        }
    }
    float total = reduce_tg32(smem, tid, acc);
    if (tid == 0) Y[(ulong)b_idx * (ulong)P.rows + (ulong)row] = total;
}

struct RmsNormParams { uint dim; float eps; };
kernel void cipanion_metal_rms_norm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* OUT [[buffer(2)]],
    constant RmsNormParams& P [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float smem[32];
    device const float* xr = X + (ulong)row * (ulong)P.dim;
    device float* yr = OUT + (ulong)row * (ulong)P.dim;
    float ss = 0.0f;
    for (uint i = tid; i < P.dim; i += 32) ss = fma(xr[i], xr[i], ss);
    float total = reduce_tg32(smem, tid, ss);
    float inv = rsqrt(total / float(P.dim) + P.eps);
    for (uint i = tid; i < P.dim; i += 32) yr[i] = xr[i] * inv * W[i];
}

kernel void cipanion_metal_silu_mul_f32(
    device const float* GATE [[buffer(0)]],
    device const float* UP [[buffer(1)]],
    device float* OUT [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = GATE[gid];
    float silu = g / (1.0f + exp(-g));
    OUT[gid] = silu * UP[gid];
}

struct RopeParams { uint n_heads; uint head_dim; uint pos; float theta; };
kernel void cipanion_metal_rope_f32(
    device float* QK [[buffer(0)]],
    constant RopeParams& P [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.y;
    uint pair = gid.x;
    uint half_d = P.head_dim >> 1;
    if (h >= P.n_heads || pair >= half_d) return;
    float freq = pow(P.theta, -float(pair * 2) / float(P.head_dim));
    float angle = float(P.pos) * freq;
    float c = cos(angle);
    float s = sin(angle);
    ulong base = (ulong)h * (ulong)P.head_dim;
    float x0 = QK[base + pair];
    float x1 = QK[base + pair + half_d];
    QK[base + pair] = x0 * c - x1 * s;
    QK[base + pair + half_d] = x0 * s + x1 * c;
}

kernel void cipanion_metal_add_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* OUT [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    OUT[gid] = A[gid] + B[gid];
}
"#;

/// Tunable Apple Silicon Metal dispatch geometry (adjustable by kernel auto-tuner).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalDispatchConfig {
    pub threads_per_tg: usize,
    pub use_simdgroup: bool,
}

impl Default for MetalDispatchConfig {
    fn default() -> Self {
        Self {
            threads_per_tg: 128,
            use_simdgroup: true,
        }
    }
}

/// Discovered Apple Metal GPU metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    pub device_name: String,
    pub recommended_max_working_set_bytes: u64,
    pub has_unified_memory: bool,
}

/// Dynamic Apple Silicon Metal GPU compute accelerator with persistent `MTLBuffer` weight cache.
#[cfg(target_os = "macos")]
pub struct MetalAccelerator {
    info: MetalDeviceInfo,
    device: *mut std::ffi::c_void,
    queue: *mut std::ffi::c_void,
    pso_f32: *mut std::ffi::c_void,
    pso_f16: *mut std::ffi::c_void,
    pso_q8_0: *mut std::ffi::c_void,
    pso_q4_0: *mut std::ffi::c_void,
    pso_q5_0: *mut std::ffi::c_void,
    pso_q5_1: *mut std::ffi::c_void,
    pso_q2_k: *mut std::ffi::c_void,
    pso_q3_k: *mut std::ffi::c_void,
    pso_q4_k: *mut std::ffi::c_void,
    pso_q5_k: *mut std::ffi::c_void,
    pso_q6_k: *mut std::ffi::c_void,
    pso_iq4_nl: *mut std::ffi::c_void,
    pso_iq4_xs: *mut std::ffi::c_void,
    pso_f16_sg4: *mut std::ffi::c_void,
    pso_q8_0_sg4: *mut std::ffi::c_void,
    pso_q4_0_sg4: *mut std::ffi::c_void,
    pso_q4_k_sg4: *mut std::ffi::c_void,
    pso_q6_k_sg4: *mut std::ffi::c_void,
    pso_iq4_xs_sg4: *mut std::ffi::c_void,
    pso_matmul_f32: *mut std::ffi::c_void,
    pso_matmul_f16: *mut std::ffi::c_void,
    pso_matmul_q8_0: *mut std::ffi::c_void,
    pso_matmul_q4_0: *mut std::ffi::c_void,
    pso_matmul_q4_k: *mut std::ffi::c_void,
    pso_matmul_q6_k: *mut std::ffi::c_void,
    pso_matmul_iq4_xs: *mut std::ffi::c_void,
    pso_flash_attn_f32: *mut std::ffi::c_void,
    pso_flash_attn_f16: *mut std::ffi::c_void,
    dispatch_cfg: std::sync::Mutex<MetalDispatchConfig>,
    /// Content-addressed persistent `MTLBuffer` weight cache: `(byte_len, fingerprint_128) -> id<MTLBuffer>`.
    weight_cache: std::sync::Mutex<std::collections::HashMap<(usize, u128), *mut std::ffi::c_void>>,
}

#[cfg(target_os = "macos")]
impl Drop for MetalAccelerator {
    fn drop(&mut self) {
        use std::ffi::c_void;
        unsafe {
            const RTLD_NOW: i32 = 2;
            unsafe extern "C" {
                fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
            }
            let objc = dlopen(b"/usr/lib/libobjc.A.dylib\0".as_ptr(), RTLD_NOW);
            if objc.is_null() {
                return;
            }
            let sel_reg_sym = dlsym(objc, b"sel_registerName\0".as_ptr());
            let msg_sym = dlsym(objc, b"objc_msgSend\0".as_ptr());
            if sel_reg_sym.is_null() || msg_sym.is_null() {
                return;
            }
            let sel_register: unsafe extern "C" fn(*const u8) -> *mut c_void =
                std::mem::transmute(sel_reg_sym);
            let send0_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                std::mem::transmute(msg_sym);
            let sel_rel = sel_register(b"release\0".as_ptr());
            if let Ok(mut cache) = self.weight_cache.lock() {
                for (_, buf) in cache.drain() {
                    if !buf.is_null() {
                        send0_void(buf, sel_rel);
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn metal_weight_fingerprint(bytes: &[u8]) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ (bytes.len() as u64).rotate_left(17);
    let stride = (bytes.len() / 64).max(1);
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i] as u64;
        h1 ^= b;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= b.wrapping_add(i as u64);
        h2 = h2.wrapping_mul(0x517c_c1b7_2722_0a95);
        i = i.saturating_add(stride);
    }
    if let Some(&last) = bytes.last() {
        h1 ^= last as u64;
        h2 ^= (last as u64).rotate_left(8);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[cfg(target_os = "macos")]
unsafe impl Send for MetalAccelerator {}
#[cfg(target_os = "macos")]
unsafe impl Sync for MetalAccelerator {}

#[cfg(not(target_os = "macos"))]
pub struct MetalAccelerator {
    info: MetalDeviceInfo,
}

impl MetalAccelerator {
    /// Initializes the default Apple Metal GPU device and compiles [`CIPANION_METAL_MSL`].
    /// Returns `None` on non-macOS systems or headless machines without a Metal device.
    #[cfg(not(target_os = "macos"))]
    pub fn try_init() -> Option<Self> {
        None
    }

    #[cfg(target_os = "macos")]
    pub fn try_init() -> Option<Self> {
        use std::ffi::c_void;
        unsafe {
            const RTLD_NOW: i32 = 2;
            unsafe extern "C" {
                fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
            }
            let metal = dlopen(
                b"/System/Library/Frameworks/Metal.framework/Metal\0".as_ptr(),
                RTLD_NOW,
            );
            let objc = dlopen(b"/usr/lib/libobjc.A.dylib\0".as_ptr(), RTLD_NOW);
            if metal.is_null() || objc.is_null() {
                return None;
            }
            let create_dev_sym = dlsym(metal, b"MTLCreateSystemDefaultDevice\0".as_ptr());
            let sel_reg_sym = dlsym(objc, b"sel_registerName\0".as_ptr());
            let get_cls_sym = dlsym(objc, b"objc_getClass\0".as_ptr());
            let msg_send_sym = dlsym(objc, b"objc_msgSend\0".as_ptr());
            if create_dev_sym.is_null()
                || sel_reg_sym.is_null()
                || get_cls_sym.is_null()
                || msg_send_sym.is_null()
            {
                return None;
            }
            let create_dev: unsafe extern "C" fn() -> *mut c_void =
                std::mem::transmute(create_dev_sym);
            let sel_register: unsafe extern "C" fn(*const u8) -> *mut c_void =
                std::mem::transmute(sel_reg_sym);
            let objc_get_class: unsafe extern "C" fn(*const u8) -> *mut c_void =
                std::mem::transmute(get_cls_sym);

            let device = create_dev();
            if device.is_null() {
                return None;
            }

            let send0_ptr: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                std::mem::transmute(msg_send_sym);
            let send0_u64: unsafe extern "C" fn(*mut c_void, *mut c_void) -> u64 =
                std::mem::transmute(msg_send_sym);
            let send0_bool: unsafe extern "C" fn(*mut c_void, *mut c_void) -> bool =
                std::mem::transmute(msg_send_sym);
            let send1_ptr: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
            ) -> *mut c_void = std::mem::transmute(msg_send_sym);
            let send1_obj: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
            ) -> *mut c_void = std::mem::transmute(msg_send_sym);
            let send2_err: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void = std::mem::transmute(msg_send_sym);
            let send3_lib: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void = std::mem::transmute(msg_send_sym);

            let name_ns = send0_ptr(device, sel_register(b"name\0".as_ptr()));
            let name_c = send0_ptr(name_ns, sel_register(b"UTF8String\0".as_ptr())) as *const i8;
            let device_name = if name_c.is_null() {
                "Apple Metal GPU".to_owned()
            } else {
                std::ffi::CStr::from_ptr(name_c)
                    .to_string_lossy()
                    .into_owned()
            };
            let max_ws = send0_u64(
                device,
                sel_register(b"recommendedMaxWorkingSetSize\0".as_ptr()),
            );
            let unified = send0_bool(device, sel_register(b"hasUnifiedMemory\0".as_ptr()));

            let queue = send0_ptr(device, sel_register(b"newCommandQueue\0".as_ptr()));
            if queue.is_null() {
                return None;
            }

            let ns_string_cls = objc_get_class(b"NSString\0".as_ptr());
            let mut msl_nul = CIPANION_METAL_MSL.as_bytes().to_vec();
            msl_nul.push(0);
            let src_ns = send1_ptr(
                ns_string_cls,
                sel_register(b"stringWithUTF8String:\0".as_ptr()),
                msl_nul.as_ptr(),
            );
            let mut err: *mut c_void = std::ptr::null_mut();
            let lib = send3_lib(
                device,
                sel_register(b"newLibraryWithSource:options:error:\0".as_ptr()),
                src_ns,
                std::ptr::null_mut(),
                &mut err,
            );
            if lib.is_null() {
                return None;
            }

            let make_pso = |fn_name: &[u8]| -> Option<*mut c_void> {
                let fn_ns = send1_ptr(
                    ns_string_cls,
                    sel_register(b"stringWithUTF8String:\0".as_ptr()),
                    fn_name.as_ptr(),
                );
                let func = send1_obj(lib, sel_register(b"newFunctionWithName:\0".as_ptr()), fn_ns);
                if func.is_null() {
                    return None;
                }
                let mut e2: *mut c_void = std::ptr::null_mut();
                let pso = send2_err(
                    device,
                    sel_register(b"newComputePipelineStateWithFunction:error:\0".as_ptr()),
                    func,
                    &mut e2,
                );
                if pso.is_null() { None } else { Some(pso) }
            };

            Some(Self {
                info: MetalDeviceInfo {
                    device_name,
                    recommended_max_working_set_bytes: max_ws,
                    has_unified_memory: unified,
                },
                device,
                queue,
                pso_f32: make_pso(b"cipanion_metal_matvec_f32\0")?,
                pso_f16: make_pso(b"cipanion_metal_matvec_f16\0")?,
                pso_q8_0: make_pso(b"cipanion_metal_matvec_q8_0\0")?,
                pso_q4_0: make_pso(b"cipanion_metal_matvec_q4_0\0")?,
                pso_q5_0: make_pso(b"cipanion_metal_matvec_q5_0\0")?,
                pso_q5_1: make_pso(b"cipanion_metal_matvec_q5_1\0")?,
                pso_q2_k: make_pso(b"cipanion_metal_matvec_q2_k\0")?,
                pso_q3_k: make_pso(b"cipanion_metal_matvec_q3_k\0")?,
                pso_q4_k: make_pso(b"cipanion_metal_matvec_q4_k\0")?,
                pso_q5_k: make_pso(b"cipanion_metal_matvec_q5_k\0")?,
                pso_q6_k: make_pso(b"cipanion_metal_matvec_q6_k\0")?,
                pso_iq4_nl: make_pso(b"cipanion_metal_matvec_iq4_nl\0")?,
                pso_iq4_xs: make_pso(b"cipanion_metal_matvec_iq4_xs\0")?,
                pso_f16_sg4: make_pso(b"cipanion_metal_matvec_f16_sg4\0").unwrap_or(std::ptr::null_mut()),
                pso_q8_0_sg4: make_pso(b"cipanion_metal_matvec_q8_0_sg4\0").unwrap_or(std::ptr::null_mut()),
                pso_q4_0_sg4: make_pso(b"cipanion_metal_matvec_q4_0_sg4\0").unwrap_or(std::ptr::null_mut()),
                pso_q4_k_sg4: make_pso(b"cipanion_metal_matvec_q4_k_sg4\0").unwrap_or(std::ptr::null_mut()),
                pso_q6_k_sg4: make_pso(b"cipanion_metal_matvec_q6_k_sg4\0").unwrap_or(std::ptr::null_mut()),
                pso_iq4_xs_sg4: make_pso(b"cipanion_metal_matvec_iq4_xs_sg4\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_f32: make_pso(b"cipanion_metal_matmul_f32\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_f16: make_pso(b"cipanion_metal_matmul_f16\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_q8_0: make_pso(b"cipanion_metal_matmul_q8_0\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_q4_0: make_pso(b"cipanion_metal_matmul_q4_0\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_q4_k: make_pso(b"cipanion_metal_matmul_q4_k\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_q6_k: make_pso(b"cipanion_metal_matmul_q6_k\0").unwrap_or(std::ptr::null_mut()),
                pso_matmul_iq4_xs: make_pso(b"cipanion_metal_matmul_iq4_xs\0").unwrap_or(std::ptr::null_mut()),
                pso_flash_attn_f32: make_pso(b"cipanion_metal_flash_attn_f32\0")?,
                pso_flash_attn_f16: make_pso(b"cipanion_metal_flash_attn_f16\0")?,
                dispatch_cfg: std::sync::Mutex::new(MetalDispatchConfig::default()),
                weight_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            })
        }
    }

    pub fn device_info(&self) -> &MetalDeviceInfo {
        &self.info
    }

    /// Updates Apple Metal threadgroup dispatch geometry (e.g. from the kernel auto-tuner).
    #[cfg(target_os = "macos")]
    pub fn set_dispatch_config(&self, cfg: MetalDispatchConfig) {
        if let Ok(mut g) = self.dispatch_cfg.lock() {
            *g = cfg;
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_dispatch_config(&self, _cfg: MetalDispatchConfig) {}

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

    /// Executes `out = W * x` on Apple Silicon Metal using zero-copy Unified Memory buffers.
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
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (weight_bytes, n_rows, n_cols, x, out);
            Err(ComputeError::InvalidConfig(
                "Metal backend is only available on macOS",
            ))
        }
        #[cfg(target_os = "macos")]
        {
            use std::ffi::c_void;
            if x.len() != n_cols || out.len() != n_rows {
                return Err(ComputeError::DimensionMismatch {
                    context: "MetalAccelerator::matvec",
                    expected: n_rows,
                    actual: out.len(),
                });
            }
            let disp = self
                .dispatch_cfg
                .lock()
                .map(|g| *g)
                .unwrap_or_default();
            let sg4_pso = if disp.use_simdgroup && disp.threads_per_tg >= 128 && n_rows >= 16 {
                match weight_type {
                    GgmlType::F16 if !self.pso_f16_sg4.is_null() => Some(self.pso_f16_sg4),
                    GgmlType::Q8_0 if !self.pso_q8_0_sg4.is_null() => Some(self.pso_q8_0_sg4),
                    GgmlType::Q4_0 if !self.pso_q4_0_sg4.is_null() => Some(self.pso_q4_0_sg4),
                    GgmlType::Q4_K if !self.pso_q4_k_sg4.is_null() => Some(self.pso_q4_k_sg4),
                    GgmlType::Q6_K if !self.pso_q6_k_sg4.is_null() => Some(self.pso_q6_k_sg4),
                    GgmlType::IQ4_XS if !self.pso_iq4_xs_sg4.is_null() => Some(self.pso_iq4_xs_sg4),
                    _ => None,
                }
            } else {
                None
            };
            let (pso, tg_width, grid_width) = if let Some(fast_pso) = sg4_pso {
                (fast_pso, 128usize, n_rows.div_ceil(4))
            } else {
                let p = match weight_type {
                    GgmlType::F32 => self.pso_f32,
                    GgmlType::F16 => self.pso_f16,
                    GgmlType::Q8_0 => self.pso_q8_0,
                    GgmlType::Q4_0 => self.pso_q4_0,
                    GgmlType::Q5_0 => self.pso_q5_0,
                    GgmlType::Q5_1 => self.pso_q5_1,
                    GgmlType::Q2_K => self.pso_q2_k,
                    GgmlType::Q3_K => self.pso_q3_k,
                    GgmlType::Q4_K => self.pso_q4_k,
                    GgmlType::Q5_K => self.pso_q5_k,
                    GgmlType::Q6_K => self.pso_q6_k,
                    GgmlType::IQ4_NL => self.pso_iq4_nl,
                    GgmlType::IQ4_XS => self.pso_iq4_xs,
                    other => return Err(ComputeError::UnsupportedQuantType(other)),
                };
                (p, 32usize, n_rows)
            };
            #[repr(C)]
            struct MtlSize {
                width: usize,
                height: usize,
                depth: usize,
            }
            unsafe {
                const RTLD_NOW: i32 = 2;
                unsafe extern "C" {
                    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
                    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
                }
                let objc = dlopen(b"/usr/lib/libobjc.A.dylib\0".as_ptr(), RTLD_NOW);
                let sel_register: unsafe extern "C" fn(*const u8) -> *mut c_void =
                    std::mem::transmute(dlsym(objc, b"sel_registerName\0".as_ptr()));
                let msg = dlsym(objc, b"objc_msgSend\0".as_ptr());

                let send0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(msg);
                let send0_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(msg);
                let new_buf_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let new_buf_len: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(msg);
                let set_buf: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(msg);
                let set_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(msg);
                let dispatch_tg: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    MtlSize,
                    MtlSize,
                ) = std::mem::transmute(msg);

                // MTLResourceStorageModeShared = 0; reuse persistent cached MTLBuffer when possible.
                let sel_rel = sel_register(b"release\0".as_ptr());
                let cache_key = (weight_bytes.len(), metal_weight_fingerprint(weight_bytes));
                let mut cached_bw = false;
                let bw = {
                    let mut cache = self.weight_cache.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(&existing) = cache.get(&cache_key) {
                        cached_bw = true;
                        existing
                    } else {
                        let created = new_buf_bytes(
                            self.device,
                            sel_register(b"newBufferWithBytes:length:options:\0".as_ptr()),
                            weight_bytes.as_ptr() as *const c_void,
                            weight_bytes.len().max(16),
                            0,
                        );
                        if !created.is_null() && cache.len() < 256 {
                            cache.insert(cache_key, created);
                            cached_bw = true;
                        }
                        created
                    }
                };
                let bx = new_buf_bytes(
                    self.device,
                    sel_register(b"newBufferWithBytes:length:options:\0".as_ptr()),
                    x.as_ptr() as *const c_void,
                    std::mem::size_of_val(x).max(16),
                    0,
                );
                let by = new_buf_len(
                    self.device,
                    sel_register(b"newBufferWithLength:options:\0".as_ptr()),
                    std::mem::size_of_val(out).max(16),
                    0,
                );
                let cmd = send0(self.queue, sel_register(b"commandBuffer\0".as_ptr()));
                let enc = send0(cmd, sel_register(b"computeCommandEncoder\0".as_ptr()));
                set_pso(enc, sel_register(b"setComputePipelineState:\0".as_ptr()), pso);
                let sel_set_buf = sel_register(b"setBuffer:offset:atIndex:\0".as_ptr());
                set_buf(enc, sel_set_buf, bw, 0, 0);
                set_buf(enc, sel_set_buf, bx, 0, 1);
                set_buf(enc, sel_set_buf, by, 0, 2);
                let params: [u32; 2] = [n_rows as u32, n_cols as u32];
                set_bytes(
                    enc,
                    sel_register(b"setBytes:length:atIndex:\0".as_ptr()),
                    params.as_ptr() as *const c_void,
                    8,
                    3,
                );
                dispatch_tg(
                    enc,
                    sel_register(b"dispatchThreadgroups:threadsPerThreadgroup:\0".as_ptr()),
                    MtlSize {
                        width: grid_width,
                        height: 1,
                        depth: 1,
                    },
                    MtlSize {
                        width: tg_width,
                        height: 1,
                        depth: 1,
                    },
                );
                send0_void(enc, sel_register(b"endEncoding\0".as_ptr()));
                send0_void(cmd, sel_register(b"commit\0".as_ptr()));
                send0_void(cmd, sel_register(b"waitUntilCompleted\0".as_ptr()));

                let out_ptr = send0(by, sel_register(b"contents\0".as_ptr())) as *const f32;
                if !out_ptr.is_null() {
                    std::ptr::copy_nonoverlapping(out_ptr, out.as_mut_ptr(), n_rows);
                }
                if !cached_bw && !bw.is_null() {
                    send0_void(bw, sel_rel);
                }
                send0_void(bx, sel_rel);
                send0_void(by, sel_rel);
                Ok(())
            }
        }
    }

    /// Executes batched `Y = W * X^T` (`batch_size` vectors) in a single Metal command buffer,
    /// using native 2D batched MSL kernels when available and looping gracefully otherwise.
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
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (weight_bytes, n_rows, n_cols, x_batch, out_batch);
            Err(ComputeError::InvalidConfig(
                "Metal backend is only available on macOS",
            ))
        }
        #[cfg(target_os = "macos")]
        {
            use std::ffi::c_void;
            if x_batch.len() != batch_size * n_cols || out_batch.len() != batch_size * n_rows {
                return Err(ComputeError::DimensionMismatch {
                    context: "MetalAccelerator::matmul",
                    expected: batch_size * n_rows,
                    actual: out_batch.len(),
                });
            }
            let pso = match weight_type {
                GgmlType::F32 => self.pso_matmul_f32,
                GgmlType::F16 => self.pso_matmul_f16,
                GgmlType::Q8_0 => self.pso_matmul_q8_0,
                GgmlType::Q4_0 => self.pso_matmul_q4_0,
                GgmlType::Q4_K => self.pso_matmul_q4_k,
                GgmlType::Q6_K => self.pso_matmul_q6_k,
                GgmlType::IQ4_XS => self.pso_matmul_iq4_xs,
                _ => std::ptr::null_mut(),
            };
            if pso.is_null() {
                for b in 0..batch_size {
                    let xb = &x_batch[b * n_cols..(b + 1) * n_cols];
                    let ob = &mut out_batch[b * n_rows..(b + 1) * n_rows];
                    self.matvec(weight_bytes, weight_type, n_rows, n_cols, xb, ob)?;
                }
                return Ok(());
            }
            #[repr(C)]
            struct MtlSize {
                width: usize,
                height: usize,
                depth: usize,
            }
            unsafe {
                const RTLD_NOW: i32 = 2;
                unsafe extern "C" {
                    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
                    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
                }
                let objc = dlopen(b"/usr/lib/libobjc.A.dylib\0".as_ptr(), RTLD_NOW);
                let sel_register: unsafe extern "C" fn(*const u8) -> *mut c_void =
                    std::mem::transmute(dlsym(objc, b"sel_registerName\0".as_ptr()));
                let msg = dlsym(objc, b"objc_msgSend\0".as_ptr());

                let send0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(msg);
                let send0_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(msg);
                let new_buf_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let new_buf_len: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(msg);
                let set_buf: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(msg);
                let set_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(msg);
                let dispatch_tg: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    MtlSize,
                    MtlSize,
                ) = std::mem::transmute(msg);

                let sel_rel = sel_register(b"release\0".as_ptr());
                let cache_key = (weight_bytes.len(), metal_weight_fingerprint(weight_bytes));
                let mut cached_bw = false;
                let bw = {
                    let mut cache = self.weight_cache.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(&existing) = cache.get(&cache_key) {
                        cached_bw = true;
                        existing
                    } else {
                        let created = new_buf_bytes(
                            self.device,
                            sel_register(b"newBufferWithBytes:length:options:\0".as_ptr()),
                            weight_bytes.as_ptr() as *const c_void,
                            weight_bytes.len().max(16),
                            0,
                        );
                        if !created.is_null() && cache.len() < 256 {
                            cache.insert(cache_key, created);
                            cached_bw = true;
                        }
                        created
                    }
                };
                let bx = new_buf_bytes(
                    self.device,
                    sel_register(b"newBufferWithBytes:length:options:\0".as_ptr()),
                    x_batch.as_ptr() as *const c_void,
                    std::mem::size_of_val(x_batch).max(16),
                    0,
                );
                let by = new_buf_len(
                    self.device,
                    sel_register(b"newBufferWithLength:options:\0".as_ptr()),
                    std::mem::size_of_val(out_batch).max(16),
                    0,
                );
                let cmd = send0(self.queue, sel_register(b"commandBuffer\0".as_ptr()));
                let enc = send0(cmd, sel_register(b"computeCommandEncoder\0".as_ptr()));
                set_pso(enc, sel_register(b"setComputePipelineState:\0".as_ptr()), pso);
                let sel_set_buf = sel_register(b"setBuffer:offset:atIndex:\0".as_ptr());
                set_buf(enc, sel_set_buf, bw, 0, 0);
                set_buf(enc, sel_set_buf, bx, 0, 1);
                set_buf(enc, sel_set_buf, by, 0, 2);
                let params: [u32; 3] = [n_rows as u32, n_cols as u32, batch_size as u32];
                set_bytes(
                    enc,
                    sel_register(b"setBytes:length:atIndex:\0".as_ptr()),
                    params.as_ptr() as *const c_void,
                    12,
                    3,
                );
                dispatch_tg(
                    enc,
                    sel_register(b"dispatchThreadgroups:threadsPerThreadgroup:\0".as_ptr()),
                    MtlSize {
                        width: n_rows,
                        height: batch_size,
                        depth: 1,
                    },
                    MtlSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                send0_void(enc, sel_register(b"endEncoding\0".as_ptr()));
                send0_void(cmd, sel_register(b"commit\0".as_ptr()));
                send0_void(cmd, sel_register(b"waitUntilCompleted\0".as_ptr()));

                let out_ptr = send0(by, sel_register(b"contents\0".as_ptr())) as *const f32;
                if !out_ptr.is_null() {
                    std::ptr::copy_nonoverlapping(out_ptr, out_batch.as_mut_ptr(), out_batch.len());
                }
                if !cached_bw && !bw.is_null() {
                    send0_void(bw, sel_rel);
                }
                send0_void(bx, sel_rel);
                send0_void(by, sel_rel);
                Ok(())
            }
        }
    }

    /// Pre-warms a quantized weight buffer in the persistent Apple Metal `MTLBuffer` cache.
    pub fn prewarm_weight(&self, weight_bytes: &[u8]) -> Result<bool> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = weight_bytes;
            Ok(false)
        }
        #[cfg(target_os = "macos")]
        {
            use std::ffi::c_void;
            if weight_bytes.is_empty() {
                return Ok(false);
            }
            let key = (weight_bytes.len(), metal_weight_fingerprint(weight_bytes));
            let mut cache = self.weight_cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.contains_key(&key) {
                return Ok(true);
            }
            if cache.len() >= 256 {
                return Ok(false);
            }
            unsafe {
                const RTLD_NOW: i32 = 2;
                unsafe extern "C" {
                    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
                    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
                }
                let objc = dlopen(b"/usr/lib/libobjc.A.dylib\0".as_ptr(), RTLD_NOW);
                let sel_register: unsafe extern "C" fn(*const u8) -> *mut c_void =
                    std::mem::transmute(dlsym(objc, b"sel_registerName\0".as_ptr()));
                let msg = dlsym(objc, b"objc_msgSend\0".as_ptr());
                let new_buf_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let created = new_buf_bytes(
                    self.device,
                    sel_register(b"newBufferWithBytes:length:options:\0".as_ptr()),
                    weight_bytes.as_ptr() as *const c_void,
                    weight_bytes.len().max(16),
                    0,
                );
                if created.is_null() {
                    return Ok(false);
                }
                cache.insert(key, created);
                Ok(true)
            }
        }
    }

    /// Returns `(cached_tensor_count, cached_bytes)` currently pinned in the Metal weight cache.
    pub fn weight_cache_stats(&self) -> (usize, usize) {
        #[cfg(not(target_os = "macos"))]
        {
            (0, 0)
        }
        #[cfg(target_os = "macos")]
        {
            let cache = self.weight_cache.lock().unwrap_or_else(|e| e.into_inner());
            let bytes = cache.keys().map(|(len, _)| *len).sum();
            (cache.len(), bytes)
        }
    }

    /// Executes GQA Online-Softmax FlashAttention directly on Apple Metal (`F32` or `F16` KV cache).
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
                "MetalAccelerator::flash_attention invalid geometry",
            ));
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                is_f16,
                q,
                k_bytes,
                v_bytes,
                start_t,
                attend_len,
                scale,
                logit_softcap,
                out,
            );
            Err(ComputeError::InvalidConfig(
                "Metal backend is only available on macOS",
            ))
        }
        #[cfg(target_os = "macos")]
        {
            use std::ffi::c_void;
            if q.len() != n_heads * head_dim || out.len() != n_heads * head_dim {
                return Err(ComputeError::DimensionMismatch {
                    context: "MetalAccelerator::flash_attention",
                    expected: n_heads * head_dim,
                    actual: out.len(),
                });
            }
            let pso = if is_f16 {
                self.pso_flash_attn_f16
            } else {
                self.pso_flash_attn_f32
            };
            #[repr(C)]
            struct MtlSize {
                width: usize,
                height: usize,
                depth: usize,
            }
            #[repr(C)]
            struct MetalFlashParams {
                n_heads: u32,
                n_kv_heads: u32,
                head_dim: u32,
                start_t: u32,
                attend_len: u32,
                scale: f32,
                softcap: f32,
            }
            unsafe {
                const RTLD_NOW: i32 = 2;
                unsafe extern "C" {
                    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
                    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
                }
                let objc = dlopen(b"/usr/lib/libobjc.A.dylib\0".as_ptr(), RTLD_NOW);
                let sel_register: unsafe extern "C" fn(*const u8) -> *mut c_void =
                    std::mem::transmute(dlsym(objc, b"sel_registerName\0".as_ptr()));
                let msg = dlsym(objc, b"objc_msgSend\0".as_ptr());

                let send0: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                    std::mem::transmute(msg);
                let send0_void: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                    std::mem::transmute(msg);
                let new_buf_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let new_buf_len: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) -> *mut c_void = std::mem::transmute(msg);
                let set_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                    std::mem::transmute(msg);
                let set_buf: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(msg);
                let set_bytes: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *const c_void,
                    usize,
                    usize,
                ) = std::mem::transmute(msg);
                let dispatch_tg: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    MtlSize,
                    MtlSize,
                ) = std::mem::transmute(msg);

                let sel_new_bytes = sel_register(b"newBufferWithBytes:length:options:\0".as_ptr());
                let sel_rel = sel_register(b"release\0".as_ptr());
                let bq = new_buf_bytes(
                    self.device,
                    sel_new_bytes,
                    q.as_ptr() as *const c_void,
                    std::mem::size_of_val(q).max(16),
                    0,
                );
                let bk = new_buf_bytes(
                    self.device,
                    sel_new_bytes,
                    k_bytes.as_ptr() as *const c_void,
                    k_bytes.len().max(16),
                    0,
                );
                let bv = new_buf_bytes(
                    self.device,
                    sel_new_bytes,
                    v_bytes.as_ptr() as *const c_void,
                    v_bytes.len().max(16),
                    0,
                );
                let bo = new_buf_len(
                    self.device,
                    sel_register(b"newBufferWithLength:options:\0".as_ptr()),
                    std::mem::size_of_val(out).max(16),
                    0,
                );

                let cmd = send0(self.queue, sel_register(b"commandBuffer\0".as_ptr()));
                let enc = send0(cmd, sel_register(b"computeCommandEncoder\0".as_ptr()));
                set_pso(enc, sel_register(b"setComputePipelineState:\0".as_ptr()), pso);
                let sel_set_buf = sel_register(b"setBuffer:offset:atIndex:\0".as_ptr());
                set_buf(enc, sel_set_buf, bq, 0, 0);
                set_buf(enc, sel_set_buf, bk, 0, 1);
                set_buf(enc, sel_set_buf, bv, 0, 2);
                set_buf(enc, sel_set_buf, bo, 0, 3);
                let params = MetalFlashParams {
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: head_dim as u32,
                    start_t: start_t as u32,
                    attend_len: attend_len as u32,
                    scale,
                    softcap: logit_softcap.unwrap_or(0.0),
                };
                set_bytes(
                    enc,
                    sel_register(b"setBytes:length:atIndex:\0".as_ptr()),
                    (&params as *const MetalFlashParams) as *const c_void,
                    std::mem::size_of::<MetalFlashParams>(),
                    4,
                );
                dispatch_tg(
                    enc,
                    sel_register(b"dispatchThreadgroups:threadsPerThreadgroup:\0".as_ptr()),
                    MtlSize {
                        width: n_heads,
                        height: 1,
                        depth: 1,
                    },
                    MtlSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                send0_void(enc, sel_register(b"endEncoding\0".as_ptr()));
                send0_void(cmd, sel_register(b"commit\0".as_ptr()));
                send0_void(cmd, sel_register(b"waitUntilCompleted\0".as_ptr()));

                let out_ptr = send0(bo, sel_register(b"contents\0".as_ptr())) as *const f32;
                if !out_ptr.is_null() {
                    std::ptr::copy_nonoverlapping(out_ptr, out.as_mut_ptr(), out.len());
                }
                for b in [bq, bk, bv, bo] {
                    if !b.is_null() {
                        send0_void(b, sel_rel);
                    }
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_msl_library_declares_all_quantized_kernels() {
        for sym in [
            "cipanion_metal_matvec_f32",
            "cipanion_metal_matvec_f16",
            "cipanion_metal_matvec_q8_0",
            "cipanion_metal_matvec_q4_0",
            "cipanion_metal_matvec_q5_0",
            "cipanion_metal_matvec_q5_1",
            "cipanion_metal_matvec_q2_k",
            "cipanion_metal_matvec_q3_k",
            "cipanion_metal_matvec_q4_k",
            "cipanion_metal_matvec_q5_k",
            "cipanion_metal_matvec_q6_k",
            "cipanion_metal_matvec_iq4_nl",
            "cipanion_metal_matvec_iq4_xs",
            "cipanion_metal_matvec_f16_sg4",
            "cipanion_metal_matvec_q8_0_sg4",
            "cipanion_metal_matvec_q4_0_sg4",
            "cipanion_metal_matvec_q4_k_sg4",
            "cipanion_metal_matvec_q6_k_sg4",
            "cipanion_metal_matvec_iq4_xs_sg4",
            "cipanion_metal_matmul_f32",
            "cipanion_metal_matmul_f16",
            "cipanion_metal_matmul_q8_0",
            "cipanion_metal_matmul_q4_0",
            "cipanion_metal_matmul_q4_k",
            "cipanion_metal_matmul_q6_k",
            "cipanion_metal_matmul_iq4_xs",
            "cipanion_metal_rms_norm_f32",
            "cipanion_metal_silu_mul_f32",
            "cipanion_metal_rope_f32",
            "cipanion_metal_add_f32",
            "simd_sum",
            "cipanion_metal_flash_attn_f32",
            "cipanion_metal_flash_attn_f16",
            "threadgroup_barrier",
        ] {
            assert!(
                CIPANION_METAL_MSL.contains(sym),
                "missing Metal kernel symbol: {sym}"
            );
        }
    }
}
