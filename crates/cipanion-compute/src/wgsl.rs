//! Cross-platform WGSL compute shader library for Vulkan, Metal, and DX12 via `wgpu`.
//!
//! Each shader uses a uniform binding ABI matching Cipanion's 64-byte aligned staging buffers
//! so streamed layer weights can be uploaded and executed without host-side repacking.

/// Metadata describing a single Cipanion WGSL compute kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgslKernelSpec {
    pub name: &'static str,
    pub entry_point: &'static str,
    pub workgroup_size: [u32; 3],
    pub source: &'static str,
}

impl WgslKernelSpec {
    /// Computes the 3D GPU workgroup dispatch grid `(gx, gy, gz)` required to cover `problem_size`.
    #[inline]
    pub const fn dispatch_grid(&self, problem_size: [u32; 3]) -> [u32; 3] {
        [
            problem_size[0].div_ceil(self.workgroup_size[0]),
            problem_size[1].div_ceil(self.workgroup_size[1]),
            problem_size[2].div_ceil(self.workgroup_size[2]),
        ]
    }
}

/// Look up a built-in WGSL compute shader specification by kernel name.
pub fn find_wgsl_kernel(name: &str) -> Option<&'static WgslKernelSpec> {
    WGSL_KERNEL_CATALOG.iter().find(|k| k.name == name)
}

/// WGSL compute shader for Root Mean Square Layer Normalization (`RMSNorm`).
pub const WGSL_RMS_NORM: &str = r#"
struct RmsParams {
    dim: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> shared_ss: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var acc: f32 = 0.0;
    var i = tid;
    while (i < params.dim) {
        let v = x_in[i];
        acc = fma(v, v, acc);
        i = i + 256u;
    }
    shared_ss[tid] = acc;
    workgroupBarrier();

    var stride = 128u;
    while (stride > 0u) {
        if (tid < stride) {
            shared_ss[tid] = shared_ss[tid] + shared_ss[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let inv_rms = inverseSqrt(shared_ss[0] / f32(params.dim) + params.eps);
    i = tid;
    while (i < params.dim) {
        y_out[i] = x_in[i] * inv_rms * weight[i];
        i = i + 256u;
    }
}
"#;

/// WGSL compute shader for fused SwiGLU activation (`gate[i] = silu(gate[i]) * up[i]`).
pub const WGSL_SWIGLU: &str = r#"
struct SwigluParams {
    len: u32,
};

@group(0) @binding(0) var<uniform> params: SwigluParams;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.len) {
        return;
    }
    let g = gate[i];
    let silu = g / (1.0 + exp(-g));
    gate[i] = silu * up[i];
}
"#;

/// WGSL compute shader for Rotary Position Embeddings (`RoPE`, Interleaved & NeoX modes).
pub const WGSL_ROPE: &str = r#"
struct RopeParams {
    n_heads: u32,
    head_dim: u32,
    pos: u32,
    is_neox: u32,
    freq_base: f32,
};

@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read_write> vec_io: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = params.head_dim >> 1u;
    let total_pairs = params.n_heads * half;
    let idx = gid.x;
    if (idx >= total_pairs) {
        return;
    }
    let h = idx / half;
    let pair = idx % half;
    let exponent = -2.0 * f32(pair) / f32(params.head_dim);
    let angle = f32(params.pos) * pow(params.freq_base, exponent);
    let c = cos(angle);
    let s = sin(angle);

    let head_base = h * params.head_dim;
    let i0 = select(head_base + 2u * pair, head_base + pair, params.is_neox != 0u);
    let i1 = select(head_base + 2u * pair + 1u, head_base + pair + half, params.is_neox != 0u);
    let x0 = vec_io[i0];
    let x1 = vec_io[i1];
    vec_io[i0] = x0 * c - x1 * s;
    vec_io[i1] = x0 * s + x1 * c;
}
"#;

/// WGSL compute shader for F32 Matrix-Vector multiplication (`y = W * x`).
pub const WGSL_MATVEC_F32: &str = r#"
struct MatVecParams {
    n_rows: u32,
    n_cols: u32,
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let row_base = row * params.n_cols;
    var acc: f32 = 0.0;
    for (var col: u32 = 0u; col < params.n_cols; col = col + 1u) {
        acc = fma(weights[row_base + col], x_in[col], acc);
    }
    y_out[row] = acc;
}
"#;

/// WGSL compute shader for fused GGML `Q4_0` dequantization + Matrix-Vector multiplication.
///
/// Reads raw 18-byte `Q4_0` blocks packed as `u32` words directly from the streamed GGUF buffer.
pub const WGSL_MATVEC_Q4_0: &str = r#"
struct MatVecParams {
    n_rows: u32,
    n_cols: u32,
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> q4_words: array<u32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn read_u8(byte_off: u32) -> u32 {
    let word = q4_words[byte_off >> 2u];
    let shift = (byte_off & 3u) << 3u;
    return (word >> shift) & 0xFFu;
}

fn read_f16(byte_off: u32) -> f32 {
    let lo = read_u8(byte_off);
    let hi = read_u8(byte_off + 1u);
    let packed = lo | (hi << 16u);
    return unpack2x16float(packed).x;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let blocks_per_row = params.n_cols >> 5u;
    let row_byte_base = row * blocks_per_row * 18u;
    var total: f32 = 0.0;

    for (var b: u32 = 0u; b < blocks_per_row; b = b + 1u) {
        let blk_off = row_byte_base + b * 18u;
        let d = read_f16(blk_off);
        let x_base = b << 5u;
        var s: f32 = 0.0;
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let qbyte = read_u8(blk_off + 2u + j);
            let q0 = f32(i32(qbyte & 0x0Fu) - 8);
            let q1 = f32(i32(qbyte >> 4u) - 8);
            s = fma(q0, x_in[x_base + j], s);
            s = fma(q1, x_in[x_base + j + 16u], s);
        }
        total = fma(s, d, total);
    }
    y_out[row] = total;
}
"#;

/// WGSL compute shader for fused GGML `Q8_0` dequantization + Matrix-Vector multiplication.
pub const WGSL_MATVEC_Q8_0: &str = r#"
struct MatVecParams {
    n_rows: u32,
    n_cols: u32,
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> q8_words: array<u32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn read_u8(byte_off: u32) -> u32 {
    let word = q8_words[byte_off >> 2u];
    let shift = (byte_off & 3u) << 3u;
    return (word >> shift) & 0xFFu;
}

fn read_i8(byte_off: u32) -> i32 {
    let u = read_u8(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_f16(byte_off: u32) -> f32 {
    let lo = read_u8(byte_off);
    let hi = read_u8(byte_off + 1u);
    return unpack2x16float(lo | (hi << 16u)).x;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.n_rows) {
        return;
    }
    let blocks_per_row = params.n_cols >> 5u;
    let row_byte_base = row * blocks_per_row * 34u;
    var total: f32 = 0.0;

    for (var b: u32 = 0u; b < blocks_per_row; b = b + 1u) {
        let blk_off = row_byte_base + b * 34u;
        let d = read_f16(blk_off);
        let x_base = b << 5u;
        var s: f32 = 0.0;
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            let q = f32(read_i8(blk_off + 2u + j));
            s = fma(q, x_in[x_base + j], s);
        }
        total = fma(s, d, total);
    }
    y_out[row] = total;
}
"#;

/// WGSL compute shader for batched Matrix-Matrix multiplication (`Y[B, R] = X[B, C] * W^T[R, C]`).
pub const WGSL_MATMUL_F32: &str = r#"
struct MatMulParams {
    n_rows: u32,
    n_cols: u32,
    batch_size: u32,
};

@group(0) @binding(0) var<uniform> params: MatMulParams;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> x_batch: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_batch: array<f32>;

@compute @workgroup_size(16, 4, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let b = gid.y;
    if (row >= params.n_rows || b >= params.batch_size) {
        return;
    }
    let w_base = row * params.n_cols;
    let x_base = b * params.n_cols;
    var acc: f32 = 0.0;
    for (var col: u32 = 0u; col < params.n_cols; col = col + 1u) {
        acc = fma(weights[w_base + col], x_batch[x_base + col], acc);
    }
    y_batch[b * params.n_rows + row] = acc;
}
"#;

/// WGSL compute shader for causal Grouped-Query Attention (GQA) score computation.
pub const WGSL_GQA_ATTENTION: &str = r#"
struct GqaParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
};

@group(0) @binding(0) var<uniform> params: GqaParams;
@group(0) @binding(1) var<storage, read> q_in: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> scores_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let h = gid.y;
    if (t >= params.seq_len || h >= params.n_heads) {
        return;
    }
    let group_size = params.n_heads / params.n_kv_heads;
    let kv_h = h / group_size;
    let q_base = h * params.head_dim;
    let k_base = (t * params.n_kv_heads + kv_h) * params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
        dot = fma(q_in[q_base + d], k_cache[k_base + d], dot);
    }
    scores_out[h * params.seq_len + t] = dot * params.scale;
}
"#;

/// Catalog of all built-in Cipanion WGSL GPU kernels.
pub const WGSL_KERNEL_CATALOG: &[WgslKernelSpec] = &[
    WgslKernelSpec {
        name: "rms_norm",
        entry_point: "main",
        workgroup_size: [256, 1, 1],
        source: WGSL_RMS_NORM,
    },
    WgslKernelSpec {
        name: "swiglu",
        entry_point: "main",
        workgroup_size: [256, 1, 1],
        source: WGSL_SWIGLU,
    },
    WgslKernelSpec {
        name: "rope",
        entry_point: "main",
        workgroup_size: [64, 1, 1],
        source: WGSL_ROPE,
    },
    WgslKernelSpec {
        name: "matvec_f32",
        entry_point: "main",
        workgroup_size: [64, 1, 1],
        source: WGSL_MATVEC_F32,
    },
    WgslKernelSpec {
        name: "matvec_q4_0",
        entry_point: "main",
        workgroup_size: [64, 1, 1],
        source: WGSL_MATVEC_Q4_0,
    },
    WgslKernelSpec {
        name: "matvec_q8_0",
        entry_point: "main",
        workgroup_size: [64, 1, 1],
        source: WGSL_MATVEC_Q8_0,
    },
    WgslKernelSpec {
        name: "matmul_f32",
        entry_point: "main",
        workgroup_size: [16, 4, 1],
        source: WGSL_MATMUL_F32,
    },
    WgslKernelSpec {
        name: "gqa_attention",
        entry_point: "main",
        workgroup_size: [64, 1, 1],
        source: WGSL_GQA_ATTENTION,
    },
];
