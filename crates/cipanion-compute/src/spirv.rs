//! Pure-Rust Zero-Dependency SPIR-V 1.0 Compute Shader Assembler for Vulkan 1.1+ GPUs
//! (AMD Radeon, Intel Arc/Iris, NVIDIA, Apple MoltenVK, Qualcomm Adreno).
//!
//! Emits spec-compliant SPIR-V binary bytecode (`0x07230203`) directly in memory with **zero
//! external compiler dependencies** (no `glslc`, `shaderc`, `naga`, or Vulkan SDK required).

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V Opcodes
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN_EQUAL: u16 = 173;
const OP_U_LESS_THAN: u16 = 176;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_SELECT: u16 = 169;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// GLSL.std.450 extended instruction opcodes
const GLSL_TANH: u32 = 21;
const GLSL_EXP: u32 = 27;
const GLSL_FMAX: u32 = 40;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

// Capabilities / Modes / Storage Classes / Decorations
const CAP_SHADER: u32 = 1;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const EXEC_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_UNIFORM: u32 = 2;
const SC_INPUT: u32 = 1;
const SC_FUNCTION: u32 = 7;

const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

struct SpvAsm {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvAsm {
    fn new() -> Self {
        Self {
            words: vec![SPIRV_MAGIC, SPIRV_VERSION_1_0, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let word_count = (1 + operands.len()) as u32;
        self.words.push((word_count << 16) | (opcode as u32));
        self.words.extend_from_slice(operands);
    }

    fn op_entry_point(&mut self, func_id: u32, name: &str, interfaces: &[u32]) {
        let mut ops = vec![EXEC_GLCOMPUTE, func_id];
        encode_spv_string(name, &mut ops);
        ops.extend_from_slice(interfaces);
        self.op(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

fn encode_spv_string(s: &str, out: &mut Vec<u32>) {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1; // include NUL terminator
    let n_words = total.div_ceil(4);
    for w in 0..n_words {
        let mut word = 0u32;
        for b in 0..4 {
            let idx = w * 4 + b;
            let val = if idx < bytes.len() { bytes[idx] } else { 0 };
            word |= (val as u32) << (b * 8);
        }
        out.push(word);
    }
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot(W[row, :], X[:])` for `F32` weights.
///
/// Bindings (DescriptorSet 0):
/// - `binding = 0`: `buffer W { float data[]; }` (row-major `[n_rows * n_cols]`)
/// - `binding = 1`: `buffer X { float data[]; }` (`[n_cols]`)
/// - `binding = 2`: `buffer Y { float data[]; }` (`[n_rows]`)
/// - `binding = 3`: `buffer Params { uint n_rows; uint n_cols; }`
pub fn build_spirv_matvec_f32() -> Vec<u32> {
    let mut a = SpvAsm::new();

    // Allocate core IDs up front
    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_w = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_f32_0 = a.id();

    // Header: Capabilities, MemoryModel, EntryPoint, ExecutionMode
    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    // Decorations
    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    // Types & Constants
    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_w, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);

    // Function main()
    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_loop_hdr = a.id();
    let lbl_loop_body = a.id();
    let lbl_loop_cont = a.id();
    let lbl_loop_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_k = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_k, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let row_base = a.id();
    a.op(OP_I_MUL, &[ty_u32, row_base, row, n_cols]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_k, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_loop_hdr]);

    a.op(OP_LABEL, &[lbl_loop_hdr]);
    let cur_k = a.id();
    let cond = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_k, var_k]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond, cur_k, n_cols]);
    a.op(OP_LOOP_MERGE, &[lbl_loop_end, lbl_loop_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond, lbl_loop_body, lbl_loop_end]);

    a.op(OP_LABEL, &[lbl_loop_body]);
    let w_idx = a.id();
    let p_w = a.id();
    let wv = a.id();
    let p_x = a.id();
    let xv = a.id();
    let prod = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();
    a.op(OP_I_ADD, &[ty_u32, w_idx, row_base, cur_k]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_w, var_w, c_u32_0, w_idx]);
    a.op(OP_LOAD, &[ty_f32, wv, p_w]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x, var_x, c_u32_0, cur_k]);
    a.op(OP_LOAD, &[ty_f32, xv, p_x]);
    a.op(OP_F_MUL, &[ty_f32, prod, wv, xv]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, prod]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_loop_cont]);

    a.op(OP_LABEL, &[lbl_loop_cont]);
    let next_k = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_k, cur_k, c_u32_1]);
    a.op(OP_STORE, &[var_k, next_k]);
    a.op(OP_BRANCH, &[lbl_loop_hdr]);

    a.op(OP_LABEL, &[lbl_loop_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_q8_0(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`i32`/`f32` instructions (no 8-bit
/// storage or fp16 extension required).
pub fn build_spirv_matvec_q8_0() -> Vec<u32> {
    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_i32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    // Constants
    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_16 = a.id();
    let c_u32_24 = a.id();
    let c_u32_32 = a.id();
    let c_u32_34 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_INT, &[ty_i32, 32, 1]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_24, 24]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_32, 32]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_34, 34]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    // 2^-24 = 0x33800000 for IEEE-754 f16 subnormal decoding
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    // Helper closure to read byte at `byte_off` from `var_w` (packed u32[])
    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_blk_hdr = a.id();
    let lbl_blk_body = a.id();
    let lbl_blk_cont = a.id();
    let lbl_blk_end = a.id();
    let lbl_j_hdr = a.id();
    let lbl_j_body = a.id();
    let lbl_j_cont = a.id();
    let lbl_j_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_blk = a.id();
    let var_j = a.id();
    let var_sub = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_j, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_sub, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = a.id();
    let row_blocks = a.id();
    let row_byte_base = a.id();
    a.op(OP_U_DIV, &[ty_u32, n_blocks, n_cols, c_u32_32]);
    let _unused_mod = OP_U_MOD; // kept for completeness
    a.op(OP_I_MUL, &[ty_u32, row_blocks, row, n_blocks]);
    a.op(OP_I_MUL, &[ty_u32, row_byte_base, row_blocks, c_u32_34]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_blk, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_hdr]);
    let cur_blk = a.id();
    let cond_blk = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_blk, var_blk]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_blk, cur_blk, n_blocks]);
    a.op(OP_LOOP_MERGE, &[lbl_blk_end, lbl_blk_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_blk, lbl_blk_body, lbl_blk_end]);

    a.op(OP_LABEL, &[lbl_blk_body]);
    let blk_rel = a.id();
    let blk_off = a.id();
    let blk_off1 = a.id();
    a.op(OP_I_MUL, &[ty_u32, blk_rel, cur_blk, c_u32_34]);
    a.op(OP_I_ADD, &[ty_u32, blk_off, row_byte_base, blk_rel]);
    a.op(OP_I_ADD, &[ty_u32, blk_off1, blk_off, c_u32_1]);

    // Decode f16 scale d from blk_off[0..2]
    let d_lo = emit_read_byte(&mut a, blk_off);
    let d_hi = emit_read_byte(&mut a, blk_off1);
    let d_hi_sh = a.id();
    let d_u16 = a.id();
    let d_sign = a.id();
    let d_sign_sh = a.id();
    let d_em = a.id();
    let is_sub = a.id();
    let norm_add = a.id();
    let norm_bits = a.id();
    let sub_f = a.id();
    let sub_scaled = a.id();
    let sub_bits = a.id();
    let mag_bits = a.id();
    let f32_bits = a.id();
    let d_f32 = a.id();

    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d_hi_sh, d_hi, c_u32_8]);
    a.op(OP_BITWISE_OR, &[ty_u32, d_u16, d_lo, d_hi_sh]);
    a.op(OP_BITWISE_AND, &[ty_u32, d_sign, d_u16, c_u32_8000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d_sign_sh, d_sign, c_u32_16]);
    a.op(OP_BITWISE_AND, &[ty_u32, d_em, d_u16, c_u32_7fff]);
    a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, d_em, c_u32_0400]);
    a.op(OP_I_ADD, &[ty_u32, norm_add, d_em, c_u32_1c000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, d_em]);
    a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
    a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
    a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
    a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, d_sign_sh, mag_bits]);
    a.op(OP_BITCAST, &[ty_f32, d_f32, f32_bits]);

    let qs_base = a.id();
    let x_base = a.id();
    a.op(OP_I_ADD, &[ty_u32, qs_base, blk_off, c_u32_2]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, x_base, cur_blk, c_u32_5]);
    a.op(OP_STORE, &[var_sub, c_f32_0]);
    a.op(OP_STORE, &[var_j, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_j_hdr]);

    a.op(OP_LABEL, &[lbl_j_hdr]);
    let cur_j = a.id();
    let cond_j = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_j, var_j]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_j, cur_j, c_u32_32]);
    a.op(OP_LOOP_MERGE, &[lbl_j_end, lbl_j_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_j, lbl_j_body, lbl_j_end]);

    a.op(OP_LABEL, &[lbl_j_body]);
    let q_off = a.id();
    a.op(OP_I_ADD, &[ty_u32, q_off, qs_base, cur_j]);
    let q_u8 = emit_read_byte(&mut a, q_off);
    // Sign-extend u8 -> i32 via (q << 24) >>_arith 24
    let q_shl = a.id();
    let q_i32_shl = a.id();
    let q_i32 = a.id();
    let q_f32 = a.id();
    let x_idx = a.id();
    let p_x = a.id();
    let xv = a.id();
    let prod = a.id();
    let prev_sub = a.id();
    let new_sub = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, q_shl, q_u8, c_u32_24]);
    a.op(OP_BITCAST, &[ty_i32, q_i32_shl, q_shl]);
    a.op(OP_SHIFT_RIGHT_ARITHMETIC, &[ty_i32, q_i32, q_i32_shl, c_u32_24]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q_f32, q_i32]);
    a.op(OP_I_ADD, &[ty_u32, x_idx, x_base, cur_j]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x, var_x, c_u32_0, x_idx]);
    a.op(OP_LOAD, &[ty_f32, xv, p_x]);
    a.op(OP_F_MUL, &[ty_f32, prod, q_f32, xv]);
    a.op(OP_LOAD, &[ty_f32, prev_sub, var_sub]);
    a.op(OP_F_ADD, &[ty_f32, new_sub, prev_sub, prod]);
    a.op(OP_STORE, &[var_sub, new_sub]);
    a.op(OP_BRANCH, &[lbl_j_cont]);

    a.op(OP_LABEL, &[lbl_j_cont]);
    let next_j = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_j, cur_j, c_u32_1]);
    a.op(OP_STORE, &[var_j, next_j]);
    a.op(OP_BRANCH, &[lbl_j_hdr]);

    a.op(OP_LABEL, &[lbl_j_end]);
    let sub_sum = a.id();
    let scaled_blk = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();
    a.op(OP_LOAD, &[ty_f32, sub_sum, var_sub]);
    a.op(OP_F_MUL, &[ty_f32, scaled_blk, sub_sum, d_f32]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, scaled_blk]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_blk_cont]);

    a.op(OP_LABEL, &[lbl_blk_cont]);
    let next_blk = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_blk, cur_blk, c_u32_1]);
    a.op(OP_STORE, &[var_blk, next_blk]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    let _ = c_u32_4;
    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_q4_0(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`i32`/`f32` instructions.
///
/// GGML `Q4_0` block layout (18 bytes = 32 weights):
/// - `bytes[0..2]`: IEEE-754 `f16` scale `d`
/// - `bytes[2..18]`: 16 packed bytes where `qs[j] & 0xF` is weight `j` and `qs[j] >> 4` is weight `16 + j` (offset by `-8`).
pub fn build_spirv_matvec_q4_0() -> Vec<u32> {
    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_i32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    // Constants
    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_15 = a.id();
    let c_u32_16 = a.id();
    let c_u32_18 = a.id();
    let c_u32_32 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_i32_8 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_INT, &[ty_i32, 32, 1]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_15, 15]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_18, 18]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_32, 32]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_i32, c_i32_8, 8]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_blk_hdr = a.id();
    let lbl_blk_body = a.id();
    let lbl_blk_cont = a.id();
    let lbl_blk_end = a.id();
    let lbl_j_hdr = a.id();
    let lbl_j_body = a.id();
    let lbl_j_cont = a.id();
    let lbl_j_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_blk = a.id();
    let var_j = a.id();
    let var_sub = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_j, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_sub, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = a.id();
    let row_blocks = a.id();
    let row_byte_base = a.id();
    a.op(OP_U_DIV, &[ty_u32, n_blocks, n_cols, c_u32_32]);
    a.op(OP_I_MUL, &[ty_u32, row_blocks, row, n_blocks]);
    a.op(OP_I_MUL, &[ty_u32, row_byte_base, row_blocks, c_u32_18]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_blk, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_hdr]);
    let cur_blk = a.id();
    let cond_blk = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_blk, var_blk]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_blk, cur_blk, n_blocks]);
    a.op(OP_LOOP_MERGE, &[lbl_blk_end, lbl_blk_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_blk, lbl_blk_body, lbl_blk_end]);

    a.op(OP_LABEL, &[lbl_blk_body]);
    let blk_rel = a.id();
    let blk_off = a.id();
    let blk_off1 = a.id();
    a.op(OP_I_MUL, &[ty_u32, blk_rel, cur_blk, c_u32_18]);
    a.op(OP_I_ADD, &[ty_u32, blk_off, row_byte_base, blk_rel]);
    a.op(OP_I_ADD, &[ty_u32, blk_off1, blk_off, c_u32_1]);

    // Decode IEEE-754 f16 scale `d`
    let d_lo = emit_read_byte(&mut a, blk_off);
    let d_hi = emit_read_byte(&mut a, blk_off1);
    let d_hi_sh = a.id();
    let d_u16 = a.id();
    let d_sign = a.id();
    let d_sign_sh = a.id();
    let d_em = a.id();
    let is_sub = a.id();
    let norm_add = a.id();
    let norm_bits = a.id();
    let sub_f = a.id();
    let sub_scaled = a.id();
    let sub_bits = a.id();
    let mag_bits = a.id();
    let f32_bits = a.id();
    let d_f32 = a.id();

    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d_hi_sh, d_hi, c_u32_8]);
    a.op(OP_BITWISE_OR, &[ty_u32, d_u16, d_lo, d_hi_sh]);
    a.op(OP_BITWISE_AND, &[ty_u32, d_sign, d_u16, c_u32_8000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d_sign_sh, d_sign, c_u32_16]);
    a.op(OP_BITWISE_AND, &[ty_u32, d_em, d_u16, c_u32_7fff]);
    a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, d_em, c_u32_0400]);
    a.op(OP_I_ADD, &[ty_u32, norm_add, d_em, c_u32_1c000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, d_em]);
    a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
    a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
    a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
    a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, d_sign_sh, mag_bits]);
    a.op(OP_BITCAST, &[ty_f32, d_f32, f32_bits]);

    let qs_base = a.id();
    let x_base = a.id();
    a.op(OP_I_ADD, &[ty_u32, qs_base, blk_off, c_u32_2]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, x_base, cur_blk, c_u32_5]);
    a.op(OP_STORE, &[var_sub, c_f32_0]);
    a.op(OP_STORE, &[var_j, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_j_hdr]);

    // Loop j = 0..16 (two weights per byte: lo at x_base + j, hi at x_base + 16 + j)
    a.op(OP_LABEL, &[lbl_j_hdr]);
    let cur_j = a.id();
    let cond_j = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_j, var_j]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_j, cur_j, c_u32_16]);
    a.op(OP_LOOP_MERGE, &[lbl_j_end, lbl_j_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_j, lbl_j_body, lbl_j_end]);

    a.op(OP_LABEL, &[lbl_j_body]);
    let q_off = a.id();
    a.op(OP_I_ADD, &[ty_u32, q_off, qs_base, cur_j]);
    let q_byte = emit_read_byte(&mut a, q_off);

    let q_lo_u = a.id();
    let q_lo_i = a.id();
    let q_lo_s = a.id();
    let q_lo_f = a.id();
    let x_idx_lo = a.id();
    let p_x_lo = a.id();
    let x_lo = a.id();
    let prod_lo = a.id();

    let q_hi_u = a.id();
    let q_hi_i = a.id();
    let q_hi_s = a.id();
    let q_hi_f = a.id();
    let x_idx_hi = a.id();
    let p_x_hi = a.id();
    let x_hi = a.id();
    let prod_hi = a.id();

    let pair_sum = a.id();
    let prev_sub = a.id();
    let new_sub = a.id();

    a.op(OP_BITWISE_AND, &[ty_u32, q_lo_u, q_byte, c_u32_15]);
    a.op(OP_BITCAST, &[ty_i32, q_lo_i, q_lo_u]);
    a.op(OP_I_SUB, &[ty_i32, q_lo_s, q_lo_i, c_i32_8]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q_lo_f, q_lo_s]);
    a.op(OP_I_ADD, &[ty_u32, x_idx_lo, x_base, cur_j]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x_lo, var_x, c_u32_0, x_idx_lo]);
    a.op(OP_LOAD, &[ty_f32, x_lo, p_x_lo]);
    a.op(OP_F_MUL, &[ty_f32, prod_lo, q_lo_f, x_lo]);

    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, q_hi_u, q_byte, c_u32_4]);
    a.op(OP_BITCAST, &[ty_i32, q_hi_i, q_hi_u]);
    a.op(OP_I_SUB, &[ty_i32, q_hi_s, q_hi_i, c_i32_8]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q_hi_f, q_hi_s]);
    a.op(OP_I_ADD, &[ty_u32, x_idx_hi, x_idx_lo, c_u32_16]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x_hi, var_x, c_u32_0, x_idx_hi]);
    a.op(OP_LOAD, &[ty_f32, x_hi, p_x_hi]);
    a.op(OP_F_MUL, &[ty_f32, prod_hi, q_hi_f, x_hi]);

    a.op(OP_F_ADD, &[ty_f32, pair_sum, prod_lo, prod_hi]);
    a.op(OP_LOAD, &[ty_f32, prev_sub, var_sub]);
    a.op(OP_F_ADD, &[ty_f32, new_sub, prev_sub, pair_sum]);
    a.op(OP_STORE, &[var_sub, new_sub]);
    a.op(OP_BRANCH, &[lbl_j_cont]);

    a.op(OP_LABEL, &[lbl_j_cont]);
    let next_j = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_j, cur_j, c_u32_1]);
    a.op(OP_STORE, &[var_j, next_j]);
    a.op(OP_BRANCH, &[lbl_j_hdr]);

    a.op(OP_LABEL, &[lbl_j_end]);
    let sub_sum = a.id();
    let scaled_blk = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();
    a.op(OP_LOAD, &[ty_f32, sub_sum, var_sub]);
    a.op(OP_F_MUL, &[ty_f32, scaled_blk, sub_sum, d_f32]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, scaled_blk]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_blk_cont]);

    a.op(OP_LABEL, &[lbl_blk_cont]);
    let next_blk = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_blk, cur_blk, c_u32_1]);
    a.op(OP_STORE, &[var_blk, next_blk]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_q4_k(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`f32` instructions.
///
/// GGML `Q4_K` super-block layout (144 bytes = 256 weights = 4 chunks of 64 weights):
/// - `bytes[0..2]`: `f16 d`, `bytes[2..4]`: `f16 dmin`
/// - `bytes[4..16]`: 12 packed bytes encoding 8 6-bit scales (`sc`) and 8 6-bit mins (`m`)
/// - `bytes[16..144]`: 128 packed nibble bytes (`chunk` 0..4, 32 bytes each: low nibble = 32 weights, high nibble = next 32 weights).
pub fn build_spirv_matvec_q4_k() -> Vec<u32> {
    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    // Constants
    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_6 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_15 = a.id();
    let c_u32_16 = a.id();
    let c_u32_32 = a.id();
    let c_u32_63 = a.id();
    let c_u32_144 = a.id();
    let c_u32_256 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_6, 6]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_15, 15]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_32, 32]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_63, 63]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_144, 144]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_256, 256]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    let emit_decode_f16 = |a: &mut SpvAsm, off_lo: u32| -> u32 {
        let off_hi = a.id();
        a.op(OP_I_ADD, &[ty_u32, off_hi, off_lo, c_u32_1]);
        let lo = emit_read_byte(a, off_lo);
        let hi = emit_read_byte(a, off_hi);
        let hi_sh = a.id();
        let u16v = a.id();
        let sign = a.id();
        let sign_sh = a.id();
        let em = a.id();
        let is_sub = a.id();
        let norm_add = a.id();
        let norm_bits = a.id();
        let sub_f = a.id();
        let sub_scaled = a.id();
        let sub_bits = a.id();
        let mag_bits = a.id();
        let f32_bits = a.id();
        let out_f32 = a.id();
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi_sh, hi, c_u32_8]);
        a.op(OP_BITWISE_OR, &[ty_u32, u16v, lo, hi_sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, sign, u16v, c_u32_8000]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sign_sh, sign, c_u32_16]);
        a.op(OP_BITWISE_AND, &[ty_u32, em, u16v, c_u32_7fff]);
        a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, em, c_u32_0400]);
        a.op(OP_I_ADD, &[ty_u32, norm_add, em, c_u32_1c000]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, em]);
        a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
        a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
        a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
        a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, sign_sh, mag_bits]);
        a.op(OP_BITCAST, &[ty_f32, out_f32, f32_bits]);
        out_f32
    };

    // Decodes `(sc_f32, m_f32)` for sub-block index `idx` (0..8) from `scales_base` (12 bytes).
    let emit_get_scale_min_k4 = |a: &mut SpvAsm, scales_base: u32, idx: u32| -> (u32, u32) {
        let is_low = a.id();
        a.op(OP_U_LESS_THAN, &[ty_bool, is_low, idx, c_u32_4]);

        // Load scales[idx], scales[idx + 4], and scales[idx - 4] (masked safely via select)
        let off_idx = a.id();
        let off_p4 = a.id();
        let idx_m4_raw = a.id();
        let idx_m4 = a.id();
        let off_m4 = a.id();
        a.op(OP_I_ADD, &[ty_u32, off_idx, scales_base, idx]);
        a.op(OP_I_ADD, &[ty_u32, off_p4, off_idx, c_u32_4]);
        a.op(OP_I_SUB, &[ty_u32, idx_m4_raw, idx, c_u32_4]);
        a.op(OP_SELECT, &[ty_u32, idx_m4, is_low, c_u32_0, idx_m4_raw]);
        a.op(OP_I_ADD, &[ty_u32, off_m4, scales_base, idx_m4]);

        let s_idx = emit_read_byte(a, off_idx);
        let s_p4 = emit_read_byte(a, off_p4);
        let s_m4 = emit_read_byte(a, off_m4);

        // Low branch (idx < 4): sc = s_idx & 63, m = s_p4 & 63
        let sc_lo = a.id();
        let m_lo = a.id();
        a.op(OP_BITWISE_AND, &[ty_u32, sc_lo, s_idx, c_u32_63]);
        a.op(OP_BITWISE_AND, &[ty_u32, m_lo, s_p4, c_u32_63]);

        // High branch (idx >= 4):
        //   sc = (s_p4 & 0xF) | ((s_m4 >> 6) << 4)
        //   m  = (s_p4 >> 4)  | ((s_idx >> 6) << 4)
        let sp4_lo = a.id();
        let sm4_hi = a.id();
        let sm4_hi_sh = a.id();
        let sc_hi = a.id();
        a.op(OP_BITWISE_AND, &[ty_u32, sp4_lo, s_p4, c_u32_15]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, sm4_hi, s_m4, c_u32_6]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sm4_hi_sh, sm4_hi, c_u32_4]);
        a.op(OP_BITWISE_OR, &[ty_u32, sc_hi, sp4_lo, sm4_hi_sh]);

        let sp4_hi = a.id();
        let sidx_hi = a.id();
        let sidx_hi_sh = a.id();
        let m_hi = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, sp4_hi, s_p4, c_u32_4]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, sidx_hi, s_idx, c_u32_6]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sidx_hi_sh, sidx_hi, c_u32_4]);
        a.op(OP_BITWISE_OR, &[ty_u32, m_hi, sp4_hi, sidx_hi_sh]);

        let sc_u = a.id();
        let m_u = a.id();
        let sc_f = a.id();
        let m_f = a.id();
        a.op(OP_SELECT, &[ty_u32, sc_u, is_low, sc_lo, sc_hi]);
        a.op(OP_SELECT, &[ty_u32, m_u, is_low, m_lo, m_hi]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, sc_f, sc_u]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, m_f, m_u]);
        (sc_f, m_f)
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_blk_hdr = a.id();
    let lbl_blk_body = a.id();
    let lbl_blk_cont = a.id();
    let lbl_blk_end = a.id();
    let lbl_ch_hdr = a.id();
    let lbl_ch_body = a.id();
    let lbl_ch_cont = a.id();
    let lbl_ch_end = a.id();
    let lbl_l_hdr = a.id();
    let lbl_l_body = a.id();
    let lbl_l_cont = a.id();
    let lbl_l_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_blk = a.id();
    let var_ch = a.id();
    let var_l = a.id();
    let var_qsum1 = a.id();
    let var_xsum1 = a.id();
    let var_qsum2 = a.id();
    let var_xsum2 = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_ch, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_l, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_qsum1, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_xsum1, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_qsum2, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_xsum2, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = a.id();
    let row_blocks = a.id();
    let row_byte_base = a.id();
    a.op(OP_U_DIV, &[ty_u32, n_blocks, n_cols, c_u32_256]);
    a.op(OP_I_MUL, &[ty_u32, row_blocks, row, n_blocks]);
    a.op(OP_I_MUL, &[ty_u32, row_byte_base, row_blocks, c_u32_144]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_blk, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    // Super-block loop: cur_blk = 0..n_blocks
    a.op(OP_LABEL, &[lbl_blk_hdr]);
    let cur_blk = a.id();
    let cond_blk = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_blk, var_blk]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_blk, cur_blk, n_blocks]);
    a.op(OP_LOOP_MERGE, &[lbl_blk_end, lbl_blk_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_blk, lbl_blk_body, lbl_blk_end]);

    a.op(OP_LABEL, &[lbl_blk_body]);
    let blk_rel = a.id();
    let blk_off = a.id();
    let dmin_off = a.id();
    let scales_base = a.id();
    let qs_base = a.id();
    let blk_x_base = a.id();
    a.op(OP_I_MUL, &[ty_u32, blk_rel, cur_blk, c_u32_144]);
    a.op(OP_I_ADD, &[ty_u32, blk_off, row_byte_base, blk_rel]);
    a.op(OP_I_ADD, &[ty_u32, dmin_off, blk_off, c_u32_2]);
    a.op(OP_I_ADD, &[ty_u32, scales_base, blk_off, c_u32_4]);
    a.op(OP_I_ADD, &[ty_u32, qs_base, blk_off, c_u32_16]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, blk_x_base, cur_blk, c_u32_8]);

    let d_f32 = emit_decode_f16(&mut a, blk_off);
    let dmin_f32 = emit_decode_f16(&mut a, dmin_off);

    a.op(OP_STORE, &[var_ch, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_ch_hdr]);

    // Chunk loop: cur_ch = 0..4 (each chunk = 64 weights = 32 bytes)
    a.op(OP_LABEL, &[lbl_ch_hdr]);
    let cur_ch = a.id();
    let cond_ch = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_ch, var_ch]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_ch, cur_ch, c_u32_4]);
    a.op(OP_LOOP_MERGE, &[lbl_ch_end, lbl_ch_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_ch, lbl_ch_body, lbl_ch_end]);

    a.op(OP_LABEL, &[lbl_ch_body]);
    let is1 = a.id();
    let is2 = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, is1, cur_ch, c_u32_1]);
    a.op(OP_I_ADD, &[ty_u32, is2, is1, c_u32_1]);
    let (sc1_f, m1_f) = emit_get_scale_min_k4(&mut a, scales_base, is1);
    let (sc2_f, m2_f) = emit_get_scale_min_k4(&mut a, scales_base, is2);

    let d1 = a.id();
    let min1 = a.id();
    let d2 = a.id();
    let min2 = a.id();
    a.op(OP_F_MUL, &[ty_f32, d1, d_f32, sc1_f]);
    a.op(OP_F_MUL, &[ty_f32, min1, dmin_f32, m1_f]);
    a.op(OP_F_MUL, &[ty_f32, d2, d_f32, sc2_f]);
    a.op(OP_F_MUL, &[ty_f32, min2, dmin_f32, m2_f]);

    let ch_q_rel = a.id();
    let ch_q_base = a.id();
    let ch_x_rel = a.id();
    let ch_x_base = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ch_q_rel, cur_ch, c_u32_5]); // cur_ch * 32
    a.op(OP_I_ADD, &[ty_u32, ch_q_base, qs_base, ch_q_rel]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ch_x_rel, cur_ch, c_u32_6]); // cur_ch * 64
    a.op(OP_I_ADD, &[ty_u32, ch_x_base, blk_x_base, ch_x_rel]);

    a.op(OP_STORE, &[var_qsum1, c_f32_0]);
    a.op(OP_STORE, &[var_xsum1, c_f32_0]);
    a.op(OP_STORE, &[var_qsum2, c_f32_0]);
    a.op(OP_STORE, &[var_xsum2, c_f32_0]);
    a.op(OP_STORE, &[var_l, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_l_hdr]);

    // Inner loop: cur_l = 0..32
    a.op(OP_LABEL, &[lbl_l_hdr]);
    let cur_l = a.id();
    let cond_l = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_l, var_l]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_l, cur_l, c_u32_32]);
    a.op(OP_LOOP_MERGE, &[lbl_l_end, lbl_l_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_l, lbl_l_body, lbl_l_end]);

    a.op(OP_LABEL, &[lbl_l_body]);
    let q_off = a.id();
    a.op(OP_I_ADD, &[ty_u32, q_off, ch_q_base, cur_l]);
    let q_byte = emit_read_byte(&mut a, q_off);

    let q_lo_u = a.id();
    let q_lo_f = a.id();
    let q_hi_u = a.id();
    let q_hi_f = a.id();
    let x_idx1 = a.id();
    let x_idx2 = a.id();
    let p_x1 = a.id();
    let p_x2 = a.id();
    let x1 = a.id();
    let x2 = a.id();
    let prod1 = a.id();
    let prod2 = a.id();
    let pq1 = a.id();
    let nq1 = a.id();
    let px1 = a.id();
    let nx1 = a.id();
    let pq2 = a.id();
    let nq2 = a.id();
    let px2 = a.id();
    let nx2 = a.id();

    a.op(OP_BITWISE_AND, &[ty_u32, q_lo_u, q_byte, c_u32_15]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, q_lo_f, q_lo_u]);
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, q_hi_u, q_byte, c_u32_4]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, q_hi_f, q_hi_u]);

    a.op(OP_I_ADD, &[ty_u32, x_idx1, ch_x_base, cur_l]);
    a.op(OP_I_ADD, &[ty_u32, x_idx2, x_idx1, c_u32_32]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x1, var_x, c_u32_0, x_idx1]);
    a.op(OP_LOAD, &[ty_f32, x1, p_x1]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x2, var_x, c_u32_0, x_idx2]);
    a.op(OP_LOAD, &[ty_f32, x2, p_x2]);

    a.op(OP_F_MUL, &[ty_f32, prod1, q_lo_f, x1]);
    a.op(OP_F_MUL, &[ty_f32, prod2, q_hi_f, x2]);

    a.op(OP_LOAD, &[ty_f32, pq1, var_qsum1]);
    a.op(OP_F_ADD, &[ty_f32, nq1, pq1, prod1]);
    a.op(OP_STORE, &[var_qsum1, nq1]);

    a.op(OP_LOAD, &[ty_f32, px1, var_xsum1]);
    a.op(OP_F_ADD, &[ty_f32, nx1, px1, x1]);
    a.op(OP_STORE, &[var_xsum1, nx1]);

    a.op(OP_LOAD, &[ty_f32, pq2, var_qsum2]);
    a.op(OP_F_ADD, &[ty_f32, nq2, pq2, prod2]);
    a.op(OP_STORE, &[var_qsum2, nq2]);

    a.op(OP_LOAD, &[ty_f32, px2, var_xsum2]);
    a.op(OP_F_ADD, &[ty_f32, nx2, px2, x2]);
    a.op(OP_STORE, &[var_xsum2, nx2]);
    a.op(OP_BRANCH, &[lbl_l_cont]);

    a.op(OP_LABEL, &[lbl_l_cont]);
    let next_l = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_l, cur_l, c_u32_1]);
    a.op(OP_STORE, &[var_l, next_l]);
    a.op(OP_BRANCH, &[lbl_l_hdr]);

    a.op(OP_LABEL, &[lbl_l_end]);
    let fq1 = a.id();
    let fx1 = a.id();
    let fq2 = a.id();
    let fx2 = a.id();
    let t1a = a.id();
    let t1b = a.id();
    let t1 = a.id();
    let t2a = a.id();
    let t2b = a.id();
    let t2 = a.id();
    let ch_sum = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();

    a.op(OP_LOAD, &[ty_f32, fq1, var_qsum1]);
    a.op(OP_LOAD, &[ty_f32, fx1, var_xsum1]);
    a.op(OP_LOAD, &[ty_f32, fq2, var_qsum2]);
    a.op(OP_LOAD, &[ty_f32, fx2, var_xsum2]);
    a.op(OP_F_MUL, &[ty_f32, t1a, d1, fq1]);
    a.op(OP_F_MUL, &[ty_f32, t1b, min1, fx1]);
    a.op(OP_F_SUB, &[ty_f32, t1, t1a, t1b]);
    a.op(OP_F_MUL, &[ty_f32, t2a, d2, fq2]);
    a.op(OP_F_MUL, &[ty_f32, t2b, min2, fx2]);
    a.op(OP_F_SUB, &[ty_f32, t2, t2a, t2b]);
    a.op(OP_F_ADD, &[ty_f32, ch_sum, t1, t2]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, ch_sum]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_ch_cont]);

    a.op(OP_LABEL, &[lbl_ch_cont]);
    let next_ch = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_ch, cur_ch, c_u32_1]);
    a.op(OP_STORE, &[var_ch, next_ch]);
    a.op(OP_BRANCH, &[lbl_ch_hdr]);

    a.op(OP_LABEL, &[lbl_ch_end]);
    a.op(OP_BRANCH, &[lbl_blk_cont]);

    a.op(OP_LABEL, &[lbl_blk_cont]);
    let next_blk = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_blk, cur_blk, c_u32_1]);
    a.op(OP_STORE, &[var_blk, next_blk]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_f16(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`f32` instructions (no `VK_KHR_16bit_storage`
/// or `Float16` capability required).
///
/// GGML `F16` row layout (`2 * n_cols` bytes): IEEE-754 half-precision floats packed little-endian.
pub fn build_spirv_matvec_f16() -> Vec<u32> {
    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_16 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_k_hdr = a.id();
    let lbl_k_body = a.id();
    let lbl_k_cont = a.id();
    let lbl_k_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_k = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_k, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let row_elems = a.id();
    let row_byte_base = a.id();
    a.op(OP_I_MUL, &[ty_u32, row_elems, row, n_cols]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, row_byte_base, row_elems, c_u32_1]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_k, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_k_hdr]);

    a.op(OP_LABEL, &[lbl_k_hdr]);
    let cur_k = a.id();
    let cond_k = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_k, var_k]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_k, cur_k, n_cols]);
    a.op(OP_LOOP_MERGE, &[lbl_k_end, lbl_k_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_k, lbl_k_body, lbl_k_end]);

    a.op(OP_LABEL, &[lbl_k_body]);
    let k_bytes = a.id();
    let off_lo = a.id();
    let off_hi = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, k_bytes, cur_k, c_u32_1]);
    a.op(OP_I_ADD, &[ty_u32, off_lo, row_byte_base, k_bytes]);
    a.op(OP_I_ADD, &[ty_u32, off_hi, off_lo, c_u32_1]);

    let lo = emit_read_byte(&mut a, off_lo);
    let hi = emit_read_byte(&mut a, off_hi);
    let hi_sh = a.id();
    let u16v = a.id();
    let sign = a.id();
    let sign_sh = a.id();
    let em = a.id();
    let is_sub = a.id();
    let norm_add = a.id();
    let norm_bits = a.id();
    let sub_f = a.id();
    let sub_scaled = a.id();
    let sub_bits = a.id();
    let mag_bits = a.id();
    let f32_bits = a.id();
    let wv = a.id();
    let p_x = a.id();
    let xv = a.id();
    let prod = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();

    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi_sh, hi, c_u32_8]);
    a.op(OP_BITWISE_OR, &[ty_u32, u16v, lo, hi_sh]);
    a.op(OP_BITWISE_AND, &[ty_u32, sign, u16v, c_u32_8000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sign_sh, sign, c_u32_16]);
    a.op(OP_BITWISE_AND, &[ty_u32, em, u16v, c_u32_7fff]);
    a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, em, c_u32_0400]);
    a.op(OP_I_ADD, &[ty_u32, norm_add, em, c_u32_1c000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, em]);
    a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
    a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
    a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
    a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, sign_sh, mag_bits]);
    a.op(OP_BITCAST, &[ty_f32, wv, f32_bits]);

    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x, var_x, c_u32_0, cur_k]);
    a.op(OP_LOAD, &[ty_f32, xv, p_x]);
    a.op(OP_F_MUL, &[ty_f32, prod, wv, xv]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, prod]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_k_cont]);

    a.op(OP_LABEL, &[lbl_k_cont]);
    let next_k = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_k, cur_k, c_u32_1]);
    a.op(OP_STORE, &[var_k, next_k]);
    a.op(OP_BRANCH, &[lbl_k_hdr]);

    a.op(OP_LABEL, &[lbl_k_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_q5_k(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`f32` instructions.
///
/// GGML `Q5_K` super-block layout (176 bytes = 256 weights = 4 chunks of 64 weights):
/// - `bytes[0..2]`: `f16 d`, `bytes[2..4]`: `f16 dmin`
/// - `bytes[4..16]`: 12 packed bytes encoding 8 6-bit scales (`sc`) and 8 6-bit mins (`m`)
/// - `bytes[16..48]`: 32 bytes of 5th high bits (`qh[l]`, bit `2*chunk` for lo, bit `2*chunk+1` for hi)
/// - `bytes[48..176]`: 128 packed nibble bytes (`qs`, 4 chunks × 32 bytes).
pub fn build_spirv_matvec_q5_k() -> Vec<u32> {
    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_6 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_15 = a.id();
    let c_u32_16 = a.id();
    let c_u32_32 = a.id();
    let c_u32_48 = a.id();
    let c_u32_63 = a.id();
    let c_u32_176 = a.id();
    let c_u32_256 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_6, 6]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_15, 15]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_32, 32]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_48, 48]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_63, 63]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_176, 176]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_256, 256]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    let emit_decode_f16 = |a: &mut SpvAsm, off_lo: u32| -> u32 {
        let off_hi = a.id();
        a.op(OP_I_ADD, &[ty_u32, off_hi, off_lo, c_u32_1]);
        let lo = emit_read_byte(a, off_lo);
        let hi = emit_read_byte(a, off_hi);
        let hi_sh = a.id();
        let u16v = a.id();
        let sign = a.id();
        let sign_sh = a.id();
        let em = a.id();
        let is_sub = a.id();
        let norm_add = a.id();
        let norm_bits = a.id();
        let sub_f = a.id();
        let sub_scaled = a.id();
        let sub_bits = a.id();
        let mag_bits = a.id();
        let f32_bits = a.id();
        let out_f32 = a.id();
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi_sh, hi, c_u32_8]);
        a.op(OP_BITWISE_OR, &[ty_u32, u16v, lo, hi_sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, sign, u16v, c_u32_8000]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sign_sh, sign, c_u32_16]);
        a.op(OP_BITWISE_AND, &[ty_u32, em, u16v, c_u32_7fff]);
        a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, em, c_u32_0400]);
        a.op(OP_I_ADD, &[ty_u32, norm_add, em, c_u32_1c000]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, em]);
        a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
        a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
        a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
        a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, sign_sh, mag_bits]);
        a.op(OP_BITCAST, &[ty_f32, out_f32, f32_bits]);
        out_f32
    };

    let emit_get_scale_min_k4 = |a: &mut SpvAsm, scales_base: u32, idx: u32| -> (u32, u32) {
        let is_low = a.id();
        a.op(OP_U_LESS_THAN, &[ty_bool, is_low, idx, c_u32_4]);

        let off_idx = a.id();
        let off_p4 = a.id();
        let idx_m4_raw = a.id();
        let idx_m4 = a.id();
        let off_m4 = a.id();
        a.op(OP_I_ADD, &[ty_u32, off_idx, scales_base, idx]);
        a.op(OP_I_ADD, &[ty_u32, off_p4, off_idx, c_u32_4]);
        a.op(OP_I_SUB, &[ty_u32, idx_m4_raw, idx, c_u32_4]);
        a.op(OP_SELECT, &[ty_u32, idx_m4, is_low, c_u32_0, idx_m4_raw]);
        a.op(OP_I_ADD, &[ty_u32, off_m4, scales_base, idx_m4]);

        let s_idx = emit_read_byte(a, off_idx);
        let s_p4 = emit_read_byte(a, off_p4);
        let s_m4 = emit_read_byte(a, off_m4);

        let sc_lo = a.id();
        let m_lo = a.id();
        a.op(OP_BITWISE_AND, &[ty_u32, sc_lo, s_idx, c_u32_63]);
        a.op(OP_BITWISE_AND, &[ty_u32, m_lo, s_p4, c_u32_63]);

        let sp4_lo = a.id();
        let sm4_hi = a.id();
        let sm4_hi_sh = a.id();
        let sc_hi = a.id();
        a.op(OP_BITWISE_AND, &[ty_u32, sp4_lo, s_p4, c_u32_15]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, sm4_hi, s_m4, c_u32_6]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sm4_hi_sh, sm4_hi, c_u32_4]);
        a.op(OP_BITWISE_OR, &[ty_u32, sc_hi, sp4_lo, sm4_hi_sh]);

        let sp4_hi = a.id();
        let sidx_hi = a.id();
        let sidx_hi_sh = a.id();
        let m_hi = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, sp4_hi, s_p4, c_u32_4]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, sidx_hi, s_idx, c_u32_6]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sidx_hi_sh, sidx_hi, c_u32_4]);
        a.op(OP_BITWISE_OR, &[ty_u32, m_hi, sp4_hi, sidx_hi_sh]);

        let sc_u = a.id();
        let m_u = a.id();
        let sc_f = a.id();
        let m_f = a.id();
        a.op(OP_SELECT, &[ty_u32, sc_u, is_low, sc_lo, sc_hi]);
        a.op(OP_SELECT, &[ty_u32, m_u, is_low, m_lo, m_hi]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, sc_f, sc_u]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, m_f, m_u]);
        (sc_f, m_f)
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_blk_hdr = a.id();
    let lbl_blk_body = a.id();
    let lbl_blk_cont = a.id();
    let lbl_blk_end = a.id();
    let lbl_ch_hdr = a.id();
    let lbl_ch_body = a.id();
    let lbl_ch_cont = a.id();
    let lbl_ch_end = a.id();
    let lbl_l_hdr = a.id();
    let lbl_l_body = a.id();
    let lbl_l_cont = a.id();
    let lbl_l_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_blk = a.id();
    let var_ch = a.id();
    let var_l = a.id();
    let var_qsum1 = a.id();
    let var_xsum1 = a.id();
    let var_qsum2 = a.id();
    let var_xsum2 = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_ch, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_l, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_qsum1, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_xsum1, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_qsum2, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_xsum2, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = a.id();
    let row_blocks = a.id();
    let row_byte_base = a.id();
    a.op(OP_U_DIV, &[ty_u32, n_blocks, n_cols, c_u32_256]);
    a.op(OP_I_MUL, &[ty_u32, row_blocks, row, n_blocks]);
    a.op(OP_I_MUL, &[ty_u32, row_byte_base, row_blocks, c_u32_176]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_blk, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_hdr]);
    let cur_blk = a.id();
    let cond_blk = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_blk, var_blk]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_blk, cur_blk, n_blocks]);
    a.op(OP_LOOP_MERGE, &[lbl_blk_end, lbl_blk_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_blk, lbl_blk_body, lbl_blk_end]);

    a.op(OP_LABEL, &[lbl_blk_body]);
    let blk_rel = a.id();
    let blk_off = a.id();
    let dmin_off = a.id();
    let scales_base = a.id();
    let qh_base = a.id();
    let qs_base = a.id();
    let blk_x_base = a.id();
    a.op(OP_I_MUL, &[ty_u32, blk_rel, cur_blk, c_u32_176]);
    a.op(OP_I_ADD, &[ty_u32, blk_off, row_byte_base, blk_rel]);
    a.op(OP_I_ADD, &[ty_u32, dmin_off, blk_off, c_u32_2]);
    a.op(OP_I_ADD, &[ty_u32, scales_base, blk_off, c_u32_4]);
    a.op(OP_I_ADD, &[ty_u32, qh_base, blk_off, c_u32_16]);
    a.op(OP_I_ADD, &[ty_u32, qs_base, blk_off, c_u32_48]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, blk_x_base, cur_blk, c_u32_8]);

    let d_f32 = emit_decode_f16(&mut a, blk_off);
    let dmin_f32 = emit_decode_f16(&mut a, dmin_off);

    a.op(OP_STORE, &[var_ch, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_ch_hdr]);

    a.op(OP_LABEL, &[lbl_ch_hdr]);
    let cur_ch = a.id();
    let cond_ch = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_ch, var_ch]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_ch, cur_ch, c_u32_4]);
    a.op(OP_LOOP_MERGE, &[lbl_ch_end, lbl_ch_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_ch, lbl_ch_body, lbl_ch_end]);

    a.op(OP_LABEL, &[lbl_ch_body]);
    let is1 = a.id();
    let is2 = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, is1, cur_ch, c_u32_1]);
    a.op(OP_I_ADD, &[ty_u32, is2, is1, c_u32_1]);
    let (sc1_f, m1_f) = emit_get_scale_min_k4(&mut a, scales_base, is1);
    let (sc2_f, m2_f) = emit_get_scale_min_k4(&mut a, scales_base, is2);

    let d1 = a.id();
    let min1 = a.id();
    let d2 = a.id();
    let min2 = a.id();
    a.op(OP_F_MUL, &[ty_f32, d1, d_f32, sc1_f]);
    a.op(OP_F_MUL, &[ty_f32, min1, dmin_f32, m1_f]);
    a.op(OP_F_MUL, &[ty_f32, d2, d_f32, sc2_f]);
    a.op(OP_F_MUL, &[ty_f32, min2, dmin_f32, m2_f]);

    let ch_q_rel = a.id();
    let ch_q_base = a.id();
    let ch_x_rel = a.id();
    let ch_x_base = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ch_q_rel, cur_ch, c_u32_5]);
    a.op(OP_I_ADD, &[ty_u32, ch_q_base, qs_base, ch_q_rel]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ch_x_rel, cur_ch, c_u32_6]);
    a.op(OP_I_ADD, &[ty_u32, ch_x_base, blk_x_base, ch_x_rel]);

    a.op(OP_STORE, &[var_qsum1, c_f32_0]);
    a.op(OP_STORE, &[var_xsum1, c_f32_0]);
    a.op(OP_STORE, &[var_qsum2, c_f32_0]);
    a.op(OP_STORE, &[var_xsum2, c_f32_0]);
    a.op(OP_STORE, &[var_l, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_l_hdr]);

    a.op(OP_LABEL, &[lbl_l_hdr]);
    let cur_l = a.id();
    let cond_l = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_l, var_l]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_l, cur_l, c_u32_32]);
    a.op(OP_LOOP_MERGE, &[lbl_l_end, lbl_l_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_l, lbl_l_body, lbl_l_end]);

    a.op(OP_LABEL, &[lbl_l_body]);
    let q_off = a.id();
    let qh_off = a.id();
    a.op(OP_I_ADD, &[ty_u32, q_off, ch_q_base, cur_l]);
    a.op(OP_I_ADD, &[ty_u32, qh_off, qh_base, cur_l]);
    let q_byte = emit_read_byte(&mut a, q_off);
    let qh_byte = emit_read_byte(&mut a, qh_off);

    let q_lo_raw = a.id();
    let qh_sh1 = a.id();
    let qh_b1 = a.id();
    let h1 = a.id();
    let q_lo_u = a.id();
    let q_lo_f = a.id();

    let q_hi_raw = a.id();
    let qh_sh2 = a.id();
    let qh_b2 = a.id();
    let h2 = a.id();
    let q_hi_u = a.id();
    let q_hi_f = a.id();

    let x_idx1 = a.id();
    let x_idx2 = a.id();
    let p_x1 = a.id();
    let p_x2 = a.id();
    let x1 = a.id();
    let x2 = a.id();
    let prod1 = a.id();
    let prod2 = a.id();
    let pq1 = a.id();
    let nq1 = a.id();
    let px1 = a.id();
    let nx1 = a.id();
    let pq2 = a.id();
    let nq2 = a.id();
    let px2 = a.id();
    let nx2 = a.id();

    a.op(OP_BITWISE_AND, &[ty_u32, q_lo_raw, q_byte, c_u32_15]);
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, qh_sh1, qh_byte, is1]);
    a.op(OP_BITWISE_AND, &[ty_u32, qh_b1, qh_sh1, c_u32_1]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, h1, qh_b1, c_u32_4]);
    a.op(OP_BITWISE_OR, &[ty_u32, q_lo_u, q_lo_raw, h1]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, q_lo_f, q_lo_u]);

    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, q_hi_raw, q_byte, c_u32_4]);
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, qh_sh2, qh_byte, is2]);
    a.op(OP_BITWISE_AND, &[ty_u32, qh_b2, qh_sh2, c_u32_1]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, h2, qh_b2, c_u32_4]);
    a.op(OP_BITWISE_OR, &[ty_u32, q_hi_u, q_hi_raw, h2]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, q_hi_f, q_hi_u]);

    a.op(OP_I_ADD, &[ty_u32, x_idx1, ch_x_base, cur_l]);
    a.op(OP_I_ADD, &[ty_u32, x_idx2, x_idx1, c_u32_32]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x1, var_x, c_u32_0, x_idx1]);
    a.op(OP_LOAD, &[ty_f32, x1, p_x1]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x2, var_x, c_u32_0, x_idx2]);
    a.op(OP_LOAD, &[ty_f32, x2, p_x2]);

    a.op(OP_F_MUL, &[ty_f32, prod1, q_lo_f, x1]);
    a.op(OP_F_MUL, &[ty_f32, prod2, q_hi_f, x2]);

    a.op(OP_LOAD, &[ty_f32, pq1, var_qsum1]);
    a.op(OP_F_ADD, &[ty_f32, nq1, pq1, prod1]);
    a.op(OP_STORE, &[var_qsum1, nq1]);

    a.op(OP_LOAD, &[ty_f32, px1, var_xsum1]);
    a.op(OP_F_ADD, &[ty_f32, nx1, px1, x1]);
    a.op(OP_STORE, &[var_xsum1, nx1]);

    a.op(OP_LOAD, &[ty_f32, pq2, var_qsum2]);
    a.op(OP_F_ADD, &[ty_f32, nq2, pq2, prod2]);
    a.op(OP_STORE, &[var_qsum2, nq2]);

    a.op(OP_LOAD, &[ty_f32, px2, var_xsum2]);
    a.op(OP_F_ADD, &[ty_f32, nx2, px2, x2]);
    a.op(OP_STORE, &[var_xsum2, nx2]);
    a.op(OP_BRANCH, &[lbl_l_cont]);

    a.op(OP_LABEL, &[lbl_l_cont]);
    let next_l = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_l, cur_l, c_u32_1]);
    a.op(OP_STORE, &[var_l, next_l]);
    a.op(OP_BRANCH, &[lbl_l_hdr]);

    a.op(OP_LABEL, &[lbl_l_end]);
    let fq1 = a.id();
    let fx1 = a.id();
    let fq2 = a.id();
    let fx2 = a.id();
    let t1a = a.id();
    let t1b = a.id();
    let t1 = a.id();
    let t2a = a.id();
    let t2b = a.id();
    let t2 = a.id();
    let ch_sum = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();

    a.op(OP_LOAD, &[ty_f32, fq1, var_qsum1]);
    a.op(OP_LOAD, &[ty_f32, fx1, var_xsum1]);
    a.op(OP_LOAD, &[ty_f32, fq2, var_qsum2]);
    a.op(OP_LOAD, &[ty_f32, fx2, var_xsum2]);
    a.op(OP_F_MUL, &[ty_f32, t1a, d1, fq1]);
    a.op(OP_F_MUL, &[ty_f32, t1b, min1, fx1]);
    a.op(OP_F_SUB, &[ty_f32, t1, t1a, t1b]);
    a.op(OP_F_MUL, &[ty_f32, t2a, d2, fq2]);
    a.op(OP_F_MUL, &[ty_f32, t2b, min2, fx2]);
    a.op(OP_F_SUB, &[ty_f32, t2, t2a, t2b]);
    a.op(OP_F_ADD, &[ty_f32, ch_sum, t1, t2]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, ch_sum]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_ch_cont]);

    a.op(OP_LABEL, &[lbl_ch_cont]);
    let next_ch = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_ch, cur_ch, c_u32_1]);
    a.op(OP_STORE, &[var_ch, next_ch]);
    a.op(OP_BRANCH, &[lbl_ch_hdr]);

    a.op(OP_LABEL, &[lbl_ch_end]);
    a.op(OP_BRANCH, &[lbl_blk_cont]);

    a.op(OP_LABEL, &[lbl_blk_cont]);
    let next_blk = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_blk, cur_blk, c_u32_1]);
    a.op(OP_STORE, &[var_blk, next_blk]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_q6_k(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`i32`/`f32` instructions.
///
/// GGML `Q6_K` super-block layout (210 bytes = 256 weights = 2 halves of 128 weights):
/// - `bytes[0..128]`: `ql[128]` (low 4 bits)
/// - `bytes[128..192]`: `qh[64]` (high 2 bits)
/// - `bytes[192..208]`: `scales[16]` (signed `i8` sub-block scales)
/// - `bytes[208..210]`: `f16 d`.
pub fn build_spirv_matvec_q6_k() -> Vec<u32> {
    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_i32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();

    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_6 = a.id();
    let c_u32_7 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_15 = a.id();
    let c_u32_16 = a.id();
    let c_u32_24 = a.id();
    let c_u32_32 = a.id();
    let c_u32_64 = a.id();
    let c_u32_96 = a.id();
    let c_u32_128 = a.id();
    let c_u32_192 = a.id();
    let c_u32_208 = a.id();
    let c_u32_210 = a.id();
    let c_u32_256 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_i32_32 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_INT, &[ty_i32, 32, 1]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_6, 6]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7, 7]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_15, 15]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_24, 24]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_32, 32]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_64, 64]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_96, 96]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_128, 128]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_192, 192]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_208, 208]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_210, 210]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_256, 256]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_i32, c_i32_32, 32]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    let emit_read_i8_f32 = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let u = emit_read_byte(a, byte_off);
        let shl = a.id();
        let ishl = a.id();
        let ival = a.id();
        let fval = a.id();
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, shl, u, c_u32_24]);
        a.op(OP_BITCAST, &[ty_i32, ishl, shl]);
        a.op(OP_SHIFT_RIGHT_ARITHMETIC, &[ty_i32, ival, ishl, c_u32_24]);
        a.op(OP_CONVERT_S_TO_F, &[ty_f32, fval, ival]);
        fval
    };

    let emit_decode_f16 = |a: &mut SpvAsm, off_lo: u32| -> u32 {
        let off_hi = a.id();
        a.op(OP_I_ADD, &[ty_u32, off_hi, off_lo, c_u32_1]);
        let lo = emit_read_byte(a, off_lo);
        let hi = emit_read_byte(a, off_hi);
        let hi_sh = a.id();
        let u16v = a.id();
        let sign = a.id();
        let sign_sh = a.id();
        let em = a.id();
        let is_sub = a.id();
        let norm_add = a.id();
        let norm_bits = a.id();
        let sub_f = a.id();
        let sub_scaled = a.id();
        let sub_bits = a.id();
        let mag_bits = a.id();
        let f32_bits = a.id();
        let out_f32 = a.id();
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, hi_sh, hi, c_u32_8]);
        a.op(OP_BITWISE_OR, &[ty_u32, u16v, lo, hi_sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, sign, u16v, c_u32_8000]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sign_sh, sign, c_u32_16]);
        a.op(OP_BITWISE_AND, &[ty_u32, em, u16v, c_u32_7fff]);
        a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, em, c_u32_0400]);
        a.op(OP_I_ADD, &[ty_u32, norm_add, em, c_u32_1c000]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
        a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, em]);
        a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
        a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
        a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
        a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, sign_sh, mag_bits]);
        a.op(OP_BITCAST, &[ty_f32, out_f32, f32_bits]);
        out_f32
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_blk_hdr = a.id();
    let lbl_blk_body = a.id();
    let lbl_blk_cont = a.id();
    let lbl_blk_end = a.id();
    let lbl_half_hdr = a.id();
    let lbl_half_body = a.id();
    let lbl_half_cont = a.id();
    let lbl_half_end = a.id();
    let lbl_l_hdr = a.id();
    let lbl_l_body = a.id();
    let lbl_l_cont = a.id();
    let lbl_l_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_blk = a.id();
    let var_half = a.id();
    let var_l = a.id();
    let var_blk_sum = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_half, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_l, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_blk_sum, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = a.id();
    let row_blocks = a.id();
    let row_byte_base = a.id();
    a.op(OP_U_DIV, &[ty_u32, n_blocks, n_cols, c_u32_256]);
    a.op(OP_I_MUL, &[ty_u32, row_blocks, row, n_blocks]);
    a.op(OP_I_MUL, &[ty_u32, row_byte_base, row_blocks, c_u32_210]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_blk, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_hdr]);
    let cur_blk = a.id();
    let cond_blk = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_blk, var_blk]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_blk, cur_blk, n_blocks]);
    a.op(OP_LOOP_MERGE, &[lbl_blk_end, lbl_blk_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_blk, lbl_blk_body, lbl_blk_end]);

    a.op(OP_LABEL, &[lbl_blk_body]);
    let blk_rel = a.id();
    let blk_off = a.id();
    let qh_base = a.id();
    let sc_base = a.id();
    let d_off = a.id();
    let blk_x_base = a.id();
    a.op(OP_I_MUL, &[ty_u32, blk_rel, cur_blk, c_u32_210]);
    a.op(OP_I_ADD, &[ty_u32, blk_off, row_byte_base, blk_rel]);
    a.op(OP_I_ADD, &[ty_u32, qh_base, blk_off, c_u32_128]);
    a.op(OP_I_ADD, &[ty_u32, sc_base, blk_off, c_u32_192]);
    a.op(OP_I_ADD, &[ty_u32, d_off, blk_off, c_u32_208]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, blk_x_base, cur_blk, c_u32_8]);

    let d_f32 = emit_decode_f16(&mut a, d_off);
    a.op(OP_STORE, &[var_blk_sum, c_f32_0]);
    a.op(OP_STORE, &[var_half, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_half_hdr]);

    a.op(OP_LABEL, &[lbl_half_hdr]);
    let cur_half = a.id();
    let cond_half = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_half, var_half]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_half, cur_half, c_u32_2]);
    a.op(OP_LOOP_MERGE, &[lbl_half_end, lbl_half_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_half, lbl_half_body, lbl_half_end]);

    a.op(OP_LABEL, &[lbl_half_body]);
    let ql_rel = a.id();
    let ql_h = a.id();
    let qh_rel = a.id();
    let qh_h = a.id();
    let sc_rel = a.id();
    let sc_h = a.id();
    let y_rel = a.id();
    let y_base = a.id();
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, ql_rel, cur_half, c_u32_6]);
    a.op(OP_I_ADD, &[ty_u32, ql_h, blk_off, ql_rel]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, qh_rel, cur_half, c_u32_5]);
    a.op(OP_I_ADD, &[ty_u32, qh_h, qh_base, qh_rel]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sc_rel, cur_half, c_u32_3]);
    a.op(OP_I_ADD, &[ty_u32, sc_h, sc_base, sc_rel]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, y_rel, cur_half, c_u32_7]);
    a.op(OP_I_ADD, &[ty_u32, y_base, blk_x_base, y_rel]);

    a.op(OP_STORE, &[var_l, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_l_hdr]);

    a.op(OP_LABEL, &[lbl_l_hdr]);
    let cur_l = a.id();
    let cond_l = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_l, var_l]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_l, cur_l, c_u32_32]);
    a.op(OP_LOOP_MERGE, &[lbl_l_end, lbl_l_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_l, lbl_l_body, lbl_l_end]);

    a.op(OP_LABEL, &[lbl_l_body]);
    let is_idx = a.id();
    let ql0_off = a.id();
    let ql1_off = a.id();
    let qh_off = a.id();
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, is_idx, cur_l, c_u32_4]);
    a.op(OP_I_ADD, &[ty_u32, ql0_off, ql_h, cur_l]);
    a.op(OP_I_ADD, &[ty_u32, ql1_off, ql0_off, c_u32_32]);
    a.op(OP_I_ADD, &[ty_u32, qh_off, qh_h, cur_l]);

    let ql0 = emit_read_byte(&mut a, ql0_off);
    let ql1 = emit_read_byte(&mut a, ql1_off);
    let qh_b = emit_read_byte(&mut a, qh_off);

    let sc0_off = a.id();
    let sc2_off = a.id();
    let sc4_off = a.id();
    let sc6_off = a.id();
    a.op(OP_I_ADD, &[ty_u32, sc0_off, sc_h, is_idx]);
    a.op(OP_I_ADD, &[ty_u32, sc2_off, sc0_off, c_u32_2]);
    a.op(OP_I_ADD, &[ty_u32, sc4_off, sc0_off, c_u32_4]);
    a.op(OP_I_ADD, &[ty_u32, sc6_off, sc0_off, c_u32_6]);

    let sc0 = emit_read_i8_f32(&mut a, sc0_off);
    let sc2 = emit_read_i8_f32(&mut a, sc2_off);
    let sc4 = emit_read_i8_f32(&mut a, sc4_off);
    let sc6 = emit_read_i8_f32(&mut a, sc6_off);

    // q1 = ((ql0 & 0xF) | ((qh_b & 3) << 4)) - 32
    let ql0_lo = a.id();
    let qh_b0 = a.id();
    let qh_s0 = a.id();
    let q1_u = a.id();
    let q1_i = a.id();
    let q1_s = a.id();
    let q1_f = a.id();
    a.op(OP_BITWISE_AND, &[ty_u32, ql0_lo, ql0, c_u32_15]);
    a.op(OP_BITWISE_AND, &[ty_u32, qh_b0, qh_b, c_u32_3]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, qh_s0, qh_b0, c_u32_4]);
    a.op(OP_BITWISE_OR, &[ty_u32, q1_u, ql0_lo, qh_s0]);
    a.op(OP_BITCAST, &[ty_i32, q1_i, q1_u]);
    a.op(OP_I_SUB, &[ty_i32, q1_s, q1_i, c_i32_32]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q1_f, q1_s]);

    // q2 = ((ql1 & 0xF) | (((qh_b >> 2) & 3) << 4)) - 32
    let ql1_lo = a.id();
    let qh_r2 = a.id();
    let qh_b1 = a.id();
    let qh_s1 = a.id();
    let q2_u = a.id();
    let q2_i = a.id();
    let q2_s = a.id();
    let q2_f = a.id();
    a.op(OP_BITWISE_AND, &[ty_u32, ql1_lo, ql1, c_u32_15]);
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, qh_r2, qh_b, c_u32_2]);
    a.op(OP_BITWISE_AND, &[ty_u32, qh_b1, qh_r2, c_u32_3]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, qh_s1, qh_b1, c_u32_4]);
    a.op(OP_BITWISE_OR, &[ty_u32, q2_u, ql1_lo, qh_s1]);
    a.op(OP_BITCAST, &[ty_i32, q2_i, q2_u]);
    a.op(OP_I_SUB, &[ty_i32, q2_s, q2_i, c_i32_32]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q2_f, q2_s]);

    // q3 = ((ql0 >> 4) | (((qh_b >> 4) & 3) << 4)) - 32
    let ql0_hi = a.id();
    let qh_r4 = a.id();
    let qh_b2 = a.id();
    let qh_s2 = a.id();
    let q3_u = a.id();
    let q3_i = a.id();
    let q3_s = a.id();
    let q3_f = a.id();
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, ql0_hi, ql0, c_u32_4]);
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, qh_r4, qh_b, c_u32_4]);
    a.op(OP_BITWISE_AND, &[ty_u32, qh_b2, qh_r4, c_u32_3]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, qh_s2, qh_b2, c_u32_4]);
    a.op(OP_BITWISE_OR, &[ty_u32, q3_u, ql0_hi, qh_s2]);
    a.op(OP_BITCAST, &[ty_i32, q3_i, q3_u]);
    a.op(OP_I_SUB, &[ty_i32, q3_s, q3_i, c_i32_32]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q3_f, q3_s]);

    // q4 = ((ql1 >> 4) | (((qh_b >> 6) & 3) << 4)) - 32
    let ql1_hi = a.id();
    let qh_r6 = a.id();
    let qh_b3 = a.id();
    let qh_s3 = a.id();
    let q4_u = a.id();
    let q4_i = a.id();
    let q4_s = a.id();
    let q4_f = a.id();
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, ql1_hi, ql1, c_u32_4]);
    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, qh_r6, qh_b, c_u32_6]);
    a.op(OP_BITWISE_AND, &[ty_u32, qh_b3, qh_r6, c_u32_3]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, qh_s3, qh_b3, c_u32_4]);
    a.op(OP_BITWISE_OR, &[ty_u32, q4_u, ql1_hi, qh_s3]);
    a.op(OP_BITCAST, &[ty_i32, q4_i, q4_u]);
    a.op(OP_I_SUB, &[ty_i32, q4_s, q4_i, c_i32_32]);
    a.op(OP_CONVERT_S_TO_F, &[ty_f32, q4_f, q4_s]);

    let x0_idx = a.id();
    let x1_idx = a.id();
    let x2_idx = a.id();
    let x3_idx = a.id();
    let p_x0 = a.id();
    let p_x1 = a.id();
    let p_x2 = a.id();
    let p_x3 = a.id();
    let x0 = a.id();
    let x1 = a.id();
    let x2 = a.id();
    let x3 = a.id();
    a.op(OP_I_ADD, &[ty_u32, x0_idx, y_base, cur_l]);
    a.op(OP_I_ADD, &[ty_u32, x1_idx, x0_idx, c_u32_32]);
    a.op(OP_I_ADD, &[ty_u32, x2_idx, x0_idx, c_u32_64]);
    a.op(OP_I_ADD, &[ty_u32, x3_idx, x0_idx, c_u32_96]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x0, var_x, c_u32_0, x0_idx]);
    a.op(OP_LOAD, &[ty_f32, x0, p_x0]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x1, var_x, c_u32_0, x1_idx]);
    a.op(OP_LOAD, &[ty_f32, x1, p_x1]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x2, var_x, c_u32_0, x2_idx]);
    a.op(OP_LOAD, &[ty_f32, x2, p_x2]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x3, var_x, c_u32_0, x3_idx]);
    a.op(OP_LOAD, &[ty_f32, x3, p_x3]);

    let w1 = a.id();
    let w2 = a.id();
    let w3 = a.id();
    let w4 = a.id();
    let t1 = a.id();
    let t2 = a.id();
    let t3 = a.id();
    let t4 = a.id();
    let s12 = a.id();
    let s34 = a.id();
    let s1234 = a.id();
    let prev_bs = a.id();
    let next_bs = a.id();

    a.op(OP_F_MUL, &[ty_f32, w1, sc0, q1_f]);
    a.op(OP_F_MUL, &[ty_f32, w2, sc2, q2_f]);
    a.op(OP_F_MUL, &[ty_f32, w3, sc4, q3_f]);
    a.op(OP_F_MUL, &[ty_f32, w4, sc6, q4_f]);
    a.op(OP_F_MUL, &[ty_f32, t1, w1, x0]);
    a.op(OP_F_MUL, &[ty_f32, t2, w2, x1]);
    a.op(OP_F_MUL, &[ty_f32, t3, w3, x2]);
    a.op(OP_F_MUL, &[ty_f32, t4, w4, x3]);
    a.op(OP_F_ADD, &[ty_f32, s12, t1, t2]);
    a.op(OP_F_ADD, &[ty_f32, s34, t3, t4]);
    a.op(OP_F_ADD, &[ty_f32, s1234, s12, s34]);
    a.op(OP_LOAD, &[ty_f32, prev_bs, var_blk_sum]);
    a.op(OP_F_ADD, &[ty_f32, next_bs, prev_bs, s1234]);
    a.op(OP_STORE, &[var_blk_sum, next_bs]);
    a.op(OP_BRANCH, &[lbl_l_cont]);

    a.op(OP_LABEL, &[lbl_l_cont]);
    let next_l = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_l, cur_l, c_u32_1]);
    a.op(OP_STORE, &[var_l, next_l]);
    a.op(OP_BRANCH, &[lbl_l_hdr]);

    a.op(OP_LABEL, &[lbl_l_end]);
    a.op(OP_BRANCH, &[lbl_half_cont]);

    a.op(OP_LABEL, &[lbl_half_cont]);
    let next_half = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_half, cur_half, c_u32_1]);
    a.op(OP_STORE, &[var_half, next_half]);
    a.op(OP_BRANCH, &[lbl_half_hdr]);

    a.op(OP_LABEL, &[lbl_half_end]);
    let bs_val = a.id();
    let scaled_blk = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();
    a.op(OP_LOAD, &[ty_f32, bs_val, var_blk_sum]);
    a.op(OP_F_MUL, &[ty_f32, scaled_blk, d_f32, bs_val]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, scaled_blk]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_blk_cont]);

    a.op(OP_LABEL, &[lbl_blk_cont]);
    let next_blk = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_blk, cur_blk, c_u32_1]);
    a.op(OP_STORE, &[var_blk, next_blk]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Assembles a SPIR-V 1.0 GLCompute shader computing `Y[row] = dot_iq4_nl(W_u32[row], X[:])`
/// using only universally supported Vulkan 1.0/1.1 `u32`/`f32` instructions and an inline
/// 16-entry `KVALUES_IQ4NL` non-linear lookup table.
///
/// GGML `IQ4_NL` block layout (18 bytes = 32 weights):
/// - `bytes[0..2]`: IEEE-754 `f16` scale `d`
/// - `bytes[2..18]`: 16 packed bytes where `qs[j] & 0xF` indexes `KVALUES_IQ4NL` for weight `j`
///   and `qs[j] >> 4` indexes `KVALUES_IQ4NL` for weight `16 + j`.
pub fn build_spirv_matvec_iq4_nl() -> Vec<u32> {
    const KVALUES_IQ4NL_F32: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];

    let mut a = SpvAsm::new();

    let main_fn = a.id();
    let ty_void = a.id();
    let ty_fn_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_f32 = a.id();
    let ty_uvec3 = a.id();
    let ty_ptr_in_uvec3 = a.id();
    let var_gid = a.id();

    let ty_rta_u32 = a.id();
    let ty_buf_u32 = a.id();
    let ty_ptr_buf_u32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let var_w = a.id();

    let ty_rta_f32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_ptr_buf_f32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let var_x = a.id();
    let var_y = a.id();

    let ty_buf_params = a.id();
    let ty_ptr_buf_params = a.id();
    let var_params = a.id();

    let ty_ptr_fn_f32 = a.id();
    let ty_ptr_fn_u32 = a.id();
    let ty_arr_f32_16 = a.id();
    let ty_ptr_fn_arr_f32_16 = a.id();

    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_8 = a.id();
    let c_u32_13 = a.id();
    let c_u32_15 = a.id();
    let c_u32_16 = a.id();
    let c_u32_18 = a.id();
    let c_u32_32 = a.id();
    let c_u32_ff = a.id();
    let c_u32_7fff = a.id();
    let c_u32_8000 = a.id();
    let c_u32_0400 = a.id();
    let c_u32_1c000 = a.id();
    let c_f32_0 = a.id();
    let c_f32_subnorm = a.id();
    let c_lut_elems: [u32; 16] = std::array::from_fn(|_| a.id());
    let c_lut = a.id();

    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(main_fn, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

    a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

    a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
    a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
    a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

    a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
    a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8, 8]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_13, 13]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_15, 15]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_16, 16]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_18, 18]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_32, 32]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_ff, 0xFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7fff, 0x7FFF]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_8000, 0x8000]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_0400, 0x0400]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1c000, 0x1C000]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_subnorm, 0x3380_0000]);

    // Array type depends on c_u32_16, so emit after c_u32_16 is defined.
    a.op(OP_TYPE_ARRAY, &[ty_arr_f32_16, ty_f32, c_u32_16]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_arr_f32_16, SC_FUNCTION, ty_arr_f32_16]);
    for (idx, &val) in KVALUES_IQ4NL_F32.iter().enumerate() {
        a.op(OP_CONSTANT, &[ty_f32, c_lut_elems[idx], val.to_bits()]);
    }
    let mut lut_ops = Vec::with_capacity(18);
    lut_ops.push(ty_arr_f32_16);
    lut_ops.push(c_lut);
    lut_ops.extend_from_slice(&c_lut_elems);
    a.op(OP_CONSTANT_COMPOSITE, &lut_ops);

    let emit_read_byte = |a: &mut SpvAsm, byte_off: u32| -> u32 {
        let word_idx = a.id();
        let rem = a.id();
        let sh = a.id();
        let ptr = a.id();
        let word = a.id();
        let shifted = a.id();
        let byte_val = a.id();
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, word_idx, byte_off, c_u32_2]);
        a.op(OP_BITWISE_AND, &[ty_u32, rem, byte_off, c_u32_3]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, sh, rem, c_u32_3]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, ptr, var_w, c_u32_0, word_idx]);
        a.op(OP_LOAD, &[ty_u32, word, ptr]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, shifted, word, sh]);
        a.op(OP_BITWISE_AND, &[ty_u32, byte_val, shifted, c_u32_ff]);
        byte_val
    };

    a.op(OP_FUNCTION, &[ty_void, main_fn, 0, ty_fn_void]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    let lbl_blk_hdr = a.id();
    let lbl_blk_body = a.id();
    let lbl_blk_cont = a.id();
    let lbl_blk_end = a.id();
    let lbl_j_hdr = a.id();
    let lbl_j_body = a.id();
    let lbl_j_cont = a.id();
    let lbl_j_end = a.id();

    a.op(OP_LABEL, &[lbl_entry]);
    let var_acc = a.id();
    let var_blk = a.id();
    let var_j = a.id();
    let var_sub = a.id();
    let var_lut = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_j, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_sub, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_arr_f32_16, var_lut, SC_FUNCTION]);

    let gid_vec = a.id();
    let row = a.id();
    a.op(OP_LOAD, &[ty_uvec3, gid_vec, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, row, gid_vec, 0]);

    let p_rows = a.id();
    let n_rows = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_rows, var_params, c_u32_0]);
    a.op(OP_LOAD, &[ty_u32, n_rows, p_rows]);

    let p_cols = a.id();
    let n_cols = a.id();
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p_cols, var_params, c_u32_1]);
    a.op(OP_LOAD, &[ty_u32, n_cols, p_cols]);

    let cmp_oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, cmp_oob, row, n_rows]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    a.op(OP_STORE, &[var_lut, c_lut]);
    let n_blocks = a.id();
    let row_blocks = a.id();
    let row_byte_base = a.id();
    a.op(OP_U_DIV, &[ty_u32, n_blocks, n_cols, c_u32_32]);
    a.op(OP_I_MUL, &[ty_u32, row_blocks, row, n_blocks]);
    a.op(OP_I_MUL, &[ty_u32, row_byte_base, row_blocks, c_u32_18]);
    a.op(OP_STORE, &[var_acc, c_f32_0]);
    a.op(OP_STORE, &[var_blk, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_hdr]);
    let cur_blk = a.id();
    let cond_blk = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_blk, var_blk]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_blk, cur_blk, n_blocks]);
    a.op(OP_LOOP_MERGE, &[lbl_blk_end, lbl_blk_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_blk, lbl_blk_body, lbl_blk_end]);

    a.op(OP_LABEL, &[lbl_blk_body]);
    let blk_rel = a.id();
    let blk_off = a.id();
    let blk_off1 = a.id();
    a.op(OP_I_MUL, &[ty_u32, blk_rel, cur_blk, c_u32_18]);
    a.op(OP_I_ADD, &[ty_u32, blk_off, row_byte_base, blk_rel]);
    a.op(OP_I_ADD, &[ty_u32, blk_off1, blk_off, c_u32_1]);

    let d_lo = emit_read_byte(&mut a, blk_off);
    let d_hi = emit_read_byte(&mut a, blk_off1);
    let d_hi_sh = a.id();
    let d_u16 = a.id();
    let d_sign = a.id();
    let d_sign_sh = a.id();
    let d_em = a.id();
    let is_sub = a.id();
    let norm_add = a.id();
    let norm_bits = a.id();
    let sub_f = a.id();
    let sub_scaled = a.id();
    let sub_bits = a.id();
    let mag_bits = a.id();
    let f32_bits = a.id();
    let d_f32 = a.id();

    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d_hi_sh, d_hi, c_u32_8]);
    a.op(OP_BITWISE_OR, &[ty_u32, d_u16, d_lo, d_hi_sh]);
    a.op(OP_BITWISE_AND, &[ty_u32, d_sign, d_u16, c_u32_8000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d_sign_sh, d_sign, c_u32_16]);
    a.op(OP_BITWISE_AND, &[ty_u32, d_em, d_u16, c_u32_7fff]);
    a.op(OP_U_LESS_THAN, &[ty_bool, is_sub, d_em, c_u32_0400]);
    a.op(OP_I_ADD, &[ty_u32, norm_add, d_em, c_u32_1c000]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, norm_bits, norm_add, c_u32_13]);
    a.op(OP_CONVERT_U_TO_F, &[ty_f32, sub_f, d_em]);
    a.op(OP_F_MUL, &[ty_f32, sub_scaled, sub_f, c_f32_subnorm]);
    a.op(OP_BITCAST, &[ty_u32, sub_bits, sub_scaled]);
    a.op(OP_SELECT, &[ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
    a.op(OP_BITWISE_OR, &[ty_u32, f32_bits, d_sign_sh, mag_bits]);
    a.op(OP_BITCAST, &[ty_f32, d_f32, f32_bits]);

    let qs_base = a.id();
    let x_base = a.id();
    a.op(OP_I_ADD, &[ty_u32, qs_base, blk_off, c_u32_2]);
    a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, x_base, cur_blk, c_u32_5]);
    a.op(OP_STORE, &[var_sub, c_f32_0]);
    a.op(OP_STORE, &[var_j, c_u32_0]);
    a.op(OP_BRANCH, &[lbl_j_hdr]);

    a.op(OP_LABEL, &[lbl_j_hdr]);
    let cur_j = a.id();
    let cond_j = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_j, var_j]);
    a.op(OP_U_LESS_THAN, &[ty_bool, cond_j, cur_j, c_u32_16]);
    a.op(OP_LOOP_MERGE, &[lbl_j_end, lbl_j_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[cond_j, lbl_j_body, lbl_j_end]);

    a.op(OP_LABEL, &[lbl_j_body]);
    let q_off = a.id();
    a.op(OP_I_ADD, &[ty_u32, q_off, qs_base, cur_j]);
    let q_byte = emit_read_byte(&mut a, q_off);

    let q_lo_u = a.id();
    let p_lut_lo = a.id();
    let q_lo_f = a.id();
    let x_idx_lo = a.id();
    let p_x_lo = a.id();
    let x_lo = a.id();
    let prod_lo = a.id();

    let q_hi_u = a.id();
    let p_lut_hi = a.id();
    let q_hi_f = a.id();
    let x_idx_hi = a.id();
    let p_x_hi = a.id();
    let x_hi = a.id();
    let prod_hi = a.id();

    let pair_sum = a.id();
    let prev_sub = a.id();
    let new_sub = a.id();

    a.op(OP_BITWISE_AND, &[ty_u32, q_lo_u, q_byte, c_u32_15]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_fn_f32, p_lut_lo, var_lut, q_lo_u]);
    a.op(OP_LOAD, &[ty_f32, q_lo_f, p_lut_lo]);
    a.op(OP_I_ADD, &[ty_u32, x_idx_lo, x_base, cur_j]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x_lo, var_x, c_u32_0, x_idx_lo]);
    a.op(OP_LOAD, &[ty_f32, x_lo, p_x_lo]);
    a.op(OP_F_MUL, &[ty_f32, prod_lo, q_lo_f, x_lo]);

    a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, q_hi_u, q_byte, c_u32_4]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_fn_f32, p_lut_hi, var_lut, q_hi_u]);
    a.op(OP_LOAD, &[ty_f32, q_hi_f, p_lut_hi]);
    a.op(OP_I_ADD, &[ty_u32, x_idx_hi, x_idx_lo, c_u32_16]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_x_hi, var_x, c_u32_0, x_idx_hi]);
    a.op(OP_LOAD, &[ty_f32, x_hi, p_x_hi]);
    a.op(OP_F_MUL, &[ty_f32, prod_hi, q_hi_f, x_hi]);

    a.op(OP_F_ADD, &[ty_f32, pair_sum, prod_lo, prod_hi]);
    a.op(OP_LOAD, &[ty_f32, prev_sub, var_sub]);
    a.op(OP_F_ADD, &[ty_f32, new_sub, prev_sub, pair_sum]);
    a.op(OP_STORE, &[var_sub, new_sub]);
    a.op(OP_BRANCH, &[lbl_j_cont]);

    a.op(OP_LABEL, &[lbl_j_cont]);
    let next_j = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_j, cur_j, c_u32_1]);
    a.op(OP_STORE, &[var_j, next_j]);
    a.op(OP_BRANCH, &[lbl_j_hdr]);

    a.op(OP_LABEL, &[lbl_j_end]);
    let sub_sum = a.id();
    let scaled_blk = a.id();
    let prev_acc = a.id();
    let new_acc = a.id();
    a.op(OP_LOAD, &[ty_f32, sub_sum, var_sub]);
    a.op(OP_F_MUL, &[ty_f32, scaled_blk, sub_sum, d_f32]);
    a.op(OP_LOAD, &[ty_f32, prev_acc, var_acc]);
    a.op(OP_F_ADD, &[ty_f32, new_acc, prev_acc, scaled_blk]);
    a.op(OP_STORE, &[var_acc, new_acc]);
    a.op(OP_BRANCH, &[lbl_blk_cont]);

    a.op(OP_LABEL, &[lbl_blk_cont]);
    let next_blk = a.id();
    a.op(OP_I_ADD, &[ty_u32, next_blk, cur_blk, c_u32_1]);
    a.op(OP_STORE, &[var_blk, next_blk]);
    a.op(OP_BRANCH, &[lbl_blk_hdr]);

    a.op(OP_LABEL, &[lbl_blk_end]);
    let final_acc = a.id();
    let p_y = a.id();
    a.op(OP_LOAD, &[ty_f32, final_acc, var_acc]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, p_y, var_y, c_u32_0, row]);
    a.op(OP_STORE, &[p_y, final_acc]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Generates a SPIR-V 1.0 compute shader for GQA Online-Softmax FlashAttention with `F32` KV-cache.
///
/// Bindings (identical 4-SSBO layout to matvec pipelines):
/// - binding 0: `KV` (`f32[]`: K slab followed immediately by V slab at `p[5]`)
/// - binding 1: `Q` (`f32[]`: `[n_heads, head_dim]`)
/// - binding 2: `OUT` (`f32[]`: `[n_heads, head_dim]`)
/// - binding 3: `P` (`u32[8]`: `[n_heads, n_kv_heads, head_dim, start_t, attend_len, v_offset, scale_bits, softcap_bits]`)
pub fn build_spirv_flash_attn_f32() -> Vec<u32> {
    build_spirv_flash_attn_impl(false)
}

/// Generates a SPIR-V 1.0 compute shader for GQA Online-Softmax FlashAttention with `F16` KV-cache
/// using hardware `GLSL.std.450` `UnpackHalf2x16` (2× KV bandwidth efficiency, any even `head_dim`).
pub fn build_spirv_flash_attn_f16() -> Vec<u32> {
    build_spirv_flash_attn_impl(true)
}

fn build_spirv_flash_attn_impl(is_f16: bool) -> Vec<u32> {
    let mut a = SpvAsm::new();

    let ext_glsl = a.id();
    let ty_void = a.id();
    let ty_bool = a.id();
    let ty_u32 = a.id();
    let ty_f32 = a.id();
    let ty_v2f32 = a.id();
    let ty_v3u32 = a.id();
    let ty_fn = a.id();

    let ty_arr_f32 = a.id();
    let ty_arr_u32 = a.id();
    let ty_buf_f32 = a.id();
    let ty_buf_u32 = a.id();

    let ty_ptr_uni_buf_f32 = a.id();
    let ty_ptr_uni_buf_u32 = a.id();
    let ty_ptr_uni_f32 = a.id();
    let ty_ptr_uni_u32 = a.id();
    let ty_ptr_in_v3u32 = a.id();
    let ty_ptr_fn_u32 = a.id();
    let ty_ptr_fn_f32 = a.id();

    let c_u32_0 = a.id();
    let c_u32_1 = a.id();
    let c_u32_2 = a.id();
    let c_u32_3 = a.id();
    let c_u32_4 = a.id();
    let c_u32_5 = a.id();
    let c_u32_6 = a.id();
    let c_u32_7 = a.id();
    let c_f32_0 = a.id();
    let c_f32_1 = a.id();
    let c_f32_neg_big = a.id();

    let var_kv = a.id();
    let var_q = a.id();
    let var_out = a.id();
    let var_p = a.id();
    let var_gid = a.id();
    let fn_main = a.id();

    // Header
    a.op(OP_CAPABILITY, &[CAP_SHADER]);
    {
        let mut ops = vec![ext_glsl];
        encode_spv_string("GLSL.std.450", &mut ops);
        a.op(OP_EXT_INST_IMPORT, &ops);
    }
    a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
    a.op_entry_point(fn_main, "main", &[var_gid]);
    a.op(OP_EXECUTION_MODE, &[fn_main, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);

    // Decorations
    a.op(OP_DECORATE, &[ty_arr_f32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_arr_u32, DEC_ARRAY_STRIDE, 4]);
    a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
    a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
    a.op(OP_DECORATE, &[var_kv, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_kv, DEC_BINDING, 0]);
    a.op(OP_DECORATE, &[var_q, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_q, DEC_BINDING, 1]);
    a.op(OP_DECORATE, &[var_out, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_out, DEC_BINDING, 2]);
    a.op(OP_DECORATE, &[var_p, DEC_DESCRIPTOR_SET, 0]);
    a.op(OP_DECORATE, &[var_p, DEC_BINDING, 3]);
    a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);

    // Types & Constants
    a.op(OP_TYPE_VOID, &[ty_void]);
    a.op(OP_TYPE_BOOL, &[ty_bool]);
    a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
    a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
    a.op(OP_TYPE_VECTOR, &[ty_v2f32, ty_f32, 2]);
    a.op(OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    a.op(OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_arr_f32, ty_f32]);
    a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_arr_u32, ty_u32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_arr_f32]);
    a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_arr_u32]);

    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_buf_f32, SC_UNIFORM, ty_buf_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_buf_u32, SC_UNIFORM, ty_buf_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_in_v3u32, SC_INPUT, ty_v3u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);
    a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);

    a.op(OP_CONSTANT, &[ty_u32, c_u32_0, 0]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_1, 1]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_2, 2]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_3, 3]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_4, 4]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_5, 5]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_6, 6]);
    a.op(OP_CONSTANT, &[ty_u32, c_u32_7, 7]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_0, 0.0f32.to_bits()]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_1, 1.0f32.to_bits()]);
    a.op(OP_CONSTANT, &[ty_f32, c_f32_neg_big, (-1.0e30f32).to_bits()]);

    // Global variables
    let kv_buf_ptr_ty = if is_f16 {
        ty_ptr_uni_buf_u32
    } else {
        ty_ptr_uni_buf_f32
    };
    a.op(OP_VARIABLE, &[kv_buf_ptr_ty, var_kv, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_uni_buf_f32, var_q, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_uni_buf_f32, var_out, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_uni_buf_u32, var_p, SC_UNIFORM]);
    a.op(OP_VARIABLE, &[ty_ptr_in_v3u32, var_gid, SC_INPUT]);

    // Function main()
    a.op(OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn]);
    let lbl_entry = a.id();
    let lbl_body = a.id();
    let lbl_ret = a.id();
    a.op(OP_LABEL, &[lbl_entry]);

    // Function-scope variables (must appear at start of entry block per SPIR-V spec)
    let var_d = a.id();
    let var_t = a.id();
    let var_m = a.id();
    let var_l = a.id();
    let var_dot = a.id();
    let var_score = a.id();
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_d, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_u32, var_t, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_m, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_l, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_dot, SC_FUNCTION]);
    a.op(OP_VARIABLE, &[ty_ptr_fn_f32, var_score, SC_FUNCTION]);

    // Load head = gl_GlobalInvocationID.x and all 8 parameters
    let gid_v = a.id();
    let head = a.id();
    a.op(OP_LOAD, &[ty_v3u32, gid_v, var_gid]);
    a.op(OP_COMPOSITE_EXTRACT, &[ty_u32, head, gid_v, 0]);

    let mut load_param = |idx_id: u32| -> u32 {
        let p = a.id();
        let v = a.id();
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, p, var_p, c_u32_0, idx_id]);
        a.op(OP_LOAD, &[ty_u32, v, p]);
        v
    };
    let n_heads = load_param(c_u32_0);
    let n_kv_heads = load_param(c_u32_1);
    let head_dim = load_param(c_u32_2);
    let start_t = load_param(c_u32_3);
    let attend_len = load_param(c_u32_4);
    let v_offset = load_param(c_u32_5);
    let scale_u = load_param(c_u32_6);
    let softcap_u = load_param(c_u32_7);

    let scale_f = a.id();
    let softcap_f = a.id();
    a.op(OP_BITCAST, &[ty_f32, scale_f, scale_u]);
    a.op(OP_BITCAST, &[ty_f32, softcap_f, softcap_u]);

    // Bounds check: if head >= n_heads -> return
    let oob = a.id();
    a.op(OP_U_GREATER_THAN_EQUAL, &[ty_bool, oob, head, n_heads]);
    a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[oob, lbl_ret, lbl_body]);

    a.op(OP_LABEL, &[lbl_body]);
    let head_mul_kv = a.id();
    let kv_h = a.id();
    let q_base = a.id();
    let kv_stride_elems = a.id();
    let half_dim = a.id();
    let kv_stride_units = a.id();
    let kv_head_off_units = a.id();
    a.op(OP_I_MUL, &[ty_u32, head_mul_kv, head, n_kv_heads]);
    a.op(OP_U_DIV, &[ty_u32, kv_h, head_mul_kv, n_heads]);
    a.op(OP_I_MUL, &[ty_u32, q_base, head, head_dim]);
    a.op(OP_I_MUL, &[ty_u32, kv_stride_elems, n_kv_heads, head_dim]);
    if is_f16 {
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, half_dim, head_dim, c_u32_1]);
        a.op(OP_SHIFT_RIGHT_LOGICAL, &[ty_u32, kv_stride_units, kv_stride_elems, c_u32_1]);
        a.op(OP_I_MUL, &[ty_u32, kv_head_off_units, kv_h, half_dim]);
    } else {
        a.op(OP_I_ADD, &[ty_u32, half_dim, head_dim, c_u32_0]);
        a.op(OP_I_ADD, &[ty_u32, kv_stride_units, kv_stride_elems, c_u32_0]);
        a.op(OP_I_MUL, &[ty_u32, kv_head_off_units, kv_h, head_dim]);
    }

    // Zero-init OUT[q_base .. q_base + head_dim]
    a.op(OP_STORE, &[var_d, c_u32_0]);
    let lbl_z_hdr = a.id();
    let lbl_z_body = a.id();
    let lbl_z_cont = a.id();
    let lbl_z_end = a.id();
    a.op(OP_BRANCH, &[lbl_z_hdr]);
    a.op(OP_LABEL, &[lbl_z_hdr]);
    let zd = a.id();
    let z_lt = a.id();
    a.op(OP_LOAD, &[ty_u32, zd, var_d]);
    a.op(OP_U_LESS_THAN, &[ty_bool, z_lt, zd, head_dim]);
    a.op(OP_LOOP_MERGE, &[lbl_z_end, lbl_z_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[z_lt, lbl_z_body, lbl_z_end]);
    a.op(OP_LABEL, &[lbl_z_body]);
    let zo_idx = a.id();
    let zo_ptr = a.id();
    a.op(OP_I_ADD, &[ty_u32, zo_idx, q_base, zd]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, zo_ptr, var_out, c_u32_0, zo_idx]);
    a.op(OP_STORE, &[zo_ptr, c_f32_0]);
    a.op(OP_BRANCH, &[lbl_z_cont]);
    a.op(OP_LABEL, &[lbl_z_cont]);
    let zd_next = a.id();
    a.op(OP_I_ADD, &[ty_u32, zd_next, zd, c_u32_1]);
    a.op(OP_STORE, &[var_d, zd_next]);
    a.op(OP_BRANCH, &[lbl_z_hdr]);

    // Init online softmax state m = -1e30, l = 0, t = start_t
    a.op(OP_LABEL, &[lbl_z_end]);
    a.op(OP_STORE, &[var_m, c_f32_neg_big]);
    a.op(OP_STORE, &[var_l, c_f32_0]);
    a.op(OP_STORE, &[var_t, start_t]);

    // Outer loop over t in start_t..attend_len
    let lbl_t_hdr = a.id();
    let lbl_t_body = a.id();
    let lbl_t_cont = a.id();
    let lbl_t_end = a.id();
    a.op(OP_BRANCH, &[lbl_t_hdr]);
    a.op(OP_LABEL, &[lbl_t_hdr]);
    let cur_t = a.id();
    let t_lt = a.id();
    a.op(OP_LOAD, &[ty_u32, cur_t, var_t]);
    a.op(OP_U_LESS_THAN, &[ty_bool, t_lt, cur_t, attend_len]);
    a.op(OP_LOOP_MERGE, &[lbl_t_end, lbl_t_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[t_lt, lbl_t_body, lbl_t_end]);

    a.op(OP_LABEL, &[lbl_t_body]);
    let t_stride = a.id();
    let k_base = a.id();
    let v_base = a.id();
    a.op(OP_I_MUL, &[ty_u32, t_stride, cur_t, kv_stride_units]);
    a.op(OP_I_ADD, &[ty_u32, k_base, t_stride, kv_head_off_units]);
    a.op(OP_I_ADD, &[ty_u32, v_base, k_base, v_offset]);

    // Inner loop 1: dot = Q[h] . K[t, kv_h]
    a.op(OP_STORE, &[var_dot, c_f32_0]);
    a.op(OP_STORE, &[var_d, c_u32_0]);
    let lbl_k_hdr = a.id();
    let lbl_k_body = a.id();
    let lbl_k_cont = a.id();
    let lbl_k_end = a.id();
    a.op(OP_BRANCH, &[lbl_k_hdr]);
    a.op(OP_LABEL, &[lbl_k_hdr]);
    let kd = a.id();
    let k_lt = a.id();
    a.op(OP_LOAD, &[ty_u32, kd, var_d]);
    a.op(OP_U_LESS_THAN, &[ty_bool, k_lt, kd, half_dim]);
    a.op(OP_LOOP_MERGE, &[lbl_k_end, lbl_k_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[k_lt, lbl_k_body, lbl_k_end]);

    a.op(OP_LABEL, &[lbl_k_body]);
    if is_f16 {
        let k_idx = a.id();
        let k_ptr = a.id();
        let k_pack = a.id();
        let k_v2 = a.id();
        let k0 = a.id();
        let k1 = a.id();
        let d2 = a.id();
        let q0_idx = a.id();
        let q1_idx = a.id();
        let q0_ptr = a.id();
        let q1_ptr = a.id();
        let q0 = a.id();
        let q1 = a.id();
        let p0 = a.id();
        let p1 = a.id();
        let psum = a.id();
        let old_dot = a.id();
        let new_dot = a.id();

        a.op(OP_I_ADD, &[ty_u32, k_idx, k_base, kd]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, k_ptr, var_kv, c_u32_0, k_idx]);
        a.op(OP_LOAD, &[ty_u32, k_pack, k_ptr]);
        a.op(OP_EXT_INST, &[ty_v2f32, k_v2, ext_glsl, GLSL_UNPACK_HALF_2X16, k_pack]);
        a.op(OP_COMPOSITE_EXTRACT, &[ty_f32, k0, k_v2, 0]);
        a.op(OP_COMPOSITE_EXTRACT, &[ty_f32, k1, k_v2, 1]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d2, kd, c_u32_1]);
        a.op(OP_I_ADD, &[ty_u32, q0_idx, q_base, d2]);
        a.op(OP_I_ADD, &[ty_u32, q1_idx, q0_idx, c_u32_1]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, q0_ptr, var_q, c_u32_0, q0_idx]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, q1_ptr, var_q, c_u32_0, q1_idx]);
        a.op(OP_LOAD, &[ty_f32, q0, q0_ptr]);
        a.op(OP_LOAD, &[ty_f32, q1, q1_ptr]);
        a.op(OP_F_MUL, &[ty_f32, p0, q0, k0]);
        a.op(OP_F_MUL, &[ty_f32, p1, q1, k1]);
        a.op(OP_F_ADD, &[ty_f32, psum, p0, p1]);
        a.op(OP_LOAD, &[ty_f32, old_dot, var_dot]);
        a.op(OP_F_ADD, &[ty_f32, new_dot, old_dot, psum]);
        a.op(OP_STORE, &[var_dot, new_dot]);
    } else {
        let k_idx = a.id();
        let k_ptr = a.id();
        let kv_val = a.id();
        let q_idx = a.id();
        let q_ptr = a.id();
        let q_val = a.id();
        let prod = a.id();
        let old_dot = a.id();
        let new_dot = a.id();

        a.op(OP_I_ADD, &[ty_u32, k_idx, k_base, kd]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, k_ptr, var_kv, c_u32_0, k_idx]);
        a.op(OP_LOAD, &[ty_f32, kv_val, k_ptr]);
        a.op(OP_I_ADD, &[ty_u32, q_idx, q_base, kd]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, q_ptr, var_q, c_u32_0, q_idx]);
        a.op(OP_LOAD, &[ty_f32, q_val, q_ptr]);
        a.op(OP_F_MUL, &[ty_f32, prod, q_val, kv_val]);
        a.op(OP_LOAD, &[ty_f32, old_dot, var_dot]);
        a.op(OP_F_ADD, &[ty_f32, new_dot, old_dot, prod]);
        a.op(OP_STORE, &[var_dot, new_dot]);
    }
    a.op(OP_BRANCH, &[lbl_k_cont]);
    a.op(OP_LABEL, &[lbl_k_cont]);
    let kd_next = a.id();
    a.op(OP_I_ADD, &[ty_u32, kd_next, kd, c_u32_1]);
    a.op(OP_STORE, &[var_d, kd_next]);
    a.op(OP_BRANCH, &[lbl_k_hdr]);

    // score = dot * scale; optional softcap
    a.op(OP_LABEL, &[lbl_k_end]);
    let raw_dot = a.id();
    let scaled_score = a.id();
    a.op(OP_LOAD, &[ty_f32, raw_dot, var_dot]);
    a.op(OP_F_MUL, &[ty_f32, scaled_score, raw_dot, scale_f]);
    a.op(OP_STORE, &[var_score, scaled_score]);

    let has_cap = a.id();
    let lbl_cap_do = a.id();
    let lbl_cap_done = a.id();
    a.op(OP_F_ORD_GREATER_THAN, &[ty_bool, has_cap, softcap_f, c_f32_0]);
    a.op(OP_SELECTION_MERGE, &[lbl_cap_done, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[has_cap, lbl_cap_do, lbl_cap_done]);
    a.op(OP_LABEL, &[lbl_cap_do]);
    let ratio = a.id();
    let th = a.id();
    let capped = a.id();
    a.op(OP_F_DIV, &[ty_f32, ratio, scaled_score, softcap_f]);
    a.op(OP_EXT_INST, &[ty_f32, th, ext_glsl, GLSL_TANH, ratio]);
    a.op(OP_F_MUL, &[ty_f32, capped, softcap_f, th]);
    a.op(OP_STORE, &[var_score, capped]);
    a.op(OP_BRANCH, &[lbl_cap_done]);

    // Online softmax update: m_new = max(m, score); alpha = exp(m - m_new); beta = exp(score - m_new)
    a.op(OP_LABEL, &[lbl_cap_done]);
    let cur_score = a.id();
    let cur_m = a.id();
    let cur_l = a.id();
    let m_new = a.id();
    let dm = a.id();
    let ds = a.id();
    let alpha = a.id();
    let beta = a.id();
    let l_scaled = a.id();
    let l_new = a.id();
    a.op(OP_LOAD, &[ty_f32, cur_score, var_score]);
    a.op(OP_LOAD, &[ty_f32, cur_m, var_m]);
    a.op(OP_LOAD, &[ty_f32, cur_l, var_l]);
    a.op(OP_EXT_INST, &[ty_f32, m_new, ext_glsl, GLSL_FMAX, cur_m, cur_score]);
    a.op(OP_F_SUB, &[ty_f32, dm, cur_m, m_new]);
    a.op(OP_F_SUB, &[ty_f32, ds, cur_score, m_new]);
    a.op(OP_EXT_INST, &[ty_f32, alpha, ext_glsl, GLSL_EXP, dm]);
    a.op(OP_EXT_INST, &[ty_f32, beta, ext_glsl, GLSL_EXP, ds]);
    a.op(OP_F_MUL, &[ty_f32, l_scaled, cur_l, alpha]);
    a.op(OP_F_ADD, &[ty_f32, l_new, l_scaled, beta]);
    a.op(OP_STORE, &[var_m, m_new]);
    a.op(OP_STORE, &[var_l, l_new]);

    // Inner loop 2: OUT[q_base + d] = OUT[q_base + d] * alpha + beta * V[t, kv_h, d]
    a.op(OP_STORE, &[var_d, c_u32_0]);
    let lbl_v_hdr = a.id();
    let lbl_v_body = a.id();
    let lbl_v_cont = a.id();
    let lbl_v_end = a.id();
    a.op(OP_BRANCH, &[lbl_v_hdr]);
    a.op(OP_LABEL, &[lbl_v_hdr]);
    let vd = a.id();
    let v_lt = a.id();
    a.op(OP_LOAD, &[ty_u32, vd, var_d]);
    a.op(OP_U_LESS_THAN, &[ty_bool, v_lt, vd, half_dim]);
    a.op(OP_LOOP_MERGE, &[lbl_v_end, lbl_v_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[v_lt, lbl_v_body, lbl_v_end]);

    a.op(OP_LABEL, &[lbl_v_body]);
    if is_f16 {
        let v_idx = a.id();
        let v_ptr = a.id();
        let v_pack = a.id();
        let v_v2 = a.id();
        let v0 = a.id();
        let v1 = a.id();
        let d2 = a.id();
        let o0_idx = a.id();
        let o1_idx = a.id();
        let o0_ptr = a.id();
        let o1_ptr = a.id();
        let o0 = a.id();
        let o1 = a.id();
        let o0_a = a.id();
        let o1_a = a.id();
        let v0_b = a.id();
        let v1_b = a.id();
        let n0 = a.id();
        let n1 = a.id();

        a.op(OP_I_ADD, &[ty_u32, v_idx, v_base, vd]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_u32, v_ptr, var_kv, c_u32_0, v_idx]);
        a.op(OP_LOAD, &[ty_u32, v_pack, v_ptr]);
        a.op(OP_EXT_INST, &[ty_v2f32, v_v2, ext_glsl, GLSL_UNPACK_HALF_2X16, v_pack]);
        a.op(OP_COMPOSITE_EXTRACT, &[ty_f32, v0, v_v2, 0]);
        a.op(OP_COMPOSITE_EXTRACT, &[ty_f32, v1, v_v2, 1]);
        a.op(OP_SHIFT_LEFT_LOGICAL, &[ty_u32, d2, vd, c_u32_1]);
        a.op(OP_I_ADD, &[ty_u32, o0_idx, q_base, d2]);
        a.op(OP_I_ADD, &[ty_u32, o1_idx, o0_idx, c_u32_1]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, o0_ptr, var_out, c_u32_0, o0_idx]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, o1_ptr, var_out, c_u32_0, o1_idx]);
        a.op(OP_LOAD, &[ty_f32, o0, o0_ptr]);
        a.op(OP_LOAD, &[ty_f32, o1, o1_ptr]);
        a.op(OP_F_MUL, &[ty_f32, o0_a, o0, alpha]);
        a.op(OP_F_MUL, &[ty_f32, o1_a, o1, alpha]);
        a.op(OP_F_MUL, &[ty_f32, v0_b, v0, beta]);
        a.op(OP_F_MUL, &[ty_f32, v1_b, v1, beta]);
        a.op(OP_F_ADD, &[ty_f32, n0, o0_a, v0_b]);
        a.op(OP_F_ADD, &[ty_f32, n1, o1_a, v1_b]);
        a.op(OP_STORE, &[o0_ptr, n0]);
        a.op(OP_STORE, &[o1_ptr, n1]);
    } else {
        let v_idx = a.id();
        let v_ptr = a.id();
        let v_val = a.id();
        let o_idx = a.id();
        let o_ptr = a.id();
        let o_val = a.id();
        let o_a = a.id();
        let v_b = a.id();
        let o_new = a.id();

        a.op(OP_I_ADD, &[ty_u32, v_idx, v_base, vd]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, v_ptr, var_kv, c_u32_0, v_idx]);
        a.op(OP_LOAD, &[ty_f32, v_val, v_ptr]);
        a.op(OP_I_ADD, &[ty_u32, o_idx, q_base, vd]);
        a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, o_ptr, var_out, c_u32_0, o_idx]);
        a.op(OP_LOAD, &[ty_f32, o_val, o_ptr]);
        a.op(OP_F_MUL, &[ty_f32, o_a, o_val, alpha]);
        a.op(OP_F_MUL, &[ty_f32, v_b, v_val, beta]);
        a.op(OP_F_ADD, &[ty_f32, o_new, o_a, v_b]);
        a.op(OP_STORE, &[o_ptr, o_new]);
    }
    a.op(OP_BRANCH, &[lbl_v_cont]);
    a.op(OP_LABEL, &[lbl_v_cont]);
    let vd_next = a.id();
    a.op(OP_I_ADD, &[ty_u32, vd_next, vd, c_u32_1]);
    a.op(OP_STORE, &[var_d, vd_next]);
    a.op(OP_BRANCH, &[lbl_v_hdr]);

    a.op(OP_LABEL, &[lbl_v_end]);
    a.op(OP_BRANCH, &[lbl_t_cont]);
    a.op(OP_LABEL, &[lbl_t_cont]);
    let t_next = a.id();
    a.op(OP_I_ADD, &[ty_u32, t_next, cur_t, c_u32_1]);
    a.op(OP_STORE, &[var_t, t_next]);
    a.op(OP_BRANCH, &[lbl_t_hdr]);

    // Final normalization: OUT[q_base + d] *= inv_l
    a.op(OP_LABEL, &[lbl_t_end]);
    let final_l = a.id();
    let l_pos = a.id();
    let raw_inv = a.id();
    let inv_l = a.id();
    a.op(OP_LOAD, &[ty_f32, final_l, var_l]);
    a.op(OP_F_ORD_GREATER_THAN, &[ty_bool, l_pos, final_l, c_f32_0]);
    a.op(OP_F_DIV, &[ty_f32, raw_inv, c_f32_1, final_l]);
    a.op(OP_SELECT, &[ty_f32, inv_l, l_pos, raw_inv, c_f32_0]);

    a.op(OP_STORE, &[var_d, c_u32_0]);
    let lbl_n_hdr = a.id();
    let lbl_n_body = a.id();
    let lbl_n_cont = a.id();
    let lbl_n_end = a.id();
    a.op(OP_BRANCH, &[lbl_n_hdr]);
    a.op(OP_LABEL, &[lbl_n_hdr]);
    let nd = a.id();
    let n_lt = a.id();
    a.op(OP_LOAD, &[ty_u32, nd, var_d]);
    a.op(OP_U_LESS_THAN, &[ty_bool, n_lt, nd, head_dim]);
    a.op(OP_LOOP_MERGE, &[lbl_n_end, lbl_n_cont, 0]);
    a.op(OP_BRANCH_CONDITIONAL, &[n_lt, lbl_n_body, lbl_n_end]);
    a.op(OP_LABEL, &[lbl_n_body]);
    let no_idx = a.id();
    let no_ptr = a.id();
    let no_val = a.id();
    let no_norm = a.id();
    a.op(OP_I_ADD, &[ty_u32, no_idx, q_base, nd]);
    a.op(OP_ACCESS_CHAIN, &[ty_ptr_uni_f32, no_ptr, var_out, c_u32_0, no_idx]);
    a.op(OP_LOAD, &[ty_f32, no_val, no_ptr]);
    a.op(OP_F_MUL, &[ty_f32, no_norm, no_val, inv_l]);
    a.op(OP_STORE, &[no_ptr, no_norm]);
    a.op(OP_BRANCH, &[lbl_n_cont]);
    a.op(OP_LABEL, &[lbl_n_cont]);
    let nd_next = a.id();
    a.op(OP_I_ADD, &[ty_u32, nd_next, nd, c_u32_1]);
    a.op(OP_STORE, &[var_d, nd_next]);
    a.op(OP_BRANCH, &[lbl_n_hdr]);

    a.op(OP_LABEL, &[lbl_n_end]);
    a.op(OP_BRANCH, &[lbl_ret]);

    a.op(OP_LABEL, &[lbl_ret]);
    a.op(OP_RETURN, &[]);
    a.op(OP_FUNCTION_END, &[]);

    a.finish()
}

/// Compact structured SPIR-V 1.0 builder for 4-SSBO quantized matvec shaders (`W[u32]`, `X[f32]`, `Y[f32]`, `P[u32, u32]`).
struct QuantSpv {
    a: SpvAsm,
    main_fn: u32,
    ty_void: u32,
    ty_fn_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_f32: u32,
    ty_uvec3: u32,
    var_gid: u32,
    ty_ptr_uni_u32: u32,
    ty_ptr_uni_f32: u32,
    var_w: u32,
    var_x: u32,
    var_y: u32,
    var_params: u32,
    ty_ptr_fn_f32: u32,
    ty_ptr_fn_u32: u32,
    ty_ptr_fn_arr_f32_16: Option<u32>,
    c_u32: std::collections::HashMap<u32, u32>,
    c_f32: std::collections::HashMap<u32, u32>,
    c_lut: Option<u32>,
}

impl QuantSpv {
    fn new(u32_consts: &[u32], f32_consts: &[f32], iq4_lut: Option<&[f32; 16]>) -> Self {
        let mut a = SpvAsm::new();
        let main_fn = a.id();
        let ty_void = a.id();
        let ty_fn_void = a.id();
        let ty_bool = a.id();
        let ty_u32 = a.id();
        let ty_f32 = a.id();
        let ty_uvec3 = a.id();
        let ty_ptr_in_uvec3 = a.id();
        let var_gid = a.id();

        let ty_rta_u32 = a.id();
        let ty_buf_u32 = a.id();
        let ty_ptr_buf_u32 = a.id();
        let ty_ptr_uni_u32 = a.id();
        let var_w = a.id();

        let ty_rta_f32 = a.id();
        let ty_buf_f32 = a.id();
        let ty_ptr_buf_f32 = a.id();
        let ty_ptr_uni_f32 = a.id();
        let var_x = a.id();
        let var_y = a.id();

        let ty_buf_params = a.id();
        let ty_ptr_buf_params = a.id();
        let var_params = a.id();

        let ty_ptr_fn_f32 = a.id();
        let ty_ptr_fn_u32 = a.id();

        a.op(OP_CAPABILITY, &[CAP_SHADER]);
        a.op(OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
        a.op_entry_point(main_fn, "main", &[var_gid]);
        a.op(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);

        a.op(OP_DECORATE, &[var_gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
        a.op(OP_DECORATE, &[ty_rta_u32, DEC_ARRAY_STRIDE, 4]);
        a.op(OP_DECORATE, &[ty_buf_u32, DEC_BUFFER_BLOCK]);
        a.op(OP_MEMBER_DECORATE, &[ty_buf_u32, 0, DEC_OFFSET, 0]);
        a.op(OP_DECORATE, &[var_w, DEC_DESCRIPTOR_SET, 0]);
        a.op(OP_DECORATE, &[var_w, DEC_BINDING, 0]);

        a.op(OP_DECORATE, &[ty_rta_f32, DEC_ARRAY_STRIDE, 4]);
        a.op(OP_DECORATE, &[ty_buf_f32, DEC_BUFFER_BLOCK]);
        a.op(OP_MEMBER_DECORATE, &[ty_buf_f32, 0, DEC_OFFSET, 0]);
        a.op(OP_DECORATE, &[var_x, DEC_DESCRIPTOR_SET, 0]);
        a.op(OP_DECORATE, &[var_x, DEC_BINDING, 1]);
        a.op(OP_DECORATE, &[var_y, DEC_DESCRIPTOR_SET, 0]);
        a.op(OP_DECORATE, &[var_y, DEC_BINDING, 2]);

        a.op(OP_DECORATE, &[ty_buf_params, DEC_BUFFER_BLOCK]);
        a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 0, DEC_OFFSET, 0]);
        a.op(OP_MEMBER_DECORATE, &[ty_buf_params, 1, DEC_OFFSET, 4]);
        a.op(OP_DECORATE, &[var_params, DEC_DESCRIPTOR_SET, 0]);
        a.op(OP_DECORATE, &[var_params, DEC_BINDING, 3]);

        a.op(OP_TYPE_VOID, &[ty_void]);
        a.op(OP_TYPE_FUNCTION, &[ty_fn_void, ty_void]);
        a.op(OP_TYPE_BOOL, &[ty_bool]);
        a.op(OP_TYPE_INT, &[ty_u32, 32, 0]);
        a.op(OP_TYPE_FLOAT, &[ty_f32, 32]);
        a.op(OP_TYPE_VECTOR, &[ty_uvec3, ty_u32, 3]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_in_uvec3, SC_INPUT, ty_uvec3]);
        a.op(OP_VARIABLE, &[ty_ptr_in_uvec3, var_gid, SC_INPUT]);

        a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
        a.op(OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_buf_u32, SC_UNIFORM, ty_buf_u32]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_uni_u32, SC_UNIFORM, ty_u32]);
        a.op(OP_VARIABLE, &[ty_ptr_buf_u32, var_w, SC_UNIFORM]);

        a.op(OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
        a.op(OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_buf_f32, SC_UNIFORM, ty_buf_f32]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_uni_f32, SC_UNIFORM, ty_f32]);
        a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_x, SC_UNIFORM]);
        a.op(OP_VARIABLE, &[ty_ptr_buf_f32, var_y, SC_UNIFORM]);

        a.op(OP_TYPE_STRUCT, &[ty_buf_params, ty_u32, ty_u32]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_buf_params, SC_UNIFORM, ty_buf_params]);
        a.op(OP_VARIABLE, &[ty_ptr_buf_params, var_params, SC_UNIFORM]);

        a.op(OP_TYPE_POINTER, &[ty_ptr_fn_f32, SC_FUNCTION, ty_f32]);
        a.op(OP_TYPE_POINTER, &[ty_ptr_fn_u32, SC_FUNCTION, ty_u32]);

        let mut c_u32 = std::collections::HashMap::new();
        let base_u32 = [
            0, 1, 2, 3, 4, 8, 13, 15, 16, 24, 32, 0xFF, 0x7FFF, 0x8000, 0x0400, 0x1C000,
        ];
        for &v in base_u32.iter().chain(u32_consts.iter()) {
            c_u32.entry(v).or_insert_with(|| {
                let id = a.id();
                a.op(OP_CONSTANT, &[ty_u32, id, v]);
                id
            });
        }

        let mut c_f32 = std::collections::HashMap::new();
        let base_f32 = [0.0f32, f32::from_bits(0x3380_0000)];
        for &v in base_f32.iter().chain(f32_consts.iter()) {
            c_f32.entry(v.to_bits()).or_insert_with(|| {
                let id = a.id();
                a.op(OP_CONSTANT, &[ty_f32, id, v.to_bits()]);
                id
            });
        }

        let (ty_ptr_fn_arr_f32_16, c_lut) = if let Some(lut) = iq4_lut {
            let ty_arr = a.id();
            let ty_ptr_arr = a.id();
            let c16 = c_u32[&16];
            a.op(OP_TYPE_ARRAY, &[ty_arr, ty_f32, c16]);
            a.op(OP_TYPE_POINTER, &[ty_ptr_arr, SC_FUNCTION, ty_arr]);
            let mut elems = [0u32; 16];
            for (i, &val) in lut.iter().enumerate() {
                let id = a.id();
                a.op(OP_CONSTANT, &[ty_f32, id, val.to_bits()]);
                elems[i] = id;
            }
            let lut_id = a.id();
            let mut ops = Vec::with_capacity(18);
            ops.push(ty_arr);
            ops.push(lut_id);
            ops.extend_from_slice(&elems);
            a.op(OP_CONSTANT_COMPOSITE, &ops);
            (Some(ty_ptr_arr), Some(lut_id))
        } else {
            (None, None)
        };

        Self {
            a,
            main_fn,
            ty_void,
            ty_fn_void,
            ty_bool,
            ty_u32,
            ty_f32,
            ty_uvec3,
            var_gid,
            ty_ptr_uni_u32,
            ty_ptr_uni_f32,
            var_w,
            var_x,
            var_y,
            var_params,
            ty_ptr_fn_f32,
            ty_ptr_fn_u32,
            ty_ptr_fn_arr_f32_16,
            c_u32,
            c_f32,
            c_lut,
        }
    }

    #[inline]
    fn u(&self, v: u32) -> u32 {
        self.c_u32[&v]
    }

    #[inline]
    fn f(&self, v: f32) -> u32 {
        self.c_f32[&v.to_bits()]
    }

    fn bin_u(&mut self, op: u16, x: u32, y: u32) -> u32 {
        let r = self.a.id();
        self.a.op(op, &[self.ty_u32, r, x, y]);
        r
    }

    fn bin_f(&mut self, op: u16, x: u32, y: u32) -> u32 {
        let r = self.a.id();
        self.a.op(op, &[self.ty_f32, r, x, y]);
        r
    }

    fn u_to_f(&mut self, x: u32) -> u32 {
        let r = self.a.id();
        self.a.op(OP_CONVERT_U_TO_F, &[self.ty_f32, r, x]);
        r
    }

    fn read_byte(&mut self, byte_off: u32) -> u32 {
        let word_idx = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, byte_off, self.u(2));
        let rem = self.bin_u(OP_BITWISE_AND, byte_off, self.u(3));
        let sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, rem, self.u(3));
        let ptr = self.a.id();
        let word = self.a.id();
        let c0 = self.u(0);
        self.a.op(OP_ACCESS_CHAIN, &[self.ty_ptr_uni_u32, ptr, self.var_w, c0, word_idx]);
        self.a.op(OP_LOAD, &[self.ty_u32, word, ptr]);
        let shifted = self.bin_u(OP_SHIFT_RIGHT_LOGICAL, word, sh);
        self.bin_u(OP_BITWISE_AND, shifted, self.u(0xFF))
    }

    fn read_u16_le(&mut self, byte_off: u32) -> u32 {
        let b0 = self.read_byte(byte_off);
        let off1 = self.bin_u(OP_I_ADD, byte_off, self.u(1));
        let b1 = self.read_byte(off1);
        let b1s = self.bin_u(OP_SHIFT_LEFT_LOGICAL, b1, self.u(8));
        self.bin_u(OP_BITWISE_OR, b0, b1s)
    }

    fn read_u32_le(&mut self, byte_off: u32) -> u32 {
        let lo = self.read_u16_le(byte_off);
        let off2 = self.bin_u(OP_I_ADD, byte_off, self.u(2));
        let hi = self.read_u16_le(off2);
        let his = self.bin_u(OP_SHIFT_LEFT_LOGICAL, hi, self.u(16));
        self.bin_u(OP_BITWISE_OR, lo, his)
    }

    fn read_f16(&mut self, byte_off: u32) -> u32 {
        let h = self.read_u16_le(byte_off);
        let sign = self.bin_u(OP_BITWISE_AND, h, self.u(0x8000));
        let sign_sh = self.bin_u(OP_SHIFT_LEFT_LOGICAL, sign, self.u(16));
        let em = self.bin_u(OP_BITWISE_AND, h, self.u(0x7FFF));
        let is_sub = self.a.id();
        let c0400 = self.u(0x0400);
        self.a.op(OP_U_LESS_THAN, &[self.ty_bool, is_sub, em, c0400]);
        let norm_add = self.bin_u(OP_I_ADD, em, self.u(0x1C000));
        let norm_bits = self.bin_u(OP_SHIFT_LEFT_LOGICAL, norm_add, self.u(13));
        let sub_f = self.u_to_f(em);
        let sub_scaled = self.bin_f(OP_F_MUL, sub_f, self.f(f32::from_bits(0x3380_0000)));
        let sub_bits = self.a.id();
        self.a.op(OP_BITCAST, &[self.ty_u32, sub_bits, sub_scaled]);
        let mag_bits = self.a.id();
        self.a.op(OP_SELECT, &[self.ty_u32, mag_bits, is_sub, sub_bits, norm_bits]);
        let f32_bits = self.bin_u(OP_BITWISE_OR, sign_sh, mag_bits);
        let res = self.a.id();
        self.a.op(OP_BITCAST, &[self.ty_f32, res, f32_bits]);
        res
    }

    fn load_x(&mut self, idx: u32) -> u32 {
        let ptr = self.a.id();
        let val = self.a.id();
        let c0 = self.u(0);
        self.a.op(OP_ACCESS_CHAIN, &[self.ty_ptr_uni_f32, ptr, self.var_x, c0, idx]);
        self.a.op(OP_LOAD, &[self.ty_f32, val, ptr]);
        val
    }

    fn load_f(&mut self, var: u32) -> u32 {
        let v = self.a.id();
        self.a.op(OP_LOAD, &[self.ty_f32, v, var]);
        v
    }

    fn load_u(&mut self, var: u32) -> u32 {
        let v = self.a.id();
        self.a.op(OP_LOAD, &[self.ty_u32, v, var]);
        v
    }

    fn add_to_f(&mut self, var: u32, delta: u32) {
        let cur = self.load_f(var);
        let next = self.bin_f(OP_F_ADD, cur, delta);
        self.a.op(OP_STORE, &[var, next]);
    }
}

/// Generates a SPIR-V 1.0 compute shader for `Q5_0` matrix-vector multiply (`22` bytes / `32` elements).
pub fn build_spirv_matvec_q5_0() -> Vec<u32> {
    let mut s = QuantSpv::new(&[5, 6, 22], &[16.0], None);
    s.a.op(OP_FUNCTION, &[s.ty_void, s.main_fn, 0, s.ty_fn_void]);
    let (lbl_entry, lbl_body, lbl_ret) = (s.a.id(), s.a.id(), s.a.id());
    let (lbl_bh, lbl_bb, lbl_bc, lbl_be) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_jh, lbl_jb, lbl_jc, lbl_je) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());

    s.a.op(OP_LABEL, &[lbl_entry]);
    let (var_acc, var_blk, var_j, var_sub) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_j, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_sub, SC_FUNCTION]);

    let (gid, row, p_rows, n_rows, p_cols, n_cols, cmp_oob) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_LOAD, &[s.ty_uvec3, gid, s.var_gid]);
    s.a.op(OP_COMPOSITE_EXTRACT, &[s.ty_u32, row, gid, 0]);
    let (c0, c1) = (s.u(0), s.u(1));
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_rows, s.var_params, c0]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_rows, p_rows]);
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_cols, s.var_params, c1]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_cols, p_cols]);
    s.a.op(OP_U_GREATER_THAN_EQUAL, &[s.ty_bool, cmp_oob, row, n_rows]);
    s.a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    s.a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = s.bin_u(OP_U_DIV, n_cols, s.u(32));
    let row_blocks = s.bin_u(OP_I_MUL, row, n_blocks);
    let row_base = s.bin_u(OP_I_MUL, row_blocks, s.u(22));
    let f0 = s.f(0.0);
    s.a.op(OP_STORE, &[var_acc, f0]);
    s.a.op(OP_STORE, &[var_blk, c0]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_bh]);
    let cur_blk = s.load_u(var_blk);
    let cond_b = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_b, cur_blk, n_blocks]);
    s.a.op(OP_LOOP_MERGE, &[lbl_be, lbl_bc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_b, lbl_bb, lbl_be]);

    s.a.op(OP_LABEL, &[lbl_bb]);
    let blk_rel = s.bin_u(OP_I_MUL, cur_blk, s.u(22));
    let blk_off = s.bin_u(OP_I_ADD, row_base, blk_rel);
    let d_f = s.read_f16(blk_off);
    let qh_off = s.bin_u(OP_I_ADD, blk_off, s.u(2));
    let qh = s.read_u32_le(qh_off);
    let qs_base = s.bin_u(OP_I_ADD, blk_off, s.u(6));
    let x_base = s.bin_u(OP_SHIFT_LEFT_LOGICAL, cur_blk, s.u(5));
    s.a.op(OP_STORE, &[var_sub, f0]);
    s.a.op(OP_STORE, &[var_j, c0]);
    s.a.op(OP_BRANCH, &[lbl_jh]);

    s.a.op(OP_LABEL, &[lbl_jh]);
    let j = s.load_u(var_j);
    let cond_j = s.a.id();
    let c16 = s.u(16);
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_j, j, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_je, lbl_jc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_j, lbl_jb, lbl_je]);

    s.a.op(OP_LABEL, &[lbl_jb]);
    let q_off = s.bin_u(OP_I_ADD, qs_base, j);
    let qb = s.read_byte(q_off);
    let lo_n = s.bin_u(OP_BITWISE_AND, qb, s.u(15));
    let hi_n = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, s.u(4));
    let xh0_b = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh, j);
    let xh0_1 = s.bin_u(OP_BITWISE_AND, xh0_b, s.u(1));
    let xh0 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, xh0_1, s.u(4));
    let j16 = s.bin_u(OP_I_ADD, j, s.u(16));
    let xh1_b = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh, j16);
    let xh1_1 = s.bin_u(OP_BITWISE_AND, xh1_b, s.u(1));
    let xh1 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, xh1_1, s.u(4));
    let q0_u = s.bin_u(OP_BITWISE_OR, lo_n, xh0);
    let q1_u = s.bin_u(OP_BITWISE_OR, hi_n, xh1);
    let q0_uf = s.u_to_f(q0_u);
    let q1_uf = s.u_to_f(q1_u);
    let q0 = s.bin_f(OP_F_SUB, q0_uf, s.f(16.0));
    let q1 = s.bin_f(OP_F_SUB, q1_uf, s.f(16.0));
    let xi0 = s.bin_u(OP_I_ADD, x_base, j);
    let xi1 = s.bin_u(OP_I_ADD, xi0, s.u(16));
    let x0 = s.load_x(xi0);
    let x1 = s.load_x(xi1);
    let p0 = s.bin_f(OP_F_MUL, q0, x0);
    let p1 = s.bin_f(OP_F_MUL, q1, x1);
    let ps = s.bin_f(OP_F_ADD, p0, p1);
    s.add_to_f(var_sub, ps);
    s.a.op(OP_BRANCH, &[lbl_jc]);

    s.a.op(OP_LABEL, &[lbl_jc]);
    let j_next = s.bin_u(OP_I_ADD, j, s.u(1));
    s.a.op(OP_STORE, &[var_j, j_next]);
    s.a.op(OP_BRANCH, &[lbl_jh]);

    s.a.op(OP_LABEL, &[lbl_je]);
    let sub = s.load_f(var_sub);
    let scaled = s.bin_f(OP_F_MUL, sub, d_f);
    s.add_to_f(var_acc, scaled);
    s.a.op(OP_BRANCH, &[lbl_bc]);

    s.a.op(OP_LABEL, &[lbl_bc]);
    let blk_next = s.bin_u(OP_I_ADD, cur_blk, s.u(1));
    s.a.op(OP_STORE, &[var_blk, blk_next]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_be]);
    let final_acc = s.load_f(var_acc);
    let p_y = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_f32, p_y, s.var_y, c0, row]);
    s.a.op(OP_STORE, &[p_y, final_acc]);
    s.a.op(OP_BRANCH, &[lbl_ret]);

    s.a.op(OP_LABEL, &[lbl_ret]);
    s.a.op(OP_RETURN, &[]);
    s.a.op(OP_FUNCTION_END, &[]);
    s.a.finish()
}

/// Generates a SPIR-V 1.0 compute shader for `Q5_1` matrix-vector multiply (`24` bytes / `32` elements).
pub fn build_spirv_matvec_q5_1() -> Vec<u32> {
    let mut s = QuantSpv::new(&[5], &[], None);
    s.a.op(OP_FUNCTION, &[s.ty_void, s.main_fn, 0, s.ty_fn_void]);
    let (lbl_entry, lbl_body, lbl_ret) = (s.a.id(), s.a.id(), s.a.id());
    let (lbl_bh, lbl_bb, lbl_bc, lbl_be) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_jh, lbl_jb, lbl_jc, lbl_je) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());

    s.a.op(OP_LABEL, &[lbl_entry]);
    let (var_acc, var_blk, var_j, var_qs, var_xs) = (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_j, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_qs, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_xs, SC_FUNCTION]);

    let (gid, row, p_rows, n_rows, p_cols, n_cols, cmp_oob) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_LOAD, &[s.ty_uvec3, gid, s.var_gid]);
    s.a.op(OP_COMPOSITE_EXTRACT, &[s.ty_u32, row, gid, 0]);
    let (c0, c1) = (s.u(0), s.u(1));
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_rows, s.var_params, c0]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_rows, p_rows]);
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_cols, s.var_params, c1]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_cols, p_cols]);
    s.a.op(OP_U_GREATER_THAN_EQUAL, &[s.ty_bool, cmp_oob, row, n_rows]);
    s.a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    s.a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = s.bin_u(OP_U_DIV, n_cols, s.u(32));
    let row_blocks = s.bin_u(OP_I_MUL, row, n_blocks);
    let row_base = s.bin_u(OP_I_MUL, row_blocks, s.u(24));
    let f0 = s.f(0.0);
    s.a.op(OP_STORE, &[var_acc, f0]);
    s.a.op(OP_STORE, &[var_blk, c0]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_bh]);
    let cur_blk = s.load_u(var_blk);
    let cond_b = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_b, cur_blk, n_blocks]);
    s.a.op(OP_LOOP_MERGE, &[lbl_be, lbl_bc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_b, lbl_bb, lbl_be]);

    s.a.op(OP_LABEL, &[lbl_bb]);
    let blk_rel = s.bin_u(OP_I_MUL, cur_blk, s.u(24));
    let blk_off = s.bin_u(OP_I_ADD, row_base, blk_rel);
    let d_f = s.read_f16(blk_off);
    let m_off = s.bin_u(OP_I_ADD, blk_off, s.u(2));
    let m_f = s.read_f16(m_off);
    let qh_off = s.bin_u(OP_I_ADD, blk_off, s.u(4));
    let qh = s.read_u32_le(qh_off);
    let qs_base = s.bin_u(OP_I_ADD, blk_off, s.u(8));
    let x_base = s.bin_u(OP_SHIFT_LEFT_LOGICAL, cur_blk, s.u(5));
    s.a.op(OP_STORE, &[var_qs, f0]);
    s.a.op(OP_STORE, &[var_xs, f0]);
    s.a.op(OP_STORE, &[var_j, c0]);
    s.a.op(OP_BRANCH, &[lbl_jh]);

    s.a.op(OP_LABEL, &[lbl_jh]);
    let j = s.load_u(var_j);
    let cond_j = s.a.id();
    let c16 = s.u(16);
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_j, j, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_je, lbl_jc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_j, lbl_jb, lbl_je]);

    s.a.op(OP_LABEL, &[lbl_jb]);
    let q_off = s.bin_u(OP_I_ADD, qs_base, j);
    let qb = s.read_byte(q_off);
    let lo_n = s.bin_u(OP_BITWISE_AND, qb, s.u(15));
    let hi_n = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, s.u(4));
    let xh0_b = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh, j);
    let xh0_1 = s.bin_u(OP_BITWISE_AND, xh0_b, s.u(1));
    let xh0 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, xh0_1, s.u(4));
    let j16 = s.bin_u(OP_I_ADD, j, s.u(16));
    let xh1_b = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qh, j16);
    let xh1_1 = s.bin_u(OP_BITWISE_AND, xh1_b, s.u(1));
    let xh1 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, xh1_1, s.u(4));
    let q0_u = s.bin_u(OP_BITWISE_OR, lo_n, xh0);
    let q1_u = s.bin_u(OP_BITWISE_OR, hi_n, xh1);
    let q0 = s.u_to_f(q0_u);
    let q1 = s.u_to_f(q1_u);
    let xi0 = s.bin_u(OP_I_ADD, x_base, j);
    let xi1 = s.bin_u(OP_I_ADD, xi0, s.u(16));
    let x0 = s.load_x(xi0);
    let x1 = s.load_x(xi1);
    let p0 = s.bin_f(OP_F_MUL, q0, x0);
    let p1 = s.bin_f(OP_F_MUL, q1, x1);
    let ps = s.bin_f(OP_F_ADD, p0, p1);
    let xs = s.bin_f(OP_F_ADD, x0, x1);
    s.add_to_f(var_qs, ps);
    s.add_to_f(var_xs, xs);
    s.a.op(OP_BRANCH, &[lbl_jc]);

    s.a.op(OP_LABEL, &[lbl_jc]);
    let j_next = s.bin_u(OP_I_ADD, j, s.u(1));
    s.a.op(OP_STORE, &[var_j, j_next]);
    s.a.op(OP_BRANCH, &[lbl_jh]);

    s.a.op(OP_LABEL, &[lbl_je]);
    let qsum = s.load_f(var_qs);
    let xsum = s.load_f(var_xs);
    let td = s.bin_f(OP_F_MUL, d_f, qsum);
    let tm = s.bin_f(OP_F_MUL, m_f, xsum);
    let blk_sum = s.bin_f(OP_F_ADD, td, tm);
    s.add_to_f(var_acc, blk_sum);
    s.a.op(OP_BRANCH, &[lbl_bc]);

    s.a.op(OP_LABEL, &[lbl_bc]);
    let blk_next = s.bin_u(OP_I_ADD, cur_blk, s.u(1));
    s.a.op(OP_STORE, &[var_blk, blk_next]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_be]);
    let final_acc = s.load_f(var_acc);
    let p_y = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_f32, p_y, s.var_y, c0, row]);
    s.a.op(OP_STORE, &[p_y, final_acc]);
    s.a.op(OP_BRANCH, &[lbl_ret]);

    s.a.op(OP_LABEL, &[lbl_ret]);
    s.a.op(OP_RETURN, &[]);
    s.a.op(OP_FUNCTION_END, &[]);
    s.a.finish()
}

/// Generates a SPIR-V 1.0 compute shader for `Q2_K` matrix-vector multiply (`84` bytes / `256` elements).
pub fn build_spirv_matvec_q2_k() -> Vec<u32> {
    let mut s = QuantSpv::new(&[5, 80, 82, 84, 256], &[], None);
    s.a.op(OP_FUNCTION, &[s.ty_void, s.main_fn, 0, s.ty_fn_void]);
    let (lbl_entry, lbl_body, lbl_ret) = (s.a.id(), s.a.id(), s.a.id());
    let (lbl_bh, lbl_bb, lbl_bc, lbl_be) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_sh, lbl_sb, lbl_sc, lbl_se) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_lh, lbl_lb, lbl_lc, lbl_le) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());

    s.a.op(OP_LABEL, &[lbl_entry]);
    let (var_acc, var_blk, var_is, var_l, var_qs, var_xs) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_is, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_l, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_qs, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_xs, SC_FUNCTION]);

    let (gid, row, p_rows, n_rows, p_cols, n_cols, cmp_oob) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_LOAD, &[s.ty_uvec3, gid, s.var_gid]);
    s.a.op(OP_COMPOSITE_EXTRACT, &[s.ty_u32, row, gid, 0]);
    let (c0, c1) = (s.u(0), s.u(1));
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_rows, s.var_params, c0]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_rows, p_rows]);
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_cols, s.var_params, c1]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_cols, p_cols]);
    s.a.op(OP_U_GREATER_THAN_EQUAL, &[s.ty_bool, cmp_oob, row, n_rows]);
    s.a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    s.a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = s.bin_u(OP_U_DIV, n_cols, s.u(256));
    let row_blocks = s.bin_u(OP_I_MUL, row, n_blocks);
    let row_base = s.bin_u(OP_I_MUL, row_blocks, s.u(84));
    let f0 = s.f(0.0);
    s.a.op(OP_STORE, &[var_acc, f0]);
    s.a.op(OP_STORE, &[var_blk, c0]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_bh]);
    let cur_blk = s.load_u(var_blk);
    let cond_b = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_b, cur_blk, n_blocks]);
    s.a.op(OP_LOOP_MERGE, &[lbl_be, lbl_bc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_b, lbl_bb, lbl_be]);

    s.a.op(OP_LABEL, &[lbl_bb]);
    let blk_rel = s.bin_u(OP_I_MUL, cur_blk, s.u(84));
    let blk_off = s.bin_u(OP_I_ADD, row_base, blk_rel);
    let d_off = s.bin_u(OP_I_ADD, blk_off, s.u(80));
    let dm_off = s.bin_u(OP_I_ADD, blk_off, s.u(82));
    let d_f = s.read_f16(d_off);
    let dmin_f = s.read_f16(dm_off);
    let qs_blk = s.bin_u(OP_I_ADD, blk_off, s.u(16));
    let x_blk = s.bin_u(OP_SHIFT_LEFT_LOGICAL, cur_blk, s.u(8));
    s.a.op(OP_STORE, &[var_is, c0]);
    s.a.op(OP_BRANCH, &[lbl_sh]);

    // Loop over all 16 sub-blocks of 16 elements
    s.a.op(OP_LABEL, &[lbl_sh]);
    let is = s.load_u(var_is);
    let cond_s = s.a.id();
    let c16 = s.u(16);
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_s, is, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_se, lbl_sc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_s, lbl_sb, lbl_se]);

    s.a.op(OP_LABEL, &[lbl_sb]);
    let sc_off = s.bin_u(OP_I_ADD, blk_off, is);
    let sc = s.read_byte(sc_off);
    let sc_lo = s.bin_u(OP_BITWISE_AND, sc, s.u(15));
    let sc_hi = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, sc, s.u(4));
    let sc_lo_f = s.u_to_f(sc_lo);
    let sc_hi_f = s.u_to_f(sc_hi);
    let dl = s.bin_f(OP_F_MUL, d_f, sc_lo_f);
    let ml = s.bin_f(OP_F_MUL, dmin_f, sc_hi_f);

    // n = is >> 3, step = (is >> 1) & 3, half16 = is & 1
    let n_half = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, is, s.u(3));
    let is_r1 = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, is, s.u(1));
    let step = s.bin_u(OP_BITWISE_AND, is_r1, s.u(3));
    let shift = s.bin_u(OP_SHIFT_LEFT_LOGICAL, step, s.u(1));
    let half16 = s.bin_u(OP_BITWISE_AND, is, s.u(1));
    let n32 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, n_half, s.u(5));
    let h16 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, half16, s.u(4));
    let q_rel = s.bin_u(OP_I_ADD, n32, h16);
    let q_base = s.bin_u(OP_I_ADD, qs_blk, q_rel);
    let is16 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, is, s.u(4));
    let x_sub = s.bin_u(OP_I_ADD, x_blk, is16);

    s.a.op(OP_STORE, &[var_qs, f0]);
    s.a.op(OP_STORE, &[var_xs, f0]);
    s.a.op(OP_STORE, &[var_l, c0]);
    s.a.op(OP_BRANCH, &[lbl_lh]);

    s.a.op(OP_LABEL, &[lbl_lh]);
    let l = s.load_u(var_l);
    let cond_l = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_l, l, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_le, lbl_lc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_l, lbl_lb, lbl_le]);

    s.a.op(OP_LABEL, &[lbl_lb]);
    let q_off = s.bin_u(OP_I_ADD, q_base, l);
    let qb = s.read_byte(q_off);
    let q_sh = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, shift);
    let q2_u = s.bin_u(OP_BITWISE_AND, q_sh, s.u(3));
    let q2_f = s.u_to_f(q2_u);
    let x_idx = s.bin_u(OP_I_ADD, x_sub, l);
    let xv = s.load_x(x_idx);
    let prod = s.bin_f(OP_F_MUL, q2_f, xv);
    s.add_to_f(var_qs, prod);
    s.add_to_f(var_xs, xv);
    s.a.op(OP_BRANCH, &[lbl_lc]);

    s.a.op(OP_LABEL, &[lbl_lc]);
    let l_next = s.bin_u(OP_I_ADD, l, s.u(1));
    s.a.op(OP_STORE, &[var_l, l_next]);
    s.a.op(OP_BRANCH, &[lbl_lh]);

    s.a.op(OP_LABEL, &[lbl_le]);
    let qsum = s.load_f(var_qs);
    let xsum = s.load_f(var_xs);
    let td = s.bin_f(OP_F_MUL, dl, qsum);
    let tm = s.bin_f(OP_F_MUL, ml, xsum);
    let diff = s.bin_f(OP_F_SUB, td, tm);
    s.add_to_f(var_acc, diff);
    s.a.op(OP_BRANCH, &[lbl_sc]);

    s.a.op(OP_LABEL, &[lbl_sc]);
    let is_next = s.bin_u(OP_I_ADD, is, s.u(1));
    s.a.op(OP_STORE, &[var_is, is_next]);
    s.a.op(OP_BRANCH, &[lbl_sh]);

    s.a.op(OP_LABEL, &[lbl_se]);
    s.a.op(OP_BRANCH, &[lbl_bc]);

    s.a.op(OP_LABEL, &[lbl_bc]);
    let blk_next = s.bin_u(OP_I_ADD, cur_blk, s.u(1));
    s.a.op(OP_STORE, &[var_blk, blk_next]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_be]);
    let final_acc = s.load_f(var_acc);
    let p_y = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_f32, p_y, s.var_y, c0, row]);
    s.a.op(OP_STORE, &[p_y, final_acc]);
    s.a.op(OP_BRANCH, &[lbl_ret]);

    s.a.op(OP_LABEL, &[lbl_ret]);
    s.a.op(OP_RETURN, &[]);
    s.a.op(OP_FUNCTION_END, &[]);
    s.a.finish()
}

/// Generates a SPIR-V 1.0 compute shader for `Q3_K` matrix-vector multiply (`110` bytes / `256` elements).
pub fn build_spirv_matvec_q3_k() -> Vec<u32> {
    let mut s = QuantSpv::new(&[5, 7, 96, 108, 110, 256], &[4.0, 32.0], None);
    s.a.op(OP_FUNCTION, &[s.ty_void, s.main_fn, 0, s.ty_fn_void]);
    let (lbl_entry, lbl_body, lbl_ret) = (s.a.id(), s.a.id(), s.a.id());
    let (lbl_bh, lbl_bb, lbl_bc, lbl_be) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_sh, lbl_sb, lbl_sc, lbl_se) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_lh, lbl_lb, lbl_lc, lbl_le) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());

    s.a.op(OP_LABEL, &[lbl_entry]);
    let (var_acc, var_blk, var_is, var_l, var_sub) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_is, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_l, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_sub, SC_FUNCTION]);

    let (gid, row, p_rows, n_rows, p_cols, n_cols, cmp_oob) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_LOAD, &[s.ty_uvec3, gid, s.var_gid]);
    s.a.op(OP_COMPOSITE_EXTRACT, &[s.ty_u32, row, gid, 0]);
    let (c0, c1) = (s.u(0), s.u(1));
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_rows, s.var_params, c0]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_rows, p_rows]);
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_cols, s.var_params, c1]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_cols, p_cols]);
    s.a.op(OP_U_GREATER_THAN_EQUAL, &[s.ty_bool, cmp_oob, row, n_rows]);
    s.a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    s.a.op(OP_LABEL, &[lbl_body]);
    let n_blocks = s.bin_u(OP_U_DIV, n_cols, s.u(256));
    let row_blocks = s.bin_u(OP_I_MUL, row, n_blocks);
    let row_base = s.bin_u(OP_I_MUL, row_blocks, s.u(110));
    let f0 = s.f(0.0);
    s.a.op(OP_STORE, &[var_acc, f0]);
    s.a.op(OP_STORE, &[var_blk, c0]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_bh]);
    let cur_blk = s.load_u(var_blk);
    let cond_b = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_b, cur_blk, n_blocks]);
    s.a.op(OP_LOOP_MERGE, &[lbl_be, lbl_bc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_b, lbl_bb, lbl_be]);

    s.a.op(OP_LABEL, &[lbl_bb]);
    let blk_rel = s.bin_u(OP_I_MUL, cur_blk, s.u(110));
    let blk_off = s.bin_u(OP_I_ADD, row_base, blk_rel);
    let qs_blk = s.bin_u(OP_I_ADD, blk_off, s.u(32));
    let sc_blk = s.bin_u(OP_I_ADD, blk_off, s.u(96));
    let d_off = s.bin_u(OP_I_ADD, blk_off, s.u(108));
    let d_f = s.read_f16(d_off);
    let x_blk = s.bin_u(OP_SHIFT_LEFT_LOGICAL, cur_blk, s.u(8));
    s.a.op(OP_STORE, &[var_is, c0]);
    s.a.op(OP_BRANCH, &[lbl_sh]);

    s.a.op(OP_LABEL, &[lbl_sh]);
    let is = s.load_u(var_is);
    let cond_s = s.a.id();
    let c16 = s.u(16);
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_s, is, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_se, lbl_sc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_s, lbl_sb, lbl_se]);

    s.a.op(OP_LABEL, &[lbl_sb]);
    // Branchless 6-bit scale decode for sub-block `is in 0..16`:
    let low_idx = s.bin_u(OP_BITWISE_AND, is, s.u(7));
    let n_half = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, is, s.u(3));
    let low_sh = s.bin_u(OP_SHIFT_LEFT_LOGICAL, n_half, s.u(2));
    let low_off = s.bin_u(OP_I_ADD, sc_blk, low_idx);
    let low_b = s.read_byte(low_off);
    let low_r = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, low_b, low_sh);
    let low4 = s.bin_u(OP_BITWISE_AND, low_r, s.u(15));

    let is_mod4 = s.bin_u(OP_BITWISE_AND, is, s.u(3));
    let hi_idx = s.bin_u(OP_I_ADD, s.u(8), is_mod4);
    let is_div4 = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, is, s.u(2));
    let hi_sh = s.bin_u(OP_SHIFT_LEFT_LOGICAL, is_div4, s.u(1));
    let hi_off = s.bin_u(OP_I_ADD, sc_blk, hi_idx);
    let hi_b = s.read_byte(hi_off);
    let hi_r = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, hi_b, hi_sh);
    let hi2 = s.bin_u(OP_BITWISE_AND, hi_r, s.u(3));
    let hi2_sh = s.bin_u(OP_SHIFT_LEFT_LOGICAL, hi2, s.u(4));
    let sc_u = s.bin_u(OP_BITWISE_OR, low4, hi2_sh);
    let sc_uf = s.u_to_f(sc_u);
    let sc_signed = s.bin_f(OP_F_SUB, sc_uf, s.f(32.0));
    let dl = s.bin_f(OP_F_MUL, d_f, sc_signed);

    // Sub-block indexing: step = (is >> 1) & 3, half16 = is & 1
    let is_r1 = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, is, s.u(1));
    let step = s.bin_u(OP_BITWISE_AND, is_r1, s.u(3));
    let shift = s.bin_u(OP_SHIFT_LEFT_LOGICAL, step, s.u(1));
    let half16 = s.bin_u(OP_BITWISE_AND, is, s.u(1));
    let n4 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, n_half, s.u(2));
    let m_sh = s.bin_u(OP_I_ADD, n4, step);
    let m_bit = s.bin_u(OP_SHIFT_LEFT_LOGICAL, s.u(1), m_sh);

    let n32 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, n_half, s.u(5));
    let h16 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, half16, s.u(4));
    let q_rel = s.bin_u(OP_I_ADD, n32, h16);
    let q_base = s.bin_u(OP_I_ADD, qs_blk, q_rel);
    let hm_base = s.bin_u(OP_I_ADD, blk_off, h16);
    let is16 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, is, s.u(4));
    let x_sub = s.bin_u(OP_I_ADD, x_blk, is16);

    s.a.op(OP_STORE, &[var_sub, f0]);
    s.a.op(OP_STORE, &[var_l, c0]);
    s.a.op(OP_BRANCH, &[lbl_lh]);

    s.a.op(OP_LABEL, &[lbl_lh]);
    let l = s.load_u(var_l);
    let cond_l = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_l, l, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_le, lbl_lc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_l, lbl_lb, lbl_le]);

    s.a.op(OP_LABEL, &[lbl_lb]);
    let q_off = s.bin_u(OP_I_ADD, q_base, l);
    let qb = s.read_byte(q_off);
    let q_sh = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, shift);
    let q2_u = s.bin_u(OP_BITWISE_AND, q_sh, s.u(3));
    let q2_f = s.u_to_f(q2_u);
    let q2_m4 = s.bin_f(OP_F_SUB, q2_f, s.f(4.0));
    let hm_off = s.bin_u(OP_I_ADD, hm_base, l);
    let hmb = s.read_byte(hm_off);
    let h_and = s.bin_u(OP_BITWISE_AND, hmb, m_bit);
    let has_h = s.a.id();
    s.a.op(OP_I_NOT_EQUAL, &[s.ty_bool, has_h, h_and, c0]);
    let q3_f = s.a.id();
    s.a.op(OP_SELECT, &[s.ty_f32, q3_f, has_h, q2_f, q2_m4]);
    let x_idx = s.bin_u(OP_I_ADD, x_sub, l);
    let xv = s.load_x(x_idx);
    let prod = s.bin_f(OP_F_MUL, q3_f, xv);
    s.add_to_f(var_sub, prod);
    s.a.op(OP_BRANCH, &[lbl_lc]);

    s.a.op(OP_LABEL, &[lbl_lc]);
    let l_next = s.bin_u(OP_I_ADD, l, s.u(1));
    s.a.op(OP_STORE, &[var_l, l_next]);
    s.a.op(OP_BRANCH, &[lbl_lh]);

    s.a.op(OP_LABEL, &[lbl_le]);
    let sub = s.load_f(var_sub);
    let scaled = s.bin_f(OP_F_MUL, dl, sub);
    s.add_to_f(var_acc, scaled);
    s.a.op(OP_BRANCH, &[lbl_sc]);

    s.a.op(OP_LABEL, &[lbl_sc]);
    let is_next = s.bin_u(OP_I_ADD, is, s.u(1));
    s.a.op(OP_STORE, &[var_is, is_next]);
    s.a.op(OP_BRANCH, &[lbl_sh]);

    s.a.op(OP_LABEL, &[lbl_se]);
    s.a.op(OP_BRANCH, &[lbl_bc]);

    s.a.op(OP_LABEL, &[lbl_bc]);
    let blk_next = s.bin_u(OP_I_ADD, cur_blk, s.u(1));
    s.a.op(OP_STORE, &[var_blk, blk_next]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_be]);
    let final_acc = s.load_f(var_acc);
    let p_y = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_f32, p_y, s.var_y, c0, row]);
    s.a.op(OP_STORE, &[p_y, final_acc]);
    s.a.op(OP_BRANCH, &[lbl_ret]);

    s.a.op(OP_LABEL, &[lbl_ret]);
    s.a.op(OP_RETURN, &[]);
    s.a.op(OP_FUNCTION_END, &[]);
    s.a.finish()
}

/// Generates a SPIR-V 1.0 compute shader for `IQ4_XS` matrix-vector multiply (`136` bytes / `256` elements).
pub fn build_spirv_matvec_iq4_xs() -> Vec<u32> {
    const KVALUES_IQ4NL_F32: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];
    let mut s = QuantSpv::new(&[5, 136, 256], &[32.0], Some(&KVALUES_IQ4NL_F32));
    s.a.op(OP_FUNCTION, &[s.ty_void, s.main_fn, 0, s.ty_fn_void]);
    let (lbl_entry, lbl_body, lbl_ret) = (s.a.id(), s.a.id(), s.a.id());
    let (lbl_bh, lbl_bb, lbl_bc, lbl_be) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_ih, lbl_ib, lbl_ic, lbl_ie) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());
    let (lbl_jh, lbl_jb, lbl_jc, lbl_je) = (s.a.id(), s.a.id(), s.a.id(), s.a.id());

    s.a.op(OP_LABEL, &[lbl_entry]);
    let (var_acc, var_blk, var_ib, var_j, var_sub, var_lut) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_acc, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_blk, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_ib, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_u32, var_j, SC_FUNCTION]);
    s.a.op(OP_VARIABLE, &[s.ty_ptr_fn_f32, var_sub, SC_FUNCTION]);
    let ty_ptr_lut = s.ty_ptr_fn_arr_f32_16.unwrap();
    let c_lut = s.c_lut.unwrap();
    s.a.op(OP_VARIABLE, &[ty_ptr_lut, var_lut, SC_FUNCTION]);

    let (gid, row, p_rows, n_rows, p_cols, n_cols, cmp_oob) =
        (s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id(), s.a.id());
    s.a.op(OP_LOAD, &[s.ty_uvec3, gid, s.var_gid]);
    s.a.op(OP_COMPOSITE_EXTRACT, &[s.ty_u32, row, gid, 0]);
    let (c0, c1) = (s.u(0), s.u(1));
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_rows, s.var_params, c0]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_rows, p_rows]);
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_u32, p_cols, s.var_params, c1]);
    s.a.op(OP_LOAD, &[s.ty_u32, n_cols, p_cols]);
    s.a.op(OP_U_GREATER_THAN_EQUAL, &[s.ty_bool, cmp_oob, row, n_rows]);
    s.a.op(OP_SELECTION_MERGE, &[lbl_ret, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cmp_oob, lbl_ret, lbl_body]);

    s.a.op(OP_LABEL, &[lbl_body]);
    s.a.op(OP_STORE, &[var_lut, c_lut]);
    let n_blocks = s.bin_u(OP_U_DIV, n_cols, s.u(256));
    let row_blocks = s.bin_u(OP_I_MUL, row, n_blocks);
    let row_base = s.bin_u(OP_I_MUL, row_blocks, s.u(136));
    let f0 = s.f(0.0);
    s.a.op(OP_STORE, &[var_acc, f0]);
    s.a.op(OP_STORE, &[var_blk, c0]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_bh]);
    let cur_blk = s.load_u(var_blk);
    let cond_b = s.a.id();
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_b, cur_blk, n_blocks]);
    s.a.op(OP_LOOP_MERGE, &[lbl_be, lbl_bc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_b, lbl_bb, lbl_be]);

    s.a.op(OP_LABEL, &[lbl_bb]);
    let blk_rel = s.bin_u(OP_I_MUL, cur_blk, s.u(136));
    let blk_off = s.bin_u(OP_I_ADD, row_base, blk_rel);
    let d_f = s.read_f16(blk_off);
    let sh_off = s.bin_u(OP_I_ADD, blk_off, s.u(2));
    let scales_h = s.read_u16_le(sh_off);
    let sl_base = s.bin_u(OP_I_ADD, blk_off, s.u(4));
    let qs_blk = s.bin_u(OP_I_ADD, blk_off, s.u(8));
    let x_blk = s.bin_u(OP_SHIFT_LEFT_LOGICAL, cur_blk, s.u(8));
    s.a.op(OP_STORE, &[var_ib, c0]);
    s.a.op(OP_BRANCH, &[lbl_ih]);

    // Loop over 8 sub-blocks of 32 elements
    s.a.op(OP_LABEL, &[lbl_ih]);
    let ib = s.load_u(var_ib);
    let cond_i = s.a.id();
    let c8 = s.u(8);
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_i, ib, c8]);
    s.a.op(OP_LOOP_MERGE, &[lbl_ie, lbl_ic, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_i, lbl_ib, lbl_ie]);

    s.a.op(OP_LABEL, &[lbl_ib]);
    let sl_idx = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, ib, s.u(1));
    let sl_off = s.bin_u(OP_I_ADD, sl_base, sl_idx);
    let sl_b = s.read_byte(sl_off);
    let ib_mod2 = s.bin_u(OP_BITWISE_AND, ib, s.u(1));
    let sl_sh = s.bin_u(OP_SHIFT_LEFT_LOGICAL, ib_mod2, s.u(2));
    let sl_r = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, sl_b, sl_sh);
    let ls_lo = s.bin_u(OP_BITWISE_AND, sl_r, s.u(15));

    let sh_sh = s.bin_u(OP_SHIFT_LEFT_LOGICAL, ib, s.u(1));
    let sh_r = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, scales_h, sh_sh);
    let ls_hi = s.bin_u(OP_BITWISE_AND, sh_r, s.u(3));
    let ls_hi4 = s.bin_u(OP_SHIFT_LEFT_LOGICAL, ls_hi, s.u(4));
    let ls = s.bin_u(OP_BITWISE_OR, ls_lo, ls_hi4);
    let ls_f = s.u_to_f(ls);
    let ls_signed = s.bin_f(OP_F_SUB, ls_f, s.f(32.0));
    let dl = s.bin_f(OP_F_MUL, d_f, ls_signed);

    let q_rel = s.bin_u(OP_SHIFT_LEFT_LOGICAL, ib, s.u(4));
    let q_base = s.bin_u(OP_I_ADD, qs_blk, q_rel);
    let x_rel = s.bin_u(OP_SHIFT_LEFT_LOGICAL, ib, s.u(5));
    let x_sub = s.bin_u(OP_I_ADD, x_blk, x_rel);

    s.a.op(OP_STORE, &[var_sub, f0]);
    s.a.op(OP_STORE, &[var_j, c0]);
    s.a.op(OP_BRANCH, &[lbl_jh]);

    s.a.op(OP_LABEL, &[lbl_jh]);
    let j = s.load_u(var_j);
    let cond_j = s.a.id();
    let c16 = s.u(16);
    s.a.op(OP_U_LESS_THAN, &[s.ty_bool, cond_j, j, c16]);
    s.a.op(OP_LOOP_MERGE, &[lbl_je, lbl_jc, 0]);
    s.a.op(OP_BRANCH_CONDITIONAL, &[cond_j, lbl_jb, lbl_je]);

    s.a.op(OP_LABEL, &[lbl_jb]);
    let q_off = s.bin_u(OP_I_ADD, q_base, j);
    let qb = s.read_byte(q_off);
    let q_lo_u = s.bin_u(OP_BITWISE_AND, qb, s.u(15));
    let q_hi_u = s.bin_u(OP_SHIFT_RIGHT_LOGICAL, qb, s.u(4));
    let p_lo = s.a.id();
    let q_lo_f = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_fn_f32, p_lo, var_lut, q_lo_u]);
    s.a.op(OP_LOAD, &[s.ty_f32, q_lo_f, p_lo]);
    let p_hi = s.a.id();
    let q_hi_f = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_fn_f32, p_hi, var_lut, q_hi_u]);
    s.a.op(OP_LOAD, &[s.ty_f32, q_hi_f, p_hi]);
    let xi0 = s.bin_u(OP_I_ADD, x_sub, j);
    let xi1 = s.bin_u(OP_I_ADD, xi0, s.u(16));
    let x0 = s.load_x(xi0);
    let x1 = s.load_x(xi1);
    let p0 = s.bin_f(OP_F_MUL, q_lo_f, x0);
    let p1 = s.bin_f(OP_F_MUL, q_hi_f, x1);
    let ps = s.bin_f(OP_F_ADD, p0, p1);
    s.add_to_f(var_sub, ps);
    s.a.op(OP_BRANCH, &[lbl_jc]);

    s.a.op(OP_LABEL, &[lbl_jc]);
    let j_next = s.bin_u(OP_I_ADD, j, s.u(1));
    s.a.op(OP_STORE, &[var_j, j_next]);
    s.a.op(OP_BRANCH, &[lbl_jh]);

    s.a.op(OP_LABEL, &[lbl_je]);
    let sub = s.load_f(var_sub);
    let scaled = s.bin_f(OP_F_MUL, dl, sub);
    s.add_to_f(var_acc, scaled);
    s.a.op(OP_BRANCH, &[lbl_ic]);

    s.a.op(OP_LABEL, &[lbl_ic]);
    let ib_next = s.bin_u(OP_I_ADD, ib, s.u(1));
    s.a.op(OP_STORE, &[var_ib, ib_next]);
    s.a.op(OP_BRANCH, &[lbl_ih]);

    s.a.op(OP_LABEL, &[lbl_ie]);
    s.a.op(OP_BRANCH, &[lbl_bc]);

    s.a.op(OP_LABEL, &[lbl_bc]);
    let blk_next = s.bin_u(OP_I_ADD, cur_blk, s.u(1));
    s.a.op(OP_STORE, &[var_blk, blk_next]);
    s.a.op(OP_BRANCH, &[lbl_bh]);

    s.a.op(OP_LABEL, &[lbl_be]);
    let final_acc = s.load_f(var_acc);
    let p_y = s.a.id();
    s.a.op(OP_ACCESS_CHAIN, &[s.ty_ptr_uni_f32, p_y, s.var_y, c0, row]);
    s.a.op(OP_STORE, &[p_y, final_acc]);
    s.a.op(OP_BRANCH, &[lbl_ret]);

    s.a.op(OP_LABEL, &[lbl_ret]);
    s.a.op(OP_RETURN, &[]);
    s.a.op(OP_FUNCTION_END, &[]);
    s.a.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_modules_have_valid_headers_and_bounds() {
        for spv in [
            build_spirv_matvec_f32(),
            build_spirv_matvec_f16(),
            build_spirv_matvec_q8_0(),
            build_spirv_matvec_q4_0(),
            build_spirv_matvec_q5_0(),
            build_spirv_matvec_q5_1(),
            build_spirv_matvec_q2_k(),
            build_spirv_matvec_q3_k(),
            build_spirv_matvec_q4_k(),
            build_spirv_matvec_q5_k(),
            build_spirv_matvec_q6_k(),
            build_spirv_matvec_iq4_nl(),
            build_spirv_matvec_iq4_xs(),
            build_spirv_flash_attn_f32(),
            build_spirv_flash_attn_f16(),
        ] {
            assert!(spv.len() > 20);
            assert_eq!(spv[0], SPIRV_MAGIC);
            assert_eq!(spv[1], SPIRV_VERSION_1_0);
            assert!(spv[3] > 10);
            // Verify instruction stream decodes cleanly to exact end of buffer
            let mut pc = 5usize;
            while pc < spv.len() {
                let wc = (spv[pc] >> 16) as usize;
                assert!(wc >= 1, "invalid 0-word instruction at {pc}");
                assert!(pc + wc <= spv.len(), "instruction overruns module at {pc}");
                pc += wc;
            }
            assert_eq!(pc, spv.len());
        }
    }
}
