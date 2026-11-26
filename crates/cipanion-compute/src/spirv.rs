//! Pure-Rust Zero-Dependency SPIR-V 1.0 Compute Shader Assembler for Vulkan 1.1+ GPUs
//! (AMD Radeon, Intel Arc/Iris, NVIDIA, Apple MoltenVK, Qualcomm Adreno).
//!
//! Emits spec-compliant SPIR-V binary bytecode (`0x07230203`) directly in memory with **zero
//! external compiler dependencies** (no `glslc`, `shaderc`, `naga`, or Vulkan SDK required).

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V Opcodes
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
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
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
const OP_U_MOD: u16 = 137;
const OP_U_GREATER_THAN_EQUAL: u16 = 173;
const OP_U_LESS_THAN: u16 = 176;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_modules_have_valid_headers_and_bounds() {
        for spv in [
            build_spirv_matvec_f32(),
            build_spirv_matvec_q8_0(),
            build_spirv_matvec_q4_0(),
            build_spirv_matvec_q4_k(),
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
