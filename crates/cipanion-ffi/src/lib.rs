//! Zero-dependency C99 ABI library exposing Cipanion Edge/Embedded inference.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cipanion_runtime::{
    CipanionRuntime, GenerationParams, RuntimeConfig, RuntimeProfile, SamplingParams,
};

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let clean: String = msg.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    if let Ok(cs) = CString::new(clean) {
        LAST_ERROR.with(|cell| {
            *cell.borrow_mut() = cs;
        });
    }
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new("").unwrap();
    });
}

/// Opaque runtime handle exposed over the C99 ABI.
pub struct CipanionHandle {
    runtime: Mutex<CipanionRuntime>,
    cancel_flag: Arc<AtomicBool>,
}

/// Callback invoked per generated UTF-8 token piece. Returning `0` cancels generation early.
pub type CipanionTokenCallback = extern "C" fn(*const c_char, usize, *mut c_void) -> i32;

/// Returns the static NUL-terminated Cipanion version string.
#[unsafe(no_mangle)]
pub extern "C" fn cipanion_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Returns the thread-local NUL-terminated error message from the last failed call (empty if none).
#[unsafe(no_mangle)]
pub extern "C" fn cipanion_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Opens a GGUF model and returns an opaque handle, or NULL on error (see `cipanion_last_error`).
///
/// # Safety
/// `model_path` must be a valid NUL-terminated UTF-8 C string; `profile` may be NULL (`"edge"` default)
/// or a NUL-terminated profile name (`"edge"`, `"eco"`, `"balanced"`, `"hpc"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cipanion_open(
    model_path: *const c_char,
    profile: *const c_char,
    ctx_len: u32,
    use_gpu: i32,
) -> *mut CipanionHandle {
    clear_last_error();
    if model_path.is_null() {
        set_last_error("cipanion_open: model_path is null");
        return ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(model_path) }.to_str() {
        Ok(s) if !s.trim().is_empty() => s,
        _ => {
            set_last_error("cipanion_open: model_path is not valid UTF-8 or is empty");
            return ptr::null_mut();
        }
    };
    let prof = if profile.is_null() {
        RuntimeProfile::Edge
    } else {
        let p_str = unsafe { CStr::from_ptr(profile) }.to_str().unwrap_or("edge");
        RuntimeProfile::parse(p_str).unwrap_or(RuntimeProfile::Edge)
    };

    let mut cfg = RuntimeConfig::for_profile(prof);
    if ctx_len > 0 {
        cfg.context_len = Some(ctx_len as usize);
    }
    cfg.use_gpu = use_gpu != 0;

    let mut rt = match CipanionRuntime::open(path_str, cfg) {
        Ok(r) => r,
        Err(e) => {
            set_last_error(&format!("cipanion_open: {e}"));
            return ptr::null_mut();
        }
    };
    let cancel_flag = Arc::new(AtomicBool::new(false));
    rt.set_cancel_flag(Some(Arc::clone(&cancel_flag)));

    let handle = Box::new(CipanionHandle {
        runtime: Mutex::new(rt),
        cancel_flag,
    });
    Box::into_raw(handle)
}

/// Releases a handle previously returned by `cipanion_open`. Safe to call with NULL.
///
/// # Safety
/// `handle` must either be NULL or a pointer previously returned by `cipanion_open` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cipanion_free(handle: *mut CipanionHandle) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Cooperatively cancels any in-flight generation on `handle` without waiting on the generation lock.
///
/// # Safety
/// `handle` must be NULL or a valid live pointer from `cipanion_open` while not being freed concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cipanion_cancel(handle: *const CipanionHandle) {
    if !handle.is_null() {
        let h = unsafe { &*handle };
        h.cancel_flag.store(true, Ordering::SeqCst);
    }
}

/// Generates up to `max_tokens` tokens from `prompt`, streaming each piece to `callback`.
///
/// Returns the number of generated tokens (`>= 0`), or `-1` on error (check `cipanion_last_error`).
///
/// # Safety
/// `handle` and `prompt` must be valid live pointers (`prompt` NUL-terminated UTF-8).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cipanion_generate_stream(
    handle: *mut CipanionHandle,
    prompt: *const c_char,
    max_tokens: u32,
    temperature: f32,
    callback: Option<CipanionTokenCallback>,
    user_data: *mut c_void,
) -> i32 {
    clear_last_error();
    if handle.is_null() || prompt.is_null() {
        set_last_error("cipanion_generate_stream: null handle or prompt");
        return -1;
    }
    let prompt_str = match unsafe { CStr::from_ptr(prompt) }.to_str() {
        Ok(s) => s,
        Err(_) => {
            set_last_error("cipanion_generate_stream: prompt is not valid UTF-8");
            return -1;
        }
    };

    let h = unsafe { &*handle };
    h.cancel_flag.store(false, Ordering::SeqCst);
    let mut rt = match h.runtime.lock() {
        Ok(g) => g,
        Err(_) => {
            set_last_error("cipanion_generate_stream: runtime mutex poisoned");
            return -1;
        }
    };

    let mut sampling = SamplingParams::default();
    if temperature <= 0.0 {
        sampling = SamplingParams::greedy();
    } else {
        sampling.temperature = temperature;
    }
    let params = GenerationParams {
        max_tokens: max_tokens.max(1) as usize,
        sampling,
        ..GenerationParams::default()
    };

    match rt.generate(prompt_str, &params, |tok| {
        if let Some(cb) = callback {
            let bytes = tok.text.as_bytes();
            let ptr = if bytes.is_empty() {
                c"".as_ptr()
            } else {
                bytes.as_ptr().cast::<c_char>()
            };
            cb(ptr, bytes.len(), user_data) != 0
        } else {
            true
        }
    }) {
        Ok(stats) => stats.generated_tokens.min(i32::MAX as usize) as i32,
        Err(e) => {
            set_last_error(&format!("cipanion_generate_stream: {e}"));
            -1
        }
    }
}

/// Computes a dense L2-normalized embedding vector for `text` into `out_buf` (`max_dims` floats).
///
/// Returns the number of floats written (`>= 0`), or `-1` on error (check `cipanion_last_error`).
///
/// # Safety
/// `handle`, `text`, and `out_buf` (with at least `max_dims` writable floats) must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cipanion_embed(
    handle: *mut CipanionHandle,
    text: *const c_char,
    out_buf: *mut f32,
    max_dims: usize,
) -> i32 {
    clear_last_error();
    if handle.is_null() || text.is_null() || out_buf.is_null() || max_dims == 0 {
        set_last_error("cipanion_embed: invalid null argument or zero max_dims");
        return -1;
    }
    let text_str = match unsafe { CStr::from_ptr(text) }.to_str() {
        Ok(s) => s,
        Err(_) => {
            set_last_error("cipanion_embed: text is not valid UTF-8");
            return -1;
        }
    };
    let h = unsafe { &*handle };
    let mut rt = match h.runtime.lock() {
        Ok(g) => g,
        Err(_) => {
            set_last_error("cipanion_embed: runtime mutex poisoned");
            return -1;
        }
    };
    match rt.embed(text_str) {
        Ok((vec, _tokens)) => {
            let n = vec.len().min(max_dims);
            let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, n) };
            dst.copy_from_slice(&vec[..n]);
            n.min(i32::MAX as usize) as i32
        }
        Err(e) => {
            set_last_error(&format!("cipanion_embed: {e}"));
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn write_test_gguf(path: &PathBuf) {
        let mut buf = Vec::new();
        let hidden = 128usize;
        let vocab = ["<unk>", "<s>", "</s>", "\u{2581}hello", "\u{2581}world"];
        let vocab_len = vocab.len();
        let scores = [0.0f32, 0.0, 0.0, -1.0, -1.1];
        let types = [2i32, 3, 3, 1, 1];

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let f32_bytes = |n: usize, val: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        };

        let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            ("token_embd.weight", vec![hidden as u64, vocab_len as u64], 0, f32_bytes(vocab_len * hidden, 0.05)),
            ("blk.0.attn_norm.weight", vec![hidden as u64], 0, f32_bytes(hidden, 1.0)),
            ("blk.0.attn_q.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("blk.0.attn_k.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("blk.0.attn_v.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("blk.0.attn_output.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("blk.0.ffn_norm.weight", vec![hidden as u64], 0, f32_bytes(hidden, 1.0)),
            ("blk.0.ffn_gate.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("blk.0.ffn_up.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("blk.0.ffn_down.weight", vec![hidden as u64, hidden as u64], 0, f32_bytes(hidden * hidden, 0.01)),
            ("output_norm.weight", vec![hidden as u64], 0, f32_bytes(hidden, 1.0)),
        ];

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&17u64.to_le_bytes());

        let write_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
        };
        let write_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let write_kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let write_kv_bool = |b: &mut Vec<u8>, k: &str, v: bool| {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&7u32.to_le_bytes());
            b.push(u8::from(v));
        };
        write_kv_str(&mut buf, "general.architecture", "llama");
        write_kv_str(&mut buf, "general.name", "Cipanion-FFI-Test");
        write_kv_u32(&mut buf, "llama.block_count", 1);
        write_kv_u32(&mut buf, "llama.context_length", 64);
        write_kv_u32(&mut buf, "llama.embedding_length", hidden as u32);
        write_kv_u32(&mut buf, "llama.attention.head_count", 4);
        write_kv_u32(&mut buf, "llama.attention.head_count_kv", 4);
        write_kv_u32(&mut buf, "llama.feed_forward_length", hidden as u32);
        write_kv_f32(&mut buf, "llama.rope.freq_base", 10_000.0);
        write_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        write_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
        for t in vocab {
            push_str(&mut buf, t);
        }
        push_str(&mut buf, "tokenizer.ggml.scores");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(scores.len() as u64).to_le_bytes());
        for s in scores {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        push_str(&mut buf, "tokenizer.ggml.token_type");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for t in types {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        write_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        write_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        write_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", true);

        let mut data = Vec::new();
        for (name, dims, ty, payload) in &tensors {
            let aligned = data.len().next_multiple_of(32);
            data.resize(aligned, 0);
            let off = data.len() as u64;
            data.extend_from_slice(payload);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        let aligned_hdr = buf.len().next_multiple_of(32);
        buf.resize(aligned_hdr, 0);
        buf.extend_from_slice(&data);
        fs::write(path, &buf).unwrap();
    }

    extern "C" fn collect_cb(_tok: *const c_char, len: usize, user_data: *mut c_void) -> i32 {
        let count = unsafe { &mut *(user_data as *mut usize) };
        *count += 1;
        let _ = len;
        if *count >= 2 { 0 } else { 1 }
    }

    #[test]
    fn ffi_version_open_stream_cancel_embed_and_error_work() {
        let ver = unsafe { CStr::from_ptr(cipanion_version()) }.to_str().unwrap();
        assert!(!ver.is_empty());

        let bad = unsafe { cipanion_open(ptr::null(), ptr::null(), 0, 0) };
        assert!(bad.is_null());
        let err = unsafe { CStr::from_ptr(cipanion_last_error()) }.to_str().unwrap();
        assert!(err.contains("null"));

        let path = std::env::temp_dir().join(format!("cipanion_ffi_test_{}.gguf", std::process::id()));
        write_test_gguf(&path);
        let c_path = CString::new(path.to_string_lossy().as_ref()).unwrap();
        let c_prof = CString::new("edge").unwrap();

        let h = unsafe { cipanion_open(c_path.as_ptr(), c_prof.as_ptr(), 64, 0) };
        let open_err = unsafe { CStr::from_ptr(cipanion_last_error()) }.to_str().unwrap().to_owned();
        assert!(!h.is_null(), "cipanion_open failed: {open_err}");

        let prompt = CString::new("hello").unwrap();
        let mut seen = 0usize;
        let gen_n = unsafe {
            cipanion_generate_stream(
                h,
                prompt.as_ptr(),
                8,
                0.0,
                Some(collect_cb),
                (&mut seen as *mut usize).cast::<c_void>(),
            )
        };
        assert!(gen_n >= 1 && (1..=2).contains(&seen));

        let mut emb = vec![0.0f32; 128];
        let dims = unsafe { cipanion_embed(h, prompt.as_ptr(), emb.as_mut_ptr(), emb.len()) };
        assert_eq!(dims, 128);

        unsafe { cipanion_cancel(h) };
        unsafe { cipanion_free(h) };
        let _ = fs::remove_file(&path);
    }
}
