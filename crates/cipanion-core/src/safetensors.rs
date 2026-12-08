//! Zero-dependency native HuggingFace Safetensors & `config.json` metadata/offset reader.
//!
//! Parses single-file `.safetensors`, sharded `model.safetensors.index.json`, and HuggingFace
//! model directories without external JSON crates, validating tensor bounds and mapping
//! tensor names to [`ModelArchMeta`] and [`LayerTensorRole`].

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use crate::error::{CoreError, Result};
use crate::ggml::GgmlType;
use crate::layout::{LayerTensorRole, ModelArchMeta};

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 64;

/// Element storage data types defined by the Safetensors specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[allow(non_camel_case_types)]
pub enum SafetensorsDtype {
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I8,
    I16,
    I32,
    I64,
    U8,
    BOOL,
}

impl SafetensorsDtype {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "F32" | "FLOAT32" => Some(Self::F32),
            "F16" | "FLOAT16" => Some(Self::F16),
            "BF16" | "BFLOAT16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::F8_E4M3),
            "F8_E5M2" => Some(Self::F8_E5M2),
            "I8" | "INT8" => Some(Self::I8),
            "I16" | "INT16" => Some(Self::I16),
            "I32" | "INT32" => Some(Self::I32),
            "I64" | "INT64" => Some(Self::I64),
            "U8" | "UINT8" => Some(Self::U8),
            "BOOL" => Some(Self::BOOL),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8_E4M3 => "F8_E4M3",
            Self::F8_E5M2 => "F8_E5M2",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::U8 => "U8",
            Self::BOOL => "BOOL",
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::F8_E4M3 | Self::F8_E5M2 | Self::I8 | Self::U8 | Self::BOOL => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }

    #[inline]
    pub const fn to_ggml_type(self) -> Option<GgmlType> {
        match self {
            Self::F32 => Some(GgmlType::F32),
            Self::F16 => Some(GgmlType::F16),
            Self::BF16 => Some(GgmlType::BF16),
            Self::I8 => Some(GgmlType::I8),
            Self::I16 => Some(GgmlType::I16),
            Self::I32 => Some(GgmlType::I32),
            Self::I64 => Some(GgmlType::I64),
            Self::F8_E4M3 | Self::F8_E5M2 | Self::U8 | Self::BOOL => None,
        }
    }
}

impl fmt::Display for SafetensorsDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Metadata & file-offset entry for one tensor inside a `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub name: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
    pub abs_offset: u64,
    pub byte_size: u64,
    pub shard_index: u16,
}

/// High-level layout summary computed from a [`SafetensorsIndex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsLayoutSummary {
    pub total_weight_bytes: u64,
    pub layer_count: usize,
    pub dtype_breakdown: BTreeMap<SafetensorsDtype, (usize, u64)>,
    pub mapped_roles: BTreeMap<String, usize>,
}

/// Parsed single-shard or multi-shard HuggingFace Safetensors index.
#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    pub shard_paths: Vec<PathBuf>,
    pub tensors: Vec<SafetensorsTensorInfo>,
    pub tensor_map: HashMap<String, usize>,
    pub metadata: BTreeMap<String, String>,
    pub arch: Option<ModelArchMeta>,
    pub total_weight_bytes: u64,
}

impl SafetensorsIndex {
    /// Inspects a single `.safetensors` file, `.index.json`, or HuggingFace model directory.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        if p.is_dir() {
            let idx_json = p.join("model.safetensors.index.json");
            if idx_json.is_file() {
                return Self::from_index_json(&idx_json);
            }
            let single = p.join("model.safetensors");
            if single.is_file() {
                return Self::from_single_file(&single);
            }
            let mut st_files: Vec<PathBuf> = std::fs::read_dir(p)?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|fp| fp.extension().and_then(|e| e.to_str()) == Some("safetensors"))
                .collect();
            st_files.sort();
            if st_files.is_empty() {
                return Err(CoreError::InvalidFormat(format!(
                    "no .safetensors or model.safetensors.index.json found in `{}`",
                    p.display()
                )));
            }
            return Self::from_shards(&st_files, p.join("config.json"));
        }

        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.ends_with(".index.json") {
            Self::from_index_json(p)
        } else {
            Self::from_single_file(p)
        }
    }

    /// Parses one `.safetensors` file (and optional sibling `config.json`).
    pub fn from_single_file(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref().to_path_buf();
        let cfg_path = p
            .parent()
            .map(|dir| dir.join("config.json"))
            .unwrap_or_else(|| PathBuf::from("config.json"));
        Self::from_shards(&[p], cfg_path)
    }

    /// Parses a HuggingFace `model.safetensors.index.json` multi-shard manifest.
    pub fn from_index_json(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p)?;
        let val = parse_json_str(&raw)?;
        let root = val.as_object().ok_or_else(|| {
            CoreError::InvalidFormat("safetensors index.json root must be a JSON object".to_owned())
        })?;
        let weight_map = root
            .get("weight_map")
            .and_then(MinJson::as_object)
            .ok_or_else(|| {
                CoreError::InvalidFormat("safetensors index.json missing `weight_map` object".to_owned())
            })?;

        let base_dir = p.parent().unwrap_or_else(|| Path::new("."));
        let mut shard_names: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        shard_names.sort();
        shard_names.dedup();
        if shard_names.is_empty() {
            return Err(CoreError::InvalidFormat(
                "safetensors index.json `weight_map` is empty".to_owned(),
            ));
        }

        let shard_paths: Vec<PathBuf> = shard_names
            .into_iter()
            .map(|rel| base_dir.join(rel))
            .collect();
        Self::from_shards(&shard_paths, base_dir.join("config.json"))
    }

    fn from_shards(shard_paths: &[PathBuf], config_path: PathBuf) -> Result<Self> {
        if shard_paths.is_empty() {
            return Err(CoreError::InvalidFormat("no safetensors shards provided".to_owned()));
        }

        let mut tensors = Vec::new();
        let mut tensor_map = HashMap::new();
        let mut metadata = BTreeMap::new();
        let mut total_weight_bytes = 0u64;

        for (idx, shard_path) in shard_paths.iter().enumerate() {
            let shard_index = u16::try_from(idx)
                .map_err(|_| CoreError::IntegerOverflow("safetensors shard index exceeds u16"))?;
            let (shard_tensors, shard_meta) = parse_single_safetensors_header(shard_path, shard_index)?;
            for (k, v) in shard_meta {
                metadata.entry(k).or_insert(v);
            }
            for t in shard_tensors {
                if tensor_map.contains_key(&t.name) {
                    return Err(CoreError::DuplicateTensorName(t.name));
                }
                total_weight_bytes = total_weight_bytes
                    .checked_add(t.byte_size)
                    .ok_or(CoreError::IntegerOverflow("safetensors total weight bytes"))?;
                let pos = tensors.len();
                tensor_map.insert(t.name.clone(), pos);
                tensors.push(t);
            }
        }

        let arch = if config_path.is_file() {
            let cfg_raw = std::fs::read_to_string(&config_path)?;
            Some(parse_hf_config_json(&cfg_raw)?)
        } else {
            None
        };

        Ok(Self {
            shard_paths: shard_paths.to_vec(),
            tensors,
            tensor_map,
            metadata,
            arch,
            total_weight_bytes,
        })
    }

    #[inline]
    pub fn tensor(&self, name: &str) -> Option<&SafetensorsTensorInfo> {
        self.tensor_map.get(name).map(|&i| &self.tensors[i])
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// Computes layer count, dtype breakdown, and mapped semantic roles across all tensors.
    pub fn summarize_layout(&self) -> SafetensorsLayoutSummary {
        let mut dtype_breakdown: BTreeMap<SafetensorsDtype, (usize, u64)> = BTreeMap::new();
        let mut mapped_roles: BTreeMap<String, usize> = BTreeMap::new();
        let mut max_layer: Option<u32> = None;

        for t in &self.tensors {
            let entry = dtype_breakdown.entry(t.dtype).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(t.byte_size);

            let (layer_idx, role) = classify_hf_tensor_role(&t.name);
            if let Some(l) = layer_idx {
                max_layer = Some(max_layer.map_or(l, |cur| cur.max(l)));
            }
            *mapped_roles.entry(format!("{role:?}")).or_insert(0) += 1;
        }

        let layer_count = self
            .arch
            .as_ref()
            .and_then(|a| a.block_count.map(|c| c as usize))
            .unwrap_or_else(|| max_layer.map_or(0, |m| m as usize + 1));

        SafetensorsLayoutSummary {
            total_weight_bytes: self.total_weight_bytes,
            layer_count,
            dtype_breakdown,
            mapped_roles,
        }
    }
}

fn parse_single_safetensors_header(
    path: &Path,
    shard_index: u16,
) -> Result<(Vec<SafetensorsTensorInfo>, BTreeMap<String, String>)> {
    let file = File::open(path)?;
    let file_size = file.metadata()?.len();
    let mut reader = BufReader::new(file);

    let mut len_buf = [0u8; 8];
    reader.read_exact(&mut len_buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            CoreError::InvalidFormat(format!(
                "safetensors file `{}` truncated before 8-byte header length",
                path.display()
            ))
        } else {
            CoreError::Io(e)
        }
    })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(CoreError::SizeLimitExceeded {
            what: "safetensors header",
            size: header_len,
            limit: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or(CoreError::IntegerOverflow("safetensors header end"))?;
    if data_base > file_size {
        return Err(CoreError::InvalidFormat(format!(
            "safetensors header length {header_len} exceeds file size {file_size}"
        )));
    }

    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| CoreError::IntegerOverflow("safetensors header usize"))?;
    let mut header_bytes = vec![0u8; header_len_usize];
    reader.read_exact(&mut header_bytes)?;
    let header_str = std::str::from_utf8(&header_bytes)?;
    let parsed = parse_json_str(header_str)?;
    let obj = parsed.as_object().ok_or_else(|| {
        CoreError::InvalidFormat("safetensors header JSON must be an object".to_owned())
    })?;

    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::with_capacity(obj.len());

    for (name, val) in obj {
        if name == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_owned());
                    }
                }
            }
            continue;
        }
        let entry = val.as_object().ok_or_else(|| {
            CoreError::InvalidFormat(format!("safetensors tensor `{name}` entry is not an object"))
        })?;
        let dtype_str = entry
            .get("dtype")
            .and_then(MinJson::as_str)
            .ok_or_else(|| CoreError::InvalidFormat(format!("tensor `{name}` missing `dtype`")))?;
        let dtype = SafetensorsDtype::parse(dtype_str).ok_or_else(|| {
            CoreError::InvalidFormat(format!("tensor `{name}` has unsupported dtype `{dtype_str}`"))
        })?;

        let shape_arr = entry
            .get("shape")
            .and_then(MinJson::as_array)
            .ok_or_else(|| CoreError::InvalidFormat(format!("tensor `{name}` missing `shape`")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut total_elems = 1u64;
        for dim_val in shape_arr {
            let d = dim_val.as_u64().ok_or_else(|| CoreError::InvalidDimensions {
                tensor: name.clone(),
                reason: "safetensors shape contains non-integer dimension",
            })?;
            total_elems = total_elems
                .checked_mul(d)
                .ok_or(CoreError::IntegerOverflow("safetensors tensor elements"))?;
            shape.push(d);
        }

        let off_arr = entry
            .get("data_offsets")
            .and_then(MinJson::as_array)
            .ok_or_else(|| {
                CoreError::InvalidFormat(format!("tensor `{name}` missing `data_offsets`"))
            })?;
        if off_arr.len() != 2 {
            return Err(CoreError::InvalidFormat(format!(
                "tensor `{name}` `data_offsets` must have exactly 2 elements"
            )));
        }
        let start = off_arr[0].as_u64().ok_or_else(|| {
            CoreError::InvalidFormat(format!("tensor `{name}` invalid start offset"))
        })?;
        let end = off_arr[1].as_u64().ok_or_else(|| {
            CoreError::InvalidFormat(format!("tensor `{name}` invalid end offset"))
        })?;
        if end < start {
            return Err(CoreError::InvalidFormat(format!(
                "tensor `{name}` has inverted data_offsets [{start}, {end}]"
            )));
        }
        let byte_size = end - start;
        let expected_bytes = total_elems
            .checked_mul(dtype.elem_bytes())
            .ok_or(CoreError::IntegerOverflow("safetensors byte size"))?;
        if !shape.is_empty() && byte_size != expected_bytes {
            return Err(CoreError::InvalidDimensions {
                tensor: name.clone(),
                reason: "data_offsets byte span does not match shape * dtype size",
            });
        }

        let abs_offset = data_base
            .checked_add(start)
            .ok_or(CoreError::IntegerOverflow("safetensors abs_offset"))?;
        let abs_end = data_base
            .checked_add(end)
            .ok_or(CoreError::IntegerOverflow("safetensors abs_end"))?;
        if abs_end > file_size {
            return Err(CoreError::InvalidTensorBounds {
                tensor: name.clone(),
                abs_offset,
                byte_size,
                file_size,
            });
        }

        tensors.push(SafetensorsTensorInfo {
            name: name.clone(),
            dtype,
            shape,
            data_offsets: [start, end],
            abs_offset,
            byte_size,
            shard_index,
        });
    }

    // Check that non-empty tensors in this shard do not overlap inside the data buffer.
    let mut ranges: Vec<(u64, u64, usize)> = tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.byte_size > 0)
        .map(|(i, t)| (t.data_offsets[0], t.data_offsets[1], i))
        .collect();
    ranges.sort_unstable_by_key(|r| (r.0, r.1));
    for w in ranges.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(CoreError::InvalidFormat(format!(
                "overlapping safetensors ranges between `{}` and `{}`",
                tensors[w[0].2].name, tensors[w[1].2].name
            )));
        }
    }

    Ok((tensors, metadata))
}

/// Parses a HuggingFace `config.json` string into [`ModelArchMeta`].
pub fn parse_hf_config_json(raw: &str) -> Result<ModelArchMeta> {
    let val = parse_json_str(raw)?;
    let obj = val
        .as_object()
        .ok_or_else(|| CoreError::InvalidFormat("config.json root must be a JSON object".to_owned()))?;

    let mut arch = obj
        .get("model_type")
        .and_then(MinJson::as_str)
        .unwrap_or("unknown")
        .to_ascii_lowercase();
    if arch == "unknown"
        && let Some(first) = obj
            .get("architectures")
            .and_then(MinJson::as_array)
            .and_then(|a| a.first())
            .and_then(MinJson::as_str)
    {
        arch = first.to_ascii_lowercase();
    }

    let model_name = obj
        .get("_name_or_path")
        .and_then(MinJson::as_str)
        .map(str::to_owned);

    let head_count = obj.get("num_attention_heads").and_then(MinJson::as_u32);
    let head_count_kv = obj
        .get("num_key_value_heads")
        .and_then(MinJson::as_u32)
        .or(head_count);

    let rope_scaling = obj.get("rope_scaling").and_then(MinJson::as_object);
    let rope_scaling_type = rope_scaling
        .and_then(|rs| rs.get("rope_type").or_else(|| rs.get("type")))
        .and_then(MinJson::as_str)
        .map(str::to_owned);
    let rope_freq_scale = rope_scaling
        .and_then(|rs| rs.get("factor"))
        .and_then(MinJson::as_f32);
    let rope_orig_ctx_len = rope_scaling
        .and_then(|rs| rs.get("original_max_position_embeddings"))
        .and_then(MinJson::as_u32);

    Ok(ModelArchMeta {
        architecture: arch,
        model_name,
        block_count: obj.get("num_hidden_layers").and_then(MinJson::as_u32),
        context_length: obj.get("max_position_embeddings").and_then(MinJson::as_u32),
        embedding_length: obj.get("hidden_size").and_then(MinJson::as_u32),
        head_count,
        head_count_kv,
        head_dim_override: obj.get("head_dim").and_then(MinJson::as_u32),
        feed_forward_length: obj.get("intermediate_size").and_then(MinJson::as_u32),
        expert_feed_forward_length: obj.get("moe_intermediate_size").and_then(MinJson::as_u32),
        expert_count: obj
            .get("num_local_experts")
            .or_else(|| obj.get("n_routed_experts"))
            .or_else(|| obj.get("num_experts"))
            .and_then(MinJson::as_u32),
        expert_used_count: obj
            .get("num_experts_per_tok")
            .or_else(|| obj.get("num_selected_experts"))
            .and_then(MinJson::as_u32),
        rope_freq_base: obj.get("rope_theta").and_then(MinJson::as_f32),
        rope_freq_scale,
        rope_scaling_type,
        rope_orig_ctx_len,
        rms_norm_eps: obj.get("rms_norm_eps").and_then(MinJson::as_f32),
        sliding_window: obj.get("sliding_window").and_then(MinJson::as_u32),
        causal_attn: obj.get("is_causal").and_then(MinJson::as_bool),
        q_lora_rank: obj.get("q_lora_rank").and_then(MinJson::as_u32),
        kv_lora_rank: obj.get("kv_lora_rank").and_then(MinJson::as_u32),
        ..ModelArchMeta::default()
    })
}

/// Maps HuggingFace tensor names (e.g. `model.layers.0.self_attn.q_proj.weight`) to
/// `(Option<layer_idx>, LayerTensorRole)`.
pub fn classify_hf_tensor_role(name: &str) -> (Option<u32>, LayerTensorRole) {
    let trimmed = name
        .strip_prefix("language_model.")
        .or_else(|| name.strip_prefix("transformer."))
        .unwrap_or(name);

    let after_prefix = trimmed
        .strip_prefix("model.layers.")
        .or_else(|| trimmed.strip_prefix("layers."))
        .or_else(|| trimmed.strip_prefix("h."));

    let Some(rest) = after_prefix else {
        return (None, LayerTensorRole::Other);
    };
    let Some((idx_str, suffix)) = rest.split_once('.') else {
        return (None, LayerTensorRole::Other);
    };
    let Ok(layer_idx) = idx_str.parse::<u32>() else {
        return (None, LayerTensorRole::Other);
    };

    let role = match suffix {
        "input_layernorm.weight" | "input_layernorm.bias" | "ln_1.weight" | "ln_1.bias" => {
            LayerTensorRole::AttnNorm
        }
        "post_attention_layernorm.weight"
        | "post_attention_layernorm.bias"
        | "ln_2.weight"
        | "ln_2.bias" => LayerTensorRole::FfnNorm,
        "pre_feedforward_layernorm.weight" => LayerTensorRole::FfnNorm,
        "post_feedforward_layernorm.weight" => LayerTensorRole::FfnPostNorm,
        "self_attn.q_proj.weight" | "self_attn.q_proj.bias" => LayerTensorRole::AttnQ,
        "self_attn.k_proj.weight" | "self_attn.k_proj.bias" => LayerTensorRole::AttnK,
        "self_attn.v_proj.weight" | "self_attn.v_proj.bias" => LayerTensorRole::AttnV,
        "self_attn.qkv_proj.weight" | "self_attn.qkv_proj.bias" => LayerTensorRole::AttnQkv,
        "self_attn.o_proj.weight"
        | "self_attn.o_proj.bias"
        | "self_attn.dense.weight" => LayerTensorRole::AttnOutput,
        "self_attn.q_norm.weight" => LayerTensorRole::AttnQNorm,
        "self_attn.k_norm.weight" => LayerTensorRole::AttnKNorm,
        "self_attn.q_a_proj.weight" => LayerTensorRole::AttnQA,
        "self_attn.q_a_layernorm.weight" => LayerTensorRole::AttnQANorm,
        "self_attn.q_b_proj.weight" => LayerTensorRole::AttnQB,
        "self_attn.kv_a_proj_with_mqa.weight" => LayerTensorRole::AttnKvAMqa,
        "self_attn.kv_a_layernorm.weight" => LayerTensorRole::AttnKvANorm,
        "self_attn.kv_b_proj.weight" => LayerTensorRole::AttnKvB,
        "mlp.gate_proj.weight" | "mlp.w1.weight" => LayerTensorRole::FfnGate,
        "mlp.up_proj.weight" | "mlp.w3.weight" => LayerTensorRole::FfnUp,
        "mlp.down_proj.weight" | "mlp.w2.weight" => LayerTensorRole::FfnDown,
        "mlp.gate.weight" | "block_sparse_moe.gate.weight" => LayerTensorRole::FfnGateInp,
        s if s.starts_with("mlp.experts.") || s.starts_with("block_sparse_moe.experts.") => {
            LayerTensorRole::FfnExpert
        }
        s if s.starts_with("mlp.shared_expert.") || s.starts_with("mlp.shared_experts.") => {
            LayerTensorRole::FfnSharedExpert
        }
        other => LayerTensorRole::classify(other),
    };

    (Some(layer_idx), role)
}

#[derive(Debug, Clone)]
enum MinJson {
    Null,
    Bool(bool),
    Number(f64, Option<u64>),
    Str(String),
    Array(Vec<MinJson>),
    Object(BTreeMap<String, MinJson>),
}

impl MinJson {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[MinJson]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    fn as_object(&self) -> Option<&BTreeMap<String, MinJson>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(_, Some(u)) => Some(*u),
            Self::Number(f, None) if *f >= 0.0 && f.fract() == 0.0 => Some(*f as u64),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Number(f, _) => Some(*f as f32),
            _ => None,
        }
    }
}

fn parse_json_str(raw: &str) -> Result<MinJson> {
    let mut parser = JsonCursor {
        bytes: raw.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(CoreError::InvalidFormat(
            "trailing characters after JSON payload".to_owned(),
        ));
    }
    Ok(val)
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<MinJson> {
        if depth > MAX_JSON_DEPTH {
            return Err(CoreError::NestingTooDeep(MAX_JSON_DEPTH));
        }
        self.skip_ws();
        let &b = self.bytes.get(self.pos).ok_or_else(|| {
            CoreError::InvalidFormat("unexpected EOF while parsing JSON".to_owned())
        })?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(MinJson::Str),
            b't' => self.consume_literal(b"true", MinJson::Bool(true)),
            b'f' => self.consume_literal(b"false", MinJson::Bool(false)),
            b'n' => self.consume_literal(b"null", MinJson::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(CoreError::InvalidFormat(format!(
                "unexpected JSON byte 0x{other:02X} at offset {}",
                self.pos
            ))),
        }
    }

    fn consume_literal(&mut self, lit: &[u8], val: MinJson) -> Result<MinJson> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(CoreError::InvalidFormat("invalid JSON literal".to_owned()))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<MinJson> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(MinJson::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(CoreError::InvalidFormat("expected ':' in JSON object".to_owned()));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(MinJson::Object(map));
                }
                _ => {
                    return Err(CoreError::InvalidFormat(
                        "expected ',' or '}' in JSON object".to_owned(),
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<MinJson> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(MinJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(MinJson::Array(items));
                }
                _ => {
                    return Err(CoreError::InvalidFormat(
                        "expected ',' or ']' in JSON array".to_owned(),
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(CoreError::InvalidFormat("expected '\"' to start JSON string".to_owned()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                    CoreError::InvalidFormat("unterminated JSON string escape".to_owned())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
                            CoreError::InvalidFormat("truncated \\u escape".to_owned())
                        })?;
                        self.pos += 4;
                        let code = u16::from_str_radix(std::str::from_utf8(hex)?, 16)
                            .map_err(|_| CoreError::InvalidFormat("invalid \\u hex".to_owned()))?;
                        if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(CoreError::InvalidFormat(format!(
                            "unknown JSON escape '\\{}'",
                            esc as char
                        )));
                    }
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                // Multi-byte UTF-8 sequence starting at self.pos - 1.
                let start = self.pos - 1;
                let width = if b & 0xE0 == 0xC0 {
                    2
                } else if b & 0xF0 == 0xE0 {
                    3
                } else if b & 0xF8 == 0xF0 {
                    4
                } else {
                    return Err(CoreError::InvalidFormat("invalid UTF-8 lead byte in JSON".to_owned()));
                };
                let slice = self.bytes.get(start..start + width).ok_or_else(|| {
                    CoreError::InvalidFormat("truncated UTF-8 sequence in JSON".to_owned())
                })?;
                let s = std::str::from_utf8(slice)?;
                out.push_str(s);
                self.pos = start + width;
            }
        }
        Err(CoreError::InvalidFormat("unterminated JSON string".to_owned()))
    }

    fn parse_number(&mut self) -> Result<MinJson> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])?;
        let u = slice.parse::<u64>().ok();
        let f = slice.parse::<f64>().map_err(|_| {
            CoreError::InvalidFormat(format!("invalid JSON number `{slice}`"))
        })?;
        Ok(MinJson::Number(f, u))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn build_safetensors_bytes(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let hdr = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn parses_single_safetensors_and_maps_roles() {
        let dir = std::env::temp_dir().join(format!("cipanion_st_single_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let st_path = dir.join("model.safetensors");
        // 2 tensors: BF16 [4, 4] (32 bytes) + F8_E4M3 [8] (8 bytes) = 40 bytes
        let hdr = r#"{"__metadata__":{"format":"pt"},"model.layers.0.self_attn.q_proj.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]},"model.layers.0.mlp.down_proj.weight":{"dtype":"F8_E4M3","shape":[8],"data_offsets":[32,40]}}"#;
        let bytes = build_safetensors_bytes(hdr, &[0xABu8; 40]);
        fs::write(&st_path, &bytes).unwrap();

        let idx = SafetensorsIndex::from_path(&st_path).unwrap();
        assert_eq!(idx.shard_count(), 1);
        assert_eq!(idx.tensors.len(), 2);
        assert_eq!(idx.total_weight_bytes, 40);
        assert_eq!(idx.metadata.get("format").map(String::as_str), Some("pt"));
        let q = idx.tensor("model.layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(q.dtype, SafetensorsDtype::BF16);
        assert_eq!(q.dtype.to_ggml_type(), Some(GgmlType::BF16));
        assert_eq!(q.abs_offset, 8 + hdr.len() as u64);
        assert_eq!(
            classify_hf_tensor_role(&q.name),
            (Some(0), LayerTensorRole::AttnQ)
        );
        let summary = idx.summarize_layout();
        assert_eq!(summary.layer_count, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_sharded_huggingface_directory_and_config_json() {
        let dir = std::env::temp_dir().join(format!("cipanion_st_dir_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);

        let cfg = r#"{"model_type":"qwen3","num_hidden_layers":2,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":512,"max_position_embeddings":32768,"rope_theta":1000000.0,"rms_norm_eps":1e-6}"#;
        fs::write(dir.join("config.json"), cfg).unwrap();

        let s1 = build_safetensors_bytes(
            r#"{"model.layers.0.input_layernorm.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            &[0u8; 16],
        );
        let s2 = build_safetensors_bytes(
            r#"{"model.layers.1.mlp.experts.0.gate_proj.weight":{"dtype":"F16","shape":[4,2],"data_offsets":[0,16]}}"#,
            &[0u8; 16],
        );
        fs::write(dir.join("model-00001-of-00002.safetensors"), &s1).unwrap();
        fs::write(dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.input_layernorm.weight":"model-00001-of-00002.safetensors","model.layers.1.mlp.experts.0.gate_proj.weight":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let idx = SafetensorsIndex::from_path(&dir).unwrap();
        assert_eq!(idx.shard_count(), 2);
        assert_eq!(idx.total_weight_bytes, 32);
        let arch = idx.arch.as_ref().unwrap();
        assert_eq!(arch.architecture, "qwen3");
        assert_eq!(arch.block_count, Some(2));
        assert_eq!(arch.head_count_kv, Some(2));
        assert_eq!(
            classify_hf_tensor_role("model.layers.1.mlp.experts.0.gate_proj.weight"),
            (Some(1), LayerTensorRole::FfnExpert)
        );
        let summary = idx.summarize_layout();
        assert_eq!(summary.layer_count, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_truncated_or_out_of_bounds_safetensors() {
        let dir = std::env::temp_dir().join(format!("cipanion_st_bad_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let bad_path = dir.join("bad.safetensors");
        // Claims [0, 64] data offsets, but file has 0 payload bytes!
        let hdr = r#"{"w":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]}}"#;
        let bytes = build_safetensors_bytes(hdr, &[]);
        fs::write(&bad_path, &bytes).unwrap();
        let err = SafetensorsIndex::from_path(&bad_path).unwrap_err();
        assert!(matches!(err, CoreError::InvalidTensorBounds { .. }));

        let _ = fs::remove_dir_all(&dir);
    }
}
