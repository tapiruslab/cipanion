use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::{CoreError, Result};
use crate::ggml::{GGML_MAX_DIMS, GgmlType};

/// 4-byte magic identifier at byte 0 of every valid GGUF file (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Default byte alignment for the tensor data section when `general.alignment` is absent.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Fixed 64 KiB read buffer used when scanning GGUF headers and metadata.
const HEADER_BUF_CAPACITY: usize = 64 * 1024;

/// Controls memory bounds while parsing GGUF headers and metadata tables.
#[derive(Debug, Clone)]
pub struct ParseOptions {
    /// Maximum length in bytes permitted for any single UTF-8 string in metadata or tensor names.
    pub max_string_bytes: usize,
    /// Arrays with more elements than this limit are not allocated in RAM; instead, their
    /// `(data_offset, byte_len)` is recorded as [`MetadataValue::SkippedArray`] for lazy loading.
    pub max_array_inline_elems: usize,
    /// Maximum nested array depth permitted.
    pub max_array_depth: usize,
    /// Safety cap on `metadata_kv_count` in the file header.
    pub max_kv_count: u64,
    /// Safety cap on `tensor_count` in the file header.
    pub max_tensor_count: u64,
    /// Validate that every tensor's `[abs_offset .. abs_offset + byte_size]` fits within `file_size`.
    pub validate_tensor_bounds: bool,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            max_string_bytes: 16 * 1024 * 1024, // 16 MiB
            max_array_inline_elems: 4096,
            max_array_depth: 8,
            max_kv_count: 1_000_000,
            max_tensor_count: 1_000_000,
            validate_tensor_bounds: true,
        }
    }
}

impl ParseOptions {
    /// Loads every metadata array inline without skipping large tokenizer tables.
    pub fn full() -> Self {
        Self {
            max_array_inline_elems: usize::MAX,
            ..Self::default()
        }
    }
}

/// Parsed GGUF file header (v2 / v3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

/// Discriminant for `gguf_metadata_value_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MetadataValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl MetadataValueType {
    pub fn from_u32(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::U8),
            1 => Ok(Self::I8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I16),
            4 => Ok(Self::U32),
            5 => Ok(Self::I32),
            6 => Ok(Self::F32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::U64),
            11 => Ok(Self::I64),
            12 => Ok(Self::F64),
            other => Err(CoreError::UnknownValueType(other)),
        }
    }

    /// Returns the fixed byte width for primitive scalar types, or `None` for variable-length types.
    #[inline]
    pub const fn fixed_byte_len(self) -> Option<u64> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 => Some(2),
            Self::U32 | Self::I32 | Self::F32 => Some(4),
            Self::U64 | Self::I64 | Self::F64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// Typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Large array skipped during header scan to keep RAM usage strictly bounded.
    SkippedArray {
        elem_type: MetadataValueType,
        len: u64,
        /// File byte offset where the first array element begins.
        data_offset: u64,
        /// Exact byte span of the serialized array elements on disk.
        byte_len: u64,
    },
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            Self::F32(v) => Some(*v as f64),
            _ => None,
        }
    }
}

/// Zero-weight descriptor for a tensor stored inside a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u8,
    pub dims: [u64; GGML_MAX_DIMS],
    pub dtype: GgmlType,
    /// Offset relative to `GgufIndex::tensor_data_offset`.
    pub rel_offset: u64,
    /// Absolute byte offset from the start of the GGUF file on disk.
    pub abs_offset: u64,
    /// Exact serialized size in bytes of this tensor on disk.
    pub byte_size: u64,
}

impl TensorInfo {
    /// Active shape slice (`dims[0..n_dims]`) in GGML column-major element order.
    #[inline]
    pub fn shape(&self) -> &[u64] {
        &self.dims[..self.n_dims as usize]
    }

    /// Exclusive ending byte offset (`abs_offset + byte_size`).
    #[inline]
    pub fn abs_end_offset(&self) -> u64 {
        self.abs_offset.saturating_add(self.byte_size)
    }
}

/// In-memory index of GGUF metadata and tensor byte offsets (zero weight bytes loaded).
#[derive(Debug, Clone)]
pub struct GgufIndex {
    pub header: GgufHeader,
    pub alignment: u64,
    /// Absolute file offset where the tensor data blob begins.
    pub tensor_data_offset: u64,
    /// Total file size in bytes if known from the underlying file/stream.
    pub file_size: Option<u64>,
    pub metadata: BTreeMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
    tensor_by_name: HashMap<String, usize>,
}

impl GgufIndex {
    /// Parses only the header, metadata table, and tensor offset table from a GGUF file on disk.
    ///
    /// Tensor weights are never read or mapped into RAM.
    pub fn from_file<P: AsRef<Path>>(path: P, options: &ParseOptions) -> Result<Self> {
        let file = File::open(path)?;
        let file_size = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(HEADER_BUF_CAPACITY, file);
        Self::from_reader(&mut reader, Some(file_size), options)
    }

    /// Parses a GGUF index from any `Read + Seek` stream.
    pub fn from_reader<R: Read + Seek>(
        reader: &mut R,
        file_size: Option<u64>,
        options: &ParseOptions,
    ) -> Result<Self> {
        let header = read_header(reader, options)?;

        let mut metadata = BTreeMap::new();
        let mut alignment = GGUF_DEFAULT_ALIGNMENT;

        for _ in 0..header.metadata_kv_count {
            let key = read_gguf_string(reader, options.max_string_bytes)?;
            let raw_ty = read_u32(reader)?;
            let val_ty = MetadataValueType::from_u32(raw_ty)?;
            let value = read_metadata_value(reader, val_ty, options, 0)?;

            if key == "general.alignment"
                && let Some(a) = value.as_u64()
            {
                if a == 0 || !a.is_power_of_two() {
                    return Err(CoreError::InvalidAlignment(a));
                }
                alignment = a;
            }

            metadata.insert(key, value);
        }

        let tensor_cap = usize::try_from(header.tensor_count).unwrap_or(0);
        let mut tensors = Vec::with_capacity(tensor_cap.min(16_384));
        let mut tensor_by_name = HashMap::with_capacity(tensor_cap.min(16_384));

        for idx in 0..tensor_cap {
            let name = read_gguf_string(reader, options.max_string_bytes)?;
            let n_dims_u32 = read_u32(reader)?;
            if n_dims_u32 == 0 || n_dims_u32 as usize > GGML_MAX_DIMS {
                return Err(CoreError::InvalidDimensions {
                    tensor: name,
                    reason: "n_dims must be in 1..=4",
                });
            }
            let n_dims = n_dims_u32 as u8;

            let mut dims = [1u64; GGML_MAX_DIMS];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = read_u64(reader)?;
            }

            let raw_dtype = read_u32(reader)?;
            let dtype = GgmlType::from_u32(raw_dtype)?;
            let rel_offset = read_u64(reader)?;

            let byte_size = dtype.tensor_byte_size(&name, &dims[..n_dims as usize])?;

            if tensor_by_name.insert(name.clone(), idx).is_some() {
                return Err(CoreError::DuplicateTensorName(name));
            }

            tensors.push(TensorInfo {
                name,
                n_dims,
                dims,
                dtype,
                rel_offset,
                abs_offset: 0, // Resolved once `tensor_data_offset` is known.
                byte_size,
            });
        }

        let table_end = reader.stream_position()?;
        let tensor_data_offset = align_up(table_end, alignment)?;

        for tensor in &mut tensors {
            let abs_offset = tensor_data_offset
                .checked_add(tensor.rel_offset)
                .ok_or(CoreError::IntegerOverflow("tensor absolute offset"))?;
            tensor.abs_offset = abs_offset;

            if options.validate_tensor_bounds
                && let Some(fsize) = file_size
            {
                let end = abs_offset
                    .checked_add(tensor.byte_size)
                    .ok_or(CoreError::IntegerOverflow("tensor end offset"))?;
                if end > fsize {
                    return Err(CoreError::InvalidTensorBounds {
                        tensor: tensor.name.clone(),
                        abs_offset,
                        byte_size: tensor.byte_size,
                        file_size: fsize,
                    });
                }
            }
        }

        Ok(Self {
            header,
            alignment,
            tensor_data_offset,
            file_size,
            metadata,
            tensors,
            tensor_by_name,
        })
    }

    #[inline]
    pub fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    #[inline]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(MetadataValue::as_str)
    }

    #[inline]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(MetadataValue::as_bool)
    }

    #[inline]
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(MetadataValue::as_u32)
    }

    #[inline]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(MetadataValue::as_u64)
    }

    #[inline]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(MetadataValue::as_f32)
    }

    #[inline]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_by_name
            .get(name)
            .and_then(|&idx| self.tensors.get(idx))
    }

    #[inline]
    pub fn tensor_index(&self, name: &str) -> Option<usize> {
        self.tensor_by_name.get(name).copied()
    }

    /// Total serialized byte size across all tensors (excluding inter-tensor alignment padding).
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.byte_size).sum()
    }

    /// Lazily reads a string array from disk whether it was loaded inline or skipped.
    pub fn read_string_array<R: Read + Seek>(
        &self,
        reader: &mut R,
        key: &str,
        max_string_bytes: usize,
    ) -> Result<Option<Vec<String>>> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };

        match val {
            MetadataValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(s) = item.as_str() {
                        out.push(s.to_owned());
                    } else {
                        return Ok(None);
                    }
                }
                Ok(Some(out))
            }
            MetadataValue::SkippedArray {
                elem_type: MetadataValueType::String,
                len,
                data_offset,
                ..
            } => {
                reader.seek(SeekFrom::Start(*data_offset))?;
                let count = usize::try_from(*len)
                    .map_err(|_| CoreError::IntegerOverflow("string array length"))?;
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    out.push(read_gguf_string(reader, max_string_bytes)?);
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    /// Lazily reads an `f32` array from disk whether it was loaded inline or skipped.
    pub fn read_f32_array<R: Read + Seek>(
        &self,
        reader: &mut R,
        key: &str,
    ) -> Result<Option<Vec<f32>>> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };

        match val {
            MetadataValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(v) = item.as_f32() {
                        out.push(v);
                    } else {
                        return Ok(None);
                    }
                }
                Ok(Some(out))
            }
            MetadataValue::SkippedArray {
                elem_type: MetadataValueType::F32,
                len,
                data_offset,
                ..
            } => {
                reader.seek(SeekFrom::Start(*data_offset))?;
                let count = usize::try_from(*len)
                    .map_err(|_| CoreError::IntegerOverflow("f32 array length"))?;
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    out.push(f32::from_le_bytes(read_exact_n::<4, _>(reader)?));
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    /// Lazily reads an `i32` (or `u32`) array from disk whether it was loaded inline or skipped.
    pub fn read_i32_array<R: Read + Seek>(
        &self,
        reader: &mut R,
        key: &str,
    ) -> Result<Option<Vec<i32>>> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };

        match val {
            MetadataValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        MetadataValue::I32(v) => out.push(*v),
                        MetadataValue::U32(v) => out.push(*v as i32),
                        MetadataValue::I8(v) => out.push(*v as i32),
                        MetadataValue::U8(v) => out.push(*v as i32),
                        _ => return Ok(None),
                    }
                }
                Ok(Some(out))
            }
            MetadataValue::SkippedArray {
                elem_type: MetadataValueType::I32 | MetadataValueType::U32,
                len,
                data_offset,
                ..
            } => {
                reader.seek(SeekFrom::Start(*data_offset))?;
                let count = usize::try_from(*len)
                    .map_err(|_| CoreError::IntegerOverflow("i32 array length"))?;
                let mut out = Vec::with_capacity(count);
                for _ in 0..count {
                    out.push(i32::from_le_bytes(read_exact_n::<4, _>(reader)?));
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }
}

fn read_header<R: Read>(reader: &mut R, options: &ParseOptions) -> Result<GgufHeader> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(CoreError::InvalidMagic(magic));
    }

    let version = read_u32(reader)?;
    if version != 2 && version != 3 {
        return Err(CoreError::UnsupportedVersion(version));
    }

    let tensor_count = read_u64(reader)?;
    if tensor_count > options.max_tensor_count {
        return Err(CoreError::SizeLimitExceeded {
            what: "tensor_count",
            size: tensor_count,
            limit: options.max_tensor_count,
        });
    }

    let metadata_kv_count = read_u64(reader)?;
    if metadata_kv_count > options.max_kv_count {
        return Err(CoreError::SizeLimitExceeded {
            what: "metadata_kv_count",
            size: metadata_kv_count,
            limit: options.max_kv_count,
        });
    }

    Ok(GgufHeader {
        version,
        tensor_count,
        metadata_kv_count,
    })
}

fn read_metadata_value<R: Read + Seek>(
    reader: &mut R,
    ty: MetadataValueType,
    options: &ParseOptions,
    depth: usize,
) -> Result<MetadataValue> {
    match ty {
        MetadataValueType::U8 => Ok(MetadataValue::U8(read_u8(reader)?)),
        MetadataValueType::I8 => Ok(MetadataValue::I8(read_u8(reader)? as i8)),
        MetadataValueType::U16 => Ok(MetadataValue::U16(read_u16(reader)?)),
        MetadataValueType::I16 => Ok(MetadataValue::I16(read_u16(reader)? as i16)),
        MetadataValueType::U32 => Ok(MetadataValue::U32(read_u32(reader)?)),
        MetadataValueType::I32 => Ok(MetadataValue::I32(read_u32(reader)? as i32)),
        MetadataValueType::F32 => Ok(MetadataValue::F32(f32::from_le_bytes(read_exact_n::<
            4,
            _,
        >(
            reader
        )?))),
        MetadataValueType::Bool => Ok(MetadataValue::Bool(read_u8(reader)? != 0)),
        MetadataValueType::String => Ok(MetadataValue::String(read_gguf_string(
            reader,
            options.max_string_bytes,
        )?)),
        MetadataValueType::U64 => Ok(MetadataValue::U64(read_u64(reader)?)),
        MetadataValueType::I64 => Ok(MetadataValue::I64(read_u64(reader)? as i64)),
        MetadataValueType::F64 => Ok(MetadataValue::F64(f64::from_le_bytes(read_exact_n::<
            8,
            _,
        >(
            reader
        )?))),
        MetadataValueType::Array => {
            if depth >= options.max_array_depth {
                return Err(CoreError::NestingTooDeep(options.max_array_depth));
            }
            let raw_elem_ty = read_u32(reader)?;
            let elem_type = MetadataValueType::from_u32(raw_elem_ty)?;
            let len = read_u64(reader)?;

            if len > options.max_array_inline_elems as u64 {
                let data_offset = reader.stream_position()?;
                skip_array_payload(reader, elem_type, len, options, depth + 1)?;
                let end_offset = reader.stream_position()?;
                let byte_len = end_offset
                    .checked_sub(data_offset)
                    .ok_or(CoreError::IntegerOverflow("skipped array byte_len"))?;
                return Ok(MetadataValue::SkippedArray {
                    elem_type,
                    len,
                    data_offset,
                    byte_len,
                });
            }

            let count = len as usize;
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(read_metadata_value(reader, elem_type, options, depth + 1)?);
            }
            Ok(MetadataValue::Array(items))
        }
    }
}

fn skip_array_payload<R: Read + Seek>(
    reader: &mut R,
    elem_type: MetadataValueType,
    len: u64,
    options: &ParseOptions,
    depth: usize,
) -> Result<()> {
    if let Some(elem_bytes) = elem_type.fixed_byte_len() {
        let total = len
            .checked_mul(elem_bytes)
            .ok_or(CoreError::IntegerOverflow("skipped fixed array size"))?;
        seek_forward(reader, total)?;
        return Ok(());
    }

    match elem_type {
        MetadataValueType::String => {
            for _ in 0..len {
                let str_len = read_u64(reader)?;
                if str_len > options.max_string_bytes as u64 {
                    return Err(CoreError::SizeLimitExceeded {
                        what: "string",
                        size: str_len,
                        limit: options.max_string_bytes as u64,
                    });
                }
                seek_forward(reader, str_len)?;
            }
            Ok(())
        }
        MetadataValueType::Array => {
            if depth >= options.max_array_depth {
                return Err(CoreError::NestingTooDeep(options.max_array_depth));
            }
            for _ in 0..len {
                let inner_ty = MetadataValueType::from_u32(read_u32(reader)?)?;
                let inner_len = read_u64(reader)?;
                skip_array_payload(reader, inner_ty, inner_len, options, depth + 1)?;
            }
            Ok(())
        }
        _ => unreachable!("all fixed-length types handled above"),
    }
}

fn seek_forward<R: Seek>(reader: &mut R, mut bytes: u64) -> Result<()> {
    while bytes > 0 {
        let chunk = bytes.min(i64::MAX as u64) as i64;
        reader.seek(SeekFrom::Current(chunk))?;
        bytes -= chunk as u64;
    }
    Ok(())
}

fn read_gguf_string<R: Read>(reader: &mut R, max_len: usize) -> Result<String> {
    let raw_len = read_u64(reader)?;
    let len = usize::try_from(raw_len).map_err(|_| CoreError::SizeLimitExceeded {
        what: "string",
        size: raw_len,
        limit: max_len as u64,
    })?;
    if len > max_len {
        return Err(CoreError::SizeLimitExceeded {
            what: "string",
            size: raw_len,
            limit: max_len as u64,
        });
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| CoreError::InvalidUtf8(e.utf8_error()))
}

#[inline]
fn align_up(offset: u64, alignment: u64) -> Result<u64> {
    let mask = alignment - 1;
    offset
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(CoreError::IntegerOverflow("aligned tensor_data_offset"))
}

#[inline]
fn read_exact_n<const N: usize, R: Read>(reader: &mut R) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

#[inline]
fn read_u8<R: Read>(reader: &mut R) -> Result<u8> {
    Ok(read_exact_n::<1, _>(reader)?[0])
}

#[inline]
fn read_u16<R: Read>(reader: &mut R) -> Result<u16> {
    Ok(u16::from_le_bytes(read_exact_n::<2, _>(reader)?))
}

#[inline]
fn read_u32<R: Read>(reader: &mut R) -> Result<u32> {
    Ok(u32::from_le_bytes(read_exact_n::<4, _>(reader)?))
}

#[inline]
fn read_u64<R: Read>(reader: &mut R) -> Result<u64> {
    Ok(u64::from_le_bytes(read_exact_n::<8, _>(reader)?))
}
