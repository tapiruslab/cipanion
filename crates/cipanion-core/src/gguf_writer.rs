//! Spec-compliant streaming **GGUF v3 Writer** (`zero-dependency`).
//!
//! Serializes GGUF headers, typed metadata key-values (including zero-RAM streaming of
//! `SkippedArray` blocks from an existing GGUF file), 32-byte aligned tensor descriptors,
//! and sequential quantized tensor payloads directly to any `Write + Seek` destination.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{CoreError, Result};
use crate::ggml::GgmlType;
use crate::gguf::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GgufIndex, MetadataValue, MetadataValueType};

/// Specification of a single tensor to be written into a GGUF v3 file.
#[derive(Debug, Clone)]
pub struct GgufTensorSpec {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub byte_size: u64,
}

impl GgufTensorSpec {
    pub fn new(name: impl Into<String>, dims: Vec<u64>, ty: GgmlType) -> Result<Self> {
        let name = name.into();
        let byte_size = ty.tensor_byte_size(&name, &dims)?;
        Ok(Self {
            name,
            dims,
            ty,
            byte_size,
        })
    }
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> Result<()> {
    let b = s.as_bytes();
    w.write_all(&(b.len() as u64).to_le_bytes())?;
    w.write_all(b)?;
    Ok(())
}

fn infer_elem_type(items: &[MetadataValue]) -> MetadataValueType {
    match items.first() {
        Some(MetadataValue::U8(_)) => MetadataValueType::U8,
        Some(MetadataValue::I8(_)) => MetadataValueType::I8,
        Some(MetadataValue::U16(_)) => MetadataValueType::U16,
        Some(MetadataValue::I16(_)) => MetadataValueType::I16,
        Some(MetadataValue::U32(_)) => MetadataValueType::U32,
        Some(MetadataValue::I32(_)) => MetadataValueType::I32,
        Some(MetadataValue::F32(_)) => MetadataValueType::F32,
        Some(MetadataValue::Bool(_)) => MetadataValueType::Bool,
        Some(MetadataValue::String(_)) => MetadataValueType::String,
        Some(MetadataValue::Array(_)) | Some(MetadataValue::SkippedArray { .. }) => {
            MetadataValueType::Array
        }
        Some(MetadataValue::U64(_)) => MetadataValueType::U64,
        Some(MetadataValue::I64(_)) => MetadataValueType::I64,
        Some(MetadataValue::F64(_)) => MetadataValueType::F64,
        None => MetadataValueType::String,
    }
}

fn write_metadata_payload<W: Write, S: Read + Seek>(
    w: &mut W,
    val: &MetadataValue,
    mut skipped_src: Option<&mut S>,
) -> Result<()> {
    match val {
        MetadataValue::U8(v) => w.write_all(&[*v])?,
        MetadataValue::I8(v) => w.write_all(&[*v as u8])?,
        MetadataValue::U16(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::I16(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::U32(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::I32(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::F32(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Bool(v) => w.write_all(&[u8::from(*v)])?,
        MetadataValue::String(s) => write_gguf_str(w, s)?,
        MetadataValue::U64(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::I64(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::F64(v) => w.write_all(&v.to_le_bytes())?,
        MetadataValue::Array(items) => {
            let elem_ty = infer_elem_type(items);
            w.write_all(&(elem_ty as u32).to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_metadata_payload(w, item, skipped_src.as_deref_mut())?;
            }
        }
        MetadataValue::SkippedArray {
            elem_type,
            len,
            data_offset,
            byte_len,
        } => {
            w.write_all(&(*elem_type as u32).to_le_bytes())?;
            w.write_all(&len.to_le_bytes())?;
            let src = skipped_src.ok_or_else(|| {
                CoreError::InvalidFormat(
                    "cannot serialize GGUF SkippedArray without source file reader".to_owned(),
                )
            })?;
            src.seek(SeekFrom::Start(*data_offset))?;
            let mut rem = *byte_len;
            let mut buf = [0u8; 65_536];
            while rem > 0 {
                let want = (rem as usize).min(buf.len());
                src.read_exact(&mut buf[..want])?;
                w.write_all(&buf[..want])?;
                rem -= want as u64;
            }
        }
    }
    Ok(())
}

const fn metadata_type_tag(val: &MetadataValue) -> MetadataValueType {
    match val {
        MetadataValue::U8(_) => MetadataValueType::U8,
        MetadataValue::I8(_) => MetadataValueType::I8,
        MetadataValue::U16(_) => MetadataValueType::U16,
        MetadataValue::I16(_) => MetadataValueType::I16,
        MetadataValue::U32(_) => MetadataValueType::U32,
        MetadataValue::I32(_) => MetadataValueType::I32,
        MetadataValue::F32(_) => MetadataValueType::F32,
        MetadataValue::Bool(_) => MetadataValueType::Bool,
        MetadataValue::String(_) => MetadataValueType::String,
        MetadataValue::Array(_) | MetadataValue::SkippedArray { .. } => MetadataValueType::Array,
        MetadataValue::U64(_) => MetadataValueType::U64,
        MetadataValue::I64(_) => MetadataValueType::I64,
        MetadataValue::F64(_) => MetadataValueType::F64,
    }
}

/// Streaming GGUF v3 serializer.
pub struct GgufWriter<W: Write + Seek> {
    writer: W,
    alignment: u64,
    tensors: Vec<GgufTensorSpec>,
    tensor_data_start: u64,
    next_tensor_idx: usize,
    written_cursor: u64,
}

impl<W: Write + Seek> GgufWriter<W> {
    /// Writes the GGUF v3 header, all metadata entries, tensor info table, and alignment padding,
    /// returning a [`GgufWriter`] positioned at byte 0 of the first tensor payload.
    pub fn start_with_source<S: Read + Seek>(
        mut writer: W,
        metadata: &BTreeMap<String, MetadataValue>,
        tensors: Vec<GgufTensorSpec>,
        alignment: u64,
        mut skipped_src: Option<&mut S>,
    ) -> Result<Self> {
        let align = if alignment == 0 {
            GGUF_DEFAULT_ALIGNMENT
        } else {
            alignment
        };

        writer.write_all(&GGUF_MAGIC)?;
        writer.write_all(&3u32.to_le_bytes())?; // GGUF v3
        writer.write_all(&(tensors.len() as u64).to_le_bytes())?;
        writer.write_all(&(metadata.len() as u64).to_le_bytes())?;

        for (key, val) in metadata {
            write_gguf_str(&mut writer, key)?;
            let tag = metadata_type_tag(val) as u32;
            writer.write_all(&tag.to_le_bytes())?;
            write_metadata_payload(&mut writer, val, skipped_src.as_deref_mut())?;
        }

        let mut rel_offset = 0u64;
        for spec in &tensors {
            write_gguf_str(&mut writer, &spec.name)?;
            writer.write_all(&(spec.dims.len() as u32).to_le_bytes())?;
            for &d in &spec.dims {
                writer.write_all(&d.to_le_bytes())?;
            }
            writer.write_all(&(spec.ty as u32).to_le_bytes())?;
            writer.write_all(&rel_offset.to_le_bytes())?;
            rel_offset = align_up_u64(rel_offset.saturating_add(spec.byte_size), align);
        }

        let pos = writer.stream_position()?;
        let padded_start = align_up_u64(pos, align);
        let pad_len = (padded_start - pos) as usize;
        if pad_len > 0 {
            let zeros = vec![0u8; pad_len];
            writer.write_all(&zeros)?;
        }

        Ok(Self {
            writer,
            alignment: align,
            tensors,
            tensor_data_start: padded_start,
            next_tensor_idx: 0,
            written_cursor: padded_start,
        })
    }

    /// Convenience constructor when no `SkippedArray` metadata entries need a backing source file.
    pub fn start(
        writer: W,
        metadata: &BTreeMap<String, MetadataValue>,
        tensors: Vec<GgufTensorSpec>,
        alignment: u64,
    ) -> Result<Self> {
        let dummy: Option<&mut std::io::Cursor<&[u8]>> = None;
        Self::start_with_source(writer, metadata, tensors, alignment, dummy)
    }

    /// Clones metadata from an existing [`GgufIndex`], updating `general.quantization_version` and
    /// `general.file_type` while preserving all tokenizer & architecture keys.
    pub fn clone_metadata_with_quant(
        src: &GgufIndex,
        file_type: u32,
        alignment: u64,
    ) -> BTreeMap<String, MetadataValue> {
        let mut out = src.metadata.clone();
        out.insert("general.file_type".to_owned(), MetadataValue::U32(file_type));
        out.insert(
            "general.quantization_version".to_owned(),
            MetadataValue::U32(2),
        );
        out.insert(
            "general.alignment".to_owned(),
            MetadataValue::U32(alignment.clamp(1, u32::MAX as u64) as u32),
        );
        out
    }

    /// Writes the exact payload bytes for the next tensor in declaration order, automatically
    /// writing alignment zero padding before the following tensor.
    pub fn write_next_tensor(&mut self, bytes: &[u8]) -> Result<()> {
        let spec = self.tensors.get(self.next_tensor_idx).ok_or_else(|| {
            CoreError::InvalidFormat(
                "attempted to write more tensors than declared in GGUF header".to_owned(),
            )
        })?;
        if bytes.len() as u64 != spec.byte_size {
            return Err(CoreError::InvalidTensorBounds {
                tensor: spec.name.clone(),
                abs_offset: self.written_cursor,
                byte_size: bytes.len() as u64,
                file_size: spec.byte_size,
            });
        }
        self.writer.write_all(bytes)?;
        self.written_cursor += bytes.len() as u64;
        self.next_tensor_idx += 1;

        if self.next_tensor_idx < self.tensors.len() {
            let aligned = align_up_u64(self.written_cursor, self.alignment);
            let pad = (aligned - self.written_cursor) as usize;
            if pad > 0 {
                let zeros = vec![0u8; pad];
                self.writer.write_all(&zeros)?;
                self.written_cursor = aligned;
            }
        }
        Ok(())
    }

    /// Flushes the underlying writer after verifying all declared tensors were written.
    pub fn finish(mut self) -> Result<W> {
        if self.next_tensor_idx != self.tensors.len() {
            return Err(CoreError::InvalidFormat(
                "GGUF writer finished before all declared tensors were written".to_owned(),
            ));
        }
        let _ = self.tensor_data_start;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::ParseOptions;
    use std::io::Cursor;

    #[test]
    fn gguf_writer_roundtrips_metadata_and_tensors_via_gguf_index() {
        let mut meta = BTreeMap::new();
        meta.insert(
            "general.architecture".to_owned(),
            MetadataValue::String("llama".to_owned()),
        );
        meta.insert("llama.block_count".to_owned(), MetadataValue::U32(2));
        meta.insert("llama.attention.layer_norm_rms_epsilon".to_owned(), MetadataValue::F32(1e-5));
        meta.insert(
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(vec![
                MetadataValue::String("<bos>".to_owned()),
                MetadataValue::String("hello".to_owned()),
            ]),
        );

        let t0 = GgufTensorSpec::new("blk.0.attn_q.weight", vec![32, 4], GgmlType::Q8_0).unwrap();
        let t1 = GgufTensorSpec::new("output_norm.weight", vec![32], GgmlType::F32).unwrap();
        let b0 = vec![0x2Au8; t0.byte_size as usize];
        let mut b1 = Vec::with_capacity(t1.byte_size as usize);
        for i in 0..32 {
            b1.extend_from_slice(&(i as f32).to_le_bytes());
        }

        let mut writer = GgufWriter::start(
            Cursor::new(Vec::new()),
            &meta,
            vec![t0.clone(), t1.clone()],
            GGUF_DEFAULT_ALIGNMENT,
        )
        .unwrap();
        writer.write_next_tensor(&b0).unwrap();
        writer.write_next_tensor(&b1).unwrap();
        let bytes = writer.finish().unwrap().into_inner();

        let total_len = bytes.len() as u64;
        let idx = GgufIndex::from_reader(
            &mut Cursor::new(&bytes),
            Some(total_len),
            &ParseOptions::full(),
        )
        .unwrap();
        assert_eq!(idx.header.version, 3);
        assert_eq!(idx.get_str("general.architecture"), Some("llama"));
        assert_eq!(idx.get_u32("llama.block_count"), Some(2));
        assert_eq!(idx.tensors.len(), 2);
        let rt0 = idx.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(rt0.dtype, GgmlType::Q8_0);
        assert_eq!(rt0.byte_size, t0.byte_size);
        let off0 = rt0.abs_offset as usize;
        assert_eq!(&bytes[off0..off0 + b0.len()], b0.as_slice());
    }
}
