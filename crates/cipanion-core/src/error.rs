use std::fmt;
use std::io;

/// Unified error type for `cipanion-core`.
#[derive(Debug)]
pub enum CoreError {
    /// Underlying I/O failure while reading or seeking the GGUF file.
    Io(io::Error),
    /// File does not begin with the `GGUF` magic header (`0x46554747`).
    InvalidMagic([u8; 4]),
    /// GGUF format version is unsupported (only versions 2 and 3 are supported).
    UnsupportedVersion(u32),
    /// Metadata key or tensor name is not valid UTF-8.
    InvalidUtf8(std::str::Utf8Error),
    /// Encountered an unknown `gguf_metadata_value_type` discriminant.
    UnknownValueType(u32),
    /// Encountered an unknown `ggml_type` discriminant.
    UnknownGgmlType(u32),
    /// Tensor dimension count exceeds GGML maximum (`4`) or contains invalid shapes for its quantization block.
    InvalidDimensions {
        tensor: String,
        reason: &'static str,
    },
    /// `general.alignment` is zero or not a power of two.
    InvalidAlignment(u64),
    /// Nested GGUF array exceeded maximum permitted recursion depth.
    NestingTooDeep(usize),
    /// A string, array, or header count exceeded configured safety bounds.
    SizeLimitExceeded {
        what: &'static str,
        size: u64,
        limit: u64,
    },
    /// Arithmetic overflow computing offsets or tensor byte sizes.
    IntegerOverflow(&'static str),
    /// Tensor byte range `[abs_offset .. abs_offset + byte_size]` falls outside the file length.
    InvalidTensorBounds {
        tensor: String,
        abs_offset: u64,
        byte_size: u64,
        file_size: u64,
    },
    /// Duplicate tensor name in tensor table.
    DuplicateTensorName(String),
    /// Malformed or unsupported container/metadata format.
    InvalidFormat(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidMagic(bytes) => write!(
                f,
                "invalid GGUF magic bytes: {:02X} {:02X} {:02X} {:02X} (expected 'GGUF')",
                bytes[0], bytes[1], bytes[2], bytes[3]
            ),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported GGUF version {v} (supported: 2, 3)")
            }
            Self::InvalidUtf8(err) => write!(f, "invalid UTF-8 string in GGUF: {err}"),
            Self::UnknownValueType(t) => write!(f, "unknown GGUF metadata value type: {t}"),
            Self::UnknownGgmlType(t) => write!(f, "unknown GGML tensor dtype: {t}"),
            Self::InvalidDimensions { tensor, reason } => {
                write!(f, "invalid dimensions for tensor '{tensor}': {reason}")
            }
            Self::InvalidAlignment(a) => {
                write!(f, "invalid GGUF alignment {a} (must be non-zero power of two)")
            }
            Self::NestingTooDeep(depth) => {
                write!(f, "GGUF metadata array nesting exceeded max depth {depth}")
            }
            Self::SizeLimitExceeded { what, size, limit } => {
                write!(f, "GGUF {what} size {size} exceeds safety limit {limit}")
            }
            Self::IntegerOverflow(ctx) => write!(f, "integer overflow while computing {ctx}"),
            Self::InvalidTensorBounds {
                tensor,
                abs_offset,
                byte_size,
                file_size,
            } => write!(
                f,
                "tensor '{tensor}' range [{abs_offset}..{}) exceeds file size {file_size}",
                abs_offset.saturating_add(*byte_size)
            ),
            Self::DuplicateTensorName(name) => {
                write!(f, "duplicate tensor name in GGUF table: '{name}'")
            }
            Self::InvalidFormat(msg) => write!(f, "invalid format: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidUtf8(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for CoreError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<std::str::Utf8Error> for CoreError {
    fn from(err: std::str::Utf8Error) -> Self {
        Self::InvalidUtf8(err)
    }
}

pub type Result<T> = std::result::Result<T, CoreError>;
