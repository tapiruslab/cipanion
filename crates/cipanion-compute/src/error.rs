use std::fmt;

use cipanion_core::{CoreError, GgmlType, LayerTensorRole};
use cipanion_io_streamer::StreamError;

/// Result alias for `cipanion-compute`.
pub type Result<T> = std::result::Result<T, ComputeError>;

/// Errors produced by quantized kernels, KV-cache operations, and Transformer execution.
#[derive(Debug)]
pub enum ComputeError {
    UnsupportedQuantType(GgmlType),
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidBufferSize {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    MissingTensor {
        layer_index: u32,
        role: LayerTensorRole,
    },
    MissingExpertTensor {
        layer_index: u32,
        expert_id: u32,
        kind: &'static str,
    },
    ContextOverflow {
        position: usize,
        max_seq_len: usize,
    },
    InvalidConfig(&'static str),
    Core(CoreError),
    Stream(StreamError),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedQuantType(t) => {
                write!(f, "unsupported GGML quantization type for compute kernel: {t}")
            }
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidBufferSize {
                context,
                expected,
                actual,
            } => write!(
                f,
                "invalid byte buffer size in {context}: expected {expected} bytes, got {actual}"
            ),
            Self::MissingTensor { layer_index, role } => {
                write!(f, "layer {layer_index} is missing required tensor role {role:?}")
            }
            Self::MissingExpertTensor {
                layer_index,
                expert_id,
                kind,
            } => write!(
                f,
                "layer {layer_index} expert {expert_id} is missing required {kind} tensor"
            ),
            Self::ContextOverflow {
                position,
                max_seq_len,
            } => write!(
                f,
                "KV-cache position {position} exceeds max_seq_len {max_seq_len}"
            ),
            Self::InvalidConfig(msg) => write!(f, "invalid compute configuration: {msg}"),
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::Stream(e) => write!(f, "stream error: {e}"),
        }
    }
}

impl std::error::Error for ComputeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            Self::Stream(e) => Some(e),
            _ => None,
        }
    }
}

impl From<CoreError> for ComputeError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

impl From<StreamError> for ComputeError {
    fn from(value: StreamError) -> Self {
        Self::Stream(value)
    }
}
