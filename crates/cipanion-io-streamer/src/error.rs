use std::fmt;

/// Errors returned by `cipanion-io-streamer`.
#[derive(Debug)]
pub enum StreamError {
    Io(std::io::Error),
    Core(cipanion_core::CoreError),
    RingBuffer(cipanion_scheduler::RingBufferError),
    LayerOutOfRange {
        layer_index: u32,
        layer_count: usize,
    },
    ExpertOutOfRange {
        layer_index: u32,
        expert_id: u32,
        expert_count: u32,
    },
    NoExpertsInLayer {
        layer_index: u32,
    },
    InvalidExpertTensorLayout {
        tensor: String,
        reason: &'static str,
    },
    TensorOutOfBounds {
        tensor: String,
        offset: u64,
        len: u64,
        file_size: u64,
    },
    BufferTooSmall {
        required: usize,
        capacity: usize,
    },
    WorkerDisconnected,
    InvalidConfig(&'static str),
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::RingBuffer(e) => write!(f, "ring buffer error: {e}"),
            Self::LayerOutOfRange {
                layer_index,
                layer_count,
            } => write!(
                f,
                "layer index {layer_index} out of range (model has {layer_count} layers)"
            ),
            Self::ExpertOutOfRange {
                layer_index,
                expert_id,
                expert_count,
            } => write!(
                f,
                "expert {expert_id} in layer {layer_index} out of range (expert_count={expert_count})"
            ),
            Self::NoExpertsInLayer { layer_index } => {
                write!(f, "layer {layer_index} does not contain MoE expert tensors")
            }
            Self::InvalidExpertTensorLayout { tensor, reason } => {
                write!(f, "invalid MoE expert tensor '{tensor}': {reason}")
            }
            Self::TensorOutOfBounds {
                tensor,
                offset,
                len,
                file_size,
            } => write!(
                f,
                "tensor '{tensor}' range [{offset}..{}) exceeds file size {file_size}",
                offset.saturating_add(*len)
            ),
            Self::BufferTooSmall { required, capacity } => write!(
                f,
                "staging buffer too small: required {required} B, capacity {capacity} B"
            ),
            Self::WorkerDisconnected => write!(f, "background I/O worker thread disconnected"),
            Self::InvalidConfig(msg) => write!(f, "invalid streamer configuration: {msg}"),
        }
    }
}

impl std::error::Error for StreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Core(e) => Some(e),
            Self::RingBuffer(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for StreamError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<cipanion_core::CoreError> for StreamError {
    fn from(err: cipanion_core::CoreError) -> Self {
        Self::Core(err)
    }
}

impl From<cipanion_scheduler::RingBufferError> for StreamError {
    fn from(err: cipanion_scheduler::RingBufferError) -> Self {
        Self::RingBuffer(err)
    }
}

pub type Result<T> = std::result::Result<T, StreamError>;
