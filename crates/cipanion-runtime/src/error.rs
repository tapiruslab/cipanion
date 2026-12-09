use std::fmt;
use std::io;

use cipanion_compute::ComputeError;
use cipanion_core::CoreError;
use cipanion_io_streamer::StreamError;

/// Unified error type for `cipanion-runtime`.
#[derive(Debug)]
pub enum RuntimeError {
    Io(io::Error),
    Core(CoreError),
    Stream(StreamError),
    Compute(ComputeError),
    InvalidConfig(&'static str),
    MissingTensor(&'static str),
    UnsupportedModel(String),
    Tokenizer(String),
    Json(String),
    Http(String),
    Overloaded(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Core(e) => write!(f, "core error: {e}"),
            Self::Stream(e) => write!(f, "stream error: {e}"),
            Self::Compute(e) => write!(f, "compute error: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid runtime configuration: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing required global tensor: {name}"),
            Self::UnsupportedModel(msg) => write!(f, "unsupported model: {msg}"),
            Self::Tokenizer(msg) => write!(f, "tokenizer error: {msg}"),
            Self::Json(msg) => write!(f, "JSON parse error: {msg}"),
            Self::Http(msg) => write!(f, "HTTP server error: {msg}"),
            Self::Overloaded(msg) => write!(f, "server overloaded: {msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Core(e) => Some(e),
            Self::Stream(e) => Some(e),
            Self::Compute(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for RuntimeError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<CoreError> for RuntimeError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

impl From<StreamError> for RuntimeError {
    fn from(value: StreamError) -> Self {
        Self::Stream(value)
    }
}

impl From<ComputeError> for RuntimeError {
    fn from(value: ComputeError) -> Self {
        Self::Compute(value)
    }
}

pub type Result<T> = std::result::Result<T, RuntimeError>;
