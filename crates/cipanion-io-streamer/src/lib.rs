//! Async NVMe-to-RAM prefetching and OS page-cache hinting (`Phase 3`).
//!
//! Will stream layer byte ranges indexed by `cipanion_core::ModelLayout` via `tokio` + `memmap2`.

pub use cipanion_core::{LayerOffsetMap, TensorInfo};
