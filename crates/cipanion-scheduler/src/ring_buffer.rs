use std::fmt;

/// Lifecycle state of a single slot inside [`VramRingBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Empty,
    /// Async DMA/NVMe transfer is actively populating this slot for `layer_index`.
    Prefetching { layer_index: u32 },
    /// Layer weights are fully resident and ready to enter compute kernels.
    Ready { layer_index: u32 },
    /// Compute shader/CPU kernel is currently executing on this slot's weights.
    InCompute { layer_index: u32 },
}

impl SlotState {
    pub fn layer_index(self) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::Prefetching { layer_index }
            | Self::Ready { layer_index }
            | Self::InCompute { layer_index } => Some(layer_index),
        }
    }
}

/// Descriptor for one fixed-capacity VRAM buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingSlot {
    pub slot_id: usize,
    pub capacity_bytes: u64,
    pub used_bytes: u64,
    pub state: SlotState,
    pub last_touch_tick: u64,
}

/// Errors produced by [`VramRingBuffer`] state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RingBufferError {
    LayerTooLarge {
        layer_index: u32,
        layer_bytes: u64,
        slot_capacity: u64,
    },
    NoAvailableSlot,
    InvalidSlot(usize),
    InvalidTransition {
        slot_id: usize,
        expected: &'static str,
        actual: SlotState,
    },
    LayerNotReady(u32),
}

impl fmt::Display for RingBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LayerTooLarge {
                layer_index,
                layer_bytes,
                slot_capacity,
            } => write!(
                f,
                "layer {layer_index} ({layer_bytes} B) exceeds ring slot capacity ({slot_capacity} B)"
            ),
            Self::NoAvailableSlot => {
                write!(f, "all VRAM ring buffer slots are busy (in compute or prefetching)")
            }
            Self::InvalidSlot(id) => write!(f, "invalid VRAM ring slot id: {id}"),
            Self::InvalidTransition {
                slot_id,
                expected,
                actual,
            } => write!(
                f,
                "invalid state transition on slot {slot_id}: expected {expected}, found {actual:?}"
            ),
            Self::LayerNotReady(layer) => {
                write!(f, "layer {layer} is not in Ready state in VRAM ring buffer")
            }
        }
    }
}

impl std::error::Error for RingBufferError {}

/// Outcome returned when scheduling a layer prefetch into [`VramRingBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchTicket {
    /// Layer is already `Ready` (or `InCompute`) in the given slot; no I/O required.
    AlreadyResident { slot_id: usize },
    /// Layer is already being prefetched into the given slot; await its completion.
    AlreadyPrefetching { slot_id: usize },
    /// Caller owns DMA/NVMe upload into `slot_id` and must call `mark_ready(slot_id)`.
    Allocated {
        slot_id: usize,
        evicted_layer: Option<u32>,
    },
}

/// Telemetry counters for [`VramRingBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RingBufferStats {
    pub slot_count: usize,
    pub slot_capacity_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_streamed: u64,
    pub active_compute_slots: usize,
    pub active_prefetch_slots: usize,
}

/// Double/triple-buffered VRAM slot state machine that overlaps NVMe-to-VRAM I/O with GPU compute.
///
/// Typical pipeline for slot count >= 2:
/// - Slot 0: `InCompute { layer_index: L }`
/// - Slot 1: `Prefetching { layer_index: L + 1 }` -> `Ready { layer_index: L + 1 }`
/// - Release Slot 0 -> immediately prefetch `L + 2` into Slot 0 while Slot 1 computes `L + 1`.
#[derive(Debug, Clone)]
pub struct VramRingBuffer {
    slots: Vec<RingSlot>,
    slot_capacity_bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    bytes_streamed: u64,
}

impl VramRingBuffer {
    /// Creates a ring buffer with `slot_count` fixed slots of `slot_capacity_bytes` each.
    pub fn new(slot_count: usize, slot_capacity_bytes: u64) -> Self {
        let slots = (0..slot_count)
            .map(|slot_id| RingSlot {
                slot_id,
                capacity_bytes: slot_capacity_bytes,
                used_bytes: 0,
                state: SlotState::Empty,
                last_touch_tick: 0,
            })
            .collect();
        Self {
            slots,
            slot_capacity_bytes,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            bytes_streamed: 0,
        }
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn slot_capacity_bytes(&self) -> u64 {
        self.slot_capacity_bytes
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        (self.slots.len() as u64).saturating_mul(self.slot_capacity_bytes)
    }

    #[inline]
    pub fn slots(&self) -> &[RingSlot] {
        &self.slots
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    /// Reserves a slot to prefetch `layer_index` of size `layer_bytes`.
    ///
    /// Never evicts a slot that is currently `InCompute` or `Prefetching`.
    pub fn begin_prefetch(
        &mut self,
        layer_index: u32,
        layer_bytes: u64,
    ) -> Result<PrefetchTicket, RingBufferError> {
        if layer_bytes > self.slot_capacity_bytes {
            return Err(RingBufferError::LayerTooLarge {
                layer_index,
                layer_bytes,
                slot_capacity: self.slot_capacity_bytes,
            });
        }

        // Check if already present in any slot.
        if let Some(slot_id) = self
            .slots
            .iter()
            .position(|s| s.state.layer_index() == Some(layer_index))
        {
            let now = self.next_tick();
            self.slots[slot_id].last_touch_tick = now;
            return match self.slots[slot_id].state {
                SlotState::Ready { .. } | SlotState::InCompute { .. } => {
                    self.hits = self.hits.saturating_add(1);
                    Ok(PrefetchTicket::AlreadyResident { slot_id })
                }
                SlotState::Prefetching { .. } => {
                    Ok(PrefetchTicket::AlreadyPrefetching { slot_id })
                }
                SlotState::Empty => unreachable!(),
            };
        }

        // Prefer an Empty slot first; otherwise evict the least-recently-touched Ready slot.
        let target_id = self
            .slots
            .iter()
            .position(|s| matches!(s.state, SlotState::Empty))
            .or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| matches!(s.state, SlotState::Ready { .. }))
                    .min_by_key(|(_, s)| s.last_touch_tick)
                    .map(|(idx, _)| idx)
            })
            .ok_or(RingBufferError::NoAvailableSlot)?;

        let evicted_layer = self.slots[target_id].state.layer_index();
        if evicted_layer.is_some() {
            self.evictions = self.evictions.saturating_add(1);
        }

        let now = self.next_tick();
        self.misses = self.misses.saturating_add(1);
        self.bytes_streamed = self.bytes_streamed.saturating_add(layer_bytes);
        self.slots[target_id].used_bytes = layer_bytes;
        self.slots[target_id].state = SlotState::Prefetching { layer_index };
        self.slots[target_id].last_touch_tick = now;

        Ok(PrefetchTicket::Allocated {
            slot_id: target_id,
            evicted_layer,
        })
    }

    /// Marks an in-flight prefetch slot as `Ready` for compute kernels.
    pub fn mark_ready(&mut self, slot_id: usize) -> Result<(), RingBufferError> {
        let now = self.next_tick();
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or(RingBufferError::InvalidSlot(slot_id))?;
        match slot.state {
            SlotState::Prefetching { layer_index } => {
                slot.state = SlotState::Ready { layer_index };
                slot.last_touch_tick = now;
                Ok(())
            }
            actual => Err(RingBufferError::InvalidTransition {
                slot_id,
                expected: "Prefetching",
                actual,
            }),
        }
    }

    /// Acquires a `Ready` slot containing `layer_index` and transitions it to `InCompute`.
    pub fn acquire_for_compute(&mut self, layer_index: u32) -> Result<usize, RingBufferError> {
        let slot_id = self
            .slots
            .iter()
            .position(|s| s.state == SlotState::Ready { layer_index })
            .ok_or(RingBufferError::LayerNotReady(layer_index))?;

        let now = self.next_tick();
        self.slots[slot_id].state = SlotState::InCompute { layer_index };
        self.slots[slot_id].last_touch_tick = now;
        Ok(slot_id)
    }

    /// Releases a slot from `InCompute`, either keeping weights warm (`Ready`) or clearing (`Empty`).
    pub fn release_compute(
        &mut self,
        slot_id: usize,
        keep_warm: bool,
    ) -> Result<(), RingBufferError> {
        let now = self.next_tick();
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or(RingBufferError::InvalidSlot(slot_id))?;
        match slot.state {
            SlotState::InCompute { layer_index } => {
                if keep_warm {
                    slot.state = SlotState::Ready { layer_index };
                } else {
                    slot.state = SlotState::Empty;
                    slot.used_bytes = 0;
                }
                slot.last_touch_tick = now;
                Ok(())
            }
            actual => Err(RingBufferError::InvalidTransition {
                slot_id,
                expected: "InCompute",
                actual,
            }),
        }
    }

    /// Returns a snapshot of ring buffer utilization and hit/miss counters.
    pub fn stats(&self) -> RingBufferStats {
        let active_compute_slots = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, SlotState::InCompute { .. }))
            .count();
        let active_prefetch_slots = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, SlotState::Prefetching { .. }))
            .count();
        RingBufferStats {
            slot_count: self.slots.len(),
            slot_capacity_bytes: self.slot_capacity_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            bytes_streamed: self.bytes_streamed,
            active_compute_slots,
            active_prefetch_slots,
        }
    }
}
