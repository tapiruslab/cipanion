use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// 64-byte alignment matching CPU cache lines, AVX-512 SIMD loads, and GPU staging transfers.
pub const CACHE_LINE_ALIGN: usize = 64;

/// 4 KiB OS page / NVMe sector alignment for raw `O_DIRECT` / `FILE_FLAG_NO_BUFFERING` I/O
/// and zero-copy CUDA pinned host RAM registration (`cuMemHostRegister`).
pub const PAGE_ALIGN: usize = 4096;

/// Cache-line-aligned heap buffer designed for zero-churn NVMe-to-RAM streaming.
///
/// All bytes up to `capacity` are zero-initialized on allocation so resizing logical `len`
/// within `capacity` never exposes uninitialized memory or triggers OS heap reallocations.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    capacity: usize,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively with no interior mutability.
unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    /// Allocates a new 64-byte aligned zeroed buffer with the requested `capacity` in bytes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_aligned(capacity, CACHE_LINE_ALIGN)
    }

    /// Allocates a new aligned zeroed buffer with explicit power-of-two `align`.
    pub fn with_capacity_aligned(capacity: usize, align: usize) -> Self {
        assert!(
            align.is_power_of_two(),
            "AlignedBuffer alignment must be a power of two"
        );
        if capacity == 0 {
            return Self {
                ptr: NonNull::dangling(),
                capacity: 0,
                len: 0,
                align,
            };
        }

        let layout = Layout::from_size_align(capacity, align)
            .expect("AlignedBuffer layout overflowed isize::MAX");
        // SAFETY: `layout.size() > 0` and `align` is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr,
            capacity,
            len: 0,
            align,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.align
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Ensures the buffer can hold at least `min_capacity` bytes without shrinking.
    ///
    /// Returns `true` if a heap reallocation occurred.
    pub fn ensure_capacity(&mut self, min_capacity: usize) -> bool {
        if min_capacity <= self.capacity {
            return false;
        }
        let mut next = Self::with_capacity_aligned(min_capacity, self.align);
        let copy_len = self.len.min(min_capacity);
        if copy_len > 0 {
            next.as_mut_slice_full()[..copy_len].copy_from_slice(&self.as_slice()[..copy_len]);
        }
        next.len = copy_len;
        *self = next;
        true
    }

    /// Sets the logical length to `new_len`, growing capacity if necessary.
    pub fn resize_len(&mut self, new_len: usize) {
        if new_len > self.capacity {
            self.ensure_capacity(new_len);
        }
        self.len = new_len;
    }

    /// Resets logical length to zero while preserving allocated capacity for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` is valid for `self.capacity >= self.len` initialized bytes.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr` is valid and exclusively owned for `self.capacity >= self.len` bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    fn as_mut_slice_full(&mut self) -> &mut [u8] {
        if self.capacity == 0 {
            return &mut [];
        }
        // SAFETY: All `self.capacity` bytes were zero-initialized on allocation.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if self.capacity > 0 {
            let layout = Layout::from_size_align(self.capacity, self.align)
                .expect("stored layout must remain valid");
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(layout)`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl std::fmt::Debug for AlignedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedBuffer")
            .field("len", &self.len)
            .field("capacity", &self.capacity)
            .field("align", &self.align)
            .finish()
    }
}

/// Telemetry counters for [`StagingBufferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    pub slot_count: usize,
    pub slot_capacity_bytes: usize,
    pub available_slots: usize,
    pub total_acquires: u64,
    pub buffer_reuses: u64,
    pub heap_allocations: u64,
}

struct PoolInner {
    free: Mutex<Vec<AlignedBuffer>>,
    ready: Condvar,
    slot_count: usize,
    slot_capacity_bytes: usize,
    total_acquires: AtomicU64,
    buffer_reuses: AtomicU64,
    heap_allocations: AtomicU64,
}

/// Fixed-capacity pool of reusable 64-byte aligned staging buffers.
///
/// Pre-allocates `slot_count` buffers once so streaming 80+ Transformer layers
/// performs zero heap allocations per token pass.
#[derive(Clone)]
pub struct StagingBufferPool {
    inner: Arc<PoolInner>,
}

impl StagingBufferPool {
    /// Pre-allocates `slot_count` aligned buffers of `slot_capacity_bytes` each.
    pub fn new(slot_count: usize, slot_capacity_bytes: usize) -> Self {
        let mut buffers = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            buffers.push(AlignedBuffer::with_capacity(slot_capacity_bytes));
        }
        Self {
            inner: Arc::new(PoolInner {
                free: Mutex::new(buffers),
                ready: Condvar::new(),
                slot_count,
                slot_capacity_bytes,
                total_acquires: AtomicU64::new(0),
                buffer_reuses: AtomicU64::new(0),
                heap_allocations: AtomicU64::new(slot_count as u64),
            }),
        }
    }

    /// Attempts to acquire a buffer immediately without blocking.
    pub fn try_acquire(&self) -> Option<PooledBuffer> {
        let mut free = self.inner.free.lock().expect("pool mutex poisoned");
        let mut buf = free.pop()?;
        buf.clear();
        let acquires = self.inner.total_acquires.fetch_add(1, Ordering::Relaxed) + 1;
        if acquires > self.inner.slot_count as u64 {
            self.inner.buffer_reuses.fetch_add(1, Ordering::Relaxed);
        }
        Some(PooledBuffer {
            buf: Some(buf),
            pool: Arc::clone(&self.inner),
        })
    }

    /// Acquires a buffer, blocking until another holder releases one back to the pool.
    pub fn acquire(&self) -> PooledBuffer {
        let mut free = self.inner.free.lock().expect("pool mutex poisoned");
        let mut buf = loop {
            if let Some(b) = free.pop() {
                break b;
            }
            free = self.inner.ready.wait(free).expect("pool condvar poisoned");
        };
        buf.clear();
        let acquires = self.inner.total_acquires.fetch_add(1, Ordering::Relaxed) + 1;
        if acquires > self.inner.slot_count as u64 {
            self.inner.buffer_reuses.fetch_add(1, Ordering::Relaxed);
        }
        PooledBuffer {
            buf: Some(buf),
            pool: Arc::clone(&self.inner),
        }
    }

    pub fn stats(&self) -> PoolStats {
        let available = self.inner.free.lock().expect("pool mutex poisoned").len();
        PoolStats {
            slot_count: self.inner.slot_count,
            slot_capacity_bytes: self.inner.slot_capacity_bytes,
            available_slots: available,
            total_acquires: self.inner.total_acquires.load(Ordering::Relaxed),
            buffer_reuses: self.inner.buffer_reuses.load(Ordering::Relaxed),
            heap_allocations: self.inner.heap_allocations.load(Ordering::Relaxed),
        }
    }
}

/// RAII handle to an [`AlignedBuffer`] checked out from [`StagingBufferPool`].
///
/// Dropping this handle automatically returns the buffer to the pool without freeing memory.
pub struct PooledBuffer {
    buf: Option<AlignedBuffer>,
    pool: Arc<PoolInner>,
}

impl PooledBuffer {
    /// Records an extra heap reallocation if the inner buffer had to grow beyond initial capacity.
    pub fn ensure_capacity(&mut self, min_capacity: usize) {
        if self.deref_mut().ensure_capacity(min_capacity) {
            self.pool.heap_allocations.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Deref for PooledBuffer {
    type Target = AlignedBuffer;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf
            .as_ref()
            .expect("PooledBuffer inner buffer missing before drop")
    }
}

impl DerefMut for PooledBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf
            .as_mut()
            .expect("PooledBuffer inner buffer missing before drop")
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(mut buf) = self.buf.take() {
            buf.clear();
            let mut free = self.pool.free.lock().expect("pool mutex poisoned");
            free.push(buf);
            self.pool.ready.notify_one();
        }
    }
}

impl std::fmt::Debug for PooledBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledBuffer")
            .field("buf", &self.buf)
            .finish()
    }
}
