use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cipanion_core::{
    GgufIndex, LayerOffsetMap, LayerTensorRole, TensorInfo, discover_gguf_shards,
};

use crate::aligned_buf::{AlignedBuffer, PAGE_ALIGN};
use crate::error::{Result, StreamError};

/// OS disk sector / page alignment required by unbuffered `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`.
pub const DIRECT_IO_SECTOR_ALIGN: usize = PAGE_ALIGN;

/// Default threshold for coalescing adjacent tensors into a single NVMe read syscall (256 KiB).
pub const DEFAULT_MAX_COALESCE_GAP_BYTES: u64 = 256 * 1024;

/// Default maximum chunk size per individual OS `read_at`/`seek_read` syscall (4 MiB).
pub const DEFAULT_MAX_READ_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// OS file access hint supplied when opening a GGUF weight file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessPattern {
    /// Dense layer-by-layer streaming (`FILE_FLAG_SEQUENTIAL_SCAN` / `POSIX_FADV_SEQUENTIAL`).
    Sequential,
    /// Sparse MoE expert slice reads (`FILE_FLAG_RANDOM_ACCESS` / `POSIX_FADV_RANDOM`).
    Random,
}

/// Advisory hint sent to the OS page cache for a specific byte range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoHint {
    /// Ask the OS to asynchronously read ahead this byte range into page cache.
    WillNeed,
    /// Ask the OS to evict consumed cold pages to prevent RAM/swap bloat on large models.
    DontNeed,
    /// Advise sequential scan over the range.
    Sequential,
    /// Advise random access over the range.
    Random,
}

/// Subset of tensors within a Transformer layer selected for streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerReadFilter {
    /// Stream every tensor in the layer (standard dense streaming).
    #[default]
    All,
    /// Stream only Attention, Norms, MoE Router, and Shared Experts (excludes MoE experts).
    NonExpertOnly,
    /// Stream only MoE expert tensors.
    ExpertOnly,
}

/// A coalesced contiguous file byte range mapped into a destination staging buffer offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedSpan {
    pub shard_index: u16,
    pub file_offset: u64,
    pub byte_len: usize,
    pub buf_offset: usize,
}

/// Exact slice location of a single GGUF tensor inside a loaded staging buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSlice {
    pub tensor_index: usize,
    pub role: LayerTensorRole,
    pub buf_offset: usize,
    pub byte_len: usize,
}

/// Pre-computed scatter/gather read plan for one Transformer layer.
#[derive(Debug, Clone)]
pub struct LayerReadPlan {
    pub layer_index: u32,
    pub spans: Vec<CoalescedSpan>,
    pub slices: Vec<TensorSlice>,
    pub total_buffer_bytes: usize,
    pub min_file_offset: u64,
    pub max_file_end_offset: u64,
}

/// Low-level I/O timing and syscall telemetry returned by a read operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReadMetrics {
    pub bytes_read: u64,
    pub read_syscalls: usize,
    pub duration: Duration,
}

/// Builds a coalesced NVMe read plan for `layer`.
///
/// Adjacent tensors separated by at most `max_coalesce_gap_bytes` (typically 32-byte GGUF padding)
/// are merged into a single contiguous read span, drastically reducing NVMe syscall overhead.
pub fn build_layer_read_plan(
    index: &GgufIndex,
    layer: &LayerOffsetMap,
    max_coalesce_gap_bytes: u64,
    filter: LayerReadFilter,
) -> Result<LayerReadPlan> {
    let mut selected: Vec<(usize, LayerTensorRole, u16, u64, u64)> = Vec::new();
    for r in &layer.tensors {
        let include = match filter {
            LayerReadFilter::All => true,
            LayerReadFilter::NonExpertOnly => !r.role.is_moe_expert(),
            LayerReadFilter::ExpertOnly => r.role.is_moe_expert(),
        };
        if include {
            let t = &index.tensors[r.tensor_index];
            selected.push((r.tensor_index, r.role, t.shard_index, t.abs_offset, t.byte_size));
        }
    }

    selected.sort_by_key(|&(_, _, shard, off, _)| (shard, off));

    if selected.is_empty() {
        return Ok(LayerReadPlan {
            layer_index: layer.layer_index,
            spans: Vec::new(),
            slices: Vec::new(),
            total_buffer_bytes: 0,
            min_file_offset: 0,
            max_file_end_offset: 0,
        });
    }

    let mut spans: Vec<CoalescedSpan> = Vec::new();
    let mut slices: Vec<TensorSlice> = Vec::with_capacity(selected.len());
    let mut buf_cursor = 0usize;

    let mut i = 0usize;
    while i < selected.len() {
        let span_shard = selected[i].2;
        let span_start = selected[i].3;
        let mut span_end = selected[i].3.saturating_add(selected[i].4);
        let group_start = i;
        i += 1;

        while i < selected.len() {
            if selected[i].2 != span_shard {
                break;
            }
            let next_start = selected[i].3;
            let next_end = next_start.saturating_add(selected[i].4);
            let gap = next_start.saturating_sub(span_end);
            if gap <= max_coalesce_gap_bytes {
                span_end = span_end.max(next_end);
                i += 1;
            } else {
                break;
            }
        }

        let span_len_u64 = span_end.saturating_sub(span_start);
        let span_len = usize::try_from(span_len_u64)
            .map_err(|_| StreamError::InvalidConfig("coalesced span exceeds usize"))?;

        // Align each independent coalesced span to 64 bytes inside the staging buffer.
        buf_cursor = buf_cursor.next_multiple_of(crate::aligned_buf::CACHE_LINE_ALIGN);
        let span_buf_offset = buf_cursor;

        spans.push(CoalescedSpan {
            shard_index: span_shard,
            file_offset: span_start,
            byte_len: span_len,
            buf_offset: span_buf_offset,
        });

        for &(tensor_index, role, _shard, abs_offset, byte_size) in &selected[group_start..i] {
            let rel_in_span = usize::try_from(abs_offset.saturating_sub(span_start))
                .map_err(|_| StreamError::InvalidConfig("tensor offset overflow"))?;
            let len = usize::try_from(byte_size)
                .map_err(|_| StreamError::InvalidConfig("tensor byte_size exceeds usize"))?;
            slices.push(TensorSlice {
                tensor_index,
                role,
                buf_offset: span_buf_offset + rel_in_span,
                byte_len: len,
            });
        }

        buf_cursor = span_buf_offset.saturating_add(span_len);
    }

    let min_file_offset = spans.first().map_or(0, |s| s.file_offset);
    let max_file_end_offset = spans
        .last()
        .map_or(0, |s| s.file_offset.saturating_add(s.byte_len as u64));

    Ok(LayerReadPlan {
        layer_index: layer.layer_index,
        spans,
        slices,
        total_buffer_bytes: buf_cursor,
        min_file_offset,
        max_file_end_offset,
    })
}

/// Read-only OS virtual memory mapping (`CreateFileMappingW`/`MapViewOfFile` on Windows,
/// `mmap` on Unix) with zero external dependencies for instant cold-start on resident models.
struct MappedFile {
    ptr: *const u8,
    len: usize,
    #[cfg(target_os = "windows")]
    mapping_handle: *mut std::ffi::c_void,
}

// SAFETY: A read-only OS memory mapping points to immutable file pages safe to read concurrently.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is a valid read-only OS mapping of `self.len` bytes until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    fn try_map(file: &File, file_size: u64) -> Option<Self> {
        let len = usize::try_from(file_size).ok()?;
        if len == 0 {
            return None;
        }
        #[cfg(target_os = "windows")]
        {
            use std::ffi::c_void;
            use std::os::windows::io::AsRawHandle;

            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x04;

            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CreateFileMappingW(
                    h_file: *mut c_void,
                    lp_attrs: *const c_void,
                    fl_protect: u32,
                    dw_max_size_high: u32,
                    dw_max_size_low: u32,
                    lp_name: *const u16,
                ) -> *mut c_void;
                fn MapViewOfFile(
                    h_file_mapping_object: *mut c_void,
                    dw_desired_access: u32,
                    dw_file_offset_high: u32,
                    dw_file_offset_low: u32,
                    dw_number_of_bytes_to_map: usize,
                ) -> *mut c_void;
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }

            let h_file = file.as_raw_handle();
            // SAFETY: Valid open read-only file handle; mapping entire file read-only.
            let h_map = unsafe {
                CreateFileMappingW(
                    h_file,
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if h_map.is_null() {
                return None;
            }
            // SAFETY: `h_map` is a valid file mapping object; mapping `len` bytes read-only.
            let view = unsafe { MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                unsafe {
                    CloseHandle(h_map);
                }
                return None;
            }
            Some(Self {
                ptr: view as *const u8,
                len,
                mapping_handle: h_map,
            })
        }

        #[cfg(unix)]
        {
            use std::ffi::c_void;
            use std::os::unix::io::AsRawFd;

            const PROT_READ: i32 = 0x01;
            const MAP_PRIVATE: i32 = 0x02;

            unsafe extern "C" {
                fn mmap(
                    addr: *mut c_void,
                    length: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut c_void;
            }

            // SAFETY: Valid open file descriptor; read-only private mapping of `len` bytes from offset 0.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr.is_null() || ptr == (usize::MAX as *mut c_void) {
                return None;
            }
            Some(Self {
                ptr: ptr as *const u8,
                len,
            })
        }

        #[cfg(not(any(target_os = "windows", unix)))]
        {
            let _ = (file, len);
            None
        }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            use std::ffi::c_void;
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const c_void);
                }
                if !self.mapping_handle.is_null() {
                    CloseHandle(self.mapping_handle);
                }
            }
        }
        #[cfg(unix)]
        {
            use std::ffi::c_void;
            unsafe extern "C" {
                fn munmap(addr: *mut c_void, length: usize) -> i32;
            }
            if !self.ptr.is_null() && self.len > 0 {
                unsafe {
                    munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }
}

struct ShardHandle {
    path: PathBuf,
    file: File,
    direct_file: Option<File>,
    file_size: u64,
    mmap: Option<MappedFile>,
}

/// Platform-native positioned GGUF file reader with hybrid zero-copy `mmap`, raw unbuffered
/// NVMe Direct I/O (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT` / `F_NOCACHE`), OS page-cache hinting,
/// and multi-shard support.
pub struct GgufFileReader {
    shards: Vec<ShardHandle>,
    total_size: u64,
    max_chunk_bytes: usize,
    direct_io_reads: AtomicU64,
    direct_io_bytes: AtomicU64,
}

impl GgufFileReader {
    /// Opens a GGUF file (and any sibling split shards) with OS hints tuned for `pattern`.
    pub fn open<P: AsRef<Path>>(path: P, pattern: AccessPattern) -> Result<Self> {
        Self::open_with_options(path, pattern, false, false)
    }

    /// Opens a GGUF file (and sibling split shards) with optional read-only OS memory mapping.
    pub fn open_with_mmap<P: AsRef<Path>>(
        path: P,
        pattern: AccessPattern,
        enable_mmap: bool,
    ) -> Result<Self> {
        Self::open_with_options(path, pattern, enable_mmap, false)
    }

    /// Opens a GGUF file (and sibling split shards) with explicit `mmap` and raw Direct NVMe I/O options.
    pub fn open_with_options<P: AsRef<Path>>(
        path: P,
        pattern: AccessPattern,
        enable_mmap: bool,
        enable_direct_io: bool,
    ) -> Result<Self> {
        let shard_paths = discover_gguf_shards(path.as_ref());
        Self::open_shards_with_options(&shard_paths, pattern, enable_mmap, enable_direct_io)
    }

    /// Opens an explicit ordered list of GGUF shard paths with OS hints tuned for `pattern`.
    pub fn open_shards<P: AsRef<Path>>(paths: &[P], pattern: AccessPattern) -> Result<Self> {
        Self::open_shards_with_options(paths, pattern, false, false)
    }

    /// Opens an explicit ordered list of GGUF shard paths with optional read-only OS memory mapping.
    pub fn open_shards_with_mmap<P: AsRef<Path>>(
        paths: &[P],
        pattern: AccessPattern,
        enable_mmap: bool,
    ) -> Result<Self> {
        Self::open_shards_with_options(paths, pattern, enable_mmap, false)
    }

    /// Opens an explicit ordered list of GGUF shard paths with explicit `mmap` and Direct I/O flags.
    pub fn open_shards_with_options<P: AsRef<Path>>(
        paths: &[P],
        pattern: AccessPattern,
        enable_mmap: bool,
        enable_direct_io: bool,
    ) -> Result<Self> {
        if paths.is_empty() {
            return Err(StreamError::InvalidConfig(
                "GgufFileReader::open_shards requires at least one shard path",
            ));
        }

        let hint = match pattern {
            AccessPattern::Sequential => IoHint::Sequential,
            AccessPattern::Random => IoHint::Random,
        };

        let mut shards = Vec::with_capacity(paths.len());
        let mut total_size = 0u64;
        for p in paths {
            let path_buf = p.as_ref().to_path_buf();
            let file = open_with_pattern(&path_buf, pattern)?;
            let file_size = file.metadata()?.len();
            advise_platform(&file, 0, file_size, hint);
            let mmap = if enable_mmap {
                MappedFile::try_map(&file, file_size)
            } else {
                None
            };
            let direct_file = if enable_direct_io && mmap.is_none() {
                try_open_direct_io(&path_buf, pattern)
            } else {
                None
            };
            total_size = total_size.saturating_add(file_size);
            shards.push(ShardHandle {
                path: path_buf,
                file,
                direct_file,
                file_size,
                mmap,
            });
        }

        Ok(Self {
            shards,
            total_size,
            max_chunk_bytes: DEFAULT_MAX_READ_CHUNK_BYTES,
            direct_io_reads: AtomicU64::new(0),
            direct_io_bytes: AtomicU64::new(0),
        })
    }

    /// Returns `true` when at least one shard is backed by raw unbuffered Direct NVMe I/O.
    #[inline]
    pub fn is_direct_io_active(&self) -> bool {
        !self.shards.is_empty() && self.shards.iter().any(|s| s.direct_file.is_some())
    }

    /// Returns `(direct_io_reads, direct_io_bytes)` served via raw unbuffered Direct NVMe I/O.
    #[inline]
    pub fn direct_io_stats(&self) -> (u64, u64) {
        (
            self.direct_io_reads.load(Ordering::Relaxed),
            self.direct_io_bytes.load(Ordering::Relaxed),
        )
    }

    /// Returns `true` if every shard is backed by a live read-only OS `mmap` view.
    #[inline]
    pub fn is_mmap_active(&self) -> bool {
        !self.shards.is_empty() && self.shards.iter().all(|s| s.mmap.is_some())
    }

    /// Returns a zero-copy byte slice for `tensor` directly from the OS page mapping when `mmap` is active.
    #[inline]
    pub fn mapped_tensor_slice(&self, tensor: &TensorInfo) -> Option<&[u8]> {
        let shard = self.shards.get(tensor.shard_index as usize)?;
        let map = shard.mmap.as_ref()?;
        let start = usize::try_from(tensor.abs_offset).ok()?;
        let len = usize::try_from(tensor.byte_size).ok()?;
        let end = start.checked_add(len)?;
        map.as_slice().get(start..end)
    }

    /// Sets the maximum byte length per individual OS read syscall (default: 4 MiB).
    pub fn with_max_chunk_bytes(mut self, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(StreamError::InvalidConfig(
                "max_chunk_bytes must be greater than zero",
            ));
        }
        self.max_chunk_bytes = bytes;
        Ok(self)
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.shards[0].path
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn file_size(&self) -> u64 {
        self.total_size
    }

    /// Reads exactly `dst.len()` bytes starting at absolute file `offset` from shard 0.
    ///
    /// Returns the number of underlying OS read syscalls performed.
    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize> {
        self.read_exact_at_shard(0, offset, dst)
    }

    /// Reads exactly `dst.len()` bytes starting at absolute file `offset` from `shard_index`.
    ///
    /// Returns the number of underlying OS read syscalls performed.
    pub fn read_exact_at_shard(
        &self,
        shard_index: u16,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<usize> {
        let total = dst.len();
        if total == 0 {
            return Ok(0);
        }
        let shard = self.shards.get(shard_index as usize).ok_or(
            StreamError::InvalidConfig("GGUF shard index out of bounds"),
        )?;
        let end = offset.saturating_add(total as u64);
        if end > shard.file_size {
            return Err(StreamError::TensorOutOfBounds {
                tensor: "<range>".to_owned(),
                offset,
                len: total as u64,
                file_size: shard.file_size,
            });
        }

        // Fast path: zero-syscall read directly from OS read-only virtual page mapping (`mmap`).
        if let Some(ref map) = shard.mmap
            && let (Ok(s), Ok(e)) = (usize::try_from(offset), usize::try_from(end))
            && let Some(src) = map.as_slice().get(s..e)
        {
            dst.copy_from_slice(src);
            return Ok(0);
        }

        // Raw unbuffered NVMe Direct I/O path (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT` / `F_NOCACHE`),
        // bypassing OS page cache on giant 125B–700B cold streams with transparent buffered fallback.
        if let Some(ref df) = shard.direct_file
            && let Some(syscalls) = self.try_read_direct_aligned(df, shard.file_size, offset, dst)
        {
            self.direct_io_reads
                .fetch_add(syscalls as u64, Ordering::Relaxed);
            self.direct_io_bytes
                .fetch_add(total as u64, Ordering::Relaxed);
            return Ok(syscalls);
        }

        let mut done = 0usize;
        let mut syscalls = 0usize;
        while done < total {
            let chunk_len = (total - done).min(self.max_chunk_bytes);
            let target = &mut dst[done..done + chunk_len];
            let cur_off = offset + done as u64;
            match read_at_platform(&shard.file, target, cur_off) {
                Ok(0) => {
                    return Err(StreamError::Io(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "unexpected EOF reading {} bytes at offset {} (shard {})",
                            chunk_len, cur_off, shard_index
                        ),
                    )));
                }
                Ok(n) => {
                    done += n;
                    syscalls += 1;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(StreamError::Io(e)),
            }
        }
        Ok(syscalls)
    }

    /// Executes 4 KiB sector-aligned positioned reads on `direct_file`, returning `None` so
    /// any unsupported sector boundary or OS quirk falls back cleanly to standard buffered I/O.
    fn try_read_direct_aligned(
        &self,
        direct_file: &File,
        file_size: u64,
        offset: u64,
        dst: &mut [u8],
    ) -> Option<usize> {
        let total = dst.len();
        let align = DIRECT_IO_SECTOR_ALIGN as u64;
        let aligned_start = offset & !(align - 1);
        let aligned_end = offset.saturating_add(total as u64).next_multiple_of(align);
        let max_aligned_chunk = self
            .max_chunk_bytes
            .max(DIRECT_IO_SECTOR_ALIGN)
            .next_multiple_of(DIRECT_IO_SECTOR_ALIGN);
        let total_aligned = usize::try_from(aligned_end.saturating_sub(aligned_start)).ok()?;
        let buf_cap = total_aligned.min(max_aligned_chunk);
        let mut scratch = AlignedBuffer::with_capacity_aligned(buf_cap, DIRECT_IO_SECTOR_ALIGN);
        scratch.resize_len(buf_cap);

        let mut cur_aligned_off = aligned_start;
        let mut copied = 0usize;
        let mut syscalls = 0usize;
        while copied < total {
            let remaining_aligned =
                usize::try_from(aligned_end.saturating_sub(cur_aligned_off)).ok()?;
            let req_len = remaining_aligned
                .min(buf_cap)
                .next_multiple_of(DIRECT_IO_SECTOR_ALIGN);
            let target_buf = &mut scratch.as_mut_slice()[..req_len];
            let n = match read_at_platform(direct_file, target_buf, cur_aligned_off) {
                Ok(n) if n > 0 => n,
                _ => return None,
            };
            syscalls += 1;
            // Short read before physical EOF is unexpected on raw I/O: bail cleanly to buffered path.
            if n < req_len && cur_aligned_off.saturating_add(n as u64) < file_size {
                return None;
            }
            let lead = usize::try_from(offset.saturating_add(copied as u64).saturating_sub(cur_aligned_off)).ok()?;
            if lead >= n {
                return None;
            }
            let avail = n - lead;
            let take = avail.min(total - copied);
            dst[copied..copied + take].copy_from_slice(&target_buf[lead..lead + take]);
            copied += take;
            cur_aligned_off = cur_aligned_off.saturating_add(n as u64);
        }
        Some(syscalls)
    }

    /// Reads a single tensor directly into `dst` (automatically routing to `tensor.shard_index`).
    pub fn read_tensor(&self, tensor: &TensorInfo, dst: &mut [u8]) -> Result<ReadMetrics> {
        let len = usize::try_from(tensor.byte_size)
            .map_err(|_| StreamError::InvalidConfig("tensor byte_size exceeds usize"))?;
        if dst.len() < len {
            return Err(StreamError::BufferTooSmall {
                required: len,
                capacity: dst.len(),
            });
        }
        let shard = self.shards.get(tensor.shard_index as usize).ok_or(
            StreamError::InvalidConfig("tensor shard_index out of bounds"),
        )?;
        if tensor.abs_end_offset() > shard.file_size {
            return Err(StreamError::TensorOutOfBounds {
                tensor: tensor.name.clone(),
                offset: tensor.abs_offset,
                len: tensor.byte_size,
                file_size: shard.file_size,
            });
        }

        let start = Instant::now();
        let syscalls = self.read_exact_at_shard(
            tensor.shard_index,
            tensor.abs_offset,
            &mut dst[..len],
        )?;
        Ok(ReadMetrics {
            bytes_read: tensor.byte_size,
            read_syscalls: syscalls,
            duration: start.elapsed(),
        })
    }

    /// Executes a [`LayerReadPlan`], populating `buf` with all coalesced spans across shards.
    pub fn execute_read_plan(
        &self,
        plan: &LayerReadPlan,
        buf: &mut AlignedBuffer,
    ) -> Result<ReadMetrics> {
        buf.resize_len(plan.total_buffer_bytes);
        let start = Instant::now();
        let mut bytes_read = 0u64;
        let mut read_syscalls = 0usize;

        let dest_all = buf.as_mut_slice();
        for span in &plan.spans {
            let slice = &mut dest_all[span.buf_offset..span.buf_offset + span.byte_len];
            let calls = self.read_exact_at_shard(span.shard_index, span.file_offset, slice)?;
            bytes_read = bytes_read.saturating_add(span.byte_len as u64);
            read_syscalls += calls;
        }

        Ok(ReadMetrics {
            bytes_read,
            read_syscalls,
            duration: start.elapsed(),
        })
    }

    /// Sends a best-effort OS page-cache advisory hint for `[offset .. offset + len)` on shard 0.
    ///
    /// Never fails; on platforms without `posix_fadvise` this is a safe no-op.
    pub fn advise(&self, offset: u64, len: u64, hint: IoHint) {
        self.advise_shard(0, offset, len, hint);
    }

    /// Sends a best-effort OS page-cache advisory hint for `[offset .. offset + len)` on `shard_index`.
    pub fn advise_shard(&self, shard_index: u16, offset: u64, len: u64, hint: IoHint) {
        if len == 0 {
            return;
        }
        if let Some(shard) = self.shards.get(shard_index as usize) {
            advise_platform(&shard.file, offset, len, hint);
        }
    }
}

#[cfg(windows)]
fn open_with_pattern(path: &Path, pattern: AccessPattern) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;

    let flag = match pattern {
        AccessPattern::Sequential => FILE_FLAG_SEQUENTIAL_SCAN,
        AccessPattern::Random => FILE_FLAG_RANDOM_ACCESS,
    };

    OpenOptions::new().read(true).custom_flags(flag).open(path)
}

#[cfg(windows)]
fn try_open_direct_io(path: &Path, pattern: AccessPattern) -> Option<File> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;

    let pflag = match pattern {
        AccessPattern::Sequential => FILE_FLAG_SEQUENTIAL_SCAN,
        AccessPattern::Random => FILE_FLAG_RANDOM_ACCESS,
    };
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | pflag)
        .open(path)
        .ok()
}

#[cfg(target_os = "linux")]
fn open_with_pattern(path: &Path, _pattern: AccessPattern) -> io::Result<File> {
    OpenOptions::new().read(true).open(path)
}

#[cfg(target_os = "linux")]
fn try_open_direct_io(path: &Path, _pattern: AccessPattern) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;

    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0x10000;
    #[cfg(any(target_arch = "powerpc", target_arch = "powerpc64"))]
    const O_DIRECT: i32 = 0x20000;
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )))]
    const O_DIRECT: i32 = 0x4000;

    OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)
        .ok()
}

#[cfg(target_os = "macos")]
fn open_with_pattern(path: &Path, _pattern: AccessPattern) -> io::Result<File> {
    OpenOptions::new().read(true).open(path)
}

#[cfg(target_os = "macos")]
fn try_open_direct_io(path: &Path, _pattern: AccessPattern) -> Option<File> {
    use std::os::unix::io::AsRawFd;

    const F_NOCACHE: i32 = 48;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }

    let file = OpenOptions::new().read(true).open(path).ok()?;
    let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
    if rc == -1 { None } else { Some(file) }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn open_with_pattern(path: &Path, _pattern: AccessPattern) -> io::Result<File> {
    OpenOptions::new().read(true).open(path)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn try_open_direct_io(_path: &Path, _pattern: AccessPattern) -> Option<File> {
    None
}

#[cfg(windows)]
fn read_at_platform(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(unix)]
fn read_at_platform(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(target_os = "linux")]
fn advise_platform(file: &File, offset: u64, len: u64, hint: IoHint) {
    use std::os::unix::io::AsRawFd;

    const POSIX_FADV_RANDOM: i32 = 1;
    const POSIX_FADV_SEQUENTIAL: i32 = 2;
    const POSIX_FADV_WILLNEED: i32 = 3;
    const POSIX_FADV_DONTNEED: i32 = 4;

    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    let advice = match hint {
        IoHint::WillNeed => POSIX_FADV_WILLNEED,
        IoHint::DontNeed => POSIX_FADV_DONTNEED,
        IoHint::Sequential => POSIX_FADV_SEQUENTIAL,
        IoHint::Random => POSIX_FADV_RANDOM,
    };

    if let (Ok(off), Ok(length)) = (i64::try_from(offset), i64::try_from(len)) {
        // SAFETY: `fd` is a valid open file descriptor borrowed for the duration of this call.
        let _ = unsafe { posix_fadvise(file.as_raw_fd(), off, length, advice) };
    }
}

#[cfg(target_os = "windows")]
fn advise_platform(_file: &File, _offset: u64, _len: u64, hint: IoHint) {
    // When evicting cold layer pages (`IoHint::DontNeed`), ask Windows to trim unused pages from
    // the current process working set (`SetProcessWorkingSetSizeEx` with `(usize::MAX, usize::MAX)`),
    // preventing multi-GiB model streams from bloating resident working-set RAM.
    if hint == IoHint::DontNeed {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetProcessWorkingSetSize(
                h_process: *mut std::ffi::c_void,
                dw_minimum_working_set_size: usize,
                dw_maximum_working_set_size: usize,
            ) -> i32;
        }
        unsafe {
            let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
        }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn advise_platform(_file: &File, _offset: u64, _len: u64, _hint: IoHint) {}
