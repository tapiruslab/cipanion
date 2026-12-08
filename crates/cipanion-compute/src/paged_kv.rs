//! Physical Block-Table Paged KV-Cache Manager with Copy-on-Write (CoW) Prefix Sharing.
//!
//! Manages physical GPU VRAM KV blocks of `KV_PAGE_TOKENS` (`16`) tokens each, decoupling
//! logical token positions from physical VRAM storage so multiple concurrent requests can:
//! 1. Share identical 16-token prefix blocks with zero VRAM duplication (`ref_count > 1`).
//! 2. Grow incrementally without static upfront `max_seq_len` slot reservations.
//! 3. Perform Copy-on-Write (`CowCopyOp`) only if a sequence appends into an unaligned shared block.
//! 4. Reclaim completed sequence blocks into an LRU prefix pool before eviction.

use std::collections::{HashMap, VecDeque};

use crate::error::{ComputeError, Result};
use crate::kv_cache::KV_PAGE_TOKENS;

/// Physical VRAM copy required when writing into a shared Copy-on-Write block (`ref_count > 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CowCopyOp {
    pub src_block: u32,
    pub dst_block: u32,
}

/// Result of allocating/reserving blocks for an incoming sequence prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedSequenceAlloc {
    pub block_table: Vec<u32>,
    /// Number of complete leading prompt tokens satisfied directly by cached physical blocks.
    pub cached_prefix_tokens: usize,
    /// Trailing tokens of the matched prefix if a partial unaligned tail block was shared via CoW.
    pub cow_copies: Vec<CowCopyOp>,
}

#[derive(Debug, Clone)]
struct PhysicalBlockMeta {
    ref_count: u32,
    prefix_hash: Option<u64>,
    last_used_tick: u64,
}

#[derive(Debug, Clone)]
struct SequenceState {
    blocks: Vec<u32>,
    block_hashes: Vec<Option<u64>>,
    token_len: usize,
}

/// Physical block allocator and CoW prefix cache for GPU-resident PagedAttention.
pub struct PagedKvBlockManager {
    num_blocks: usize,
    meta: Vec<PhysicalBlockMeta>,
    free_list: VecDeque<u32>,
    /// Maps chained prefix hash (16-token chunk + parent hash) -> physical block ID.
    prefix_table: HashMap<u64, u32>,
    sequences: HashMap<u64, SequenceState>,
    tick: u64,
    prefix_cache_hits: u64,
}

impl PagedKvBlockManager {
    /// Creates a physical block manager over `0..num_blocks` VRAM pages of `KV_PAGE_TOKENS` tokens.
    pub fn new(num_blocks: usize) -> Self {
        let mut meta = Vec::with_capacity(num_blocks);
        let mut free_list = VecDeque::with_capacity(num_blocks);
        for id in 0..num_blocks {
            meta.push(PhysicalBlockMeta {
                ref_count: 0,
                prefix_hash: None,
                last_used_tick: 0,
            });
            free_list.push_back(id as u32);
        }
        Self {
            num_blocks,
            meta,
            free_list,
            prefix_table: HashMap::new(),
            sequences: HashMap::new(),
            tick: 1,
            prefix_cache_hits: 0,
        }
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    #[inline]
    pub fn free_blocks(&self) -> usize {
        let evictable = self
            .meta
            .iter()
            .filter(|m| m.ref_count == 0 && m.prefix_hash.is_some())
            .count();
        self.free_list.len() + evictable
    }

    #[inline]
    pub fn used_blocks(&self) -> usize {
        self.meta.iter().filter(|m| m.ref_count > 0).count()
    }

    #[inline]
    pub fn cached_prefix_blocks(&self) -> usize {
        self.prefix_table.len()
    }

    #[inline]
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits
    }

    #[inline]
    pub fn block_table(&self, seq_id: u64) -> Option<&[u32]> {
        self.sequences.get(&seq_id).map(|s| s.blocks.as_slice())
    }

    /// Chained 64-bit FNV-1a hash over one full `KV_PAGE_TOKENS` (16-token) chunk and parent hash.
    #[inline]
    pub fn hash_block(parent_hash: u64, tokens_16: &[u32; KV_PAGE_TOKENS]) -> u64 {
        let mut h = if parent_hash == 0 {
            0xcbf29ce484222325u64
        } else {
            parent_hash ^ 0x9e3779b97f4a7c15u64
        };
        for &tok in tokens_16 {
            for b in tok.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3u64);
            }
        }
        if h == 0 { 1 } else { h }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn alloc_physical_block(&mut self) -> Result<u32> {
        if let Some(id) = self.free_list.pop_front() {
            let tick = self.next_tick();
            let slot = &mut self.meta[id as usize];
            if let Some(old_h) = slot.prefix_hash.take() {
                self.prefix_table.remove(&old_h);
            }
            slot.ref_count = 1;
            slot.last_used_tick = tick;
            return Ok(id);
        }

        // Evict oldest zero-refcount cached prefix block (LRU).
        let mut best_id: Option<usize> = None;
        let mut best_tick = u64::MAX;
        for (idx, m) in self.meta.iter().enumerate() {
            if m.ref_count == 0 && m.last_used_tick < best_tick {
                best_tick = m.last_used_tick;
                best_id = Some(idx);
            }
        }

        let Some(victim) = best_id else {
            return Err(ComputeError::InvalidConfig(
                "PagedKvBlockManager out of physical VRAM KV blocks",
            ));
        };
        let tick = self.next_tick();
        let slot = &mut self.meta[victim];
        if let Some(old_h) = slot.prefix_hash.take() {
            self.prefix_table.remove(&old_h);
        }
        slot.ref_count = 1;
        slot.last_used_tick = tick;
        Ok(victim as u32)
    }

    /// Allocates logical blocks for `seq_id`, reusing all cached 16-token prefix blocks with zero copy.
    ///
    /// Note: Leaves at least the final token uncached so autoregressive decode/sampling always runs
    /// at least one forward pass if callers need logits for the next token, while still sharing
    /// every complete 16-token block strictly before the end of the prompt.
    pub fn allocate_sequence(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[u32],
    ) -> Result<PagedSequenceAlloc> {
        if self.sequences.contains_key(&seq_id) {
            self.free_sequence(seq_id);
        }
        if self.num_blocks == 0 || prompt_tokens.is_empty() {
            return Err(ComputeError::InvalidConfig(
                "allocate_sequence requires non-empty prompt and > 0 blocks",
            ));
        }

        let needed_blocks = prompt_tokens.len().div_ceil(KV_PAGE_TOKENS);
        let full_blocks = prompt_tokens.len().saturating_sub(1) / KV_PAGE_TOKENS;

        let mut blocks = Vec::with_capacity(needed_blocks);
        let mut block_hashes = Vec::with_capacity(needed_blocks);
        let mut parent_hash = 0u64;
        let mut matched_full = 0usize;

        // 1. Match prefix blocks against `prefix_table`.
        for b_idx in 0..full_blocks {
            let start = b_idx * KV_PAGE_TOKENS;
            let chunk: &[u32; KV_PAGE_TOKENS] = prompt_tokens[start..start + KV_PAGE_TOKENS]
                .try_into()
                .expect("chunk length is KV_PAGE_TOKENS");
            let h = Self::hash_block(parent_hash, chunk);
            if let Some(&phys_id) = self.prefix_table.get(&h) {
                let tick = self.next_tick();
                let m = &mut self.meta[phys_id as usize];
                m.ref_count = m.ref_count.saturating_add(1);
                m.last_used_tick = tick;
                self.prefix_cache_hits += 1;
                blocks.push(phys_id);
                block_hashes.push(Some(h));
                parent_hash = h;
                matched_full += 1;
            } else {
                break;
            }
        }

        // 2. Allocate physical blocks for remaining uncached tail.
        let uncached_blocks = needed_blocks - matched_full;
        for _ in 0..uncached_blocks {
            match self.alloc_physical_block() {
                Ok(id) => {
                    blocks.push(id);
                    block_hashes.push(None);
                }
                Err(e) => {
                    // Roll back partial allocations for this sequence cleanly.
                    self.sequences.insert(
                        seq_id,
                        SequenceState {
                            blocks,
                            block_hashes,
                            token_len: 0,
                        },
                    );
                    self.free_sequence(seq_id);
                    return Err(e);
                }
            }
        }

        // Register complete uncached full prompt blocks right away (tail block stays mutable until filled).
        for b_idx in matched_full..full_blocks {
            let start = b_idx * KV_PAGE_TOKENS;
            let chunk: &[u32; KV_PAGE_TOKENS] = prompt_tokens[start..start + KV_PAGE_TOKENS]
                .try_into()
                .expect("chunk length is KV_PAGE_TOKENS");
            let h = Self::hash_block(parent_hash, chunk);
            let phys_id = blocks[b_idx];
            if !self.prefix_table.contains_key(&h) {
                self.meta[phys_id as usize].prefix_hash = Some(h);
                self.prefix_table.insert(h, phys_id);
            }
            block_hashes[b_idx] = Some(h);
            parent_hash = h;
        }

        self.sequences.insert(
            seq_id,
            SequenceState {
                blocks: blocks.clone(),
                block_hashes,
                token_len: prompt_tokens.len(),
            },
        );

        Ok(PagedSequenceAlloc {
            block_table: blocks,
            cached_prefix_tokens: matched_full * KV_PAGE_TOKENS,
            cow_copies: Vec::new(),
        })
    }

    /// Ensures `seq_id` has writable capacity at `logical_pos`, returning any CoW copy operation
    /// needed if `logical_pos` writes into a previously shared physical block (`ref_count > 1`).
    pub fn ensure_capacity_for_pos(
        &mut self,
        seq_id: u64,
        logical_pos: usize,
    ) -> Result<Option<CowCopyOp>> {
        let logical_blk = logical_pos / KV_PAGE_TOKENS;
        if !self.sequences.contains_key(&seq_id) {
            return Err(ComputeError::InvalidConfig("unknown seq_id in PagedKvBlockManager"));
        }

        // Grow block table if appending crosses into a new page.
        while self.sequences[&seq_id].blocks.len() <= logical_blk {
            let new_phys = self.alloc_physical_block()?;
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            seq.blocks.push(new_phys);
            seq.block_hashes.push(None);
        }

        let cur_phys = self.sequences[&seq_id].blocks[logical_blk];
        let tick = self.next_tick();
        self.meta[cur_phys as usize].last_used_tick = tick;

        let mut cow_op = None;
        if self.meta[cur_phys as usize].ref_count > 1 {
            // Shared block: Copy-on-Write into a private physical page before mutating.
            let dst_phys = self.alloc_physical_block()?;
            self.meta[cur_phys as usize].ref_count -= 1;
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            seq.blocks[logical_blk] = dst_phys;
            seq.block_hashes[logical_blk] = None;
            cow_op = Some(CowCopyOp {
                src_block: cur_phys,
                dst_block: dst_phys,
            });
        } else if self.sequences[&seq_id].block_hashes[logical_blk].is_some()
            && self.meta[cur_phys as usize].prefix_hash.is_some()
        {
            // Mutating a cached private block invalidates its old hash entry.
            if let Some(old_h) = self.meta[cur_phys as usize].prefix_hash.take() {
                self.prefix_table.remove(&old_h);
            }
            self.sequences.get_mut(&seq_id).unwrap().block_hashes[logical_blk] = None;
        }

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        if logical_pos + 1 > seq.token_len {
            seq.token_len = logical_pos + 1;
        }
        Ok(cow_op)
    }

    /// Registers a newly completed 16-token block into the shared prefix cache and returns its hash.
    pub fn register_completed_block(
        &mut self,
        seq_id: u64,
        logical_block_idx: usize,
        tokens_16: &[u32; KV_PAGE_TOKENS],
        parent_hash: u64,
    ) -> u64 {
        let h = Self::hash_block(parent_hash, tokens_16);
        let Some(seq) = self.sequences.get_mut(&seq_id) else {
            return h;
        };
        let Some(&phys_id) = seq.blocks.get(logical_block_idx) else {
            return h;
        };
        if self.prefix_table.contains_key(&h) {
            return h;
        }
        if self.meta[phys_id as usize].ref_count == 1 {
            self.meta[phys_id as usize].prefix_hash = Some(h);
            self.prefix_table.insert(h, phys_id);
            seq.block_hashes[logical_block_idx] = Some(h);
        }
        h
    }

    /// Releases all block references held by `seq_id`.
    /// Unhashed blocks return immediately to `free_list`; hashed prefix blocks enter LRU eviction pool.
    pub fn free_sequence(&mut self, seq_id: u64) {
        let Some(seq) = self.sequences.remove(&seq_id) else {
            return;
        };
        let tick = self.next_tick();
        for phys_id in seq.blocks {
            let m = &mut self.meta[phys_id as usize];
            if m.ref_count > 0 {
                m.ref_count -= 1;
                m.last_used_tick = tick;
                if m.ref_count == 0 && m.prefix_hash.is_none() {
                    self.free_list.push_back(phys_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_prefix_blocks_zero_copy_and_performs_cow_on_write() {
        let mut mgr = PagedKvBlockManager::new(16);
        let mut p1: Vec<u32> = (1..=35).collect(); // 3 blocks (32 cached tokens + 3 tail tokens)
        let mut p2: Vec<u32> = (1..=32).collect();
        p2.extend_from_slice(&[99, 100, 101]);

        let a1 = mgr.allocate_sequence(1, &p1).unwrap();
        assert_eq!(a1.block_table.len(), 3);
        assert_eq!(a1.cached_prefix_tokens, 0);

        let a2 = mgr.allocate_sequence(2, &p2).unwrap();
        assert_eq!(a2.block_table.len(), 3);
        assert_eq!(a2.cached_prefix_tokens, 32);
        // Leading 2 physical blocks must be strictly identical physical IDs (zero-copy sharing)!
        assert_eq!(a2.block_table[0], a1.block_table[0]);
        assert_eq!(a2.block_table[1], a1.block_table[1]);
        assert_ne!(a2.block_table[2], a1.block_table[2]);
        assert_eq!(mgr.prefix_cache_hits(), 2);

        // CoW test: writing into shared block 0 must fork to a fresh block for seq 2 while seq 1 keeps old!
        let cow = mgr.ensure_capacity_for_pos(2, 5).unwrap().unwrap();
        assert_eq!(cow.src_block, a1.block_table[0]);
        assert_ne!(cow.dst_block, cow.src_block);
        assert_eq!(mgr.block_table(2).unwrap()[0], cow.dst_block);
        assert_eq!(mgr.block_table(1).unwrap()[0], a1.block_table[0]);

        // Growing decode past block 2 allocates a fresh block on demand.
        assert!(mgr.ensure_capacity_for_pos(1, 48).unwrap().is_none());
        assert_eq!(mgr.block_table(1).unwrap().len(), 4);

        mgr.free_sequence(1);
        mgr.free_sequence(2);
        assert_eq!(mgr.used_blocks(), 0);
        // All 16 blocks remain available (either directly free or zero-ref prefix evictable).
        assert_eq!(mgr.free_blocks(), 16);
        p1.clear();
    }

    #[test]
    fn evicts_lru_prefix_blocks_cleanly_under_pressure() {
        let mut mgr = PagedKvBlockManager::new(4);
        let p1: Vec<u32> = (10..28).collect(); // 18 tokens -> 2 blocks
        mgr.allocate_sequence(1, &p1).unwrap();
        mgr.free_sequence(1);
        assert_eq!(mgr.cached_prefix_blocks(), 1);
        assert_eq!(mgr.free_blocks(), 4);

        // Request requiring all 4 physical blocks must evict the zero-refcount cached prefix block cleanly!
        let p2: Vec<u32> = (100..150).collect(); // 50 tokens -> 4 blocks
        let a2 = mgr.allocate_sequence(2, &p2).unwrap();
        assert_eq!(a2.block_table.len(), 4);
        assert_eq!(mgr.free_blocks(), 0);
        assert_eq!(mgr.cached_prefix_blocks(), 3);

        mgr.free_sequence(2);
        assert_eq!(mgr.free_blocks(), 4);
    }
}
