use std::collections::HashMap;

/// Unique identifier for a single Mixture-of-Experts (MoE) expert tensor slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer_index: u32,
    pub expert_id: u32,
}

impl ExpertKey {
    #[inline]
    pub const fn new(layer_index: u32, expert_id: u32) -> Self {
        Self {
            layer_index,
            expert_id,
        }
    }
}

/// Residency tier of a Mixture-of-Experts slice across the 3-tier hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    /// Hot expert promoted to resident GPU VRAM cache.
    VramHot,
    /// Warm expert cached in system RAM.
    RamWarm,
    /// Cold expert residing only on NVMe SSD until activated.
    NvmeCold,
}

/// Public view of a cached expert entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCacheEntry {
    pub key: ExpertKey,
    pub byte_size: u64,
    pub tier: ExpertTier,
    pub pinned: bool,
    pub access_count: u64,
    pub last_access_tick: u64,
}

/// Result returned when admitting a new expert weight slice into [`MoeExpertCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmitOutcome {
    /// True if the expert was admitted (or already resident); false if it exceeds available unpinned budget.
    pub admitted: bool,
    /// Experts evicted in LRU order to make room for this admission.
    pub evicted: Vec<ExpertKey>,
}

/// Utilization and hit-rate telemetry for [`MoeExpertCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoeCacheStats {
    pub capacity_bytes: u64,
    pub used_bytes: u64,
    pub pinned_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_entry_count: usize,
    pub entry_count: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl MoeCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone)]
struct LruNode {
    entry: ExpertCacheEntry,
    prev: Option<usize>,
    next: Option<usize>,
    alive: bool,
}

/// Byte-budgeted O(1) LRU cache tailored for Mixture-of-Experts (MoE) expert weights.
///
/// Tracks which `(layer_index, expert_id)` weights stay warm in RAM/VRAM while
/// automatically evicting cold experts to stay strictly within `capacity_bytes`.
#[derive(Debug, Clone)]
pub struct MoeExpertCache {
    capacity_bytes: u64,
    used_bytes: u64,
    pinned_bytes: u64,
    vram_budget_bytes: u64,
    vram_used_bytes: u64,
    vram_entry_count: usize,
    nodes: Vec<LruNode>,
    free_indices: Vec<usize>,
    index: HashMap<ExpertKey, usize>,
    /// Most recently used node index.
    head: Option<usize>,
    /// Least recently used node index.
    tail: Option<usize>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl MoeExpertCache {
    /// Creates an empty MoE expert cache bounded to `capacity_bytes` of RAM.
    pub fn new(capacity_bytes: u64) -> Self {
        Self::with_vram_budget(capacity_bytes, 0)
    }

    /// Creates an empty 3-tier MoE expert cache with `capacity_bytes` RAM and `vram_budget_bytes` hot VRAM.
    pub fn with_vram_budget(capacity_bytes: u64, vram_budget_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            pinned_bytes: 0,
            vram_budget_bytes,
            vram_used_bytes: 0,
            vram_entry_count: 0,
            nodes: Vec::new(),
            free_indices: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.index.contains_key(&key)
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    /// Looks up `key`, promoting it to MRU on hit and updating hit/miss telemetry.
    pub fn get(&mut self, key: ExpertKey) -> Option<ExpertCacheEntry> {
        let Some(&node_idx) = self.index.get(&key) else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };
        let now = self.next_tick();
        self.hits = self.hits.saturating_add(1);
        self.nodes[node_idx].entry.access_count =
            self.nodes[node_idx].entry.access_count.saturating_add(1);
        self.nodes[node_idx].entry.last_access_tick = now;
        self.move_to_front(node_idx);
        Some(self.nodes[node_idx].entry)
    }

    /// Admits `key` with `byte_size`, evicting least-recently-used unpinned entries if required.
    ///
    /// If `byte_size` cannot fit without evicting pinned entries (or exceeds `capacity_bytes`),
    /// no entries are evicted and `AdmitOutcome { admitted: false, evicted: [] }` is returned.
    pub fn admit(&mut self, key: ExpertKey, byte_size: u64) -> AdmitOutcome {
        if let Some(&existing_idx) = self.index.get(&key) {
            let now = self.next_tick();
            self.nodes[existing_idx].entry.access_count =
                self.nodes[existing_idx].entry.access_count.saturating_add(1);
            self.nodes[existing_idx].entry.last_access_tick = now;
            self.move_to_front(existing_idx);
            return AdmitOutcome {
                admitted: true,
                evicted: Vec::new(),
            };
        }

        let max_evictable = self.capacity_bytes.saturating_sub(self.pinned_bytes);
        if byte_size > max_evictable {
            return AdmitOutcome {
                admitted: false,
                evicted: Vec::new(),
            };
        }

        let mut evicted = Vec::new();
        while self.used_bytes.saturating_add(byte_size) > self.capacity_bytes {
            let Some(victim_idx) = self.find_lru_unpinned() else {
                // Defensive guard; `byte_size <= max_evictable` prevents reaching here.
                return AdmitOutcome {
                    admitted: false,
                    evicted,
                };
            };
            let victim_key = self.remove_node(victim_idx);
            self.evictions = self.evictions.saturating_add(1);
            evicted.push(victim_key);
        }

        let now = self.next_tick();
        let entry = ExpertCacheEntry {
            key,
            byte_size,
            tier: ExpertTier::RamWarm,
            pinned: false,
            access_count: 1,
            last_access_tick: now,
        };
        let node_idx = self.alloc_node(entry);
        self.attach_front(node_idx);
        self.index.insert(key, node_idx);
        self.used_bytes = self.used_bytes.saturating_add(byte_size);

        AdmitOutcome {
            admitted: true,
            evicted,
        }
    }

    /// Pins a cached expert (e.g., an active expert currently in compute or a hot shared expert)
    /// so it cannot be evicted until unpinned.
    pub fn pin(&mut self, key: ExpertKey) -> bool {
        let Some(&node_idx) = self.index.get(&key) else {
            return false;
        };
        if !self.nodes[node_idx].entry.pinned {
            self.nodes[node_idx].entry.pinned = true;
            self.pinned_bytes = self
                .pinned_bytes
                .saturating_add(self.nodes[node_idx].entry.byte_size);
        }
        true
    }

    /// Unpins a previously pinned expert, allowing LRU eviction when memory pressure rises.
    pub fn unpin(&mut self, key: ExpertKey) -> bool {
        let Some(&node_idx) = self.index.get(&key) else {
            return false;
        };
        if self.nodes[node_idx].entry.pinned {
            self.nodes[node_idx].entry.pinned = false;
            self.pinned_bytes = self
                .pinned_bytes
                .saturating_sub(self.nodes[node_idx].entry.byte_size);
        }
        true
    }

    /// Explicitly removes an expert from the cache.
    pub fn remove(&mut self, key: ExpertKey) -> bool {
        let Some(&node_idx) = self.index.get(&key) else {
            return false;
        };
        self.remove_node(node_idx);
        true
    }

    /// Returns up to `k` hottest cached experts ordered by `(access_count desc, last_access_tick desc)`.
    pub fn top_hot_experts(&self, k: usize) -> Vec<ExpertCacheEntry> {
        let mut entries: Vec<ExpertCacheEntry> = self
            .nodes
            .iter()
            .filter(|n| n.alive)
            .map(|n| n.entry)
            .collect();
        entries.sort_by(|a, b| {
            b.access_count
                .cmp(&a.access_count)
                .then_with(|| b.last_access_tick.cmp(&a.last_access_tick))
                .then_with(|| a.key.cmp(&b.key))
        });
        entries.truncate(k);
        entries
    }

    /// Demotes least-hot `VramHot` experts back to `RamWarm` until at least `needed_bytes`
    /// of VRAM budget is available, returning the demoted keys.
    pub fn demote_cold_vram_experts(&mut self, needed_bytes: u64) -> Vec<ExpertKey> {
        let mut demoted = Vec::new();
        if self.vram_used_bytes.saturating_add(needed_bytes) <= self.vram_budget_bytes {
            return demoted;
        }
        let mut candidates: Vec<(usize, ExpertCacheEntry)> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive && n.entry.tier == ExpertTier::VramHot)
            .map(|(i, n)| (i, n.entry))
            .collect();
        // Coldest first (lowest access_count, oldest last_access_tick).
        candidates.sort_by(|(_, a), (_, b)| {
            a.access_count
                .cmp(&b.access_count)
                .then_with(|| a.last_access_tick.cmp(&b.last_access_tick))
                .then_with(|| a.key.cmp(&b.key))
        });

        for (idx, entry) in candidates {
            if self.vram_used_bytes.saturating_add(needed_bytes) <= self.vram_budget_bytes {
                break;
            }
            self.nodes[idx].entry.tier = ExpertTier::RamWarm;
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(entry.byte_size);
            self.vram_entry_count = self.vram_entry_count.saturating_sub(1);
            demoted.push(entry.key);
        }
        demoted
    }

    /// Promotes the hottest resident `RamWarm` experts (`access_count >= min_access_count`)
    /// into [`ExpertTier::VramHot`] within `vram_budget_bytes`, displacing colder VRAM entries
    /// back to `RamWarm` if needed. Returns the current list of `VramHot` expert keys.
    pub fn promote_hot_experts(&mut self, min_access_count: u64) -> Vec<ExpertKey> {
        if self.vram_budget_bytes == 0 {
            return Vec::new();
        }
        let min_hits = min_access_count.max(1);
        let mut ranked: Vec<(usize, ExpertCacheEntry)> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive)
            .map(|(i, n)| (i, n.entry))
            .collect();
        ranked.sort_by(|(_, a), (_, b)| {
            b.access_count
                .cmp(&a.access_count)
                .then_with(|| b.last_access_tick.cmp(&a.last_access_tick))
                .then_with(|| a.key.cmp(&b.key))
        });

        for (idx, entry) in ranked {
            if entry.tier == ExpertTier::VramHot || entry.access_count < min_hits {
                continue;
            }
            if entry.byte_size > self.vram_budget_bytes {
                continue;
            }
            if self.vram_used_bytes.saturating_add(entry.byte_size) > self.vram_budget_bytes {
                // Only displace strictly colder VRAM entries.
                let has_colder = self.nodes.iter().any(|n| {
                    n.alive
                        && n.entry.tier == ExpertTier::VramHot
                        && (n.entry.access_count, n.entry.last_access_tick)
                            < (entry.access_count, entry.last_access_tick)
                });
                if !has_colder {
                    continue;
                }
                self.demote_cold_vram_experts(entry.byte_size);
            }
            if self.vram_used_bytes.saturating_add(entry.byte_size) <= self.vram_budget_bytes {
                self.nodes[idx].entry.tier = ExpertTier::VramHot;
                self.vram_used_bytes = self.vram_used_bytes.saturating_add(entry.byte_size);
                self.vram_entry_count = self.vram_entry_count.saturating_add(1);
            }
        }

        self.vram_hot_keys()
    }

    /// Returns all expert keys currently in [`ExpertTier::VramHot`].
    pub fn vram_hot_keys(&self) -> Vec<ExpertKey> {
        self.nodes
            .iter()
            .filter(|n| n.alive && n.entry.tier == ExpertTier::VramHot)
            .map(|n| n.entry.key)
            .collect()
    }

    /// Returns current capacity, usage, and hit/miss statistics.
    pub fn stats(&self) -> MoeCacheStats {
        MoeCacheStats {
            capacity_bytes: self.capacity_bytes,
            used_bytes: self.used_bytes,
            pinned_bytes: self.pinned_bytes,
            vram_budget_bytes: self.vram_budget_bytes,
            vram_used_bytes: self.vram_used_bytes,
            vram_entry_count: self.vram_entry_count,
            entry_count: self.index.len(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    fn alloc_node(&mut self, entry: ExpertCacheEntry) -> usize {
        if let Some(idx) = self.free_indices.pop() {
            self.nodes[idx] = LruNode {
                entry,
                prev: None,
                next: None,
                alive: true,
            };
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(LruNode {
                entry,
                prev: None,
                next: None,
                alive: true,
            });
            idx
        }
    }

    fn find_lru_unpinned(&self) -> Option<usize> {
        let mut cur = self.tail;
        while let Some(idx) = cur {
            if !self.nodes[idx].entry.pinned {
                return Some(idx);
            }
            cur = self.nodes[idx].prev;
        }
        None
    }

    fn detach(&mut self, idx: usize) {
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;

        if let Some(p) = prev {
            self.nodes[p].next = next;
        } else {
            self.head = next;
        }

        if let Some(n) = next {
            self.nodes[n].prev = prev;
        } else {
            self.tail = prev;
        }

        self.nodes[idx].prev = None;
        self.nodes[idx].next = None;
    }

    fn attach_front(&mut self, idx: usize) {
        self.nodes[idx].prev = None;
        self.nodes[idx].next = self.head;

        if let Some(old_head) = self.head {
            self.nodes[old_head].prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        self.detach(idx);
        self.attach_front(idx);
    }

    fn remove_node(&mut self, idx: usize) -> ExpertKey {
        self.detach(idx);
        let entry = self.nodes[idx].entry;
        self.nodes[idx].alive = false;
        self.index.remove(&entry.key);
        self.used_bytes = self.used_bytes.saturating_sub(entry.byte_size);
        if entry.tier == ExpertTier::VramHot {
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(entry.byte_size);
            self.vram_entry_count = self.vram_entry_count.saturating_sub(1);
        }
        if entry.pinned {
            self.pinned_bytes = self.pinned_bytes.saturating_sub(entry.byte_size);
        }
        self.free_indices.push(idx);
        entry.key
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotes_hot_experts_to_vram_within_budget_and_demotes_colder_entries() {
        let mut cache = MoeExpertCache::with_vram_budget(1024, 200);
        let e0 = ExpertKey::new(0, 0);
        let e1 = ExpertKey::new(0, 1);
        let e2 = ExpertKey::new(0, 2);

        cache.admit(e0, 100);
        cache.admit(e1, 100);
        cache.admit(e2, 100);

        cache.get(e0);
        cache.get(e1);
        let hot = cache.promote_hot_experts(2);
        assert_eq!(hot.len(), 2);
        assert!(hot.contains(&e0));
        assert!(hot.contains(&e1));
        assert_eq!(cache.stats().vram_used_bytes, 200);

        // Now e2 becomes much hotter than e0/e1 and should displace the coldest VRAM expert.
        for _ in 0..4 {
            cache.get(e2);
        }
        let hot_after = cache.promote_hot_experts(2);
        assert_eq!(hot_after.len(), 2);
        assert!(hot_after.contains(&e2));
        assert!(hot_after.contains(&e1));
        assert!(!hot_after.contains(&e0));
        assert_eq!(cache.stats().vram_used_bytes, 200);
    }
}
