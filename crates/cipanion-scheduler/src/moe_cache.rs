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

/// Public view of a cached expert entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCacheEntry {
    pub key: ExpertKey,
    pub byte_size: u64,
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
    /// Creates an empty MoE expert cache bounded to `capacity_bytes`.
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            pinned_bytes: 0,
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

    /// Returns current capacity, usage, and hit/miss statistics.
    pub fn stats(&self) -> MoeCacheStats {
        MoeCacheStats {
            capacity_bytes: self.capacity_bytes,
            used_bytes: self.used_bytes,
            pinned_bytes: self.pinned_bytes,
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
        if entry.pinned {
            self.pinned_bytes = self.pinned_bytes.saturating_sub(entry.byte_size);
        }
        self.free_indices.push(idx);
        entry.key
    }
}
