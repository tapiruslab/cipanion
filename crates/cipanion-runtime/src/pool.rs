//! Multi-Model Resident Pool (`MAX_LOADED_MODELS`) & Parallel Request Slot Scheduler (`NUM_PARALLEL`).
//!
//! Solves two key enterprise serving bottlenecks:
//! 1. **Multi-Model Co-Residency**: keeps up to `max_loaded_models` (default 2, e.g., primary chat LLM
//!    and dedicated embedding model, or two LLMs) resident in memory simultaneously with per-model
//!    mutex granularity so requests targeting different models run concurrently without evicting each other.
//! 2. **Parallel Slot Coordination**: tracks active inference slots up to `num_parallel` (default 4)
//!    and exposes continuous-batching metrics for `/api/ps`, `/api/status`, and Prometheus `/metrics`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::session::CipanionRuntime;

/// Summary of one resident model in [`MultiModelPool`], used by `/api/ps` and `/api/status`.
#[derive(Debug, Clone)]
pub struct LoadedModelSummary {
    pub model_id: String,
    pub path: Option<PathBuf>,
    pub last_used_ms: u64,
    pub total_requests: u64,
    pub is_primary: bool,
    pub busy: bool,
}

/// Pool telemetry snapshot.
#[derive(Debug, Clone, Copy, Default)]
pub struct PoolTelemetry {
    pub max_loaded_models: usize,
    pub loaded_models: usize,
    pub num_parallel: usize,
    pub active_slots: usize,
    pub total_evictions: u64,
}

struct PooledModelEntry {
    model_id: String,
    path: Option<PathBuf>,
    runtime: Arc<Mutex<CipanionRuntime>>,
    last_used_ms: AtomicU64,
    total_requests: AtomicU64,
}

/// Thread-safe LRU pool holding up to `max_loaded_models` resident [`CipanionRuntime`] instances.
///
/// Each resident model owns its own `Arc<Mutex<CipanionRuntime>>`, so concurrent requests to
/// distinct models (e.g. `/v1/chat/completions` on an LLM and `/v1/embeddings` on an embedding
/// model) execute in parallel without contending on a global runtime lock.
pub struct MultiModelPool {
    max_loaded_models: usize,
    num_parallel: usize,
    entries: Mutex<HashMap<String, Arc<PooledModelEntry>>>,
    primary_id: Mutex<Option<String>>,
    active_slots: AtomicUsize,
    evictions: AtomicU64,
}

impl MultiModelPool {
    pub fn new(max_loaded_models: usize, num_parallel: usize) -> Self {
        Self {
            max_loaded_models: max_loaded_models.clamp(1, 32),
            num_parallel: num_parallel.clamp(1, 64),
            entries: Mutex::new(HashMap::new()),
            primary_id: Mutex::new(None),
            active_slots: AtomicUsize::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub fn from_env() -> Self {
        let max_models = std::env::var("CIPANION_MAX_LOADED_MODELS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2);
        let num_parallel = std::env::var("CIPANION_NUM_PARALLEL")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4);
        Self::new(max_models, num_parallel)
    }

    pub fn max_loaded_models(&self) -> usize {
        self.max_loaded_models
    }

    pub fn num_parallel(&self) -> usize {
        self.num_parallel
    }

    /// Registers or replaces a loaded model in the pool, evicting the least-recently-used
    /// idle model if capacity (`max_loaded_models`) is exceeded.
    pub fn insert(&self, runtime: CipanionRuntime, path: Option<PathBuf>, make_primary: bool) -> String {
        let model_id = runtime.model_id().to_owned();
        let key = path
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map(normalize_model_key)
            .filter(|k| !k.is_empty())
            .unwrap_or_else(|| normalize_model_key(&model_id));
        let now = now_ms();
        let entry = Arc::new(PooledModelEntry {
            model_id: model_id.clone(),
            path,
            runtime: Arc::new(Mutex::new(runtime)),
            last_used_ms: AtomicU64::new(now),
            total_requests: AtomicU64::new(0),
        });

        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(key.clone(), entry);

        if make_primary {
            let mut prim = self.primary_id.lock().unwrap_or_else(|e| e.into_inner());
            *prim = Some(key.clone());
        } else {
            let mut prim = self.primary_id.lock().unwrap_or_else(|e| e.into_inner());
            if prim.is_none() {
                *prim = Some(key.clone());
            }
        }

        // Evict LRU idle entries if over capacity.
        while map.len() > self.max_loaded_models {
            let victim = map
                .iter()
                .filter(|(k, v)| {
                    *k != &key && v.runtime.try_lock().is_ok()
                })
                .min_by_key(|(_, v)| v.last_used_ms.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            match victim {
                Some(vk) => {
                    map.remove(&vk);
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                }
                None => break,
            }
        }

        model_id
    }

    /// Looks up a loaded model by name/alias/filename fragment, or returns the primary model if
    /// `requested` is `None`/empty.
    pub fn acquire(&self, requested: Option<&str>) -> Option<Arc<Mutex<CipanionRuntime>>> {
        let map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return None;
        }

        let found = if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            let needle = normalize_model_key(req);
            map.get(&needle).cloned().or_else(|| {
                map.values()
                    .find(|e| {
                        let ek = normalize_model_key(&e.model_id);
                        let pk = e
                            .path
                            .as_deref()
                            .and_then(|p| p.file_stem())
                            .and_then(|s| s.to_str())
                            .map(normalize_model_key)
                            .unwrap_or_default();
                        ek.contains(&needle)
                            || needle.contains(&ek)
                            || (!pk.is_empty() && (pk.contains(&needle) || needle.contains(&pk)))
                    })
                    .cloned()
            })
        } else {
            let prim = self.primary_id.lock().unwrap_or_else(|e| e.into_inner());
            prim.as_deref()
                .and_then(|pk| map.get(pk).cloned())
                .or_else(|| map.values().next().cloned())
        };

        if let Some(entry) = found {
            entry.last_used_ms.store(now_ms(), Ordering::Relaxed);
            entry.total_requests.fetch_add(1, Ordering::Relaxed);
            Some(Arc::clone(&entry.runtime))
        } else {
            None
        }
    }

    /// Evicts the least-recently-used idle model from the pool when enforcing a combined cap.
    pub fn evict_lru_if_over(&self, max_entries: usize) -> usize {
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0usize;
        while map.len() > max_entries {
            let victim = map
                .iter()
                .filter(|(_, v)| v.runtime.try_lock().is_ok())
                .min_by_key(|(_, v)| v.last_used_ms.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone());
            match victim {
                Some(vk) => {
                    map.remove(&vk);
                    self.evictions.fetch_add(1, Ordering::Relaxed);
                    removed += 1;
                }
                None => break,
            }
        }
        removed
    }

    /// Unloads a specific model by name (or all models if `model_id` is `None`).
    pub fn unload(&self, model_id: Option<&str>) -> usize {
        let mut map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut prim = self.primary_id.lock().unwrap_or_else(|e| e.into_inner());
        match model_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(target) => {
                let needle = normalize_model_key(target);
                let before = map.len();
                map.retain(|k, v| {
                    k != &needle && !normalize_model_key(&v.model_id).contains(&needle)
                });
                if let Some(pk) = prim.as_deref()
                    && !map.contains_key(pk)
                {
                    *prim = map.keys().next().cloned();
                }
                before.saturating_sub(map.len())
            }
            None => {
                let removed = map.len();
                map.clear();
                *prim = None;
                removed
            }
        }
    }

    /// Returns a snapshot of all currently resident models for `/api/ps`.
    pub fn list_loaded(&self) -> Vec<LoadedModelSummary> {
        let map = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let prim = self.primary_id.lock().unwrap_or_else(|e| e.into_inner());
        let mut list: Vec<LoadedModelSummary> = map
            .iter()
            .map(|(k, e)| LoadedModelSummary {
                model_id: e.model_id.clone(),
                path: e.path.clone(),
                last_used_ms: e.last_used_ms.load(Ordering::Relaxed),
                total_requests: e.total_requests.load(Ordering::Relaxed),
                is_primary: prim.as_deref() == Some(k.as_str()),
                busy: e.runtime.try_lock().is_err(),
            })
            .collect();
        list.sort_by_key(|a| std::cmp::Reverse(a.last_used_ms));
        list
    }

    /// Acquires a concurrency slot guard (tracks live parallel requests).
    pub fn enter_slot(&self) -> ParallelSlotGuard<'_> {
        self.active_slots.fetch_add(1, Ordering::Relaxed);
        ParallelSlotGuard(&self.active_slots)
    }

    pub fn telemetry(&self) -> PoolTelemetry {
        let loaded_models = self
            .entries
            .lock()
            .map(|m| m.len())
            .unwrap_or(0);
        PoolTelemetry {
            max_loaded_models: self.max_loaded_models,
            loaded_models,
            num_parallel: self.num_parallel,
            active_slots: self.active_slots.load(Ordering::Relaxed),
            total_evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

/// RAII guard decrementing active parallel slot counter on request exit or panic unwind.
pub struct ParallelSlotGuard<'a>(&'a AtomicUsize);

impl Drop for ParallelSlotGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn normalize_model_key(s: &str) -> String {
    s.trim()
        .trim_end_matches(".gguf")
        .trim_end_matches(".GGUF")
        .to_ascii_lowercase()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_telemetry_and_slot_guard_track_parallel_requests() {
        let pool = MultiModelPool::new(3, 8);
        assert_eq!(pool.max_loaded_models(), 3);
        assert_eq!(pool.num_parallel(), 8);
        {
            let _g1 = pool.enter_slot();
            let _g2 = pool.enter_slot();
            assert_eq!(pool.telemetry().active_slots, 2);
        }
        assert_eq!(pool.telemetry().active_slots, 0);
    }
}
