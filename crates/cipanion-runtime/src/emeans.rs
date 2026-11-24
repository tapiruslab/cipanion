//! Pure-Rust, zero-dependency **E-Means** (Exponential Moving Average Mini-Batch Clustering)
//! and **IVF (Inverted File) Vector Index** for large-scale Cipanion research corpora.
//!
//! Implements Meta FAIR's **e-means** optimization strategy:
//! - **EMA Sufficient Statistics**: Tracks per-cluster running vector sum $S_j$ and effective
//!   mass $N_j$, updating via $S_j \leftarrow (1-\alpha_t) S_j + \alpha_t s_j$ and
//!   $N_j \leftarrow (1-\alpha_t) N_j + \alpha_t n_j$, recovering centroids as $c_j = S_j / N_j$
//!   (L2-normalized in spherical cosine space).
//! - **Half-Cosine Annealing & Automatic Scaling Laws**: Derives mini-batch size $b$ and peak
//!   decay rate $\alpha_{\max}$ directly from corpus size $N$, cluster count $K$, and epoch
//!   budget $E$ (default `2.5` epochs) with zero manual hyperparameter sweeps.
//! - **Proportional Dead-Cluster Revival**: Detects starved clusters and revives them by
//!   splitting the largest active donor cluster, keeping 100% codebook capacity active.
//! - **IVF Search & Medoid Synthesis**: Supports sub-linear `nprobe` partitioned vector lookup
//!   for large corpora plus centroid-nearest medoid extraction for cross-document overview RAG.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::time::Instant;

/// Default vector dimensionality for zero-dependency local feature-hash embeddings.
pub const DEFAULT_EMEANS_DIMS: usize = 256;
/// Corpus chunk threshold above which `LocalJsonProjectRagStore` activates E-Means IVF pruning.
pub const EMEANS_IVF_THRESHOLD: usize = 256;

/// Configuration for fitting an [`EMeansIndex`].
#[derive(Debug, Clone, Copy)]
pub struct EMeansConfig {
    /// Target number of clusters $K$. When `None`, automatically derived as $\lfloor\sqrt{N}\rfloor$
    /// clamped to `[2, min(128, N / 2)]`.
    pub k: Option<usize>,
    /// Number of dataset passes (epochs). E-means typically converges in 1.4–2.6 epochs.
    pub epochs: f32,
    /// When `true`, L2-normalizes centroids after each update (spherical cosine space).
    pub spherical: bool,
    /// Deterministic PRNG seed for reproducible shuffling and cluster seeding.
    pub seed: u64,
}

impl Default for EMeansConfig {
    fn default() -> Self {
        Self {
            k: None,
            epochs: 2.5,
            spherical: true,
            seed: 0xC1FA_9104_5EED_2026,
        }
    }
}

/// Fitted **E-Means** clustering and IVF (Inverted File) index over a collection of vectors.
#[derive(Debug, Clone)]
pub struct EMeansIndex {
    pub dims: usize,
    pub k: usize,
    pub spherical: bool,
    pub centroids: Vec<Vec<f32>>,
    pub assignments: Vec<usize>,
    pub inverted_lists: Vec<Vec<usize>>,
    pub cluster_medoids: Vec<Option<usize>>,
    pub epochs_run: f32,
    pub batch_size: usize,
    pub alpha_max: f32,
    pub fit_ms: u64,
    pub mean_sq_dist: f32,
    pub revived_clusters: usize,
}

impl EMeansIndex {
    /// Fits an E-Means clustering & IVF index over `vectors` using EMA sufficient statistics,
    /// automatic scaling laws, half-cosine annealing, and proportional dead-cluster revival.
    pub fn fit(vectors: &[Vec<f32>], cfg: EMeansConfig) -> Self {
        let t0 = Instant::now();
        let n = vectors.len();
        if n == 0 {
            return Self::empty(0, cfg.spherical);
        }
        let dims = vectors[0].len();
        if dims == 0 {
            return Self::empty(0, cfg.spherical);
        }

        // Auto-select K via scaling law when omitted: sqrt(N) clamped cleanly for research corpora.
        let max_k = (n / 2).clamp(1, 128);
        let auto_k = ((n as f32).sqrt().round() as usize).clamp(1, max_k);
        let k = cfg.k.unwrap_or(auto_k).clamp(1, n);

        if k == 1 {
            let mut centroid = vec![0.0f32; dims];
            for v in vectors {
                if v.len() == dims {
                    for (c, &x) in centroid.iter_mut().zip(v.iter()) {
                        *c += x;
                    }
                }
            }
            let inv_n = 1.0 / (n as f32);
            for c in &mut centroid {
                *c *= inv_n;
            }
            if cfg.spherical {
                l2_normalize(&mut centroid);
            }
            let mut best_idx = 0usize;
            let mut best_dist = f32::INFINITY;
            let mut sq_sum = 0.0f32;
            for (i, v) in vectors.iter().enumerate() {
                let d = sq_l2(v, &centroid);
                sq_sum += d;
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                }
            }
            return Self {
                dims,
                k: 1,
                spherical: cfg.spherical,
                centroids: vec![centroid],
                assignments: vec![0; n],
                inverted_lists: vec![(0..n).collect()],
                cluster_medoids: vec![Some(best_idx)],
                epochs_run: 1.0,
                batch_size: n,
                alpha_max: 1.0,
                fit_ms: t0.elapsed().as_millis() as u64,
                mean_sq_dist: sq_sum / (n as f32),
                revived_clusters: 0,
            };
        }

        let epochs = if n <= 64 {
            cfg.epochs.clamp(4.0, 12.0)
        } else {
            cfg.epochs.clamp(1.0, 10.0)
        };
        // Scaling-law mini-batch size & peak EMA decay rate:
        // - For tiny corpora (N <= 64), use full-batch EMA (`b = N`), which is the exact
        //   zero-variance boundary of e-means and completes in microseconds.
        // - For medium/large corpora (N > 64), use ~16 samples per cluster per mini-batch.
        let batch_size = if n <= 64 {
            n
        } else {
            (k * 16).clamp(32, (n / 2).max(32)).min(4096)
        };
        let steps_per_epoch = (n as f32 / batch_size as f32).max(1.0);
        let total_steps = ((epochs * steps_per_epoch).ceil() as usize).max(4);
        let alpha_max = if batch_size == n {
            0.85
        } else {
            (2.0 / steps_per_epoch.sqrt()).clamp(0.08, 0.55)
        };

        let mut rng = SplitMix64::new(cfg.seed ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        // Deterministic spread initialization (fast farthest-probe seeding over a capped sample).
        let mut centroids = seed_centroids_spread(vectors, k, dims, cfg.spherical, &mut rng);

        // EMA sufficient statistics: running sum S_j and running mass N_j.
        let init_mass = (batch_size as f32 / k as f32).max(1.0);
        let mut sums: Vec<Vec<f32>> = centroids
            .iter()
            .map(|c| c.iter().map(|&x| x * init_mass).collect())
            .collect();
        let mut masses: Vec<f32> = vec![init_mass; k];
        let mut stale_steps: Vec<usize> = vec![0; k];
        let mut revived_clusters = 0usize;

        // Reusable mini-batch accumulators.
        let mut batch_sums: Vec<Vec<f32>> = vec![vec![0.0f32; dims]; k];
        let mut batch_counts: Vec<usize> = vec![0; k];
        let mut batch_furthest: Vec<(usize, f32)> = vec![(0, -1.0f32); k];
        let mut perm: Vec<usize> = (0..n).collect();
        shuffle_indices(&mut perm, &mut rng);
        let mut cursor = 0usize;

        for step in 0..total_steps {
            // Half-cosine annealing from alpha_max down to 0.1 * alpha_max.
            let progress = step as f32 / (total_steps.saturating_sub(1).max(1)) as f32;
            let alpha = 0.1 * alpha_max + 0.9 * alpha_max * 0.5 * (1.0 + (PI * progress).cos());
            let one_minus_alpha = 1.0 - alpha;

            for j in 0..k {
                batch_sums[j].fill(0.0);
                batch_counts[j] = 0;
                batch_furthest[j] = (0, -1.0f32);
            }

            // Pull next mini-batch, reshuffling deterministically at epoch boundaries.
            for _ in 0..batch_size {
                if cursor >= n {
                    shuffle_indices(&mut perm, &mut rng);
                    cursor = 0;
                }
                let idx = perm[cursor];
                cursor += 1;
                let v = &vectors[idx];
                if v.len() != dims {
                    continue;
                }
                let (best_c, best_dist) = nearest_centroid(v, &centroids, cfg.spherical);
                let bsum = &mut batch_sums[best_c];
                for (s, &x) in bsum.iter_mut().zip(v.iter()) {
                    *s += x;
                }
                batch_counts[best_c] += 1;
                if best_dist > batch_furthest[best_c].1 {
                    batch_furthest[best_c] = (idx, best_dist);
                }
            }

            // EMA update on sufficient statistics S_j and N_j, recovering c_j = S_j / N_j.
            for j in 0..k {
                let cnt = batch_counts[j] as f32;
                let s_j = &mut sums[j];
                let b_j = &batch_sums[j];
                for (sv, &bv) in s_j.iter_mut().zip(b_j.iter()) {
                    *sv = one_minus_alpha * (*sv) + alpha * bv;
                }
                masses[j] = one_minus_alpha * masses[j] + alpha * cnt;

                if batch_counts[j] == 0 {
                    stale_steps[j] += 1;
                } else {
                    stale_steps[j] = 0;
                }

                if masses[j] > 1e-6 {
                    let inv_m = 1.0 / masses[j];
                    for (cv, &sv) in centroids[j].iter_mut().zip(sums[j].iter()) {
                        *cv = sv * inv_m;
                    }
                    if cfg.spherical {
                        l2_normalize(&mut centroids[j]);
                    }
                }
            }

            // Proportional Dead-Cluster Revival: split highest-mass donor clusters into starved slots.
            // Require at least 2 full epochs of zero assignments before reviving so small valid
            // clusters are never prematurely split by mini-batch sampling variance.
            let dead_mass_thresh = (0.05 * (batch_size as f32 / k as f32)).max(1e-4);
            let stale_limit = ((steps_per_epoch.ceil() as usize) * 2).max(3);
            for j in 0..k {
                if masses[j] < dead_mass_thresh || stale_steps[j] >= stale_limit {
                    // Choose active donor proportionally biased toward the heaviest active cluster.
                    if let Some((donor, _)) = masses
                        .iter()
                        .enumerate()
                        .filter(|&(idx, &m)| idx != j && m > dead_mass_thresh * 2.0 && batch_counts[idx] >= 2)
                        .max_by(|a, b| a.1.total_cmp(b.1))
                    {
                        let half_mass = (masses[donor] * 0.5).max(1.0);
                        masses[donor] = half_mass;
                        masses[j] = half_mass;

                        // Seed revived centroid at the donor's furthest assigned batch vector
                        // (or tiny deterministic perturbation if coincident).
                        let furthest_idx = batch_furthest[donor].0;
                        let mut new_c = if furthest_idx < n && vectors[furthest_idx].len() == dims {
                            vectors[furthest_idx].clone()
                        } else {
                            centroids[donor].clone()
                        };
                        for (di, val) in new_c.iter_mut().enumerate() {
                            let eps = if (di + step + j) % 2 == 0 { 1e-3 } else { -1e-3 };
                            *val += eps;
                        }
                        if cfg.spherical {
                            l2_normalize(&mut new_c);
                        }
                        for (sv, &cv) in sums[j].iter_mut().zip(new_c.iter()) {
                            *sv = cv * half_mass;
                        }
                        for sv in &mut sums[donor] {
                            *sv *= 0.5;
                        }
                        centroids[j] = new_c;
                        stale_steps[j] = 0;
                        revived_clusters += 1;
                    }
                }
            }
        }

        // Final assignment pass: build IVF inverted lists, exact cluster medoids, and distortion loss.
        let mut assignments = vec![0usize; n];
        let mut inverted_lists: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut medoid_best: Vec<(Option<usize>, f32)> = vec![(None, f32::INFINITY); k];
        let mut total_sq_dist = 0.0f32;

        for (i, v) in vectors.iter().enumerate() {
            if v.len() != dims {
                continue;
            }
            let (cid, dist) = nearest_centroid(v, &centroids, cfg.spherical);
            assignments[i] = cid;
            inverted_lists[cid].push(i);
            total_sq_dist += dist;
            if dist < medoid_best[cid].1 {
                medoid_best[cid] = (Some(i), dist);
            }
        }

        let cluster_medoids = medoid_best.into_iter().map(|(m, _)| m).collect();

        Self {
            dims,
            k,
            spherical: cfg.spherical,
            centroids,
            assignments,
            inverted_lists,
            cluster_medoids,
            epochs_run: (total_steps as f32 * batch_size as f32) / (n as f32),
            batch_size,
            alpha_max,
            fit_ms: t0.elapsed().as_millis() as u64,
            mean_sq_dist: total_sq_dist / (n as f32),
            revived_clusters,
        }
    }

    fn empty(dims: usize, spherical: bool) -> Self {
        Self {
            dims,
            k: 0,
            spherical,
            centroids: Vec::new(),
            assignments: Vec::new(),
            inverted_lists: Vec::new(),
            cluster_medoids: Vec::new(),
            epochs_run: 0.0,
            batch_size: 0,
            alpha_max: 0.0,
            fit_ms: 0,
            mean_sq_dist: 0.0,
            revived_clusters: 0,
        }
    }

    /// Sub-linear IVF vector search: probes only the `nprobe` nearest centroids' inverted lists
    /// and returns up to `top_k` `(item_index, cosine_similarity)` pairs sorted descending.
    pub fn search_ivf(
        &self,
        query: &[f32],
        vectors: &[Vec<f32>],
        nprobe: usize,
        top_k: usize,
    ) -> Vec<(usize, f32)> {
        if self.k == 0 || query.len() != self.dims || top_k == 0 {
            return Vec::new();
        }
        let probes = nprobe.clamp(1, self.k);

        let mut centroid_scores: Vec<(usize, f32)> = self
            .centroids
            .iter()
            .enumerate()
            .filter(|(cid, _)| !self.inverted_lists[*cid].is_empty())
            .map(|(cid, c)| (cid, dot(query, c)))
            .collect();
        centroid_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        centroid_scores.truncate(probes);

        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (cid, _) in centroid_scores {
            for &idx in &self.inverted_lists[cid] {
                if let Some(v) = vectors.get(idx)
                    && v.len() == self.dims
                {
                    scored.push((idx, dot(query, v)));
                }
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(top_k);
        scored
    }

    /// Returns `(cluster_id, cluster_size, medoid_item_index)` for all non-empty clusters sorted
    /// descending by size (largest research themes first).
    pub fn medoids_by_cluster_size(&self) -> Vec<(usize, usize, usize)> {
        let mut out: Vec<(usize, usize, usize)> = self
            .inverted_lists
            .iter()
            .enumerate()
            .filter_map(|(cid, list)| {
                let medoid = self.cluster_medoids.get(cid).copied().flatten()?;
                if list.is_empty() {
                    None
                } else {
                    Some((cid, list.len(), medoid))
                }
            })
            .collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Returns the non-empty cluster count (active topics).
    pub fn active_clusters(&self) -> usize {
        self.inverted_lists.iter().filter(|l| !l.is_empty()).count()
    }
}

/// Zero-dependency 256-dim morphology-aware feature-hash embedding (word unigrams + bigrams +
/// character trigrams, signed FNV-1a hashing, unit L2-normalized) for Bahasa Melayu & English.
pub fn hash_embed_text(text: &str, dims: usize) -> Vec<f32> {
    let d = dims.max(16);
    let mut vec = vec![0.0f32; d];
    let tokens = tokenize_alpha_terms(text);
    if tokens.is_empty() {
        return vec;
    }

    // 1. Word unigrams (weight 1.4) + word bigrams (weight 1.0)
    for (i, tok) in tokens.iter().enumerate() {
        add_signed_feature(&mut vec, tok.as_bytes(), 1.4);
        if i + 1 < tokens.len() {
            let mut bi = String::with_capacity(tok.len() + 1 + tokens[i + 1].len());
            bi.push_str(tok);
            bi.push('_');
            bi.push_str(&tokens[i + 1]);
            add_signed_feature(&mut vec, bi.as_bytes(), 1.0);
        }
    }

    // 2. Character trigrams on each token (weight 0.45) for Malay/English morphological matching
    for tok in &tokens {
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 3 {
            let mut tri = String::with_capacity(12);
            for w in chars.windows(3) {
                tri.clear();
                tri.push('#');
                tri.push(w[0]);
                tri.push(w[1]);
                tri.push(w[2]);
                add_signed_feature(&mut vec, tri.as_bytes(), 0.45);
            }
        }
    }

    l2_normalize(&mut vec);
    vec
}

/// Extracts top descriptive theme keywords for a cluster of passages (BM & EN stopword filtered).
pub fn extract_cluster_keywords(texts: &[&str], top_n: usize) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        // English
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "can", "will", "into", "about", "more", "also", "than", "then",
        "they", "their", "them", "there", "these", "those", "which", "when", "where", "what",
        "who", "how", "why", "its", "our", "your", "you", "all", "any", "one", "two", "use",
        "using", "used", "such", "may", "can", "only", "other", "some", "been", "being", "each",
        "http", "https", "www", "com", "org", "html", "source", "url", "page",
        // Bahasa Melayu / Indonesia
        "yang", "dan", "untuk", "dengan", "pada", "dalam", "dari", "daripada", "kepada", "oleh",
        "atau", "adalah", "ialah", "juga", "tidak", "akan", "telah", "boleh", "dapat", "bagi",
        "sebagai", "kerana", "bahawa", "ini", "itu", "tersebut", "lebih", "serta", "jika",
        "apabila", "antara", "seperti", "hingga", "masih", "sudah", "belum", "sahaja", "hanya",
        "semua", "setiap", "lain", "ada", "tiada", "merupakan", "terhadap", "melalui", "secara",
        "iaitu", "namun", "tetapi", "manakala", "justeru", "maka", "sangat", "kami", "kita",
        "anda", "mereka", "beliau", "pula", "lagi", "atas", "bawah", "lihat",
    ];

    let mut freq: HashMap<String, usize> = HashMap::new();
    for text in texts {
        for tok in tokenize_alpha_terms(text) {
            if tok.chars().count() < 3 || tok.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if STOPWORDS.contains(&tok.as_str()) {
                continue;
            }
            *freq.entry(tok).or_insert(0) += 1;
        }
    }
    let mut ranked: Vec<(String, usize)> = freq.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(top_n).map(|(w, _)| w).collect()
}

fn tokenize_alpha_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 {
        out.push(cur);
    }
    out
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn add_signed_feature(vec: &mut [f32], bytes: &[u8], weight: f32) {
    let h = fnv1a_64(bytes);
    let idx = (h as usize) % vec.len();
    let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
    vec[idx] += sign * weight;
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

#[inline]
fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
fn nearest_centroid(v: &[f32], centroids: &[Vec<f32>], spherical: bool) -> (usize, f32) {
    let mut best_idx = 0usize;
    if spherical {
        let mut best_sim = f32::NEG_INFINITY;
        for (j, c) in centroids.iter().enumerate() {
            let sim = dot(v, c);
            if sim > best_sim {
                best_sim = sim;
                best_idx = j;
            }
        }
        // Equivalent squared distance on unit hypersphere: ||u - v||^2 = 2 - 2*(u·v)
        let dist = (2.0 - 2.0 * best_sim).max(0.0);
        (best_idx, dist)
    } else {
        let mut best_dist = f32::INFINITY;
        for (j, c) in centroids.iter().enumerate() {
            let d = sq_l2(v, c);
            if d < best_dist {
                best_dist = d;
                best_idx = j;
            }
        }
        (best_idx, best_dist)
    }
}

/// Fast deterministic spread seeding (farthest-probe over a bounded subsample for O(K * sample) init).
fn seed_centroids_spread(
    vectors: &[Vec<f32>],
    k: usize,
    dims: usize,
    spherical: bool,
    rng: &mut SplitMix64,
) -> Vec<Vec<f32>> {
    let n = vectors.len();
    let sample_cap = n.min((k * 16).clamp(64, 1024));
    let mut pool: Vec<usize> = Vec::with_capacity(sample_cap);
    if sample_cap == n {
        pool.extend(0..n);
    } else {
        let step = (n / sample_cap).max(1);
        let mut pos = (rng.next_u64() as usize) % step;
        while pool.len() < sample_cap && pos < n {
            pool.push(pos);
            pos += step;
        }
    }

    let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
    let first_idx = pool[(rng.next_u64() as usize) % pool.len()];
    let mut first = vectors[first_idx].clone();
    first.resize(dims, 0.0);
    if spherical {
        l2_normalize(&mut first);
    }
    centroids.push(first);

    let mut min_dists: Vec<f32> = vec![f32::INFINITY; pool.len()];
    while centroids.len() < k {
        let last_c = centroids.last().expect("non-empty centroids");
        let mut best_pos = 0usize;
        let mut best_d = -1.0f32;
        for (pi, &vi) in pool.iter().enumerate() {
            let v = &vectors[vi];
            if v.len() != dims {
                continue;
            }
            let d = if spherical {
                (2.0 - 2.0 * dot(v, last_c)).max(0.0)
            } else {
                sq_l2(v, last_c)
            };
            if d < min_dists[pi] {
                min_dists[pi] = d;
            }
            if min_dists[pi] > best_d {
                best_d = min_dists[pi];
                best_pos = pi;
            }
        }
        let chosen = pool[best_pos];
        let mut next_c = vectors[chosen].clone();
        next_c.resize(dims, 0.0);
        if spherical {
            l2_normalize(&mut next_c);
        }
        centroids.push(next_c);
    }
    centroids
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn shuffle_indices(indices: &mut [usize], rng: &mut SplitMix64) {
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emeans_clusters_well_separated_synthetic_embeddings_cleanly() {
        // Build 3 well-separated orthogonal topic clusters in 24-dim space (180 vectors).
        let dims = 24;
        let mut rng = SplitMix64::new(42);
        let mut vecs = Vec::with_capacity(180);
        for cluster in 0..3 {
            for _ in 0..60 {
                let mut v = vec![0.0f32; dims];
                let base = cluster * 8;
                for val in &mut v[base..base + 8] {
                    let jitter = ((rng.next_u64() % 1000) as f32 / 1000.0) * 0.2;
                    *val = 1.0 + jitter;
                }
                l2_normalize(&mut v);
                vecs.push(v);
            }
        }

        let idx = EMeansIndex::fit(
            &vecs,
            EMeansConfig {
                k: Some(3),
                epochs: 2.5,
                spherical: true,
                seed: 7,
            },
        );
        assert_eq!(idx.k, 3);
        assert_eq!(idx.active_clusters(), 3);
        // Each synthetic group of 60 should map to a single pure cluster.
        let c0 = idx.assignments[0];
        let c1 = idx.assignments[60];
        let c2 = idx.assignments[120];
        assert_ne!(c0, c1);
        assert_ne!(c1, c2);
        assert_ne!(c0, c2);
        assert!(idx.assignments[0..60].iter().all(|&c| c == c0));
        assert!(idx.assignments[60..120].iter().all(|&c| c == c1));
        assert!(idx.assignments[120..180].iter().all(|&c| c == c2));

        // IVF search with nprobe=1 must retrieve items strictly from the matching cluster.
        let hits = idx.search_ivf(&vecs[65], &vecs, 1, 5);
        assert_eq!(hits.len(), 5);
        assert!(hits.iter().all(|&(i, sim)| (60..120).contains(&i) && sim > 0.95));
    }

    #[test]
    fn emeans_handles_malay_and_english_research_documents_and_keywords() {
        let docs = [
            "Hukum faraid pembahagian harta pusaka Islam kepada waris sah mengikut kadar al-Quran.",
            "Pengiraan faraid harta pusaka isteri anak lelaki dan anak perempuan dalam undang-undang syariah.",
            "Rust CUDA PTX kernel optimization for quantized GGUF matrix multiplication on NVIDIA GPUs.",
            "High performance AVX2 SIMD vector quantization and NVMe streaming inference in Rust.",
            "Rawatan kanser menggunakan imunoterapi moden dan ujian klinikal di hospital penyelidikan.",
            "Kajian klinikal perubatan kanser paru-paru serta kesan sampingan kemoterapi terhadap pesakit.",
        ];
        let vecs: Vec<Vec<f32>> = docs
            .iter()
            .map(|d| hash_embed_text(d, DEFAULT_EMEANS_DIMS))
            .collect();
        let idx = EMeansIndex::fit(
            &vecs,
            EMeansConfig {
                k: Some(3),
                epochs: 3.0,
                spherical: true,
                seed: 123,
            },
        );
        assert_eq!(idx.active_clusters(), 3);
        // Paired topic documents must share the same cluster.
        assert_eq!(idx.assignments[0], idx.assignments[1]);
        assert_eq!(idx.assignments[2], idx.assignments[3]);
        assert_eq!(idx.assignments[4], idx.assignments[5]);

        let kw = extract_cluster_keywords(&[docs[0], docs[1]], 4);
        assert!(
            kw.iter().any(|w| w == "faraid" || w == "pusaka" || w == "harta"),
            "expected faraid/pusaka keywords, got {kw:?}"
        );
    }
}
