//! Deterministic zero-dependency token sampling pipeline (Greedy, Temperature, Top-K, Top-P, Min-P, Repeat Penalty).

/// Token sampling hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature (`<= 0.0` selects deterministic greedy argmax).
    pub temperature: f32,
    /// Retain at most the top `k` highest-logit tokens (`0` disables top-k).
    pub top_k: usize,
    /// Nucleus probability mass cutoff in `(0.0, 1.0]` (`>= 1.0` disables top-p).
    pub top_p: f32,
    /// Relative probability floor (`prob >= min_p * max_prob`; `<= 0.0` disables min-p).
    pub min_p: f32,
    /// Multiplicative repetition penalty (`1.0` disables penalty; applied once per unique token in window).
    pub repeat_penalty: f32,
    /// Number of most recent tokens considered for repetition & DRY penalties.
    pub repeat_last_n: usize,
    /// DRY (Don't Repeat Yourself) sequence repetition penalty multiplier (`0.0` disables DRY; default `0.8`).
    /// Exponentially penalizes tokens that extend an exact repeated span of length > `dry_allowed_length`,
    /// preventing infinite phrase/list loops on small models without harming normal prose on large models.
    pub dry_multiplier: f32,
    /// Exponential base for DRY sequence penalty (default `1.75`).
    pub dry_base: f32,
    /// Maximum repeated prefix length allowed before DRY activates (default `2`, triggering at 3+ tokens).
    pub dry_allowed_length: usize,
    /// PRNG seed for reproducible generation.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            repeat_last_n: 256,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_length: 2,
            seed: 42,
        }
    }
}

impl SamplingParams {
    /// Deterministic greedy decoding (`argmax`).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            seed: 0,
        }
    }
}

/// Zero-dependency XorShift64* PRNG with SplitMix64 seeding.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // SplitMix64 scramble so seed 0 still produces well-distributed state.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let state = z ^ (z >> 31);
        Self {
            state: if state == 0 {
                0xA5A5_5A5A_1234_5678
            } else {
                state
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Top 24 bits mapped cleanly into [0, 1).
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Stateful token sampler backed by reusable scratch buffers.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplingParams,
    rng: Rng,
    work_logits: Vec<f32>,
    candidates: Vec<(u32, f32)>,
    seen_tokens: Vec<u32>,
    dry_hits: Vec<(u32, usize)>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        Self {
            rng: Rng::new(params.seed),
            params,
            work_logits: Vec::new(),
            candidates: Vec::new(),
            seen_tokens: Vec::new(),
            dry_hits: Vec::new(),
        }
    }

    /// Returns `true` when sampling is strictly deterministic argmax with no logit penalties.
    pub fn is_pure_greedy(&self) -> bool {
        self.params.temperature <= 0.0
            && (self.params.repeat_penalty - 1.0).abs() < 1e-6
            && self.params.dry_multiplier <= 0.0
    }

    /// Applies deduplicated repetition penalty and DRY sequence repetition penalty onto `self.work_logits`.
    fn apply_repetition_penalties(&mut self, recent_tokens: &[u32]) {
        // 1. Deduplicated multiplicative repeat_penalty (applied ONCE per unique token in window
        //    so frequent spaces/punctuation/common words never compound and collapse small models).
        if (self.params.repeat_penalty - 1.0).abs() > 1e-6 && self.params.repeat_last_n > 0 {
            let start = recent_tokens.len().saturating_sub(self.params.repeat_last_n);
            let penalty = self.params.repeat_penalty;
            self.seen_tokens.clear();
            self.seen_tokens.extend_from_slice(&recent_tokens[start..]);
            self.seen_tokens.sort_unstable();
            self.seen_tokens.dedup();
            for &tok in &self.seen_tokens {
                if let Some(logit) = self.work_logits.get_mut(tok as usize)
                    && logit.is_finite()
                {
                    if *logit > 0.0 {
                        *logit /= penalty;
                    } else {
                        *logit *= penalty;
                    }
                }
            }
        }

        // 2. DRY (Don't Repeat Yourself) sequence repetition penalty:
        //    Finds earlier occurrences of the current suffix inside the lookback window and applies
        //    an exponential penalty `dry_multiplier * dry_base^(match_len - allowed)` to tokens
        //    that would extend an exact repeating sequence.
        let allowed = self.params.dry_allowed_length.max(1);
        if self.params.dry_multiplier > 0.0
            && self.params.dry_base >= 1.0
            && recent_tokens.len() > allowed
        {
            let dry_window = self.params.repeat_last_n.max(256);
            let start = recent_tokens.len().saturating_sub(dry_window);
            let win = &recent_tokens[start..];
            let n = win.len();
            if n > allowed {
                let last_tok = win[n - 1];
                self.dry_hits.clear();
                for i in 0..(n - 1) {
                    if win[i] != last_tok {
                        continue;
                    }
                    let mut mlen = 1usize;
                    let max_back = (i + 1).min(n - 1 - i).min(32);
                    while mlen < max_back && win[i - mlen] == win[n - 1 - mlen] {
                        mlen += 1;
                    }
                    if mlen >= allowed {
                        let next_tok = win[i + 1];
                        if let Some(existing) =
                            self.dry_hits.iter_mut().find(|(id, _)| *id == next_tok)
                        {
                            if mlen > existing.1 {
                                existing.1 = mlen;
                            }
                        } else {
                            self.dry_hits.push((next_tok, mlen));
                        }
                    }
                }
                for &(tok, mlen) in &self.dry_hits {
                    if let Some(logit) = self.work_logits.get_mut(tok as usize)
                        && logit.is_finite()
                    {
                        let exp = (mlen.saturating_sub(allowed)).min(16) as i32;
                        let pen = (self.params.dry_multiplier * self.params.dry_base.powi(exp))
                            .min(30.0);
                        *logit -= pen;
                    }
                }
            }
        }
    }

    pub fn params(&self) -> SamplingParams {
        self.params
    }

    /// Returns a deterministic uniform float in `[0.0, 1.0)` from the sampler's PRNG.
    #[inline]
    pub fn next_uniform(&mut self) -> f32 {
        self.rng.next_f32()
    }

    /// Computes the exact filtered probability distribution over vocabulary `logits` after
    /// repetition penalty, temperature, top-k, min-p, and top-p truncation.
    ///
    /// Used by lossless speculative decoding rejection sampling (`p(x) / q(x)`).
    pub fn probabilities(&mut self, logits: &[f32], recent_tokens: &[u32]) -> Vec<f32> {
        let vocab = logits.len();
        let mut probs = vec![0.0f32; vocab];
        if vocab == 0 {
            return probs;
        }

        self.work_logits.clear();
        self.work_logits.extend_from_slice(logits);
        for v in &mut self.work_logits {
            if !v.is_finite() {
                *v = f32::NEG_INFINITY;
            }
        }

        self.apply_repetition_penalties(recent_tokens);

        if self.params.temperature <= 0.0 || self.params.top_k == 1 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in self.work_logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }
            probs[best_id] = 1.0;
            return probs;
        }

        let inv_temp = 1.0 / self.params.temperature.max(1e-6);
        self.candidates.clear();
        self.candidates.reserve(vocab);
        for (i, &v) in self.work_logits.iter().enumerate() {
            if v.is_finite() {
                self.candidates.push((i as u32, v * inv_temp));
            }
        }
        if self.candidates.is_empty() {
            probs[0] = 1.0;
            return probs;
        }

        self.candidates
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if self.params.top_k > 0 && self.params.top_k < self.candidates.len() {
            self.candidates.truncate(self.params.top_k);
        }

        let max_logit = self.candidates[0].1;
        let mut sum = 0.0f32;
        for (_, score) in &mut self.candidates {
            let p = (*score - max_logit).exp();
            *score = p;
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            probs[self.candidates[0].0 as usize] = 1.0;
            return probs;
        }
        let inv_sum = 1.0 / sum;
        for (_, p) in &mut self.candidates {
            *p *= inv_sum;
        }

        if self.params.min_p > 0.0 && self.params.min_p < 1.0 {
            let threshold = self.candidates[0].1 * self.params.min_p;
            let keep = self
                .candidates
                .iter()
                .position(|&(_, p)| p < threshold)
                .unwrap_or(self.candidates.len())
                .max(1);
            self.candidates.truncate(keep);
        }

        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cumulative = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &self.candidates {
                cumulative += p;
                keep += 1;
                if cumulative >= self.params.top_p {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        let final_sum: f32 = self.candidates.iter().map(|&(_, p)| p).sum();
        if final_sum > 0.0 {
            let inv = 1.0 / final_sum;
            for &(id, p) in &self.candidates {
                probs[id as usize] = p * inv;
            }
        } else {
            probs[self.candidates[0].0 as usize] = 1.0;
        }
        probs
    }

    /// Samples a token ID from an explicit (possibly unnormalized) non-negative probability slice.
    pub fn sample_from_probs(&mut self, probs: &[f32]) -> u32 {
        let sum: f32 = probs.iter().copied().filter(|p| *p > 0.0 && p.is_finite()).sum();
        if sum <= 0.0 {
            return 0;
        }
        let target = self.rng.next_f32() * sum;
        let mut acc = 0.0f32;
        let mut last_pos = 0u32;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 && p.is_finite() {
                acc += p;
                last_pos = i as u32;
                if acc >= target {
                    return last_pos;
                }
            }
        }
        last_pos
    }

    /// Samples the next token ID from raw vocabulary `logits`.
    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }

        self.work_logits.clear();
        self.work_logits.extend_from_slice(logits);

        // Sanitize non-finite logits so sorting/argmax never misbehaves.
        for v in &mut self.work_logits {
            if !v.is_finite() {
                *v = f32::NEG_INFINITY;
            }
        }

        // Apply deduplicated repeat_penalty + DRY sequence repetition penalty.
        self.apply_repetition_penalties(recent_tokens);

        // Fast greedy argmax path.
        if self.params.temperature <= 0.0 || self.params.top_k == 1 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in self.work_logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            return best_id;
        }

        let inv_temp = 1.0 / self.params.temperature.max(1e-5);
        self.candidates.clear();
        self.candidates.reserve(self.work_logits.len());
        for (i, &v) in self.work_logits.iter().enumerate() {
            if v.is_finite() {
                self.candidates.push((i as u32, v * inv_temp));
            }
        }
        if self.candidates.is_empty() {
            return 0;
        }

        // Sort descending by scaled logit (partial select when top_k is small).
        let vocab_len = self.candidates.len();
        if self.params.top_k > 0 && self.params.top_k < vocab_len {
            let k = self.params.top_k;
            self.candidates
                .select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Convert surviving candidates to normalized probabilities.
        let max_logit = self.candidates[0].1;
        let mut sum = 0.0f32;
        for (_, score) in &mut self.candidates {
            let p = (*score - max_logit).exp();
            *score = p;
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return self.candidates[0].0;
        }
        let inv_sum = 1.0 / sum;
        for (_, p) in &mut self.candidates {
            *p *= inv_sum;
        }

        // Min-P filter relative to top candidate probability.
        if self.params.min_p > 0.0 {
            let threshold = self.candidates[0].1 * self.params.min_p;
            let keep = self
                .candidates
                .iter()
                .position(|&(_, p)| p < threshold)
                .unwrap_or(self.candidates.len())
                .max(1);
            self.candidates.truncate(keep);
        }

        // Top-P (nucleus) filter.
        if self.params.top_p > 0.0 && self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = self.candidates.len();
            for (idx, &(_, p)) in self.candidates.iter().enumerate() {
                cum += p;
                if cum >= self.params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
        }

        // Weighted random draw.
        let total_p: f32 = self.candidates.iter().map(|&(_, p)| p).sum();
        let target = self.rng.next_f32() * total_p;
        let mut acc = 0.0f32;
        for &(id, p) in &self.candidates {
            acc += p;
            if target <= acc {
                return id;
            }
        }
        self.candidates.last().map_or(0, |&(id, _)| id)
    }
}

/// Zero-dependency incremental JSON state machine for Structured Output (`response_format: json_object`).
///
/// Tracks structural JSON nesting (`{...}`, `[...]`, strings, escapes, and top-level completion)
/// so token sampling can mask out any token piece that would violate valid JSON syntax.
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    started: bool,
    completed: bool,
    in_string: bool,
    escape_next: bool,
    stack: Vec<u8>, // b'{' or b'['
}

impl Default for JsonConstraint {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonConstraint {
    pub fn new() -> Self {
        Self {
            started: false,
            completed: false,
            in_string: false,
            escape_next: false,
            stack: Vec::new(),
        }
    }

    /// Returns `true` if a complete top-level JSON object/array has been closed.
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.completed
    }

    /// Checks whether appending `bytes` keeps the JSON stream in a syntactically valid prefix state.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if self.completed {
            return bytes.iter().all(|b| b.is_ascii_whitespace());
        }
        let mut probe = self.clone();
        probe.advance_checked(bytes)
    }

    /// Advances the JSON state machine with emitted `bytes`.
    pub fn advance(&mut self, bytes: &[u8]) {
        let _ = self.advance_checked(bytes);
    }

    fn advance_checked(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if self.completed {
                if !b.is_ascii_whitespace() {
                    return false;
                }
                continue;
            }
            if !self.started {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'{' || b == b'[' {
                    self.started = true;
                    self.stack.push(b);
                    continue;
                }
                return false;
            }
            if self.in_string {
                if self.escape_next {
                    self.escape_next = false;
                } else if b == b'\\' {
                    self.escape_next = true;
                } else if b == b'"' {
                    self.in_string = false;
                } else if b < 0x20 {
                    return false;
                }
                continue;
            }
            match b {
                b'"' => self.in_string = true,
                b'{' | b'[' => self.stack.push(b),
                b'}' => {
                    if self.stack.pop() != Some(b'{') {
                        return false;
                    }
                    if self.stack.is_empty() {
                        self.completed = true;
                    }
                }
                b']' => {
                    if self.stack.pop() != Some(b'[') {
                        return false;
                    }
                    if self.stack.is_empty() {
                        self.completed = true;
                    }
                }
                b':' | b',' | b' ' | b'\n' | b'\r' | b'\t' => {}
                b'0'..=b'9' | b'-' | b'.' | b'e' | b'E' | b'+' | b't' | b'r' | b'u' | b'f'
                | b'a' | b'l' | b's' | b'n' => {}
                _ => return false,
            }
        }
        true
    }
}
