//! Pure-Rust zero-dependency local **Knowledge Graph** overlay for Studio project RAG.
//!
//! Builds an entity graph (names, terms, identifiers and section topics) from a project's grounding
//! chunks and links entities that co-occur, so retrieval can follow connections *across* chunks and
//! documents (multi-hop "GraphRAG") instead of relying on a single matching passage.
//!
//! Like [`crate::rag::NeuralRagVectorStore`], this is a backend-agnostic overlay: it reads chunks through
//! `StudioProjectRagBackend::list_project_chunks`, so it works identically on the built-in JSON store,
//! embedded `TapirusDB`, and remote `TapisaurusDB`, without changing their on-disk schemas.
//!
//! Extraction is language-agnostic and corpus-adaptive (no fixed keyword or language lists): a capitalised
//! word is only treated as a name when the corpus itself uses it capitalised more often than lowercase.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::error::{Result, RuntimeError};
use crate::rag::{RagChunkRecord, is_rag_stopword, unix_timestamp_secs};

const GRAPH_MAGIC: &str = "CIPKG1";
const MAX_ENTITIES: usize = 6000;
const MAX_PHRASE_TOKENS: usize = 4;
const MAX_EDGE_ENTITIES_PER_CHUNK: usize = 14;
const MAX_NEIGHBORS: usize = 16;
const HOP_DECAY: f32 = 0.55;
const MIN_EXPANSION_SCORE: f32 = 0.12;

/// One named entity (person, product, term, identifier, or section topic) found in the corpus.
#[derive(Debug, Clone)]
pub struct GraphEntity {
    pub name: String,
    pub key: String,
    /// Indices into [`KnowledgeGraph::chunk_keys`] where the entity appears.
    pub chunks: Vec<u32>,
}

/// Lightweight summary of a project's graph for the Studio UI.
#[derive(Debug, Clone, Default)]
pub struct KnowledgeGraphStatus {
    pub built: bool,
    pub entities: usize,
    pub relations: usize,
    pub chunks: usize,
    pub total_chunks: usize,
    pub stale: bool,
    pub built_at: u64,
    pub top_entities: Vec<(String, usize)>,
}

/// Extra passages reached by following graph links from the query and the first-pass hits.
#[derive(Debug, Clone, Default)]
pub struct GraphExpansion {
    /// `(doc_id, chunk_index, relevance 0..=1)` for passages not already in the first-pass hits.
    pub chunks: Vec<(String, usize, f32)>,
    /// Entities that were found directly in the question.
    pub matched_entities: Vec<String>,
    /// Related entities reached only through graph links (shown to the user as "also related").
    pub linked_entities: Vec<String>,
}

/// In-memory entity graph with chunk membership and weighted co-occurrence links.
#[derive(Debug, Clone, Default)]
pub struct KnowledgeGraph {
    pub project_id: String,
    pub built_at: u64,
    pub chunk_keys: Vec<(String, usize)>,
    pub entities: Vec<GraphEntity>,
    adjacency: Vec<Vec<(u32, f32)>>,
    chunk_entities: Vec<Vec<u32>>,
    key_index: HashMap<String, u32>,
    token_index: HashMap<String, Vec<u32>>,
    chunk_index: HashMap<(String, usize), u32>,
}

#[derive(Debug, Clone)]
struct RawTok {
    text: String,
    entity_like: bool,
    sentence_start: bool,
    joined_prev: bool,
}

fn classify_entity_like(tok: &str) -> bool {
    let letters = tok.chars().filter(|c| c.is_alphabetic()).count();
    if letters == 0 {
        return false;
    }
    let len = tok.chars().count();
    let upper = tok.chars().filter(|c| c.is_uppercase()).count();
    let has_digit = tok.chars().any(char::is_numeric);
    let first_upper = tok.chars().next().is_some_and(char::is_uppercase);
    if tok.contains('_') {
        return true;
    }
    if first_upper && len >= 2 {
        return true;
    }
    if has_digit && (upper >= 1 || len >= 3) {
        return true;
    }
    upper >= 2
}

fn scan_tokens(text: &str) -> Vec<RawTok> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut next_start = true;
    let mut next_join = false;
    for ch in text.chars().chain(std::iter::once('\n')) {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
            continue;
        }
        if !cur.is_empty() {
            let tok = std::mem::take(&mut cur);
            let entity_like = classify_entity_like(&tok);
            out.push(RawTok {
                text: tok,
                entity_like,
                sentence_start: next_start,
                joined_prev: next_join,
            });
            next_start = false;
            next_join = true;
        }
        if ch == ' ' || ch == '\u{a0}' || ch == '-' {
            continue;
        }
        next_join = false;
        if matches!(ch, '.' | '!' | '?' | ':' | ';' | '\n' | '\r' | '\t' | '•' | '|') {
            next_start = true;
        }
    }
    out
}

fn lower_key(tokens: &[&str]) -> String {
    tokens
        .iter()
        .map(|t| t.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_identifier_like(tok: &str) -> bool {
    let upper = tok.chars().filter(|c| c.is_uppercase()).count();
    let len = tok.chars().count();
    tok.contains('_')
        || tok.chars().any(char::is_numeric)
        || (upper >= 2 && upper == tok.chars().filter(|c| c.is_alphabetic()).count() && len >= 2)
        || (upper >= 2 && tok.chars().next().is_some_and(char::is_lowercase))
        || (upper >= 2 && len > upper)
}

/// Corpus statistics deciding whether a capitalised word is really a name.
#[derive(Default)]
struct CapStats {
    lower: u32,
    mid: u32,
    initial: u32,
}

fn collect_cap_stats(chunks: &[RagChunkRecord]) -> HashMap<String, CapStats> {
    let mut stats: HashMap<String, CapStats> = HashMap::new();
    for ch in chunks {
        for t in scan_tokens(&ch.content) {
            if !t.text.chars().any(char::is_alphabetic) {
                continue;
            }
            let e = stats.entry(t.text.to_lowercase()).or_default();
            if !t.entity_like {
                e.lower += 1;
            } else if t.sentence_start {
                e.initial += 1;
            } else {
                e.mid += 1;
            }
        }
    }
    stats
}

fn sanitize_field(s: &str) -> String {
    s.chars()
        .map(|c| if matches!(c, '\t' | '\n' | '\r') { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_owned()
}

fn extract_phrases(
    text: &str,
    stats: &HashMap<String, CapStats>,
) -> Vec<(String, String)> {
    let toks = scan_tokens(text);
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        if !toks[i].entity_like {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < toks.len()
            && j - i < MAX_PHRASE_TOKENS
            && toks[j].entity_like
            && toks[j].joined_prev
        {
            j += 1;
        }
        let mut run: Vec<&str> = toks[i..j].iter().map(|t| t.text.as_str()).collect();
        i = j;
        while run
            .first()
            .is_some_and(|t| is_rag_stopword(&t.to_lowercase()))
        {
            run.remove(0);
        }
        while run
            .last()
            .is_some_and(|t| is_rag_stopword(&t.to_lowercase()))
        {
            run.pop();
        }
        if run.is_empty() {
            continue;
        }
        if run.len() == 1 {
            let tok = run[0];
            if tok.chars().count() < 2 {
                continue;
            }
            let accept = if is_identifier_like(tok) {
                true
            } else if let Some(s) = stats.get(&tok.to_lowercase()) {
                s.mid > s.lower || (s.mid + s.initial >= 2 && s.lower == 0)
            } else {
                false
            };
            if !accept {
                continue;
            }
        }
        let name = sanitize_field(&run.join(" "));
        let key = lower_key(&run);
        if !key.is_empty() {
            out.push((name, key));
        }
    }
    out
}

fn section_topic(title: &str) -> Option<(String, String)> {
    let clean = sanitize_field(title);
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.is_empty() || words.len() > 6 || clean.chars().count() > 60 {
        return None;
    }
    let digits = clean.chars().filter(|c| c.is_numeric()).count();
    let total = clean.chars().filter(|c| !c.is_whitespace()).count().max(1);
    if digits * 10 >= total * 4 {
        return None;
    }
    let key_tokens: Vec<String> = words
        .iter()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_')
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if key_tokens.is_empty() {
        return None;
    }
    if key_tokens.len() == 1 && is_rag_stopword(&key_tokens[0]) {
        return None;
    }
    Some((clean, key_tokens.join(" ")))
}

fn query_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars().chain(std::iter::once(' ')) {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur).to_lowercase());
        }
    }
    out
}

impl KnowledgeGraph {
    /// Builds a graph from every chunk of `project_id`.
    pub fn build(project_id: &str, chunks: &[RagChunkRecord]) -> Self {
        let stats = collect_cap_stats(chunks);
        let n_chunks = chunks.len();

        let mut chunk_keys: Vec<(String, usize)> = Vec::with_capacity(n_chunks);
        let mut surface: HashMap<String, String> = HashMap::new();
        let mut presence: HashMap<String, Vec<u32>> = HashMap::new();
        for (ci, ch) in chunks.iter().enumerate() {
            chunk_keys.push((sanitize_field(&ch.doc_id), ch.chunk_index));
            let mut seen: HashSet<String> = HashSet::new();
            let mut found = extract_phrases(&ch.content, &stats);
            if let Some(topic) = section_topic(&ch.section_title) {
                found.push(topic);
            }
            for (name, key) in found {
                if !seen.insert(key.clone()) {
                    continue;
                }
                surface.entry(key.clone()).or_insert(name);
                presence.entry(key).or_default().push(ci as u32);
            }
        }

        // Drop ubiquitous terms on larger corpora, then keep the most connected entities.
        let max_df = if n_chunks >= 20 {
            ((n_chunks as f32) * 0.5).ceil() as usize
        } else {
            usize::MAX
        };
        let mut ranked: Vec<(String, Vec<u32>)> = presence
            .into_iter()
            .filter(|(_, v)| !v.is_empty() && v.len() <= max_df)
            .collect();
        ranked.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(MAX_ENTITIES);

        let entities: Vec<GraphEntity> = ranked
            .into_iter()
            .map(|(key, chunks)| GraphEntity {
                name: surface.get(&key).cloned().unwrap_or_else(|| key.clone()),
                key,
                chunks,
            })
            .collect();

        let mut chunk_entities: Vec<Vec<u32>> = vec![Vec::new(); n_chunks];
        for (ei, e) in entities.iter().enumerate() {
            for &c in &e.chunks {
                chunk_entities[c as usize].push(ei as u32);
            }
        }

        let mut pair_counts: HashMap<(u32, u32), u32> = HashMap::new();
        for ents in &chunk_entities {
            let mut by_rarity: Vec<u32> = ents.clone();
            by_rarity.sort_by(|a, b| {
                entities[*a as usize]
                    .chunks
                    .len()
                    .cmp(&entities[*b as usize].chunks.len())
                    .then_with(|| a.cmp(b))
            });
            by_rarity.truncate(MAX_EDGE_ENTITIES_PER_CHUNK);
            for (x, &a) in by_rarity.iter().enumerate() {
                for &b in &by_rarity[x + 1..] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    *pair_counts.entry(key).or_insert(0) += 1;
                }
            }
        }

        let mut adjacency: Vec<Vec<(u32, f32)>> = vec![Vec::new(); entities.len()];
        for ((a, b), count) in pair_counts {
            let da = entities[a as usize].chunks.len() as f32;
            let db = entities[b as usize].chunks.len() as f32;
            let w = (count as f32) / (da * db).sqrt().max(1.0);
            adjacency[a as usize].push((b, w));
            adjacency[b as usize].push((a, w));
        }
        for list in &mut adjacency {
            list.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
            list.truncate(MAX_NEIGHBORS);
        }

        let mut g = Self {
            project_id: project_id.to_owned(),
            built_at: unix_timestamp_secs(),
            chunk_keys,
            entities,
            adjacency,
            ..Self::default()
        };
        g.finalize();
        g
    }

    fn finalize(&mut self) {
        self.key_index.clear();
        self.token_index.clear();
        self.chunk_index.clear();
        for (i, e) in self.entities.iter().enumerate() {
            self.key_index.insert(e.key.clone(), i as u32);
            for tok in e.key.split(' ') {
                if tok.chars().count() >= 3 && !is_rag_stopword(tok) {
                    self.token_index.entry(tok.to_owned()).or_default().push(i as u32);
                }
            }
        }
        for (i, k) in self.chunk_keys.iter().enumerate() {
            self.chunk_index.insert(k.clone(), i as u32);
        }
        self.chunk_entities = vec![Vec::new(); self.chunk_keys.len()];
        for (ei, e) in self.entities.iter().enumerate() {
            for &c in &e.chunks {
                if let Some(slot) = self.chunk_entities.get_mut(c as usize) {
                    slot.push(ei as u32);
                }
            }
        }
        if self.adjacency.len() != self.entities.len() {
            self.adjacency.resize(self.entities.len(), Vec::new());
        }
    }

    /// Number of undirected links.
    pub fn relation_count(&self) -> usize {
        self.adjacency.iter().map(Vec::len).sum::<usize>() / 2
    }

    /// Summary for the Studio UI (`total_chunks` = current chunk count of the project).
    pub fn status(&self, total_chunks: usize) -> KnowledgeGraphStatus {
        let mut scored: Vec<(String, f32)> = self
            .entities
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let weight: f32 = self.adjacency[i].iter().map(|(_, w)| *w).sum();
                (e.name.clone(), weight * (1.0 + (e.chunks.len() as f32).ln()))
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        KnowledgeGraphStatus {
            built: true,
            entities: self.entities.len(),
            relations: self.relation_count(),
            chunks: self.chunk_keys.len(),
            total_chunks,
            stale: self.chunk_keys.len() != total_chunks,
            built_at: self.built_at,
            top_entities: scored
                .into_iter()
                .take(8)
                .map(|(n, w)| (n, (w * 100.0).round() as usize))
                .collect(),
        }
    }

    /// Follows graph links from the question and the first-pass hits to find supporting passages that
    /// share no words with the question but are connected through related entities (multi-hop).
    pub fn expand(
        &self,
        query: &str,
        seeds: &[(String, usize, f32)],
        extra: usize,
    ) -> GraphExpansion {
        let n = self.entities.len();
        if n == 0 || extra == 0 {
            return GraphExpansion::default();
        }
        let mut act = vec![0f32; n];
        let mut matched: Vec<u32> = Vec::new();

        let q_toks = query_tokens(query);
        let mut whole_match_tokens: HashSet<usize> = HashSet::new();
        for size in (1..=MAX_PHRASE_TOKENS).rev() {
            if q_toks.len() < size {
                continue;
            }
            for start in 0..=(q_toks.len() - size) {
                let key = q_toks[start..start + size].join(" ");
                if let Some(&ei) = self.key_index.get(&key) {
                    let w = 1.0 + 0.25 * (size as f32 - 1.0);
                    if act[ei as usize] < w {
                        act[ei as usize] = w;
                    }
                    if !matched.contains(&ei) {
                        matched.push(ei);
                    }
                    for p in start..start + size {
                        whole_match_tokens.insert(p);
                    }
                }
            }
        }
        for (p, tok) in q_toks.iter().enumerate() {
            if whole_match_tokens.contains(&p) || tok.chars().count() < 3 || is_rag_stopword(tok) {
                continue;
            }
            if let Some(list) = self.token_index.get(tok) {
                let w = 0.5 / (list.len() as f32).sqrt();
                for &ei in list {
                    if act[ei as usize] < w {
                        act[ei as usize] = w;
                    }
                    if !matched.contains(&ei) {
                        matched.push(ei);
                    }
                }
            }
        }

        let max_seed = seeds.iter().map(|s| s.2).fold(0.0f32, f32::max).max(1e-6);
        let mut seed_chunks: HashSet<u32> = HashSet::new();
        for (doc, idx, score) in seeds {
            let Some(&ci) = self.chunk_index.get(&(doc.clone(), *idx)) else {
                continue;
            };
            seed_chunks.insert(ci);
            let ents = &self.chunk_entities[ci as usize];
            if ents.is_empty() {
                continue;
            }
            let share = 0.35 * (score / max_seed) / (ents.len() as f32).sqrt();
            for &ei in ents {
                act[ei as usize] += share;
            }
        }

        let direct = act.clone();
        let mut total = act.clone();
        let mut frontier = act;
        for _ in 0..2 {
            let mut next = vec![0f32; n];
            for (i, &a) in frontier.iter().enumerate() {
                if a <= 1e-4 {
                    continue;
                }
                for &(nb, w) in &self.adjacency[i] {
                    next[nb as usize] += a * w * HOP_DECAY;
                }
            }
            for (t, v) in total.iter_mut().zip(next.iter()) {
                *t += *v;
            }
            frontier = next;
        }

        let nf = self.chunk_keys.len().max(1) as f32;
        let mut chunk_scores: HashMap<u32, f32> = HashMap::new();
        for (ei, &a) in total.iter().enumerate() {
            if a <= 1e-4 {
                continue;
            }
            let e = &self.entities[ei];
            let idf = (1.0 + nf / e.chunks.len().max(1) as f32).ln();
            for &c in &e.chunks {
                if seed_chunks.contains(&c) {
                    continue;
                }
                *chunk_scores.entry(c).or_insert(0.0) += a * idf;
            }
        }
        let mut ranked: Vec<(u32, f32)> = chunk_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top = ranked.first().map(|r| r.1).unwrap_or(0.0);
        let chunks: Vec<(String, usize, f32)> = ranked
            .into_iter()
            .filter(|(_, s)| *s >= MIN_EXPANSION_SCORE)
            .take(extra)
            .map(|(c, s)| {
                let (doc, idx) = &self.chunk_keys[c as usize];
                (doc.clone(), *idx, if top > 0.0 { s / top } else { 0.0 })
            })
            .collect();

        let mut linked: Vec<(usize, f32)> = total
            .iter()
            .enumerate()
            .filter(|(i, v)| direct[*i] <= 1e-4 && **v > 1e-3)
            .map(|(i, v)| (i, *v))
            .collect();
        linked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        GraphExpansion {
            chunks,
            matched_entities: matched
                .iter()
                .take(6)
                .map(|&i| self.entities[i as usize].name.clone())
                .collect(),
            linked_entities: linked
                .into_iter()
                .take(6)
                .map(|(i, _)| self.entities[i].name.clone())
                .collect(),
        }
    }

    fn encode(&self) -> String {
        let mut out = String::new();
        out.push_str(GRAPH_MAGIC);
        out.push('\n');
        out.push_str(&format!("P\t{}\n", sanitize_field(&self.project_id)));
        out.push_str(&format!("T\t{}\n", self.built_at));
        for (doc, idx) in &self.chunk_keys {
            out.push_str(&format!("K\t{}\t{idx}\n", sanitize_field(doc)));
        }
        for e in &self.entities {
            let ids = e
                .chunks
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            out.push_str(&format!("E\t{}\t{}\t{ids}\n", e.name, e.key));
        }
        for (a, list) in self.adjacency.iter().enumerate() {
            for &(b, w) in list {
                if (a as u32) < b {
                    out.push_str(&format!("G\t{a}\t{b}\t{w:.6}\n"));
                }
            }
        }
        out
    }

    fn decode(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()? != GRAPH_MAGIC {
            return None;
        }
        let mut g = Self::default();
        let mut edges: Vec<(u32, u32, f32)> = Vec::new();
        for line in lines {
            let parts: Vec<&str> = line.split('\t').collect();
            match parts.first().copied() {
                Some("P") if parts.len() >= 2 => g.project_id = parts[1].to_owned(),
                Some("T") if parts.len() >= 2 => g.built_at = parts[1].parse().ok()?,
                Some("K") if parts.len() >= 3 => {
                    g.chunk_keys.push((parts[1].to_owned(), parts[2].parse().ok()?));
                }
                Some("E") if parts.len() >= 4 => {
                    let chunks = if parts[3].is_empty() {
                        Vec::new()
                    } else {
                        parts[3]
                            .split(',')
                            .map(|s| s.parse::<u32>().ok())
                            .collect::<Option<Vec<_>>>()?
                    };
                    g.entities.push(GraphEntity {
                        name: parts[1].to_owned(),
                        key: parts[2].to_owned(),
                        chunks,
                    });
                }
                Some("G") if parts.len() >= 4 => {
                    edges.push((parts[1].parse().ok()?, parts[2].parse().ok()?, parts[3].parse().ok()?));
                }
                _ => {}
            }
        }
        g.adjacency = vec![Vec::new(); g.entities.len()];
        for (a, b, w) in edges {
            if (a as usize) < g.entities.len() && (b as usize) < g.entities.len() {
                g.adjacency[a as usize].push((b, w));
                g.adjacency[b as usize].push((a, w));
            }
        }
        for list in &mut g.adjacency {
            list.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        }
        let nk = g.chunk_keys.len() as u32;
        if g.entities.iter().any(|e| e.chunks.iter().any(|&c| c >= nk)) {
            return None;
        }
        g.finalize();
        Some(g)
    }
}

/// Persists one graph per Studio project in `~/.cipanion/rag_graph/*.kgraph`.
pub struct KnowledgeGraphStore {
    dir: PathBuf,
    cache: Mutex<HashMap<String, Arc<KnowledgeGraph>>>,
}

impl KnowledgeGraphStore {
    /// Opens or creates `~/.cipanion/rag_graph`.
    pub fn open_default() -> Self {
        let home = env::var("USERPROFILE")
            .or_else(|_| env::var("HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| env::temp_dir());
        Self::open(home.join(".cipanion").join("rag_graph"))
    }

    /// Opens or creates a graph directory at `dir`.
    pub fn open(dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&dir);
        Self {
            dir,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn project_file(&self, project_id: &str) -> PathBuf {
        let safe: String = project_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let stem = if safe.is_empty() { "default" } else { &safe };
        self.dir.join(format!("{stem}.kgraph"))
    }

    /// Returns the stored graph for `project_id`, if one was built.
    pub fn get(&self, project_id: &str) -> Option<Arc<KnowledgeGraph>> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = cache.get(project_id) {
            return Some(Arc::clone(g));
        }
        let path = self.project_file(project_id);
        let text = fs::read_to_string(&path).ok()?;
        let g = Arc::new(KnowledgeGraph::decode(&text)?);
        cache.insert(project_id.to_owned(), Arc::clone(&g));
        Some(g)
    }

    /// Rebuilds the graph for `project_id` from `chunks` and persists it.
    pub fn rebuild(&self, project_id: &str, chunks: &[RagChunkRecord]) -> Result<Arc<KnowledgeGraph>> {
        let g = Arc::new(KnowledgeGraph::build(project_id, chunks));
        let _ = fs::create_dir_all(&self.dir);
        fs::write(self.project_file(project_id), g.encode()).map_err(RuntimeError::Io)?;
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(project_id.to_owned(), Arc::clone(&g));
        Ok(g)
    }

    /// Removes the stored graph (project deleted, or its documents changed).
    pub fn delete_project(&self, project_id: &str) {
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(project_id);
        let _ = fs::remove_file(self.project_file(project_id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(doc: &str, idx: usize, section: &str, text: &str) -> RagChunkRecord {
        RagChunkRecord {
            doc_id: doc.to_owned(),
            filename: format!("{doc}.md"),
            rel_path: format!("{doc}.md"),
            section_title: section.to_owned(),
            chunk_index: idx,
            content: text.to_owned(),
            content_hash: format!("h{doc}{idx}"),
        }
    }

    fn corpus() -> Vec<RagChunkRecord> {
        vec![
            chunk("d1", 0, "Pengasas", "Ahmad Faiz mengasaskan Tapirus Lab pada tahun 2024. Tapirus Lab membangunkan TapirusDB untuk pangkalan data."),
            chunk("d1", 1, "Produk", "TapirusDB menyokong carian vektor dan graf. Pengguna boleh menggunakan Cipanion untuk enjin tempatan."),
            chunk("d2", 0, "Cipanion", "Cipanion ialah enjin LLM tempatan yang dibina oleh Tapirus Lab. Ia berjalan tanpa internet dan melindungi data pensyarah."),
            chunk("d2", 1, "Lesen", "Syarat lesen dan bayaran perkhidmatan dinyatakan dalam perjanjian rasmi. Rujuk Jabatan Undang-undang untuk butiran."),
            chunk("d3", 0, "Sejarah", "Dalam kata-kata ringkas, projek ini bermula sebagai eksperimen kecil. Projek lain wujud juga. Projek akhirnya berkembang."),
        ]
    }

    #[test]
    fn extracts_names_but_not_common_sentence_initial_words() {
        let g = KnowledgeGraph::build("p1", &corpus());
        let names: Vec<&str> = g.entities.iter().map(|e| e.name.as_str()).collect();
        assert!(names.contains(&"Tapirus Lab"), "{names:?}");
        assert!(names.contains(&"TapirusDB"), "{names:?}");
        assert!(names.contains(&"Cipanion"), "{names:?}");
        assert!(!names.iter().any(|n| n.eq_ignore_ascii_case("dalam")), "{names:?}");
        assert!(!names.iter().any(|n| n.eq_ignore_ascii_case("projek")), "{names:?}");
        assert!(g.relation_count() > 0);
    }

    #[test]
    fn expands_to_connected_passage_without_shared_query_words() {
        let g = KnowledgeGraph::build("p1", &corpus());
        // First-pass hit is only the "Pengasas" chunk; the question names "Cipanion".
        let seeds = vec![("d1".to_owned(), 0usize, 1.0f32)];
        let ex = g.expand("Siapa yang membina Cipanion?", &seeds, 3);
        assert!(ex.matched_entities.iter().any(|n| n == "Cipanion"), "{ex:?}");
        let keys: Vec<(String, usize)> = ex.chunks.iter().map(|c| (c.0.clone(), c.1)).collect();
        assert!(keys.contains(&("d2".to_owned(), 0)), "{keys:?}");
        assert!(!keys.contains(&("d1".to_owned(), 0)), "seed chunks must not repeat: {keys:?}");
        assert!(ex.chunks.iter().all(|c| (0.0..=1.0).contains(&c.2)));
    }

    #[test]
    fn persists_and_reloads_identically() {
        let dir = std::env::temp_dir().join(format!("cip_kg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let store = KnowledgeGraphStore::open(dir.clone());
        let built = store.rebuild("proj/1", &corpus()).unwrap();
        let fresh = KnowledgeGraphStore::open(dir.clone());
        let loaded = fresh.get("proj/1").expect("graph reloads from disk");
        assert_eq!(built.entities.len(), loaded.entities.len());
        assert_eq!(built.relation_count(), loaded.relation_count());
        assert_eq!(built.chunk_keys, loaded.chunk_keys);
        let st = loaded.status(5);
        assert!(st.built && !st.stale && st.entities > 0);
        assert!(loaded.status(6).stale);
        fresh.delete_project("proj/1");
        assert!(KnowledgeGraphStore::open(dir.clone()).get("proj/1").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_graph_expands_to_nothing() {
        let g = KnowledgeGraph::build("empty", &[]);
        assert!(g.expand("apa-apa", &[], 3).chunks.is_empty());
        assert_eq!(g.status(0).entities, 0);
    }
}
