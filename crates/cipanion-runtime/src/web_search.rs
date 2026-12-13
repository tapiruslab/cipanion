//! Lightweight, zero-dependency, SSRF-safe live web search for Perplexity-style grounded answers.
//!
//! Disabled (`OFF`) by default to guarantee 100% local offline privacy unless the user explicitly
//! turns Web Search on. Supports zero-config public search (`auto`: DuckDuckGo HTML + Wikipedia
//! fallback) as well as self-hosted `searxng`, `brave`, and `tavily` providers.

use std::collections::HashSet;
use std::process::Command;
use std::time::Instant;

use crate::json::{JsonValue, json_string, parse_json};
use crate::web_crawler::{
    decode_html_entities, fetch_url_resource, html_to_clean_markdown, is_crawlable_page_url,
    is_safe_public_web_url, parse_url,
};

const MAX_SEARCH_BODY_BYTES: usize = 1024 * 1024;
const MAX_PAGE_EXCERPT_CHARS: usize = 900;

/// Input request for `POST /api/studio/web-search`.
#[derive(Debug, Clone)]
pub struct WebSearchRequest {
    pub query: String,
    pub provider: String,
    pub max_results: usize,
    pub fetch_pages: bool,
    pub searxng_url: Option<String>,
    pub api_key: Option<String>,
}

/// Single sanitized public web result returned to the Studio and LLM context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebSearchHit {
    pub title: String,
    pub url: String,
    pub domain: String,
    pub snippet: String,
    pub content: String,
    pub fetched: bool,
}

/// Complete response from executing a live web search.
#[derive(Debug, Clone)]
pub struct WebSearchResponse {
    pub ok: bool,
    pub query: String,
    pub provider_used: String,
    pub elapsed_ms: u64,
    pub hits: Vec<WebSearchHit>,
    pub note: String,
}

/// Percent-encodes a search query cleanly for HTTPS query strings.
pub fn url_encode_query(q: &str) -> String {
    let mut out = String::with_capacity(q.len() * 2);
    for b in q.trim().as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char);
            }
            b' ' => out.push('+'),
            _ => {
                use std::fmt::Write;
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

/// Percent-decodes URL query parameter values (`+` -> space, `%XX` -> raw UTF-8 byte).
fn url_decode_component(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        if ch == '<' {
            in_tag = true;
            out.push(' ');
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    let decoded = decode_html_entities(&out);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let mut cut: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    if let Some(sp) = cut.rfind(' ')
        && sp > cut.len() / 2
    {
        cut.truncate(sp);
    }
    cut.push('…');
    cut
}

fn domain_of(url: &str) -> String {
    parse_url(url)
        .map(|p| p.host.trim_start_matches("www.").to_owned())
        .unwrap_or_default()
}

fn unwrap_ddg_href(raw_href: &str) -> Option<String> {
    let href = decode_html_entities(raw_href.trim());
    let normalized = if href.starts_with("//") {
        format!("https:{href}")
    } else if href.starts_with('/') {
        format!("https://duckduckgo.com{href}")
    } else {
        href
    };
    if normalized.contains("uddg=") {
        let query_part = normalized.split_once('?')?.1;
        for pair in query_part.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && k == "uddg"
            {
                let target = url_decode_component(v);
                if is_safe_public_web_url(&target) {
                    return Some(target);
                }
                return None;
            }
        }
    }
    if is_safe_public_web_url(&normalized) {
        Some(normalized)
    } else {
        None
    }
}

fn extract_attr<'a>(tag_open: &'a str, attr: &str) -> Option<&'a str> {
    let low = tag_open.to_ascii_lowercase();
    let needle = format!("{attr}=");
    let pos = low.find(&needle)?;
    let after = &tag_open[pos + needle.len()..];
    let first = after.chars().next()?;
    if first == '"' || first == '\'' {
        let rest = &after[1..];
        let end = rest.find(first)?;
        Some(&rest[..end])
    } else {
        let end = after
            .find(|c: char| c.is_ascii_whitespace() || c == '>')
            .unwrap_or(after.len());
        Some(&after[..end])
    }
}

fn is_bot_challenge_html(low: &str) -> bool {
    (low.contains("anomaly-modal") || low.contains("challenge-form") || low.contains("g-recaptcha"))
        && !low.contains("result__a")
}

/// Parses DuckDuckGo HTML search page into sanitized, deduplicated public [`WebSearchHit`] items.
pub fn parse_ddg_html_results(html: &str, max_results: usize) -> Vec<WebSearchHit> {
    if max_results == 0 || html.trim().is_empty() {
        return Vec::new();
    }
    let low = html.to_ascii_lowercase();
    if is_bot_challenge_html(&low) {
        return Vec::new();
    }

    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    let mut cursor = 0usize;

    while hits.len() < max_results && cursor < low.len() {
        let Some(rel_anchor) = low[cursor..].find("<a ") else {
            break;
        };
        let a_start = cursor + rel_anchor;
        let Some(rel_gt) = low[a_start..].find('>') else {
            break;
        };
        let tag_end = a_start + rel_gt;
        let tag_open = &html[a_start..=tag_end];
        let cls = extract_attr(tag_open, "class").unwrap_or("");
        if !cls.contains("result__a") {
            cursor = tag_end + 1;
            continue;
        }

        let Some(rel_close) = low[tag_end + 1..].find("</a>") else {
            break;
        };
        let title_raw = &html[tag_end + 1..tag_end + 1 + rel_close];
        let a_close_end = tag_end + 1 + rel_close + 4;
        cursor = a_close_end;

        let Some(href_raw) = extract_attr(tag_open, "href") else {
            continue;
        };
        let Some(url) = unwrap_ddg_href(href_raw) else {
            continue;
        };
        if !seen.insert(url.clone()) {
            continue;
        }
        let title = strip_html_tags(title_raw);
        if title.is_empty() {
            continue;
        }

        // Look ahead up to the next result anchor for `result__snippet`.
        let next_a = low[a_close_end..]
            .find("result__a")
            .map(|x| a_close_end + x)
            .unwrap_or(low.len());
        let block = &html[a_close_end..next_a];
        let block_low = &low[a_close_end..next_a];
        let mut snippet = String::new();
        if let Some(sn_pos) = block_low.find("result__snippet")
            && let Some(sn_gt) = block[sn_pos..].find('>')
        {
            let body_start = sn_pos + sn_gt + 1;
            let body_end = block_low[body_start..]
                .find("</a>")
                .or_else(|| block_low[body_start..].find("</div>"))
                .map(|x| body_start + x)
                .unwrap_or(block.len());
            snippet = truncate_chars(&strip_html_tags(&block[body_start..body_end]), 320);
        }

        let domain = domain_of(&url);
        let content = snippet.clone();
        hits.push(WebSearchHit {
            title,
            url,
            domain,
            snippet,
            content,
            fetched: false,
        });
    }

    hits
}

/// Parses MediaWiki (`wikipedia.org/w/api.php`) JSON search results into [`WebSearchHit`] items.
pub fn parse_wikipedia_search_json(
    body: &str,
    lang: &str,
    max_results: usize,
) -> Vec<WebSearchHit> {
    if max_results == 0 || body.trim().is_empty() {
        return Vec::new();
    }
    let Ok(val) = parse_json(body) else {
        return Vec::new();
    };
    let Some(arr) = val
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(JsonValue::as_array)
    else {
        return Vec::new();
    };

    let lang_low = lang.trim().to_ascii_lowercase();
    let clean_lang = if lang_low.len() == 2 && lang_low.bytes().all(|b| b.is_ascii_lowercase()) {
        lang_low.as_str()
    } else {
        "en"
    };
    let mut hits = Vec::new();
    for item in arr {
        if hits.len() >= max_results {
            break;
        }
        let Some(title) = item.get("title").and_then(JsonValue::as_str) else {
            continue;
        };
        let slug = url_encode_query(&title.replace(' ', "_")).replace('+', "%20");
        let url = format!("https://{clean_lang}.wikipedia.org/wiki/{slug}");
        if !is_safe_public_web_url(&url) {
            continue;
        }
        let snippet_raw = item
            .get("snippet")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let snippet = truncate_chars(&strip_html_tags(snippet_raw), 320);
        let content = snippet.clone();
        hits.push(WebSearchHit {
            title: title.to_owned(),
            url,
            domain: format!("{clean_lang}.wikipedia.org"),
            snippet,
            content,
            fetched: false,
        });
    }
    hits
}

/// Parses SearXNG JSON (`format=json`) results into [`WebSearchHit`] items.
pub fn parse_searxng_json(body: &str, max_results: usize) -> Vec<WebSearchHit> {
    let Ok(val) = parse_json(body) else {
        return Vec::new();
    };
    let Some(arr) = val.get("results").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    for item in arr {
        if hits.len() >= max_results {
            break;
        }
        let Some(url) = item.get("url").and_then(JsonValue::as_str) else {
            continue;
        };
        if !is_safe_public_web_url(url) || !seen.insert(url.to_owned()) {
            continue;
        }
        let title = item
            .get("title")
            .and_then(JsonValue::as_str)
            .unwrap_or(url)
            .trim()
            .to_owned();
        let snippet = truncate_chars(
            &strip_html_tags(
                item.get("content")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
            320,
        );
        let content = snippet.clone();
        hits.push(WebSearchHit {
            title,
            url: url.to_owned(),
            domain: domain_of(url),
            snippet,
            content,
            fetched: false,
        });
    }
    hits
}

/// Parses Brave Web Search API JSON (`web.results[]`) into [`WebSearchHit`] items.
pub fn parse_brave_json(body: &str, max_results: usize) -> Vec<WebSearchHit> {
    let Ok(val) = parse_json(body) else {
        return Vec::new();
    };
    let Some(arr) = val
        .get("web")
        .and_then(|w| w.get("results"))
        .and_then(JsonValue::as_array)
    else {
        return Vec::new();
    };
    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    for item in arr {
        if hits.len() >= max_results {
            break;
        }
        let Some(url) = item.get("url").and_then(JsonValue::as_str) else {
            continue;
        };
        if !is_safe_public_web_url(url) || !seen.insert(url.to_owned()) {
            continue;
        }
        let title = item
            .get("title")
            .and_then(JsonValue::as_str)
            .unwrap_or(url)
            .trim()
            .to_owned();
        let snippet = truncate_chars(
            &strip_html_tags(
                item.get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
            320,
        );
        let content = snippet.clone();
        hits.push(WebSearchHit {
            title,
            url: url.to_owned(),
            domain: domain_of(url),
            snippet,
            content,
            fetched: false,
        });
    }
    hits
}

/// Parses Tavily Search API JSON (`results[]`) into [`WebSearchHit`] items.
pub fn parse_tavily_json(body: &str, max_results: usize) -> Vec<WebSearchHit> {
    let Ok(val) = parse_json(body) else {
        return Vec::new();
    };
    let Some(arr) = val.get("results").and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut hits = Vec::new();
    let mut seen = HashSet::new();
    for item in arr {
        if hits.len() >= max_results {
            break;
        }
        let Some(url) = item.get("url").and_then(JsonValue::as_str) else {
            continue;
        };
        if !is_safe_public_web_url(url) || !seen.insert(url.to_owned()) {
            continue;
        }
        let title = item
            .get("title")
            .and_then(JsonValue::as_str)
            .unwrap_or(url)
            .trim()
            .to_owned();
        let raw_content = item
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let snippet = truncate_chars(&strip_html_tags(raw_content), 320);
        let content = truncate_chars(&strip_html_tags(raw_content), MAX_PAGE_EXCERPT_CHARS);
        hits.push(WebSearchHit {
            title,
            url: url.to_owned(),
            domain: domain_of(url),
            snippet,
            content,
            fetched: !raw_content.trim().is_empty(),
        });
    }
    hits
}

fn validate_searxng_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() || trimmed.contains(char::is_whitespace) || trimmed.contains("..") {
        return None;
    }
    if trimmed.starts_with("https://")
        || trimmed.starts_with("http://127.0.0.1")
        || trimmed.starts_with("http://localhost")
        || trimmed.starts_with("http://[::1]")
    {
        Some(trimmed.to_owned())
    } else {
        None
    }
}

fn curl_text(
    url: &str,
    headers: &[(&str, &str)],
    post_json: Option<&str>,
    timeout_secs: u64,
) -> std::result::Result<String, String> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let t_str = timeout_secs.clamp(3, 15).to_string();
    let max_bytes = MAX_SEARCH_BODY_BYTES.to_string();
    let mut cmd = Command::new(curl_bin);
    crate::configure_silent_command(&mut cmd);
    cmd.arg("-sSLf")
        .arg("--max-time")
        .arg(&t_str)
        .arg("--max-filesize")
        .arg(&max_bytes)
        .arg("-A")
        .arg("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36");
    for (k, v) in headers {
        cmd.arg("-H").arg(format!("{k}: {v}"));
    }
    if let Some(body) = post_json {
        cmd.arg("-X")
            .arg("POST")
            .arg("-H")
            .arg("Content-Type: application/json")
            .arg("-d")
            .arg(body);
    }
    cmd.arg(url);
    let output = cmd
        .output()
        .map_err(|e| format!("failed to run `{curl_bin}`: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "HTTP request failed with status {}",
            output.status.code().unwrap_or(-1)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Detects primary international Wikipedia language editions from Unicode script blocks and
/// natural language cues so global queries (CJK, Arabic, Indic, Cyrillic, European, SEA, EN) route cleanly.
pub fn detect_query_wiki_langs(q: &str) -> Vec<&'static str> {
    let mut has_jp_kana = false;
    let mut has_cjk = false;
    let mut has_hangul = false;
    let mut has_arabic = false;
    let mut has_devanagari = false;
    let mut has_tamil = false;
    let mut has_bengali = false;
    let mut has_thai = false;
    let mut has_cyrillic = false;

    for ch in q.chars() {
        let u = ch as u32;
        if (0x3040..=0x30FF).contains(&u) || (0x31F0..=0x31FF).contains(&u) {
            has_jp_kana = true;
        } else if (0xAC00..=0xD7AF).contains(&u) || (0x1100..=0x11FF).contains(&u) {
            has_hangul = true;
        } else if (0x4E00..=0x9FFF).contains(&u) || (0x3400..=0x4DBF).contains(&u) {
            has_cjk = true;
        } else if (0x0600..=0x06FF).contains(&u) || (0x0750..=0x077F).contains(&u) {
            has_arabic = true;
        } else if (0x0900..=0x097F).contains(&u) {
            has_devanagari = true;
        } else if (0x0B80..=0x0BFF).contains(&u) {
            has_tamil = true;
        } else if (0x0980..=0x09FF).contains(&u) {
            has_bengali = true;
        } else if (0x0E00..=0x0E7F).contains(&u) {
            has_thai = true;
        } else if (0x0400..=0x04FF).contains(&u) {
            has_cyrillic = true;
        }
    }

    // Check Japanese Kana before CJK Unified Ideographs so Kanji+Kana routes to `ja`.
    let mut langs: Vec<&'static str> = Vec::new();
    if has_jp_kana {
        langs.push("ja");
    } else if has_hangul {
        langs.push("ko");
    } else if has_cjk {
        langs.push("zh");
    }
    if has_arabic {
        langs.push("ar");
    }
    if has_devanagari {
        langs.push("hi");
    }
    if has_tamil {
        langs.push("ta");
    }
    if has_bengali {
        langs.push("bn");
    }
    if has_thai {
        langs.push("th");
    }
    if has_cyrillic {
        langs.push("ru");
    }

    if !langs.is_empty() {
        langs.push("en");
        return langs;
    }

    let low = q.to_lowercase();
    let words: HashSet<&str> = low
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    let has_any = |kws: &[&str]| kws.iter().any(|kw| words.contains(kw));

    if q.chars().any(|c| matches!(c, 'ß' | 'ä' | 'ö' | 'ü' | 'Ä' | 'Ö' | 'Ü'))
        || has_any(&["und", "der", "die", "das", "wie", "warum", "was", "ist", "deutschland"])
    {
        langs.push("de");
    } else if q.chars().any(|c| matches!(c, 'é' | 'è' | 'ê' | 'à' | 'ç' | 'ù' | 'ô'))
        || has_any(&["est", "pour", "dans", "avec", "quoi", "comment", "pourquoi", "france", "histoire"])
    {
        langs.push("fr");
    } else if q.chars().any(|c| matches!(c, 'ñ' | '¿' | '¡'))
        || has_any(&["qué", "como", "cómo", "para", "sobre", "historia", "españa", "donde", "dónde"])
    {
        langs.push("es");
    } else if q.chars().any(|c| matches!(c, 'ã' | 'õ'))
        || has_any(&["você", "sobre", "história", "brasil", "portugal"])
    {
        langs.push("pt");
    } else if has_any(&["bagaimana", "mengapa", "indonesia", "jakarta", "pemerintah"]) {
        langs.push("id");
    } else if has_any(&[
        "apa", "apakah", "siapa", "bila", "dimana", "kenapa", "berapa", "malaysia", "kerajaan",
        "universiti", "sejarah", "terkini", "harga", "hukum", "syarikat",
    ]) {
        langs.push("ms");
    }

    langs.push("en");
    langs
}

fn enrich_top_hits(hits: &mut [WebSearchHit], limit: usize) {
    let take = hits.len().min(limit);
    if take == 0 {
        return;
    }
    let urls: Vec<(usize, String)> = hits
        .iter()
        .enumerate()
        .take(take)
        .filter(|(_, h)| !h.fetched && is_safe_public_web_url(&h.url) && is_crawlable_page_url(&h.url))
        .map(|(i, h)| (i, h.url.clone()))
        .collect();
    if urls.is_empty() {
        return;
    }

    let fetched: Vec<(usize, String, String)> = std::thread::scope(|scope| {
        let handles: Vec<_> = urls
            .into_iter()
            .map(|(idx, u)| {
                scope.spawn(move || {
                    let res = fetch_url_resource(&u, 5).ok()?;
                    let (title, md) = html_to_clean_markdown(&res.body);
                    let clean_md = truncate_chars(
                        &md.split_whitespace().collect::<Vec<_>>().join(" "),
                        MAX_PAGE_EXCERPT_CHARS,
                    );
                    if clean_md.len() < 40 {
                        return None;
                    }
                    Some((idx, title, clean_md))
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok().flatten())
            .collect()
    });

    for (idx, title, excerpt) in fetched {
        if let Some(hit) = hits.get_mut(idx) {
            if !title.is_empty() && hit.title.len() < 8 {
                hit.title = title;
            }
            hit.content = excerpt;
            hit.fetched = true;
        }
    }
}

/// Executes a live, SSRF-protected web search using the configured provider (`auto`, `searxng`,
/// `brave`, or `tavily`).
pub fn execute_web_search(req: &WebSearchRequest) -> WebSearchResponse {
    let started = Instant::now();
    let q = req.query.trim();
    if q.is_empty() {
        return WebSearchResponse {
            ok: false,
            query: String::new(),
            provider_used: "none".to_owned(),
            elapsed_ms: 0,
            hits: Vec::new(),
            note: "Search query cannot be empty.".to_owned(),
        };
    }

    let max_results = req.max_results.clamp(1, 6);
    let prov = req.provider.trim().to_ascii_lowercase();
    let enc_q = url_encode_query(q);
    let mut provider_used = if prov.is_empty() { "auto" } else { prov.as_str() }.to_owned();
    let mut hits: Vec<WebSearchHit> = Vec::new();
    let mut note = String::new();

    match prov.as_str() {
        "searxng" => {
            let Some(base) = req.searxng_url.as_deref().and_then(validate_searxng_url) else {
                return WebSearchResponse {
                    ok: false,
                    query: q.to_owned(),
                    provider_used: "searxng".to_owned(),
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    hits,
                    note: "Invalid SearXNG URL (must use https:// or local http://127.0.0.1)."
                        .to_owned(),
                };
            };
            let url = format!("{base}/search?q={enc_q}&format=json");
            match curl_text(&url, &[], None, 7) {
                Ok(body) => hits = parse_searxng_json(&body, max_results),
                Err(e) => note = format!("SearXNG unreachable: {e}"),
            }
        }
        "brave" => {
            let key = req.api_key.as_deref().map(str::trim).unwrap_or("");
            if key.is_empty() {
                return WebSearchResponse {
                    ok: false,
                    query: q.to_owned(),
                    provider_used: "brave".to_owned(),
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    hits,
                    note: "Brave Search API key is required in Web Search settings.".to_owned(),
                };
            }
            let url = format!(
                "https://api.search.brave.com/res/v1/web/search?q={enc_q}&count={max_results}"
            );
            match curl_text(&url, &[("X-Subscription-Token", key)], None, 7) {
                Ok(body) => hits = parse_brave_json(&body, max_results),
                Err(e) => note = format!("Brave Search request failed: {e}"),
            }
        }
        "tavily" => {
            let key = req.api_key.as_deref().map(str::trim).unwrap_or("");
            if key.is_empty() {
                return WebSearchResponse {
                    ok: false,
                    query: q.to_owned(),
                    provider_used: "tavily".to_owned(),
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    hits,
                    note: "Tavily API key is required in Web Search settings.".to_owned(),
                };
            }
            let payload = format!(
                r#"{{"api_key":{},"query":{},"search_depth":"basic","max_results":{max_results}}}"#,
                json_string(key),
                json_string(q),
            );
            match curl_text("https://api.tavily.com/search", &[], Some(&payload), 8) {
                Ok(body) => hits = parse_tavily_json(&body, max_results),
                Err(e) => note = format!("Tavily Search request failed: {e}"),
            }
        }
        _ => {
            // Auto mode: fast zero-key DuckDuckGo HTML first, then Wikipedia API fallback.
            let ddg_url = format!("https://html.duckduckgo.com/html/?q={enc_q}");
            if let Ok(html) = curl_text(&ddg_url, &[], None, 6) {
                hits = parse_ddg_html_results(&html, max_results);
                if !hits.is_empty() {
                    provider_used = "duckduckgo".to_owned();
                }
            }
            if hits.is_empty() {
                let langs = detect_query_wiki_langs(q);
                for lang in langs {
                    let wp_url = format!(
                        "https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch={enc_q}&srlimit={max_results}&format=json&utf8=1"
                    );
                    if let Ok(body) = curl_text(&wp_url, &[], None, 5) {
                        let wp_hits = parse_wikipedia_search_json(&body, lang, max_results);
                        if !wp_hits.is_empty() {
                            hits.extend(wp_hits);
                            provider_used = format!("wikipedia-{lang}");
                            if hits.len() >= max_results {
                                break;
                            }
                        }
                    }
                }
                hits.truncate(max_results);
            }
            if hits.is_empty() && note.is_empty() {
                note = "No public search results found or device is offline.".to_owned();
            }
        }
    }

    if req.fetch_pages && !hits.is_empty() {
        enrich_top_hits(&mut hits, 2);
    }

    WebSearchResponse {
        ok: true,
        query: q.to_owned(),
        provider_used,
        elapsed_ms: started.elapsed().as_millis() as u64,
        hits,
        note,
    }
}

/// Serializes [`WebSearchResponse`] as JSON for `POST /api/studio/web-search`.
pub fn format_web_search_response_json(resp: &WebSearchResponse) -> String {
    let hits_json = resp
        .hits
        .iter()
        .map(|h| {
            format!(
                r#"{{"title":{},"url":{},"domain":{},"snippet":{},"content":{},"fetched":{}}}"#,
                json_string(&h.title),
                json_string(&h.url),
                json_string(&h.domain),
                json_string(&h.snippet),
                json_string(&h.content),
                h.fetched,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        r#"{{"ok":{},"query":{},"provider_used":{},"elapsed_ms":{},"hits":[{}],"note":{}}}"#,
        resp.ok,
        json_string(&resp.query),
        json_string(&resp.provider_used),
        resp.elapsed_ms,
        hits_json,
        json_string(&resp.note),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_encode_and_decode_handle_spaces_and_unicode() {
        let enc = url_encode_query("cipanion local AI 2026");
        assert_eq!(enc, "cipanion+local+AI+2026");
        assert_eq!(url_decode_component(&enc), "cipanion local AI 2026");
    }

    #[test]
    fn parse_ddg_html_unwraps_uddg_decodes_entities_and_blocks_ssrf() {
        let html = r#"
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Ftapirusdb.com%2Fcipanion&amp;rut=123">Cipanion &amp; TapirusDB</a>
          <a class="result__snippet">Run local AI models privately with <b>Pure Rust</b>.</a>
        </div>
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=http%3A%2F%2F127.0.0.1%3A8080%2Fadmin">Local SSRF Target</a>
          <a class="result__snippet">Should be rejected cleanly.</a>
        </div>
        <div class="result">
          <a class="result__a" href="https://docs.rs/tokio/latest/tokio/">Tokio Docs</a>
          <a class="result__snippet">Asynchronous runtime for Rust.</a>
        </div>"#;

        let hits = parse_ddg_html_results(html, 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].url, "https://tapirusdb.com/cipanion");
        assert_eq!(hits[0].title, "Cipanion & TapirusDB");
        assert_eq!(hits[0].domain, "tapirusdb.com");
        assert!(hits[0].snippet.contains("Pure Rust"));
        assert_eq!(hits[1].url, "https://docs.rs/tokio/latest/tokio/");
        assert!(!hits.iter().any(|h| h.url.contains("127.0.0.1")));
    }

    #[test]
    fn parse_wikipedia_searxng_brave_and_tavily_json_results() {
        let wp_json = r#"{"query":{"search":[{"title":"Rust (programming language)","snippet":"<span class=\"searchmatch\">Rust</span> is a systems language."}]}}"#;
        let wp = parse_wikipedia_search_json(wp_json, "en", 3);
        assert_eq!(wp.len(), 1);
        assert_eq!(
            wp[0].url,
            "https://en.wikipedia.org/wiki/Rust_%28programming_language%29"
        );
        assert_eq!(wp[0].snippet, "Rust is a systems language.");

        let sx_json = r#"{"results":[{"url":"https://example.org/post","title":"Example","content":"Hello world"},{"url":"http://192.168.1.1/","title":"LAN","content":"blocked"}]}"#;
        let sx = parse_searxng_json(sx_json, 4);
        assert_eq!(sx.len(), 1);
        assert_eq!(sx[0].domain, "example.org");

        let br_json = r#"{"web":{"results":[{"url":"https://rust-lang.org","title":"Rust","description":"Fast & reliable"}]}}"#;
        let br = parse_brave_json(br_json, 4);
        assert_eq!(br.len(), 1);
        assert_eq!(br[0].snippet, "Fast & reliable");

        let tv_json = r#"{"results":[{"url":"https://docs.python.org","title":"Python","content":"Full extracted web content here"}]}"#;
        let tv = parse_tavily_json(tv_json, 4);
        assert_eq!(tv.len(), 1);
        assert!(tv[0].fetched);
        assert!(tv[0].content.contains("Full extracted web content"));

        let zh_wp = parse_wikipedia_search_json(wp_json, "zh", 2);
        assert!(zh_wp[0].url.starts_with("https://zh.wikipedia.org/wiki/"));
    }

    #[test]
    fn detect_query_wiki_langs_covers_global_scripts_and_languages() {
        assert_eq!(detect_query_wiki_langs("人工智能最新进展"), vec!["zh", "en"]);
        assert_eq!(detect_query_wiki_langs("東京の天気予報"), vec!["ja", "en"]);
        assert_eq!(detect_query_wiki_langs("한국 인공지능 뉴스"), vec!["ko", "en"]);
        assert_eq!(detect_query_wiki_langs("الذكاء الاصطناعي في التعليم"), vec!["ar", "en"]);
        assert_eq!(detect_query_wiki_langs("भारत में एआई"), vec!["hi", "en"]);
        assert_eq!(detect_query_wiki_langs("histoire de France Paris"), vec!["fr", "en"]);
        assert_eq!(detect_query_wiki_langs("Was ist Künstliche Intelligenz"), vec!["de", "en"]);
        assert_eq!(detect_query_wiki_langs("¿Cómo funciona la energía solar?"), vec!["es", "en"]);
        assert_eq!(detect_query_wiki_langs("apakah sejarah Malaysia"), vec!["ms", "en"]);
        assert_eq!(detect_query_wiki_langs("Rust async runtime performance"), vec!["en"]);
    }
}
