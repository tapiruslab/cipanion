//! Pure-Rust, zero-dependency **Same-Domain Web Crawler, Sitemap/llms.txt Discovery,
//! GitHub Repository Smart Fetcher & Rich HTML-to-Markdown Extractor**.
//!
//! Used by Cipanion Studio's `/api/studio/rag/ingest-url` and `/api/studio/rag/resync-urls`
//! endpoints to fetch single articles (`max_depth = 0`) or crawl multi-page documentation
//! sections (`max_depth = 1..=3`, `max_pages = 1..=50`, prefix-scoped, same-domain).

use std::collections::{HashSet, VecDeque};
use std::process::Command;

use crate::json::{JsonValue, parse_json};
use crate::rag::{is_readable_grounding_text, sha256_hex};

/// Maximum URL crawl depth allowed for a single Studio web ingest job.
pub const MAX_WEB_CRAWL_DEPTH: usize = 3;
/// Maximum pages fetched per Studio web crawl job.
pub const MAX_WEB_CRAWL_PAGES: usize = 50;
/// Maximum HTTP response payload accepted per crawled page (5 MiB).
pub const MAX_WEB_PAGE_BYTES: usize = 5 * 1024 * 1024;

/// Parsed URL components without any external `url` crate dependency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: Option<u16>,
    pub path: String,
    pub query: Option<String>,
}

impl ParsedUrl {
    /// Returns `"scheme://host[:port]"` without trailing slash.
    pub fn origin(&self) -> String {
        let host_fmt = if self.host.contains(':') && !self.host.starts_with('[') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        match self.port {
            Some(p) => format!("{}://{host_fmt}:{p}", self.scheme),
            None => format!("{}://{host_fmt}", self.scheme),
        }
    }

    /// Formats back to a canonical URL string.
    pub fn to_url_string(&self) -> String {
        let mut out = self.origin();
        out.push_str(&self.path);
        if let Some(ref q) = self.query
            && !q.is_empty()
        {
            out.push('?');
            out.push_str(q);
        }
        out
    }
}

/// Configuration for crawling a website or fetching a single page.
#[derive(Debug, Clone)]
pub struct WebCrawlConfig {
    pub seed_url: String,
    pub max_depth: usize,
    pub max_pages: usize,
    pub path_prefix: Option<String>,
    pub same_path_prefix: bool,
    pub use_sitemap: bool,
    pub timeout_secs: u64,
}

impl Default for WebCrawlConfig {
    fn default() -> Self {
        Self {
            seed_url: String::new(),
            max_depth: 0,
            max_pages: 15,
            path_prefix: None,
            same_path_prefix: true,
            use_sitemap: true,
            timeout_secs: 20,
        }
    }
}

/// Raw HTTP resource returned by the network fetcher or an offline test double.
#[derive(Debug, Clone)]
pub struct FetchedResource {
    pub final_url: String,
    pub content_type: String,
    pub body: String,
}

/// Extracted web page ready for semantic chunking & RAG indexing.
#[derive(Debug, Clone)]
pub struct CrawledPage {
    pub url: String,
    pub title: String,
    pub markdown: String,
    pub depth: usize,
    pub from_sitemap: bool,
}

/// Outcome of a web fetch/crawl job.
#[derive(Debug, Clone)]
pub struct WebCrawlReport {
    pub seed_url: String,
    pub effective_prefix: String,
    pub github_mode: bool,
    pub sitemap_urls_found: usize,
    pub pages: Vec<CrawledPage>,
    pub errors: Vec<String>,
}

/// Parses an HTTP/HTTPS URL into normalized components, stripping any `#fragment` and default
/// ports (`:80` for http, `:443` for https).
pub fn parse_url(raw: &str) -> Option<ParsedUrl> {
    let trimmed = raw.trim();
    let (scheme_raw, rest) = trimmed.split_once("://")?;
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }

    let no_frag = rest.split('#').next().unwrap_or(rest);
    if no_frag.is_empty() {
        return None;
    }

    let auth_end = no_frag.find(['/', '?']).unwrap_or(no_frag.len());
    let authority_raw = &no_frag[..auth_end];
    let after_auth = &no_frag[auth_end..];
    if authority_raw.is_empty() {
        return None;
    }

    // Reject embedded credentials `user:pass@host` and ignore anything before '@'.
    let host_port = authority_raw.rsplit('@').next().unwrap_or(authority_raw);
    if host_port.is_empty() || host_port.chars().any(char::is_whitespace) {
        return None;
    }

    let (host, port) = if let Some(inner) = host_port.strip_prefix('[') {
        let close = inner.find(']')?;
        let ipv6 = inner[..close].to_ascii_lowercase();
        let after_bracket = &inner[close + 1..];
        let parsed_port = if let Some(p_str) = after_bracket.strip_prefix(':') {
            p_str.parse::<u16>().ok()
        } else {
            None
        };
        (ipv6, parsed_port)
    } else if let Some((h, p_str)) = host_port.rsplit_once(':') {
        if !p_str.is_empty() && p_str.chars().all(|c| c.is_ascii_digit()) {
            (h.to_ascii_lowercase(), p_str.parse::<u16>().ok())
        } else {
            (host_port.to_ascii_lowercase(), None)
        }
    } else {
        (host_port.to_ascii_lowercase(), None)
    };

    if host.is_empty() {
        return None;
    }

    let default_port = if scheme == "https" { 443 } else { 80 };
    let port = port.filter(|&p| p != default_port && p != 0);

    let (raw_path, raw_query) = match after_auth.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (after_auth, None),
    };

    let normalized_path = normalize_url_path(if raw_path.is_empty() { "/" } else { raw_path });
    let normalized_query = raw_query.and_then(clean_tracking_query);

    Some(ParsedUrl {
        scheme,
        host,
        port,
        path: normalized_path,
        query: normalized_query,
    })
}

fn normalize_url_path(raw_path: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    for seg in raw_path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            stack.pop();
        } else {
            stack.push(seg);
        }
    }
    if stack.is_empty() {
        return "/".to_owned();
    }
    format!("/{}", stack.join("/"))
}

fn clean_tracking_query(raw_query: &str) -> Option<String> {
    let kept: Vec<&str> = raw_query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter(|pair| {
            let key = pair.split('=').next().unwrap_or("").to_ascii_lowercase();
            !key.starts_with("utm_")
                && !matches!(
                    key.as_str(),
                    "fbclid" | "gclid" | "msclkid" | "mc_cid" | "mc_eid" | "ref" | "source" | "_hsenc" | "_hsmi"
                )
        })
        .collect();
    if kept.is_empty() {
        None
    } else {
        Some(kept.join("&"))
    }
}

/// Canonicalizes an HTTP/HTTPS URL string (lowercase host, dot-segment resolution, stripped
/// `#fragment` and tracking query params).
pub fn canonicalize_url(raw: &str) -> Option<String> {
    parse_url(raw).map(|u| u.to_url_string())
}

/// Resolves a possibly relative HTML `href` against `base_url` and returns the canonicalized
/// `http://` / `https://` URL, or `None` for non-web schemes (`mailto:`, `javascript:`, etc.).
pub fn resolve_link(base_url: &str, href: &str) -> Option<String> {
    let decoded = decode_html_entities(href.trim());
    let link = decoded.trim();
    if link.is_empty() || link.starts_with('#') {
        return None;
    }
    let lower = link.to_ascii_lowercase();
    if lower.starts_with("mailto:")
        || lower.starts_with("tel:")
        || lower.starts_with("javascript:")
        || lower.starts_with("data:")
        || lower.starts_with("blob:")
    {
        return None;
    }

    let base = parse_url(base_url)?;
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return canonicalize_url(link);
    }
    if let Some(proto_rel) = link.strip_prefix("//") {
        return canonicalize_url(&format!("{}:{}{proto_rel}", base.scheme, "//"));
    }
    if link.starts_with('/') {
        return canonicalize_url(&format!("{}{link}", base.origin()));
    }
    if link.starts_with('?') {
        return canonicalize_url(&format!("{}{}{link}", base.origin(), base.path));
    }

    // Relative link (`guide/install` or `../api`): preserve directory trailing slash on base_url
    // per RFC 3986 so `../releases` from `/cipanion/learn/` resolves to `/cipanion/releases`.
    let raw_after_scheme = base_url.trim().split_once("://").map(|(_, r)| r).unwrap_or("");
    let raw_after_auth = raw_after_scheme
        .split_once('/')
        .map(|(_, p)| format!("/{p}"))
        .unwrap_or_else(|| "/".to_owned());
    let raw_path_only = raw_after_auth.split(['?', '#']).next().unwrap_or("/");
    let base_dir = if raw_path_only.ends_with('/') {
        base.path.as_str()
    } else if let Some((dir, _)) = base.path.rsplit_once('/') {
        if dir.is_empty() { "/" } else { dir }
    } else {
        "/"
    };
    let joined = if base_dir == "/" {
        format!("{}/{link}", base.origin())
    } else {
        format!("{}{base_dir}/{link}", base.origin())
    };
    canonicalize_url(&joined)
}

/// Validates that `url` is a public `http://` or `https://` address (blocks loopback, link-local,
/// RFC1918 private LAN IPs, `.local` hosts, and private IPv6 ranges).
pub fn is_safe_public_web_url(url: &str) -> bool {
    let Some(parsed) = parse_url(url) else {
        return false;
    };
    if parsed.scheme != "http" && parsed.scheme != "https" {
        return false;
    }
    let h = parsed.host.trim_matches(['[', ']']).to_ascii_lowercase();
    if h.is_empty()
        || h == "localhost"
        || h.ends_with(".localhost")
        || h.ends_with(".local")
        || h.ends_with(".internal")
        || h == "0.0.0.0"
        || h == "::1"
        || h == "::"
        || h.starts_with("fe80:")
        || h.starts_with("fc")
        || h.starts_with("fd")
    {
        return false;
    }

    let octets: Vec<u8> = h.split('.').filter_map(|p| p.parse::<u8>().ok()).collect();
    if octets.len() == 4 && h.split('.').count() == 4 {
        let [a, b, _, _] = [octets[0], octets[1], octets[2], octets[3]];
        if a == 127
            || a == 10
            || a == 0
            || (a == 192 && b == 168)
            || (a == 169 && b == 254)
            || (a == 172 && (16..=31).contains(&b))
        {
            return false;
        }
    }
    true
}

/// Returns `true` when the URL path looks like an HTML/text/Markdown web page rather than an
/// image, archive, binary installer, font, or media file.
pub fn is_crawlable_page_url(url: &str) -> bool {
    let Some(parsed) = parse_url(url) else {
        return false;
    };
    let lower_path = parsed.path.to_ascii_lowercase();
    let last_seg = lower_path.rsplit('/').next().unwrap_or("");
    let Some((_, ext)) = last_seg.rsplit_once('.') else {
        return true;
    };
    !matches!(
        ext,
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "svg" | "ico" | "bmp" | "avif" | "tiff"
            | "pdf" | "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "7z" | "rar"
            | "exe" | "msi" | "msix" | "dmg" | "pkg" | "deb" | "rpm" | "appimage"
            | "mp4" | "mp3" | "wav" | "ogg" | "webm" | "mov" | "avi" | "flac"
            | "woff" | "woff2" | "ttf" | "otf" | "eot"
            | "css" | "js" | "mjs" | "cjs" | "map" | "wasm"
    )
}

fn normalize_prefix(raw: &str) -> String {
    let mut s = raw.trim().to_owned();
    if s.is_empty() {
        return "/".to_owned();
    }
    if !s.starts_with('/') {
        s.insert(0, '/');
    }
    if s.len() > 1 {
        s = s.trim_end_matches('/').to_owned();
    }
    s
}

/// Derives a clean default crawl path prefix from the seed URL's path.
pub fn derive_default_path_prefix(seed_path: &str) -> String {
    let p = seed_path.trim();
    if p.is_empty() || p == "/" {
        return "/".to_owned();
    }
    let clean = p.trim_end_matches('/');
    if clean.is_empty() {
        return "/".to_owned();
    }
    if let Some((parent, last)) = clean.rsplit_once('/') {
        if last.contains('.') {
            return if parent.is_empty() {
                "/".to_owned()
            } else {
                normalize_prefix(parent)
            };
        }
    }
    normalize_prefix(clean)
}

fn canonical_host(host: &str) -> &str {
    host.strip_prefix("www.").unwrap_or(host)
}

/// Checks whether `candidate` belongs to the same site (`www.` equivalent to apex) and lies under
/// `effective_prefix` along a clean path-segment boundary.
pub fn matches_domain_and_prefix(
    seed: &ParsedUrl,
    candidate: &ParsedUrl,
    effective_prefix: &str,
) -> bool {
    if canonical_host(&seed.host) != canonical_host(&candidate.host) {
        return false;
    }
    if seed.port != candidate.port {
        return false;
    }
    let prefix = normalize_prefix(effective_prefix);
    if prefix == "/" {
        return true;
    }
    candidate.path == prefix
        || candidate
            .path
            .strip_prefix(&prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

/// Decodes standard HTML entities (`&amp;`, `&nbsp;`, smart quotes, arrows) as well as numeric
/// decimal (`&#123;`) and hex (`&#x1F600;`) character references cleanly.
pub fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp..];
        if let Some(semi) = after[1..].find(';').filter(|&idx| idx < 14) {
            let entity = &after[1..=semi];
            if let Some(decoded) = resolve_entity(entity) {
                out.push_str(&decoded);
                rest = &after[semi + 2..];
                continue;
            }
        }
        out.push('&');
        rest = &after[1..];
    }
    out.push_str(rest);
    out
}

fn resolve_entity(entity: &str) -> Option<String> {
    if let Some(hex) = entity
        .strip_prefix("#x")
        .or_else(|| entity.strip_prefix("#X"))
    {
        let code = u32::from_str_radix(hex, 16).ok()?;
        let ch = char::from_u32(code)?;
        return Some(ch.to_string());
    }
    if let Some(dec) = entity.strip_prefix('#') {
        let code = dec.parse::<u32>().ok()?;
        let ch = char::from_u32(code)?;
        return Some(ch.to_string());
    }
    let named = match entity {
        "nbsp" => " ",
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" => "'",
        "lsquo" => "'",
        "rsquo" => "'",
        "ldquo" => "\"",
        "rdquo" => "\"",
        "ndash" => "–",
        "mdash" => "—",
        "hellip" => "…",
        "rarr" => "→",
        "larr" => "←",
        "copy" => "©",
        "reg" => "®",
        "trade" => "™",
        "middot" => "·",
        "bull" => "•",
        _ => return None,
    };
    Some(named.to_owned())
}

/// Extracts `<title>...</title>` cleanly, decoding HTML entities.
pub fn extract_html_title(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let Some(start) = lower.find("<title") else {
        return String::new();
    };
    let Some(gt_rel) = lower[start..].find('>') else {
        return String::new();
    };
    let content_start = start + gt_rel + 1;
    let Some(end_rel) = lower[content_start..].find("</title>") else {
        return String::new();
    };
    let raw_title = &html[content_start..content_start + end_rel];
    decode_html_entities(raw_title)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Strips `<script>/<style>/<svg>` inner content and extracts compact lines from a `<footer>`
/// block by turning structural boundaries into newlines.
fn extract_footer_lines(footer_html: &str) -> Vec<String> {
    let mut text = String::new();
    let mut chars = footer_html.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '<' {
            if chars.peek() == Some(&'!') {
                let mut probe = String::new();
                while let Some(&nc) = chars.peek() {
                    probe.push(nc);
                    chars.next();
                    if probe.ends_with("-->") || (!probe.starts_with("!--") && nc == '>') || probe.len() > 16384 {
                        break;
                    }
                }
                continue;
            }
            let mut tag = String::new();
            while let Some(&nc) = chars.peek() {
                chars.next();
                if nc == '>' {
                    break;
                }
                tag.push(nc);
            }
            let tag_lower = tag.trim().to_ascii_lowercase();
            let is_closing = tag_lower.starts_with('/');
            let name = tag_lower
                .strip_prefix('/')
                .unwrap_or(&tag_lower)
                .split(|ch: char| ch.is_whitespace() || ch == '/')
                .next()
                .unwrap_or("");
            if !is_closing && matches!(name, "script" | "style" | "svg" | "noscript") {
                let closing = format!("</{name}");
                let mut buf = String::new();
                while let Some(sc) = chars.next() {
                    buf.push(sc);
                    if buf.len() > closing.len() + 16 {
                        let drain_to = buf.len() - (closing.len() + 4);
                        if let Some((cut, _)) = buf.char_indices().find(|&(i, _)| i >= drain_to) {
                            buf.drain(..cut);
                        }
                    }
                    if buf.to_ascii_lowercase().ends_with(&closing) {
                        for cc in chars.by_ref() {
                            if cc == '>' {
                                break;
                            }
                        }
                        break;
                    }
                }
                continue;
            }
            if matches!(
                name,
                "p" | "div" | "li" | "br" | "tr" | "section" | "address" | "h1" | "h2" | "h3" | "h4"
                    | "h5" | "h6"
            ) || (is_closing && name == "span")
            {
                text.push('\n');
            } else {
                text.push(' ');
            }
        } else {
            text.push(c);
        }
    }

    let decoded = decode_html_entities(&text);
    decoded
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect()
}

fn push_unique_ci(dest: &mut Vec<String>, seen: &mut HashSet<String>, value: &str) {
    let norm: String = value.split_whitespace().collect::<Vec<_>>().join(" ");
    let clean = norm.trim();
    if clean.is_empty() {
        return;
    }
    let key = clean.to_ascii_lowercase();
    if seen.insert(key) {
        dest.push(clean.to_owned());
    }
}

fn collect_jsonld_entity_names(
    val: &JsonValue,
    dest: &mut Vec<String>,
    seen: &mut HashSet<String>,
    depth: usize,
) {
    if depth > 4 {
        return;
    }
    match val {
        JsonValue::String(s) => push_unique_ci(dest, seen, s),
        JsonValue::Array(arr) => {
            for item in arr.iter().take(8) {
                collect_jsonld_entity_names(item, dest, seen, depth + 1);
            }
        }
        JsonValue::Object(map) => {
            if let Some(name) = map.get("name").and_then(JsonValue::as_str) {
                push_unique_ci(dest, seen, name);
            } else if let Some(legal) = map.get("legalName").and_then(JsonValue::as_str) {
                push_unique_ci(dest, seen, legal);
            }
        }
        _ => {}
    }
}

#[derive(Default)]
struct HtmlAttributionAcc {
    authors: Vec<String>,
    publishers: Vec<String>,
    copyrights: Vec<String>,
    seen_a: HashSet<String>,
    seen_p: HashSet<String>,
    seen_c: HashSet<String>,
}

fn inspect_jsonld_node(val: &JsonValue, acc: &mut HtmlAttributionAcc, depth: usize) {
    if depth > 5 {
        return;
    }
    match val {
        JsonValue::Array(arr) => {
            for item in arr.iter().take(16) {
                inspect_jsonld_node(item, acc, depth + 1);
            }
        }
        JsonValue::Object(map) => {
            for k in ["author", "creator"] {
                if let Some(v) = map.get(k) {
                    collect_jsonld_entity_names(v, &mut acc.authors, &mut acc.seen_a, 0);
                }
            }
            if let Some(v) = map.get("publisher") {
                collect_jsonld_entity_names(v, &mut acc.publishers, &mut acc.seen_p, 0);
            }
            if let Some(v) = map.get("copyrightHolder") {
                collect_jsonld_entity_names(v, &mut acc.copyrights, &mut acc.seen_c, 0);
            }
            if let Some(graph) = map.get("@graph") {
                inspect_jsonld_node(graph, acc, depth + 1);
            }
        }
        _ => {}
    }
}

/// Extracts structured page authorship, publisher, and copyright attribution metadata cleanly
/// without importing navigation links or footer boilerplate.
pub fn extract_html_attribution_metadata(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut acc = HtmlAttributionAcc::default();

    // 1. Scan `<meta>` tags inside `<head>` (or document start).
    let head_limit = lower.find("</head>").unwrap_or_else(|| lower.len().min(65536));
    let mut meta_pos = 0usize;
    while meta_pos < head_limit {
        let Some(rel) = lower[meta_pos..head_limit].find("<meta") else {
            break;
        };
        let tag_start = meta_pos + rel;
        let after_tag = tag_start + 5;
        let next_ws = lower
            .as_bytes()
            .get(after_tag)
            .is_some_and(|b| b.is_ascii_whitespace());
        let Some(gt_rel) = lower[after_tag..head_limit].find('>') else {
            break;
        };
        if next_ws && html.is_char_boundary(after_tag) && html.is_char_boundary(after_tag + gt_rel) {
            let tag_inner = &html[after_tag..after_tag + gt_rel];
            let key = extract_html_attr(tag_inner, "name")
                .or_else(|| extract_html_attr(tag_inner, "property"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if let Some(content) = extract_html_attr(tag_inner, "content") {
                let decoded = decode_html_entities(&content);
                match key.as_str() {
                    "author" | "article:author" | "creator" | "dc.creator" | "dcterms.creator" => {
                        push_unique_ci(&mut acc.authors, &mut acc.seen_a, &decoded);
                    }
                    "publisher" | "article:publisher" | "og:site_name" | "application-name" => {
                        push_unique_ci(&mut acc.publishers, &mut acc.seen_p, &decoded);
                    }
                    "copyright" | "dcterms.rights" => {
                        push_unique_ci(&mut acc.copyrights, &mut acc.seen_c, &decoded);
                    }
                    _ => {}
                }
            }
        }
        meta_pos = after_tag + gt_rel + 1;
    }

    // 2. Scan `<script type="application/ld+json">...</script>` blocks.
    let mut script_pos = 0usize;
    while script_pos < lower.len() {
        let Some(rel) = lower[script_pos..].find("<script") else {
            break;
        };
        let s_start = script_pos + rel + 7;
        let Some(gt_rel) = lower[s_start..].find('>') else {
            break;
        };
        let open_end = s_start + gt_rel;
        let Some(close_rel) = lower[open_end + 1..].find("</script>") else {
            break;
        };
        let body_start = open_end + 1;
        let body_end = body_start + close_rel;
        if html.is_char_boundary(s_start)
            && html.is_char_boundary(open_end)
            && html.is_char_boundary(body_start)
            && html.is_char_boundary(body_end)
        {
            let tag_inner = &html[s_start..open_end];
            let is_ld_json = extract_html_attr(tag_inner, "type")
                .is_some_and(|t| t.to_ascii_lowercase().contains("ld+json"));
            if is_ld_json {
                let raw_json = html[body_start..body_end].trim();
                if let Ok(parsed) = parse_json(raw_json) {
                    inspect_jsonld_node(&parsed, &mut acc, 0);
                }
            }
        }
        script_pos = body_end + "</script>".len();
    }

    // 3. Scan compact copyright / attribution lines inside `<footer>...</footer>`.
    const STRONG_ATTR_SIGNALS: &[&str] = &[
        "©",
        "all rights reserved",
        "created by",
        "built by",
        "developed by",
        "maintained by",
        "founded by",
        "author:",
        "licensor",
        "licensed under",
    ];
    let mut footer_pos = 0usize;
    while footer_pos < lower.len() && acc.copyrights.len() < 3 {
        let Some(rel) = lower[footer_pos..].find("<footer") else {
            break;
        };
        let f_start = footer_pos + rel + 7;
        let after_ok = lower
            .as_bytes()
            .get(f_start)
            .is_some_and(|&b| b == b'>' || b.is_ascii_whitespace());
        let Some(gt_rel) = lower[f_start..].find('>') else {
            break;
        };
        let body_start = f_start + gt_rel + 1;
        let Some(close_rel) = lower[body_start..].find("</footer>") else {
            break;
        };
        let body_end = body_start + close_rel;
        if after_ok && html.is_char_boundary(body_start) && html.is_char_boundary(body_end) {
            for line in extract_footer_lines(&html[body_start..body_end]) {
                if acc.copyrights.len() >= 3 {
                    break;
                }
                let char_len = line.chars().count();
                if !(10..=180).contains(&char_len) {
                    continue;
                }
                let low_line = line.to_lowercase();
                let has_4digit_year = line
                    .as_bytes()
                    .windows(4)
                    .any(|w| w.iter().all(|b| b.is_ascii_digit()));
                let is_attr = STRONG_ATTR_SIGNALS.iter().any(|sig| low_line.contains(sig))
                    || (low_line.contains("copyright") && has_4digit_year);
                if is_attr {
                    push_unique_ci(&mut acc.copyrights, &mut acc.seen_c, &line);
                }
            }
        }
        footer_pos = body_end + "</footer>".len();
    }

    if acc.authors.is_empty() && acc.publishers.is_empty() && acc.copyrights.is_empty() {
        return String::new();
    }

    let mut lines = vec!["## Page Metadata & Attribution".to_owned()];
    if !acc.authors.is_empty() {
        lines.push(format!("- Author / Creator: {}", acc.authors.join(", ")));
    }
    if !acc.publishers.is_empty() {
        lines.push(format!("- Publisher: {}", acc.publishers.join(", ")));
    }
    if !acc.copyrights.is_empty() {
        lines.push(format!(
            "- Copyright / Attribution: {}",
            acc.copyrights.join(" | ")
        ));
    }

    let mut out = lines.join("\n");
    if out.chars().count() > 500 {
        let truncated: String = out.chars().take(499).collect();
        out = format!("{truncated}…");
    }
    out
}

fn html_to_clean_markdown_parts(html: &str) -> (String, String, String) {
    let title = extract_html_title(html);
    let attribution = extract_html_attribution_metadata(html);
    let body_md = if let Some(region) = extract_primary_content_region(html) {
        let md = convert_html_fragment_to_markdown(&region);
        if md.chars().count() >= 200 {
            md
        } else {
            convert_html_fragment_to_markdown(html)
        }
    } else {
        convert_html_fragment_to_markdown(html)
    };
    (title, body_md, attribution)
}

/// Converts raw HTML into clean Markdown text, returning `(title, markdown)`.
///
/// Strips boilerplate (`script`, `style`, `svg`, `noscript`, `head`, `nav`, `footer`, `aside`,
/// `template`, `iframe`, `form`, `select`, `button`, HTML comments), prefers `<main>`/`<article>`
/// when substantial (`>= 200` chars), preserves fenced `<pre><code>` blocks verbatim, converts
/// HTML tables and headings into crisp Markdown, and appends compact page attribution metadata
/// when available.
pub fn html_to_clean_markdown(html: &str) -> (String, String) {
    let (title, body_md, attribution) = html_to_clean_markdown_parts(html);
    if attribution.is_empty() {
        (title, body_md)
    } else if body_md.trim().is_empty() {
        (title, attribution)
    } else {
        (title, format!("{body_md}\n\n{attribution}"))
    }
}

fn extract_primary_content_region(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    for tag in ["main", "article"] {
        let open_needle = format!("<{tag}");
        let close_needle = format!("</{tag}>");
        if let Some(start) = lower.find(&open_needle) {
            let after_tag = lower[start + open_needle.len()..].chars().next();
            if after_tag.is_none_or(|c| c == '>' || c.is_whitespace())
                && let Some(gt_rel) = lower[start..].find('>')
            {
                let body_start = start + gt_rel + 1;
                if let Some(end_rel) = lower[body_start..].find(&close_needle) {
                    return Some(html[body_start..body_start + end_rel].to_owned());
                }
            }
        }
    }
    None
}

fn convert_html_fragment_to_markdown(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut chars = html.chars().peekable();
    let mut in_pre = false;
    let mut in_inline_code = false;
    let mut in_table = false;
    let mut table_row_cells: Vec<String> = Vec::new();
    let mut current_cell = String::new();
    let mut in_cell = false;
    let mut row_has_header = false;
    let mut table_has_separator = false;

    while let Some(c) = chars.next() {
        if c == '<' {
            // Skip HTML comments `<!-- ... -->`
            if chars.peek() == Some(&'!') {
                let mut probe = String::new();
                while let Some(&nc) = chars.peek() {
                    probe.push(nc);
                    chars.next();
                    if probe.ends_with("-->") || (!probe.starts_with("!--") && nc == '>') {
                        break;
                    }
                    if probe.len() > 65536 {
                        break;
                    }
                }
                continue;
            }

            let mut tag_content = String::new();
            while let Some(&nc) = chars.peek() {
                chars.next();
                if nc == '>' {
                    break;
                }
                tag_content.push(nc);
            }
            let tag_trim = tag_content.trim();
            let tag_lower = tag_trim.to_ascii_lowercase();
            let is_closing = tag_lower.starts_with('/');
            let after_slash = tag_lower.strip_prefix('/').unwrap_or(&tag_lower);
            let clean_name = after_slash
                .split(|ch: char| ch.is_whitespace() || ch == '/')
                .next()
                .unwrap_or("");

            if !is_closing
                && matches!(
                    clean_name,
                    "script"
                        | "style"
                        | "svg"
                        | "noscript"
                        | "head"
                        | "nav"
                        | "footer"
                        | "aside"
                        | "template"
                        | "iframe"
                        | "form"
                        | "select"
                        | "button"
                )
            {
                let closing = format!("</{clean_name}");
                let mut close_buf = String::new();
                while let Some(sc) = chars.next() {
                    close_buf.push(sc);
                    if close_buf.len() > closing.len() + 16 {
                        let drain_to = close_buf.len() - (closing.len() + 4);
                        if let Some((safe_cut, _)) = close_buf.char_indices().find(|&(i, _)| i >= drain_to) {
                            close_buf.drain(..safe_cut);
                        }
                    }
                    if close_buf.to_ascii_lowercase().ends_with(&closing) {
                        for cc in chars.by_ref() {
                            if cc == '>' {
                                break;
                            }
                        }
                        break;
                    }
                }
                continue;
            }

            let target = if in_cell { &mut current_cell } else { &mut out };

            match (is_closing, clean_name) {
                (false, "pre") => {
                    in_pre = true;
                    target.push_str("\n```\n");
                }
                (true, "pre") => {
                    if in_pre {
                        in_pre = false;
                        if !target.ends_with('\n') {
                            target.push('\n');
                        }
                        target.push_str("```\n\n");
                    }
                }
                (false, "code") if !in_pre => {
                    in_inline_code = true;
                    target.push('`');
                }
                (true, "code") if !in_pre && in_inline_code => {
                    in_inline_code = false;
                    target.push('`');
                }
                (false, "table") => {
                    in_table = true;
                    table_has_separator = false;
                    out.push('\n');
                }
                (true, "table") => {
                    in_table = false;
                    in_cell = false;
                    table_row_cells.clear();
                    out.push('\n');
                }
                (false, "tr") if in_table => {
                    table_row_cells.clear();
                    row_has_header = false;
                }
                (false, "th") | (false, "td") if in_table => {
                    in_cell = true;
                    if clean_name == "th" {
                        row_has_header = true;
                    }
                    current_cell.clear();
                }
                (true, "th") | (true, "td") if in_table && in_cell => {
                    let cell_txt = decode_html_entities(&current_cell)
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .replace('|', "\\|");
                    table_row_cells.push(cell_txt);
                    current_cell.clear();
                    in_cell = false;
                }
                (true, "tr") if in_table => {
                    if in_cell {
                        let cell_txt = decode_html_entities(&current_cell)
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ")
                            .replace('|', "\\|");
                        table_row_cells.push(cell_txt);
                        current_cell.clear();
                        in_cell = false;
                    }
                    if !table_row_cells.is_empty() {
                        out.push_str("| ");
                        out.push_str(&table_row_cells.join(" | "));
                        out.push_str(" |\n");
                        if row_has_header && !table_has_separator {
                            out.push('|');
                            for _ in 0..table_row_cells.len() {
                                out.push_str(" --- |");
                            }
                            out.push('\n');
                            table_has_separator = true;
                        }
                        table_row_cells.clear();
                    }
                }
                (false, "h1") => target.push_str("\n# "),
                (false, "h2") => target.push_str("\n## "),
                (false, "h3") => target.push_str("\n### "),
                (false, "h4") => target.push_str("\n#### "),
                (false, "h5") => target.push_str("\n##### "),
                (false, "h6") => target.push_str("\n###### "),
                (false, "li") => target.push_str("\n- "),
                (false, "blockquote") => target.push_str("\n> "),
                (false, "hr") => target.push_str("\n---\n"),
                (false, "br") => target.push('\n'),
                (_, "p" | "div" | "section" | "article" | "ul" | "ol" | "dl" | "dt" | "dd")
                | (true, "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "li" | "blockquote") => {
                    target.push('\n');
                }
                _ => {}
            }
        } else if in_cell {
            current_cell.push(c);
        } else {
            out.push(c);
        }
    }

    let decoded = decode_html_entities(&out);
    normalize_markdown_preserving_code(&decoded)
}

fn normalize_markdown_preserving_code(raw: &str) -> String {
    let mut result: Vec<String> = Vec::new();
    let mut inside_fence = false;
    let mut code_buf: Vec<String> = Vec::new();

    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let trim = line.trim();
        if trim == "```" {
            if !inside_fence {
                inside_fence = true;
                code_buf.clear();
            } else {
                inside_fence = false;
                let code_body = code_buf.join("\n").trim().to_owned();
                if !code_body.is_empty() {
                    result.push(format!("```\n{code_body}\n```"));
                }
                code_buf.clear();
            }
            continue;
        }
        if inside_fence {
            code_buf.push(line.trim_end().to_owned());
        } else if trim.starts_with('|') && trim.ends_with('|') {
            // Keep adjacent Markdown table lines tightly grouped with single newline inside result.
            if let Some(last) = result.last_mut()
                && last.starts_with('|')
                && last.ends_with('|')
            {
                last.push('\n');
                last.push_str(trim);
            } else {
                result.push(trim.to_owned());
            }
        } else {
            let norm: String = line.split_whitespace().collect::<Vec<_>>().join(" ");
            if !norm.is_empty() {
                result.push(norm);
            }
        }
    }

    if inside_fence && !code_buf.is_empty() {
        let code_body = code_buf.join("\n").trim().to_owned();
        if !code_body.is_empty() {
            result.push(format!("```\n{code_body}\n```"));
        }
    }

    result.join("\n\n")
}

/// Extracts and canonicalizes `<a href="...">` links from raw HTML relative to `base_url`.
pub fn extract_html_links(html: &str, base_url: &str) -> Vec<String> {
    let mut links = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut chars = html.chars().peekable();

    while let Some(c) = chars.next() {
        if c != '<' {
            continue;
        }
        let mut tag = String::new();
        while let Some(&nc) = chars.peek() {
            chars.next();
            if nc == '>' {
                break;
            }
            tag.push(nc);
        }
        let trimmed = tag.trim_start();
        if !(trimmed.starts_with("a ") || trimmed.starts_with("A "))
            && !(trimmed.starts_with("a\t") || trimmed.starts_with("A\t"))
            && !(trimmed.starts_with("a\n") || trimmed.starts_with("A\n"))
        {
            continue;
        }
        if let Some(href) = extract_href_attr(trimmed)
            && let Some(resolved) = resolve_link(base_url, &href)
            && seen.insert(resolved.clone())
        {
            links.push(resolved);
        }
    }
    links
}

fn extract_html_attr(tag_inner: &str, attr_name: &str) -> Option<String> {
    let lower = tag_inner.to_ascii_lowercase();
    let needle = attr_name.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&needle) {
        let pos = search_from + rel;
        let prev_ok = pos == 0 || {
            let b = lower.as_bytes()[pos - 1];
            !b.is_ascii_alphanumeric() && b != b'-' && b != b'_'
        };
        let after_idx = pos + needle.len();
        if prev_ok && tag_inner.is_char_boundary(after_idx) {
            let rest = &tag_inner[after_idx..];
            let rest_trim = rest.trim_start();
            if let Some(after_eq) = rest_trim.strip_prefix('=') {
                let val_start = after_eq.trim_start();
                if let Some(inner) = val_start.strip_prefix('"') {
                    let end = inner.find('"').unwrap_or(inner.len());
                    return Some(inner[..end].to_owned());
                }
                if let Some(inner) = val_start.strip_prefix('\'') {
                    let end = inner.find('\'').unwrap_or(inner.len());
                    return Some(inner[..end].to_owned());
                }
                let end = val_start
                    .find(|c: char| c.is_whitespace())
                    .unwrap_or(val_start.len());
                return Some(val_start[..end].to_owned());
            }
        }
        search_from = after_idx;
    }
    None
}

fn extract_href_attr(tag_inner: &str) -> Option<String> {
    extract_html_attr(tag_inner, "href")
}

/// Parses XML sitemaps (`<urlset>` or `<sitemapindex>`), returning `(nested_sitemaps, page_urls)`.
pub fn parse_sitemap_xml(xml: &str) -> (Vec<String>, Vec<String>) {
    let mut nested = Vec::new();
    let mut pages = Vec::new();
    let mut seen_nested: HashSet<String> = HashSet::new();
    let mut seen_pages: HashSet<String> = HashSet::new();
    let lower = xml.to_ascii_lowercase();

    let is_index = lower.contains("<sitemapindex");
    if is_index {
        let mut rest_low = lower.as_str();
        let mut rest_orig = xml;
        while let Some(s_start) = rest_low.find("<sitemap") {
            let Some(s_end_rel) = rest_low[s_start..].find("</sitemap>") else {
                break;
            };
            let block_orig = &rest_orig[s_start..s_start + s_end_rel];
            for loc in extract_xml_locs(block_orig) {
                if let Some(c) = canonicalize_url(&loc)
                    && seen_nested.insert(c.clone())
                {
                    nested.push(c);
                }
            }
            let adv = s_start + s_end_rel + "</sitemap>".len();
            rest_low = &rest_low[adv..];
            rest_orig = &rest_orig[adv..];
        }
    }

    for loc in extract_xml_locs(xml) {
        if let Some(c) = canonicalize_url(&loc) {
            if is_index && seen_nested.contains(&c) {
                continue;
            }
            if seen_pages.insert(c.clone()) {
                pages.push(c);
            }
        }
    }

    (nested, pages)
}

fn extract_xml_locs(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = xml.to_ascii_lowercase();
    let mut offset = 0usize;
    while let Some(rel) = lower[offset..].find("<loc>") {
        let val_start = offset + rel + 5;
        let Some(end_rel) = lower[val_start..].find("</loc>") else {
            break;
        };
        let raw = decode_html_entities(xml[val_start..val_start + end_rel].trim());
        let clean = raw
            .trim()
            .trim_start_matches("<![CDATA[")
            .trim_end_matches("]]>")
            .trim();
        if !clean.is_empty() {
            out.push(clean.to_owned());
        }
        offset = val_start + end_rel + 6;
    }
    out
}

/// Extracts links from `/llms.txt` or `/llms-full.txt` (`[title](url)` and bare `http(s)://` URLs).
pub fn parse_llms_txt_links(text: &str, base_url: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for line in text.lines() {
        let mut cursor = line;
        while let Some(open) = cursor.find("](") {
            let after = &cursor[open + 2..];
            if let Some(close) = after.find(')') {
                let raw_target = after[..close].split_whitespace().next().unwrap_or("");
                if let Some(resolved) = resolve_link(base_url, raw_target)
                    && seen.insert(resolved.clone())
                {
                    out.push(resolved);
                }
                cursor = &after[close + 1..];
            } else {
                break;
            }
        }
        for tok in line.split_whitespace() {
            let clean = tok
                .trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '<' | '>' | ',' | ';'))
                .trim_end_matches('.');
            if (clean.starts_with("https://") || clean.starts_with("http://"))
                && let Some(resolved) = canonicalize_url(clean)
                && seen.insert(resolved.clone())
            {
                out.push(resolved);
            }
        }
    }
    out
}

/// Parses GitHub repository URLs into `(owner, repo, optional_subdir)`.
///
/// Matches `https://github.com/<owner>/<repo>` or `/tree/<branch>/<subdir>` while skipping
/// `/issues`, `/pull`, `/releases`, `/actions`, `/discussions`, `/commit`, and `/blob`.
pub fn parse_github_repo_url(url: &str) -> Option<(String, String, Option<String>)> {
    let parsed = parse_url(url)?;
    if parsed.host != "github.com" {
        return None;
    }
    let segs: Vec<&str> = parsed
        .path
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    if segs.len() < 2 {
        return None;
    }
    let owner = segs[0];
    let repo = segs[1].strip_suffix(".git").unwrap_or(segs[1]);
    if owner.is_empty() || repo.is_empty() {
        return None;
    }
    if segs.len() == 2 {
        return Some((owner.to_owned(), repo.to_owned(), None));
    }
    let kind = segs[2];
    if matches!(
        kind,
        "issues" | "pull" | "pulls" | "releases" | "actions" | "discussions" | "commit" | "commits" | "blob"
    ) {
        return None;
    }
    if kind == "tree" {
        if segs.len() > 4 {
            let subdir = segs[4..].join("/");
            return Some((owner.to_owned(), repo.to_owned(), Some(subdir)));
        }
        return Some((owner.to_owned(), repo.to_owned(), None));
    }
    None
}

/// Fetches a single URL via OS `curl` / `curl.exe` (`0` external dependencies), returning its
/// final URL, Content-Type, and UTF-8 text body.
pub fn fetch_url_resource(url: &str, timeout_secs: u64) -> std::result::Result<FetchedResource, String> {
    if !is_safe_public_web_url(url) {
        return Err(format!("Blocked unsafe or unsupported URL: {url}"));
    }
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let t_str = timeout_secs.clamp(5, 60).to_string();
    let max_bytes = MAX_WEB_PAGE_BYTES.to_string();
    let mut cmd = Command::new(curl_bin);
    crate::configure_silent_command(&mut cmd);
    let output = cmd
        .arg("-sSLf")
        .arg("--max-time")
        .arg(&t_str)
        .arg("--max-filesize")
        .arg(&max_bytes)
        .arg("-A")
        .arg("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36 Cipanion/1.0")
        .arg("-w")
        .arg("\n__CIP_CT__:%{content_type}\n__CIP_URL__:%{url_effective}")
        .arg(url)
        .output()
        .map_err(|e| format!("failed to run `{curl_bin}`: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "HTTP request failed with status code {}",
            output.status.code().unwrap_or(-1)
        ));
    }

    let raw_all = String::from_utf8_lossy(&output.stdout).into_owned();
    let (without_url, final_url_raw) = raw_all
        .rsplit_once("\n__CIP_URL__:")
        .unwrap_or((raw_all.as_str(), url));
    let (body_slice, ct_raw) = without_url
        .rsplit_once("\n__CIP_CT__:")
        .unwrap_or((without_url, ""));

    let final_url = final_url_raw.trim().to_owned();
    let content_type = ct_raw.trim().to_ascii_lowercase();
    if !is_safe_public_web_url(&final_url) {
        return Err(format!("Redirect target is not a safe public URL: {final_url}"));
    }
    if !content_type.is_empty() {
        let mime = content_type.split(';').next().unwrap_or("").trim();
        let allowed = mime.starts_with("text/")
            || matches!(
                mime,
                "application/xhtml+xml" | "application/xml" | "text/xml" | "application/json" | "application/javascript"
            );
        if !allowed {
            return Err(format!("Skipped non-text MIME type: {mime}"));
        }
    }

    Ok(FetchedResource {
        final_url,
        content_type,
        body: body_slice.to_owned(),
    })
}

fn fetch_github_api_json(url: &str, timeout_secs: u64) -> std::result::Result<String, String> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let t_str = timeout_secs.clamp(5, 30).to_string();
    let mut cmd = Command::new(curl_bin);
    crate::configure_silent_command(&mut cmd);
    let output = cmd
        .arg("-sSLf")
        .arg("--max-time")
        .arg(&t_str)
        .arg("-H")
        .arg("Accept: application/vnd.github+json")
        .arg("-A")
        .arg("Cipanion-Studio/1.0")
        .arg(url)
        .output()
        .map_err(|e| format!("failed to query GitHub API: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "GitHub API returned status {}",
            output.status.code().unwrap_or(-1)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Live web crawl entry point using OS `curl`.
pub fn crawl_website_with_progress<P>(
    cfg: &WebCrawlConfig,
    on_progress: P,
) -> std::result::Result<WebCrawlReport, String>
where
    P: FnMut(usize, usize, &str),
{
    crawl_website_with_fetcher(
        cfg,
        |url| fetch_url_resource(url, cfg.timeout_secs),
        |api_url| fetch_github_api_json(api_url, cfg.timeout_secs),
        on_progress,
    )
}

/// Core testable Same-Domain BFS Crawler parameterized over HTTP & GitHub fetchers.
pub fn crawl_website_with_fetcher<F, G, P>(
    cfg: &WebCrawlConfig,
    mut fetch_res: F,
    mut fetch_gh_api: G,
    mut on_progress: P,
) -> std::result::Result<WebCrawlReport, String>
where
    F: FnMut(&str) -> std::result::Result<FetchedResource, String>,
    G: FnMut(&str) -> std::result::Result<String, String>,
    P: FnMut(usize, usize, &str),
{
    let seed_norm = canonicalize_url(&cfg.seed_url)
        .ok_or_else(|| format!("Invalid web URL: {}", cfg.seed_url))?;
    if !is_safe_public_web_url(&seed_norm) {
        return Err(format!(
            "Unsafe URL rejected (only public http:// or https:// sites are allowed): {}",
            cfg.seed_url
        ));
    }
    let seed_parsed = parse_url(&seed_norm)
        .ok_or_else(|| format!("Invalid web URL: {}", cfg.seed_url))?;

    let max_depth = cfg.max_depth.min(MAX_WEB_CRAWL_DEPTH);
    let max_pages = if max_depth == 0 {
        1
    } else {
        cfg.max_pages.clamp(1, MAX_WEB_CRAWL_PAGES)
    };
    let effective_prefix = match cfg.path_prefix.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => normalize_prefix(custom),
        None if cfg.same_path_prefix => derive_default_path_prefix(&seed_parsed.path),
        None => "/".to_owned(),
    };

    // Fast path for GitHub repositories: pull clean raw README.md + docs/*.md directly instead of HTML chrome.
    if let Some((owner, repo, subdir)) = parse_github_repo_url(&seed_norm)
        && let Some(gh_report) = try_crawl_github_repo(
            &seed_norm,
            &effective_prefix,
            &owner,
            &repo,
            subdir.as_deref(),
            max_depth,
            max_pages,
            &mut fetch_res,
            &mut fetch_gh_api,
            &mut on_progress,
        )
    {
        return Ok(gh_report);
    }

    let mut queue: VecDeque<(String, usize, bool)> = VecDeque::new();
    let mut queued: HashSet<String> = HashSet::new();
    let mut visited_hashes: HashSet<String> = HashSet::new();
    let mut seen_attributions: HashSet<String> = HashSet::new();
    let mut pages: Vec<CrawledPage> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut sitemap_urls_found = 0usize;

    queued.insert(seed_norm.clone());
    queue.push_back((seed_norm.clone(), 0, false));

    // When crawling multi-page sites, seed queue with matching sitemap.xml & llms.txt entries.
    if max_depth > 0 && cfg.use_sitemap {
        let origin = seed_parsed.origin();
        let llms_url = format!("{origin}/llms.txt");
        if let Ok(res) = fetch_res(&llms_url) {
            for link in parse_llms_txt_links(&res.body, &llms_url) {
                if is_safe_public_web_url(&link)
                    && is_crawlable_page_url(&link)
                    && let Some(cand) = parse_url(&link)
                    && matches_domain_and_prefix(&seed_parsed, &cand, &effective_prefix)
                    && queued.len() < max_pages * 4
                    && queued.insert(link.clone())
                {
                    sitemap_urls_found += 1;
                    queue.push_back((link, 1, true));
                }
            }
        }

        let mut sitemap_queue = VecDeque::from([format!("{origin}/sitemap.xml")]);
        let mut seen_sitemaps = HashSet::new();
        let mut sitemaps_read = 0usize;
        while let Some(sm_url) = sitemap_queue.pop_front() {
            if sitemaps_read >= 4 || !seen_sitemaps.insert(sm_url.clone()) {
                continue;
            }
            if let Ok(res) = fetch_res(&sm_url) {
                sitemaps_read += 1;
                let (nested, sm_pages) = parse_sitemap_xml(&res.body);
                for n in nested.into_iter().take(3) {
                    if is_safe_public_web_url(&n) {
                        sitemap_queue.push_back(n);
                    }
                }
                for u in sm_pages {
                    if is_safe_public_web_url(&u)
                        && is_crawlable_page_url(&u)
                        && let Some(cand) = parse_url(&u)
                        && matches_domain_and_prefix(&seed_parsed, &cand, &effective_prefix)
                    {
                        sitemap_urls_found += 1;
                        if queued.len() < max_pages * 4 && queued.insert(u.clone()) {
                            queue.push_back((u, 1, true));
                        }
                    }
                }
            }
        }
    }

    while let Some((url, depth, from_sitemap)) = queue.pop_front() {
        if pages.len() >= max_pages {
            break;
        }
        on_progress(pages.len(), max_pages, &url);

        let res = match fetch_res(&url) {
            Ok(r) => r,
            Err(e) => {
                errors.push(format!("{url}: {e}"));
                continue;
            }
        };

        let final_norm = canonicalize_url(&res.final_url).unwrap_or_else(|| url.clone());
        let is_raw_markdown = res.content_type.contains("markdown")
            || res.content_type.starts_with("text/plain")
            || final_norm.to_ascii_lowercase().ends_with(".md");

        let (title, md) = if is_raw_markdown {
            let heading = res
                .body
                .lines()
                .find_map(|l| l.trim().strip_prefix("# "))
                .unwrap_or("")
                .trim()
                .to_owned();
            (heading, res.body.trim().to_owned())
        } else {
            let (t, body_md, attr_md) = html_to_clean_markdown_parts(&res.body);
            let combined = if !attr_md.is_empty() && seen_attributions.insert(attr_md.to_ascii_lowercase())
            {
                if body_md.trim().is_empty() {
                    attr_md
                } else {
                    format!("{body_md}\n\n{attr_md}")
                }
            } else {
                body_md
            };
            (t, combined)
        };

        if !md.trim().is_empty() && is_readable_grounding_text(&md) {
            let hash = sha256_hex(md.as_bytes());
            if visited_hashes.insert(hash) {
                pages.push(CrawledPage {
                    url: final_norm.clone(),
                    title,
                    markdown: md,
                    depth,
                    from_sitemap,
                });
            }
        } else {
            errors.push(format!("{url}: no readable text extracted"));
        }

        if depth < max_depth && !is_raw_markdown && pages.len() < max_pages {
            for link in extract_html_links(&res.body, &final_norm) {
                if queued.len() >= max_pages * 6 {
                    break;
                }
                if !is_safe_public_web_url(&link) || !is_crawlable_page_url(&link) {
                    continue;
                }
                if let Some(cand) = parse_url(&link)
                    && matches_domain_and_prefix(&seed_parsed, &cand, &effective_prefix)
                    && queued.insert(link.clone())
                {
                    queue.push_back((link, depth + 1, false));
                }
            }
        }
    }

    if pages.is_empty() {
        let first_err = errors
            .into_iter()
            .next()
            .unwrap_or_else(|| "No readable web pages found at that URL".to_owned());
        return Err(first_err);
    }

    Ok(WebCrawlReport {
        seed_url: seed_norm,
        effective_prefix,
        github_mode: false,
        sitemap_urls_found,
        pages,
        errors,
    })
}

#[allow(clippy::too_many_arguments)]
fn try_crawl_github_repo<F, G, P>(
    seed_url: &str,
    effective_prefix: &str,
    owner: &str,
    repo: &str,
    subdir: Option<&str>,
    max_depth: usize,
    max_pages: usize,
    fetch_res: &mut F,
    fetch_gh_api: &mut G,
    on_progress: &mut P,
) -> Option<WebCrawlReport>
where
    F: FnMut(&str) -> std::result::Result<FetchedResource, String>,
    G: FnMut(&str) -> std::result::Result<String, String>,
    P: FnMut(usize, usize, &str),
{
    let mut pages: Vec<CrawledPage> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();

    // Depth 0 or no subdir: try README.md first cleanly.
    let readme_candidates = match subdir {
        Some(sub) => vec![
            format!("https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{sub}/README.md"),
            format!("https://raw.githubusercontent.com/{owner}/{repo}/main/{sub}/README.md"),
        ],
        None => vec![
            format!("https://raw.githubusercontent.com/{owner}/{repo}/HEAD/README.md"),
            format!("https://raw.githubusercontent.com/{owner}/{repo}/main/README.md"),
            format!("https://raw.githubusercontent.com/{owner}/{repo}/master/README.md"),
        ],
    };

    on_progress(0, max_pages, seed_url);
    for raw_url in readme_candidates {
        if let Ok(res) = fetch_res(&raw_url)
            && !res.body.trim().is_empty()
            && is_readable_grounding_text(&res.body)
        {
            let title = res
                .body
                .lines()
                .find_map(|l| l.trim().strip_prefix("# "))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{owner}/{repo} README"));
            seen_paths.insert("README.md".to_ascii_lowercase());
            pages.push(CrawledPage {
                url: raw_url,
                title,
                markdown: res.body.trim().to_owned(),
                depth: 0,
                from_sitemap: false,
            });
            break;
        }
    }

    let meta_block = fetch_github_repo_metadata_block(owner, repo, fetch_res);
    if !meta_block.is_empty() {
        if let Some(root_page) = pages.first_mut() {
            root_page.markdown.push_str("\n\n");
            root_page.markdown.push_str(&meta_block);
        } else {
            pages.push(CrawledPage {
                url: seed_url.to_owned(),
                title: format!("{owner}/{repo} Metadata"),
                markdown: meta_block,
                depth: 0,
                from_sitemap: false,
            });
        }
    }

    if max_depth > 0 && pages.len() < max_pages {
        let mut api_dirs: Vec<String> = Vec::new();
        if let Some(sub) = subdir {
            api_dirs.push(format!("https://api.github.com/repos/{owner}/{repo}/contents/{sub}"));
        } else {
            api_dirs.push(format!("https://api.github.com/repos/{owner}/{repo}/contents"));
            api_dirs.push(format!("https://api.github.com/repos/{owner}/{repo}/contents/docs"));
        }

        let mut download_targets: Vec<(String, String)> = Vec::new();
        for api_url in api_dirs {
            if download_targets.len() >= max_pages * 2 {
                break;
            }
            match fetch_gh_api(&api_url) {
                Ok(json_str) => {
                    if let Ok(JsonValue::Array(items)) = parse_json(&json_str) {
                        for item in items {
                            let kind = item.get("type").and_then(JsonValue::as_str).unwrap_or("");
                            let name = item.get("name").and_then(JsonValue::as_str).unwrap_or("");
                            let path = item.get("path").and_then(JsonValue::as_str).unwrap_or(name);
                            let dl = item.get("download_url").and_then(JsonValue::as_str);
                            if kind == "file"
                                && is_github_doc_filename(name)
                                && !seen_paths.contains(&path.to_ascii_lowercase())
                                && let Some(dl_url) = dl
                            {
                                seen_paths.insert(path.to_ascii_lowercase());
                                download_targets.push((path.to_owned(), dl_url.to_owned()));
                            }
                        }
                    }
                }
                Err(e) => errors.push(e),
            }
        }

        for (repo_path, dl_url) in download_targets {
            if pages.len() >= max_pages {
                break;
            }
            on_progress(pages.len(), max_pages, &dl_url);
            match fetch_res(&dl_url) {
                Ok(res) if !res.body.trim().is_empty() && is_readable_grounding_text(&res.body) => {
                    pages.push(CrawledPage {
                        url: dl_url,
                        title: format!("{owner}/{repo}: {repo_path}"),
                        markdown: res.body.trim().to_owned(),
                        depth: 1,
                        from_sitemap: false,
                    });
                }
                Ok(_) => {}
                Err(e) => errors.push(format!("{repo_path}: {e}")),
            }
        }
    }

    if pages.is_empty() {
        return None;
    }

    Some(WebCrawlReport {
        seed_url: seed_url.to_owned(),
        effective_prefix: effective_prefix.to_owned(),
        github_mode: true,
        sitemap_urls_found: 0,
        pages,
        errors,
    })
}

fn is_github_doc_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".md")
        || lower.ends_with(".mdx")
        || lower.ends_with(".txt")
        || lower.ends_with(".rst")
}

type RepoManifestMeta = (
    Option<String>,
    Option<String>,
    Option<String>,
    Vec<String>,
    Option<String>,
    Option<String>,
);

fn unquote_toml_scalar(raw: &str) -> Option<String> {
    let trim = raw.trim().trim_end_matches(',').trim();
    if trim.is_empty() {
        return None;
    }
    if trim.starts_with('"') && trim.len() >= 2 && trim.ends_with('"') {
        return Some(trim[1..trim.len() - 1].trim().to_owned());
    }
    if trim.starts_with('\'') && trim.len() >= 2 && trim.ends_with('\'') {
        return Some(trim[1..trim.len() - 1].trim().to_owned());
    }
    None
}

fn collect_toml_quoted_strings(raw: &str, dest: &mut Vec<String>, seen: &mut HashSet<String>) {
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' || c == '\'' {
            let quote = c;
            let mut val = String::new();
            while let Some(nc) = chars.next() {
                if nc == '\\' && quote == '"' {
                    if let Some(esc) = chars.next() {
                        val.push(esc);
                    }
                    continue;
                }
                if nc == quote {
                    break;
                }
                val.push(nc);
            }
            push_unique_ci(dest, seen, &val);
        }
    }
}

fn parse_toml_package_metadata(toml: &str) -> RepoManifestMeta {
    let mut name: Option<String> = None;
    let mut version: Option<String> = None;
    let mut description: Option<String> = None;
    let mut authors: Vec<String> = Vec::new();
    let mut seen_authors: HashSet<String> = HashSet::new();
    let mut license: Option<String> = None;
    let mut homepage: Option<String> = None;

    let mut in_meta_section = false;
    let mut multiline_author_buf: Option<String> = None;

    for line in toml.lines().take(220) {
        let trim = line.trim();
        if trim.is_empty() || trim.starts_with('#') {
            continue;
        }
        if let Some(mut buf) = multiline_author_buf.take() {
            buf.push(' ');
            buf.push_str(trim);
            if trim.contains(']') {
                collect_toml_quoted_strings(&buf, &mut authors, &mut seen_authors);
            } else {
                multiline_author_buf = Some(buf);
            }
            continue;
        }
        if trim.starts_with('[') && trim.ends_with(']') {
            let sec = trim[1..trim.len() - 1].trim().to_ascii_lowercase();
            in_meta_section = matches!(
                sec.as_str(),
                "package" | "workspace.package" | "project" | "tool.poetry"
            );
            continue;
        }
        if !in_meta_section {
            continue;
        }
        let Some((k_raw, v_raw)) = trim.split_once('=') else {
            continue;
        };
        let key = k_raw.trim().to_ascii_lowercase();
        let val = v_raw.trim();
        match key.as_str() {
            "name" if name.is_none() => name = unquote_toml_scalar(val),
            "version" if version.is_none() => version = unquote_toml_scalar(val),
            "description" if description.is_none() => description = unquote_toml_scalar(val),
            "license" if license.is_none() => license = unquote_toml_scalar(val),
            "homepage" if homepage.is_none() => homepage = unquote_toml_scalar(val),
            "authors" | "maintainers" => {
                if val.contains('[') && !val.contains(']') {
                    multiline_author_buf = Some(val.to_owned());
                } else {
                    collect_toml_quoted_strings(val, &mut authors, &mut seen_authors);
                }
            }
            _ => {}
        }
    }
    (name, version, description, authors, license, homepage)
}

fn push_json_person(val: &JsonValue, dest: &mut Vec<String>, seen: &mut HashSet<String>) {
    match val {
        JsonValue::String(s) => push_unique_ci(dest, seen, s),
        JsonValue::Array(arr) => {
            for item in arr.iter().take(12) {
                push_json_person(item, dest, seen);
            }
        }
        JsonValue::Object(map) => {
            if let Some(name) = map.get("name").and_then(JsonValue::as_str) {
                let email = map
                    .get("email")
                    .and_then(JsonValue::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                let formatted = match email {
                    Some(em) => format!("{} <{em}>", name.trim()),
                    None => name.trim().to_owned(),
                };
                push_unique_ci(dest, seen, &formatted);
            }
        }
        _ => {}
    }
}

fn parse_json_manifest_metadata(json_str: &str) -> RepoManifestMeta {
    let Ok(JsonValue::Object(map)) = parse_json(json_str) else {
        return (None, None, None, Vec::new(), None, None);
    };
    let name = map
        .get("name")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let version = map
        .get("version")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let description = map
        .get("description")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut authors = Vec::new();
    let mut seen_a = HashSet::new();
    if let Some(v) = map.get("author") {
        push_json_person(v, &mut authors, &mut seen_a);
    }
    if let Some(v) = map.get("authors") {
        push_json_person(v, &mut authors, &mut seen_a);
    }
    if let Some(v) = map.get("contributors") {
        push_json_person(v, &mut authors, &mut seen_a);
    }
    let license = map
        .get("license")
        .and_then(|v| match v {
            JsonValue::String(s) => Some(s.trim().to_owned()),
            JsonValue::Array(arr) => {
                let items: Vec<&str> = arr.iter().filter_map(JsonValue::as_str).collect();
                if items.is_empty() {
                    None
                } else {
                    Some(items.join(", "))
                }
            }
            _ => None,
        })
        .filter(|s| !s.is_empty());
    let homepage = map
        .get("homepage")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    (name, version, description, authors, license, homepage)
}

fn extract_license_attribution(license_text: &str) -> (Option<String>, Vec<String>) {
    const SIGNALS: &[&str] = &[
        "licensor",
        "copyright",
        "©",
        "author",
        "maintainer",
        "created by",
        "developed by",
    ];
    let raw_lines: Vec<String> = license_text
        .lines()
        .take(80)
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();

    let header = raw_lines
        .iter()
        .find(|l| !l.is_empty())
        .filter(|l| {
            let len = l.chars().count();
            len <= 90 && !l.to_ascii_lowercase().starts_with("copyright")
        })
        .cloned();

    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut idx = 0usize;
    while idx < raw_lines.len() && out.len() < 4 {
        let line = &raw_lines[idx];
        if !line.is_empty() {
            let low = line.to_lowercase();
            if SIGNALS.iter().any(|s| low.contains(s)) {
                let mut combined = line.clone();
                if line.ends_with(':') {
                    for next in raw_lines.iter().skip(idx + 1) {
                        if !next.is_empty() {
                            combined = format!("{line} {next}");
                            idx += 1;
                            break;
                        }
                        idx += 1;
                    }
                }
                if combined.chars().count() <= 160 {
                    push_unique_ci(&mut out, &mut seen, &combined);
                }
            }
        }
        idx += 1;
    }

    (header, out)
}

fn fetch_github_repo_metadata_block<F>(owner: &str, repo: &str, fetch_res: &mut F) -> String
where
    F: FnMut(&str) -> std::result::Result<FetchedResource, String>,
{
    let mut meta: RepoManifestMeta = (None, None, None, Vec::new(), None, None);
    for manifest in ["Cargo.toml", "package.json", "pyproject.toml", "composer.json"] {
        let url = format!("https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{manifest}");
        if let Ok(res) = fetch_res(&url)
            && !res.body.trim().is_empty()
        {
            meta = if manifest.ends_with(".json") {
                parse_json_manifest_metadata(&res.body)
            } else {
                parse_toml_package_metadata(&res.body)
            };
            break;
        }
    }

    let mut license_header: Option<String> = None;
    let mut lic_lines: Vec<String> = Vec::new();
    for lic_file in [
        "LICENSE",
        "LICENSE.md",
        "LICENSE.txt",
        "LICENSE-APACHE",
        "LICENSE-MIT",
        "AUTHORS",
        "AUTHORS.md",
    ] {
        let url = format!("https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{lic_file}");
        if let Ok(res) = fetch_res(&url)
            && !res.body.trim().is_empty()
        {
            let (hdr, lines) = extract_license_attribution(&res.body);
            license_header = hdr;
            lic_lines = lines;
            break;
        }
    }

    let (pkg_name, pkg_ver, desc, authors, mut license, homepage) = meta;
    if license.is_none() {
        license = license_header;
    }

    if authors.is_empty()
        && lic_lines.is_empty()
        && license.is_none()
        && desc.is_none()
        && homepage.is_none()
    {
        return String::new();
    }

    let mut lines = vec![
        "## Repository Metadata & Attribution".to_owned(),
        format!("- Repository: {owner}/{repo} (https://github.com/{owner}/{repo})"),
    ];
    if let Some(name) = pkg_name {
        match pkg_ver {
            Some(ver) => lines.push(format!("- Package: {name} (v{ver})")),
            None => lines.push(format!("- Package: {name}")),
        }
    }
    if let Some(d) = desc {
        lines.push(format!("- Description: {d}"));
    }
    if !authors.is_empty() {
        lines.push(format!("- Authors / Developers: {}", authors.join(", ")));
    }
    if let Some(lic) = license {
        lines.push(format!("- License: {lic}"));
    }
    if !lic_lines.is_empty() {
        lines.push(format!("- Licensor / Copyright: {}", lic_lines.join(" | ")));
    }
    if let Some(hp) = homepage {
        lines.push(format!("- Homepage: {hp}"));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn canonicalize_and_resolve_links_cleanly() {
        assert_eq!(
            canonicalize_url("HTTPS://TapirusDB.com:443/cipanion/learn/?utm_source=x&tab=cli#top")
                .as_deref(),
            Some("https://tapirusdb.com/cipanion/learn?tab=cli")
        );
        assert_eq!(
            resolve_link("https://tapirusdb.com/cipanion/learn/", "../releases/")
                .as_deref(),
            Some("https://tapirusdb.com/cipanion/releases")
        );
        assert_eq!(
            resolve_link("https://tapirusdb.com/docs/intro", "sub/page.html?ref=nav#sec")
                .as_deref(),
            Some("https://tapirusdb.com/docs/sub/page.html")
        );
        assert!(resolve_link("https://tapirusdb.com", "mailto:hi@tapirusdb.com").is_none());
        assert!(resolve_link("https://tapirusdb.com", "javascript:void(0)").is_none());
    }

    #[test]
    fn rejects_ssrf_and_binary_assets() {
        assert!(is_safe_public_web_url("https://tapirusdb.com/cipanion"));
        assert!(!is_safe_public_web_url("http://127.0.0.1:11434/api/tags"));
        assert!(!is_safe_public_web_url("http://localhost:8080/admin"));
        assert!(!is_safe_public_web_url("http://192.168.1.10/"));
        assert!(!is_safe_public_web_url("http://10.0.0.1/"));
        assert!(!is_safe_public_web_url("http://169.254.169.254/latest/meta-data"));
        assert!(!is_safe_public_web_url("file:///etc/passwd"));

        assert!(is_crawlable_page_url("https://tapirusdb.com/cipanion/learn"));
        assert!(!is_crawlable_page_url("https://tapirusdb.com/assets/logo.png"));
        assert!(!is_crawlable_page_url("https://tapirusdb.com/dl/app.zip"));
    }

    #[test]
    fn html_to_clean_markdown_preserves_code_and_tables() {
        let html = r#"<!doctype html><html><head><title>Guide &amp; Specs &#x2014; Cipanion</title><script>var secret=1;</script></head>
<body>
<nav><a href="/">Home</a><a href="/pricing">Pricing</a></nav>
<main>
  <h1>Install &amp; Quick Start</h1>
  <p>Run <code>cipanion ui</code> to start the studio locally.</p>
  <pre><code>curl -fsSL https://tapirusdb.com/install.sh | sh
cipanion pull qwen3</code></pre>
  <table>
    <tr><th>Tier</th><th>Latency</th></tr>
    <tr><td>VRAM</td><td>0.4 ms</td></tr>
    <tr><td>NVMe</td><td>3.2 ms</td></tr>
  </table>
</main>
<footer>Copyright footer ignored</footer>
</body></html>"#;

        let (title, md) = html_to_clean_markdown(html);
        assert_eq!(title, "Guide & Specs — Cipanion");
        assert!(!md.contains("var secret=1"));
        assert!(!md.contains("Copyright footer ignored"));
        assert!(md.contains("# Install & Quick Start"));
        assert!(md.contains("`cipanion ui`"));
        assert!(md.contains("```\ncurl -fsSL https://tapirusdb.com/install.sh | sh\ncipanion pull qwen3\n```"));
        assert!(md.contains("| Tier | Latency |\n| --- | --- |\n| VRAM | 0.4 ms |\n| NVMe | 3.2 ms |"));
    }

    #[test]
    fn parse_sitemap_and_llms_txt() {
        let index_xml = r#"<sitemapindex><sitemap><loc>https://example.com/sitemap-docs.xml</loc></sitemap></sitemapindex>"#;
        let (nested, root_pages) = parse_sitemap_xml(index_xml);
        assert_eq!(nested, vec!["https://example.com/sitemap-docs.xml"]);
        assert!(root_pages.is_empty());

        let urlset = r#"<urlset><url><loc>https://example.com/docs/a</loc></url><url><loc>https://example.com/docs/b</loc></url></urlset>"#;
        let (nested2, pages) = parse_sitemap_xml(urlset);
        assert!(nested2.is_empty());
        assert_eq!(pages.len(), 2);

        let llms = "# Docs\n- [Guide](https://example.com/docs/guide)\nAlso see https://example.com/docs/faq.";
        let links = parse_llms_txt_links(llms, "https://example.com");
        assert!(links.contains(&"https://example.com/docs/guide".to_owned()));
        assert!(links.contains(&"https://example.com/docs/faq".to_owned()));
    }

    #[test]
    fn bfs_crawler_respects_depth_max_pages_and_prefix() {
        let mut mock: HashMap<&str, (&str, &str)> = HashMap::new();
        mock.insert(
            "https://example.com/docs",
            (
                "text/html",
                r#"<html><head><title>Docs Home</title></head><body>
                <a href="/docs/install">Install</a>
                <a href="/docs/api">API</a>
                <a href="/blog/news">Blog Outside Prefix</a>
                <a href="https://other.example/docs/x">External Site</a>
                <p>Welcome to Cipanion documentation portal.</p></body></html>"#,
            ),
        );
        mock.insert(
            "https://example.com/docs/install",
            (
                "text/html",
                r#"<html><head><title>Install</title></head><body>
                <a href="/docs/install/windows">Windows</a>
                <p>Install Cipanion with one command on desktop and server.</p></body></html>"#,
            ),
        );
        mock.insert(
            "https://example.com/docs/api",
            (
                "text/html",
                r#"<html><head><title>API</title></head><body><p>OpenAI and Anthropic compatible REST endpoints.</p></body></html>"#,
            ),
        );
        mock.insert(
            "https://example.com/docs/install/windows",
            (
                "text/html",
                r#"<html><head><title>Windows</title></head><body><p>Windows installer MSIX package guide.</p></body></html>"#,
            ),
        );
        mock.insert(
            "https://example.com/docs/from-sitemap",
            (
                "text/html",
                r#"<html><head><title>Sitemap Page</title></head><body><p>Discovered directly from sitemap index.</p></body></html>"#,
            ),
        );
        mock.insert(
            "https://example.com/blog/news",
            (
                "text/html",
                r#"<html><head><title>Blog</title></head><body><p>Should not be crawled when prefix is /docs.</p></body></html>"#,
            ),
        );
        mock.insert(
            "https://example.com/sitemap.xml",
            (
                "application/xml",
                r#"<urlset><url><loc>https://example.com/docs/from-sitemap</loc></url><url><loc>https://example.com/blog/news</loc></url></urlset>"#,
            ),
        );

        let fetcher = |url: &str| -> std::result::Result<FetchedResource, String> {
            let clean = canonicalize_url(url).unwrap_or_else(|| url.to_owned());
            if let Some(&(ct, body)) = mock.get(clean.as_str()) {
                Ok(FetchedResource {
                    final_url: clean,
                    content_type: ct.to_owned(),
                    body: body.to_owned(),
                })
            } else {
                Err("404".to_owned())
            }
        };

        // Depth 0 must strictly fetch only 1 page.
        let r0 = crawl_website_with_fetcher(
            &WebCrawlConfig {
                seed_url: "https://example.com/docs".to_owned(),
                max_depth: 0,
                max_pages: 10,
                ..WebCrawlConfig::default()
            },
            fetcher,
            |_| Err("no".to_owned()),
            |_, _, _| {},
        )
        .unwrap();
        assert_eq!(r0.pages.len(), 1);
        assert_eq!(r0.pages[0].url, "https://example.com/docs");

        // Depth 1 reaches install, api, and prefix-matched sitemap page, skipping /blog & depth-2 /windows.
        let r1 = crawl_website_with_fetcher(
            &WebCrawlConfig {
                seed_url: "https://example.com/docs".to_owned(),
                max_depth: 1,
                max_pages: 10,
                ..WebCrawlConfig::default()
            },
            fetcher,
            |_| Err("no".to_owned()),
            |_, _, _| {},
        )
        .unwrap();
        let urls1: Vec<&str> = r1.pages.iter().map(|p| p.url.as_str()).collect();
        assert!(urls1.contains(&"https://example.com/docs/install"));
        assert!(urls1.contains(&"https://example.com/docs/api"));
        assert!(urls1.contains(&"https://example.com/docs/from-sitemap"));
        assert!(!urls1.contains(&"https://example.com/blog/news"));
        assert!(!urls1.contains(&"https://example.com/docs/install/windows"));

        // Depth 2 reaches /docs/install/windows while honoring max_pages cap.
        let r2 = crawl_website_with_fetcher(
            &WebCrawlConfig {
                seed_url: "https://example.com/docs".to_owned(),
                max_depth: 2,
                max_pages: 3,
                use_sitemap: false,
                ..WebCrawlConfig::default()
            },
            fetcher,
            |_| Err("no".to_owned()),
            |_, _, _| {},
        )
        .unwrap();
        assert_eq!(r2.pages.len(), 3);
    }

    #[test]
    fn github_repo_smart_fetch_pulls_clean_markdown() {
        assert_eq!(
            parse_github_repo_url("https://github.com/tapiruslab/TapirusDB"),
            Some(("tapiruslab".to_owned(), "TapirusDB".to_owned(), None))
        );
        assert!(parse_github_repo_url("https://github.com/tapiruslab/TapirusDB/issues/12").is_none());

        let rep = crawl_website_with_fetcher(
            &WebCrawlConfig {
                seed_url: "https://github.com/tapiruslab/TapirusDB".to_owned(),
                max_depth: 1,
                max_pages: 5,
                ..WebCrawlConfig::default()
            },
            |url| {
                if url.ends_with("/HEAD/README.md") {
                    Ok(FetchedResource {
                        final_url: url.to_owned(),
                        content_type: "text/markdown".to_owned(),
                        body: "# TapirusDB\nHigh-speed embedded SQL + Vector database engine.".to_owned(),
                    })
                } else if url.ends_with("/ARCHITECTURE.md") {
                    Ok(FetchedResource {
                        final_url: url.to_owned(),
                        content_type: "text/plain".to_owned(),
                        body: "# Architecture\nUses IVF-EMEANS and hybrid RRF.".to_owned(),
                    })
                } else {
                    Err("404".to_owned())
                }
            },
            |api| {
                if api.ends_with("/contents") {
                    Ok(r#"[{"type":"file","name":"ARCHITECTURE.md","path":"ARCHITECTURE.md","download_url":"https://raw.githubusercontent.com/tapiruslab/TapirusDB/main/ARCHITECTURE.md"}]"#.to_owned())
                } else {
                    Ok("[]".to_owned())
                }
            },
            |_, _, _| {},
        )
        .unwrap();
        assert!(rep.github_mode);
        assert_eq!(rep.pages.len(), 2);
        assert_eq!(rep.pages[0].title, "TapirusDB");
        assert!(rep.pages[1].markdown.contains("IVF-EMEANS"));
    }

    #[test]
    fn html_attribution_extracts_author_and_deduplicates_across_crawl() {
        let page1 = r#"<!doctype html><html><head>
            <title>Cipanion</title>
            <meta name="author" content="Ahmad Faiz">
            <script type="application/ld+json">{"@type":"SoftwareApplication","author":{"name":"Ahmad Faiz"}}</script>
        </head><body>
            <main><h1>Cipanion Engine</h1><p>Pure-Rust local LLM inference runtime with NVMe streaming.</p><a href="/docs">Docs</a></main>
            <footer><p>© 2026 Ahmad Faiz · Tapirus Tech Lab</p><a href="/privacy">Privacy Policy</a><a href="/terms">Terms of Service</a></footer>
        </body></html>"#;
        let page2 = r#"<!doctype html><html><head><title>Docs</title><meta name="author" content="Ahmad Faiz"></head>
        <body><main><h1>Documentation</h1><p>Install via official CLI script and configure hardware tiers.</p></main>
        <footer><p>© 2026 Ahmad Faiz · Tapirus Tech Lab</p></footer></body></html>"#;

        let (_, md) = html_to_clean_markdown(page1);
        assert!(md.contains("## Page Metadata & Attribution"));
        assert!(md.contains("Ahmad Faiz"));
        assert!(!md.contains("Privacy Policy"));
        assert!(!md.contains("Terms of Service"));

        let mut mock: HashMap<&str, (&str, &str)> = HashMap::new();
        mock.insert("https://example.com/", ("text/html", page1));
        mock.insert("https://example.com/docs", ("text/html", page2));
        let rep = crawl_website_with_fetcher(
            &WebCrawlConfig {
                seed_url: "https://example.com/".to_owned(),
                max_depth: 1,
                max_pages: 5,
                use_sitemap: false,
                ..WebCrawlConfig::default()
            },
            |url| {
                let clean = canonicalize_url(url).unwrap_or_else(|| url.to_owned());
                mock.get(clean.as_str())
                    .map(|&(ct, b)| FetchedResource {
                        final_url: clean,
                        content_type: ct.to_owned(),
                        body: b.to_owned(),
                    })
                    .ok_or_else(|| "404".to_owned())
            },
            |_| Err("404".to_owned()),
            |_, _, _| {},
        )
        .unwrap();

        assert_eq!(rep.pages.len(), 2);
        assert!(rep.pages[0].markdown.contains("## Page Metadata & Attribution"));
        assert!(rep.pages[0].markdown.contains("Ahmad Faiz"));
        assert!(!rep.pages[1].markdown.contains("## Page Metadata & Attribution"));
    }

    #[test]
    fn github_repo_metadata_extracts_authors_and_licensor_without_legal_bloat() {
        let mut legal_bloat = String::from("Business Source License 1.1\n\nParameters:\n\nLicensor:\n    Ahmad Faiz (TapirusLab / TapirusDB)\n\n");
        for i in 0..250 {
            legal_bloat.push_str(&format!("Clause {i}: Standard commercial licensing terms and warranty disclaimer filler text.\n"));
        }

        let cargo_toml = r#"[package]
name = "tapirus"
version = "1.3.0"
edition = "2024"
authors = ["Ahmad Faiz <faiz@tapirusdb.com>"]
license = "BUSL-1.1"
description = "Embedded quad-model AI database."
homepage = "https://tapirusdb.com"

[dependencies]
tokio = "1.0"
"#;

        let rep = crawl_website_with_fetcher(
            &WebCrawlConfig {
                seed_url: "https://github.com/tapiruslab/TapirusDB".to_owned(),
                max_depth: 0,
                max_pages: 1,
                ..WebCrawlConfig::default()
            },
            |url| {
                if url.ends_with("/HEAD/README.md") {
                    Ok(FetchedResource {
                        final_url: url.to_owned(),
                        content_type: "text/markdown".to_owned(),
                        body: "# TapirusDB\nSingle-file ACID embedded database.".to_owned(),
                    })
                } else if url.ends_with("/HEAD/Cargo.toml") {
                    Ok(FetchedResource {
                        final_url: url.to_owned(),
                        content_type: "text/plain".to_owned(),
                        body: cargo_toml.to_owned(),
                    })
                } else if url.ends_with("/HEAD/LICENSE") {
                    Ok(FetchedResource {
                        final_url: url.to_owned(),
                        content_type: "text/plain".to_owned(),
                        body: legal_bloat.clone(),
                    })
                } else {
                    Err("404".to_owned())
                }
            },
            |_| Err("404".to_owned()),
            |_, _, _| {},
        )
        .unwrap();

        assert_eq!(rep.pages.len(), 1);
        let root_md = &rep.pages[0].markdown;
        assert!(root_md.contains("## Repository Metadata & Attribution"));
        assert!(root_md.contains("Ahmad Faiz <faiz@tapirusdb.com>"));
        assert!(root_md.contains("BUSL-1.1"));
        assert!(root_md.contains("Licensor: Ahmad Faiz (TapirusLab / TapirusDB)"));
        assert!(!root_md.contains("tokio"));
        assert!(!root_md.contains("Clause 10"));

        let pkg_json = r#"{"name":"demo-sdk","version":"2.0.0","author":{"name":"Ahmad Faiz","email":"faiz@tapirusdb.com"},"license":"Apache-2.0"}"#;
        let (name, ver, _, authors, lic, _) = parse_json_manifest_metadata(pkg_json);
        assert_eq!(name.as_deref(), Some("demo-sdk"));
        assert_eq!(ver.as_deref(), Some("2.0.0"));
        assert_eq!(authors, vec!["Ahmad Faiz <faiz@tapirusdb.com>"]);
        assert_eq!(lic.as_deref(), Some("Apache-2.0"));
    }
}
