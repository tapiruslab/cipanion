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

/// Converts raw HTML into clean Markdown text, returning `(title, markdown)`.
///
/// Strips boilerplate (`script`, `style`, `svg`, `noscript`, `head`, `nav`, `footer`, `aside`,
/// `template`, `iframe`, `form`, `select`, `button`, HTML comments), prefers `<main>`/`<article>`
/// when substantial (`>= 200` chars), preserves fenced `<pre><code>` blocks verbatim, and converts
/// HTML tables and headings into crisp Markdown.
pub fn html_to_clean_markdown(html: &str) -> (String, String) {
    let title = extract_html_title(html);
    if let Some(region) = extract_primary_content_region(html) {
        let md = convert_html_fragment_to_markdown(&region);
        if md.chars().count() >= 200 {
            return (title, md);
        }
    }
    let md = convert_html_fragment_to_markdown(html);
    (title, md)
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

fn extract_href_attr(tag_inner: &str) -> Option<String> {
    let lower = tag_inner.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find("href") {
        let pos = search_from + rel;
        let prev_ok = pos == 0 || !lower.as_bytes()[pos - 1].is_ascii_alphanumeric();
        let after_idx = pos + 4;
        if prev_ok {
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
    let output = Command::new(curl_bin)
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
    let output = Command::new(curl_bin)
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
            html_to_clean_markdown(&res.body)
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
}
