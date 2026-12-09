//! Pure-Rust zero-dependency **Office Open XML (`.docx`, `.pptx`, `.xlsx`)** ZIP + XML text
//! extractor for local Hybrid RAG grounding and Studio document attachments.
//!
//! Uses [`crate::pdf::inflate_raw_deflate`] for RFC 1951 DEFLATE decompression with zero
//! third-party dependencies.

use std::collections::{BTreeMap, HashMap};

use crate::error::{Result, RuntimeError};
use crate::pdf::inflate_raw_deflate;

/// Maximum inflated size per individual XML part inside an Office archive (16 MiB).
const MAX_OFFICE_XML_BYTES: usize = 16 * 1024 * 1024;
/// Maximum total extracted UTF-8 characters per Office document (12M chars).
const MAX_OFFICE_TOTAL_CHARS: usize = 12_000_000;
/// Maximum Central Directory search tail (64 KiB comment + 22 byte EOCD).
const MAX_EOCD_SEARCH_BYTES: usize = 65_557;
/// Legacy binary OLE2 compound document header (`.doc`, `.ppt`, `.xls`, or encrypted Office).
const OLE2_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfficeKind {
    Docx,
    Pptx,
    Xlsx,
}

impl OfficeKind {
    pub fn from_extension(ext_or_name: &str) -> Option<Self> {
        let trimmed = ext_or_name.trim().trim_start_matches('.');
        let ext = trimmed
            .rsplit('.')
            .next()
            .unwrap_or(trimmed)
            .to_ascii_lowercase();
        match ext.as_str() {
            "docx" => Some(Self::Docx),
            "pptx" => Some(Self::Pptx),
            "xlsx" => Some(Self::Xlsx),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Docx => "Word (.docx)",
            Self::Pptx => "PowerPoint (.pptx)",
            Self::Xlsx => "Excel (.xlsx)",
        }
    }
}

/// Returns `true` if `ext_lower` (or filename) refers to `.docx`, `.pptx`, or `.xlsx`.
pub fn is_office_extension(ext_lower: &str) -> bool {
    OfficeKind::from_extension(ext_lower).is_some()
}

// ============================================================================
// Pure-Rust ZIP Reader (Stored = 0, DEFLATE = 8)
// ============================================================================

#[derive(Debug, Clone)]
struct ZipEntryMeta {
    name: String,
    method: u16,
    comp_size: usize,
    uncomp_size: usize,
    local_header_offset: usize,
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn find_eocd_offset(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let start = bytes.len().saturating_sub(MAX_EOCD_SEARCH_BYTES);
    let mut i = bytes.len() - 22;
    loop {
        if bytes[i..i + 4] == [0x50, 0x4B, 0x05, 0x06] {
            let comment_len = u16::from_le_bytes([bytes[i + 20], bytes[i + 21]]) as usize;
            if i + 22 + comment_len == bytes.len() {
                return Some(i);
            }
        }
        if i == start {
            break;
        }
        i -= 1;
    }
    None
}

fn parse_zip_directory(bytes: &[u8]) -> Result<Vec<ZipEntryMeta>> {
    if bytes.starts_with(&OLE2_MAGIC) {
        return Err(RuntimeError::Http(
            "Office file is encrypted/password-protected or uses legacy binary format (.doc/.ppt/.xls); save an unlocked .docx, .pptx, or .xlsx copy before indexing"
                .to_owned(),
        ));
    }

    // Prefer Central Directory via EOCD so data-descriptor (bit 3) archives written by
    // PowerPoint, Excel, LibreOffice, and Google Docs parse with exact compressed sizes.
    if let Some(eocd) = find_eocd_offset(bytes) {
        let total_entries = read_u16_le(bytes, eocd + 10).unwrap_or(0) as usize;
        let cd_size = read_u32_le(bytes, eocd + 12).unwrap_or(0) as usize;
        let cd_offset = read_u32_le(bytes, eocd + 16).unwrap_or(0) as usize;

        if cd_offset < bytes.len() && cd_offset.saturating_add(cd_size) <= bytes.len() {
            let mut entries = Vec::with_capacity(total_entries.min(4096));
            let mut pos = cd_offset;
            let cd_end = cd_offset + cd_size;
            while pos + 46 <= cd_end && bytes[pos..pos + 4] == [0x50, 0x4B, 0x01, 0x02] {
                let method = read_u16_le(bytes, pos + 10).unwrap_or(0);
                let comp_size = read_u32_le(bytes, pos + 20).unwrap_or(0) as usize;
                let uncomp_size = read_u32_le(bytes, pos + 24).unwrap_or(0) as usize;
                let name_len = read_u16_le(bytes, pos + 28).unwrap_or(0) as usize;
                let extra_len = read_u16_le(bytes, pos + 30).unwrap_or(0) as usize;
                let comment_len = read_u16_le(bytes, pos + 32).unwrap_or(0) as usize;
                let local_header_offset = read_u32_le(bytes, pos + 42).unwrap_or(0) as usize;

                let name_start = pos + 46;
                let name_end = name_start.saturating_add(name_len);
                let next_pos = name_end
                    .saturating_add(extra_len)
                    .saturating_add(comment_len);
                if next_pos > cd_end {
                    break;
                }
                let name = String::from_utf8_lossy(&bytes[name_start..name_end]).into_owned();
                entries.push(ZipEntryMeta {
                    name,
                    method,
                    comp_size,
                    uncomp_size,
                    local_header_offset,
                });
                pos = next_pos;
            }
            if !entries.is_empty() {
                return Ok(entries);
            }
        }
    }

    // Fallback: sequential Local File Header scan when EOCD is missing/truncated.
    let mut entries = Vec::new();
    let mut pos = 0usize;
    while pos + 30 <= bytes.len() {
        if bytes[pos..pos + 4] != [0x50, 0x4B, 0x03, 0x04] {
            break;
        }
        let flags = read_u16_le(bytes, pos + 6).unwrap_or(0);
        let method = read_u16_le(bytes, pos + 8).unwrap_or(0);
        let comp_size = read_u32_le(bytes, pos + 18).unwrap_or(0) as usize;
        let uncomp_size = read_u32_le(bytes, pos + 22).unwrap_or(0) as usize;
        let name_len = read_u16_le(bytes, pos + 26).unwrap_or(0) as usize;
        let extra_len = read_u16_le(bytes, pos + 28).unwrap_or(0) as usize;
        let data_start = pos + 30 + name_len + extra_len;
        if data_start > bytes.len() || (flags & 0x0008) != 0 {
            break;
        }
        let name = String::from_utf8_lossy(&bytes[pos + 30..pos + 30 + name_len]).into_owned();
        entries.push(ZipEntryMeta {
            name,
            method,
            comp_size,
            uncomp_size,
            local_header_offset: pos,
        });
        pos = data_start.saturating_add(comp_size);
    }

    if entries.is_empty() {
        return Err(RuntimeError::Http(
            "invalid Office document: could not locate ZIP archive directory".to_owned(),
        ));
    }
    Ok(entries)
}

fn read_zip_entry(bytes: &[u8], entry: &ZipEntryMeta) -> Result<Vec<u8>> {
    if entry.uncomp_size > MAX_OFFICE_XML_BYTES {
        return Err(RuntimeError::Http(format!(
            "Office XML entry `{}` exceeds 16 MiB safety limit",
            entry.name
        )));
    }
    let off = entry.local_header_offset;
    if off + 30 > bytes.len() || bytes[off..off + 4] != [0x50, 0x4B, 0x03, 0x04] {
        return Err(RuntimeError::Http(format!(
            "corrupted ZIP local header for `{}`",
            entry.name
        )));
    }
    let lfh_flags = read_u16_le(bytes, off + 6).unwrap_or(0);
    if (lfh_flags & 0x0001) != 0 {
        return Err(RuntimeError::Http(
            "Office archive entries are encrypted; export an unlocked copy before indexing"
                .to_owned(),
        ));
    }
    let name_len = read_u16_le(bytes, off + 26).unwrap_or(0) as usize;
    let extra_len = read_u16_le(bytes, off + 28).unwrap_or(0) as usize;
    let data_start = off + 30 + name_len + extra_len;
    let data_end = data_start.saturating_add(entry.comp_size);
    let payload = bytes.get(data_start..data_end).ok_or_else(|| {
        RuntimeError::Http(format!(
            "truncated ZIP payload for `{}`",
            entry.name
        ))
    })?;

    let decoded = match entry.method {
        0 => payload.to_vec(),
        8 => inflate_raw_deflate(payload).ok_or_else(|| {
            RuntimeError::Http(format!(
                "failed to DEFLATE-decompress `{}`",
                entry.name
            ))
        })?,
        other => {
            return Err(RuntimeError::Http(format!(
                "unsupported ZIP compression method {other} for `{}`",
                entry.name
            )));
        }
    };
    if decoded.len() > MAX_OFFICE_XML_BYTES {
        return Err(RuntimeError::Http(format!(
            "Office XML entry `{}` exceeds 16 MiB decompressed limit",
            entry.name
        )));
    }
    Ok(decoded)
}

// ============================================================================
// XML Helpers (Tag Scanner & Entity Unescaping)
// ============================================================================

fn unescape_xml(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&'
            && let Some(semi_rel) = bytes[i + 1..].iter().take(12).position(|&b| b == b';')
        {
            let entity = &raw[i + 1..i + 1 + semi_rel];
            let decoded_char = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                s if s.starts_with("#x") || s.starts_with("#X") => {
                    u32::from_str_radix(&s[2..], 16).ok().and_then(char::from_u32)
                }
                s if s.starts_with('#') => s[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded_char {
                out.push(ch);
                i += semi_rel + 2;
                continue;
            }
        }
        let ch = raw[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_xml_attr<'a>(tag_inner: &'a str, attr_name: &str) -> Option<&'a str> {
    let mut search_from = 0usize;
    while let Some(pos) = tag_inner[search_from..].find(attr_name) {
        let abs = search_from + pos;
        let before_ok = abs == 0
            || tag_inner.as_bytes()[abs - 1].is_ascii_whitespace()
            || tag_inner.as_bytes()[abs - 1] == b':';
        let after_idx = abs + attr_name.len();
        if before_ok && tag_inner[after_idx..].trim_start().starts_with('=') {
            let after_eq = tag_inner[after_idx..]
                .split_once('=')
                .map(|(_, r)| r.trim_start())?;
            let quote = after_eq.as_bytes().first().copied()?;
            if quote == b'"' || quote == b'\'' {
                let val_rest = &after_eq[1..];
                if let Some(end_q) = val_rest.find(quote as char) {
                    return Some(&val_rest[..end_q]);
                }
            }
        }
        search_from = abs + attr_name.len();
    }
    None
}

enum XmlToken<'a> {
    Start { name: &'a str, inner: &'a str, self_closing: bool },
    End { name: &'a str },
    Text(&'a str),
}

fn tokenize_xml(xml: &str) -> Vec<XmlToken<'_>> {
    let mut tokens = Vec::new();
    let mut pos = 0usize;
    while pos < xml.len() {
        if let Some(lt_rel) = xml[pos..].find('<') {
            if lt_rel > 0 {
                tokens.push(XmlToken::Text(&xml[pos..pos + lt_rel]));
            }
            let tag_start = pos + lt_rel + 1;
            if xml[tag_start..].starts_with("![CDATA[")
                && let Some(end_cdata) = xml[tag_start + 8..].find("]]>")
            {
                tokens.push(XmlToken::Text(&xml[tag_start + 8..tag_start + 8 + end_cdata]));
                pos = tag_start + 8 + end_cdata + 3;
                continue;
            }
            if xml[tag_start..].starts_with("!--")
                && let Some(end_comment) = xml[tag_start + 3..].find("-->")
            {
                pos = tag_start + 3 + end_comment + 3;
                continue;
            }
            let Some(gt_rel) = xml[tag_start..].find('>') else {
                break;
            };
            let raw_tag = xml[tag_start..tag_start + gt_rel].trim();
            pos = tag_start + gt_rel + 1;
            if raw_tag.is_empty() || raw_tag.starts_with('?') || raw_tag.starts_with('!') {
                continue;
            }
            if let Some(rest) = raw_tag.strip_prefix('/') {
                let name = rest.split_whitespace().next().unwrap_or("");
                tokens.push(XmlToken::End { name });
            } else {
                let self_closing = raw_tag.ends_with('/');
                let inner = raw_tag.trim_end_matches('/').trim();
                let name = inner.split_whitespace().next().unwrap_or("");
                tokens.push(XmlToken::Start {
                    name,
                    inner,
                    self_closing,
                });
            }
        } else {
            tokens.push(XmlToken::Text(&xml[pos..]));
            break;
        }
    }
    tokens
}

#[inline]
fn xml_local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

fn push_capped(dst: &mut String, piece: &str) {
    if dst.len() >= MAX_OFFICE_TOTAL_CHARS {
        return;
    }
    let rem = MAX_OFFICE_TOTAL_CHARS - dst.len();
    if piece.len() <= rem {
        dst.push_str(piece);
    } else {
        let mut end = rem;
        while end > 0 && !piece.is_char_boundary(end) {
            end -= 1;
        }
        dst.push_str(&piece[..end]);
    }
}

fn extract_trailing_number(path: &str, prefix: &str) -> Option<usize> {
    let rest = path.strip_prefix(prefix)?;
    let num_str: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num_str.parse::<usize>().ok()
}

fn render_markdown_table(rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let col_count = rows.iter().map(Vec::len).max().unwrap_or(0);
    if col_count == 0 {
        return String::new();
    }
    let mut out = String::new();
    for (r_idx, row) in rows.iter().enumerate() {
        out.push('|');
        for c in 0..col_count {
            let cell = row
                .get(c)
                .map(String::as_str)
                .unwrap_or("")
                .replace('\n', " ")
                .replace('|', "\\|");
            out.push(' ');
            out.push_str(cell.trim());
            out.push_str(" |");
        }
        out.push('\n');
        if r_idx == 0 {
            out.push('|');
            for _ in 0..col_count {
                out.push_str(" --- |");
            }
            out.push('\n');
        }
    }
    out
}

// ============================================================================
// Word (.docx)
// ============================================================================

fn parse_docx_xml_fragment(xml: &str) -> String {
    let mut out = String::new();
    let mut para_buf = String::new();
    let mut heading_level: usize = 0;
    let mut in_text = false;
    let mut in_deleted = false;
    let mut in_table = false;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut cur_row: Vec<String> = Vec::new();
    let mut cur_cell = String::new();
    let mut in_cell = false;

    for tok in tokenize_xml(xml) {
        match tok {
            XmlToken::Start {
                name,
                inner,
                self_closing,
            } => {
                let local = xml_local_name(name);
                match local {
                    "del" | "delText" | "instrText" => in_deleted = true,
                    "p" => {
                        para_buf.clear();
                        heading_level = 0;
                    }
                    "pStyle" => {
                        if let Some(val) = extract_xml_attr(inner, "val") {
                            let lower = val.to_ascii_lowercase();
                            if let Some(num) = lower
                                .strip_prefix("heading")
                                .or_else(|| lower.strip_prefix("title").map(|_| "1"))
                                .and_then(|s| s.trim().parse::<usize>().ok())
                            {
                                heading_level = num.clamp(1, 6);
                            }
                        }
                    }
                    "t" if !in_deleted => {
                        if !self_closing {
                            in_text = true;
                        }
                    }
                    "br" | "cr" => {
                        if in_cell {
                            cur_cell.push('\n');
                        } else {
                            para_buf.push('\n');
                        }
                    }
                    "tab" => {
                        if in_cell {
                            cur_cell.push(' ');
                        } else {
                            para_buf.push(' ');
                        }
                    }
                    "tbl" => {
                        in_table = true;
                        table_rows.clear();
                    }
                    "tr" if in_table => {
                        cur_row.clear();
                    }
                    "tc" if in_table => {
                        in_cell = true;
                        cur_cell.clear();
                    }
                    _ => {}
                }
            }
            XmlToken::Text(t) => {
                if in_text && !in_deleted {
                    let clean = unescape_xml(t);
                    if in_cell {
                        cur_cell.push_str(&clean);
                    } else {
                        para_buf.push_str(&clean);
                    }
                }
            }
            XmlToken::End { name } => {
                let local = xml_local_name(name);
                match local {
                    "del" | "delText" | "instrText" => in_deleted = false,
                    "t" => in_text = false,
                    "p" => {
                        let trimmed = para_buf.trim();
                        if !trimmed.is_empty() {
                            if in_cell {
                                if !cur_cell.is_empty() && !cur_cell.ends_with('\n') {
                                    cur_cell.push(' ');
                                }
                            } else {
                                if heading_level > 0 {
                                    for _ in 0..heading_level {
                                        out.push('#');
                                    }
                                    out.push(' ');
                                }
                                out.push_str(trimmed);
                                out.push_str("\n\n");
                            }
                        }
                        para_buf.clear();
                        heading_level = 0;
                    }
                    "tc" if in_table => {
                        cur_row.push(cur_cell.trim().to_owned());
                        cur_cell.clear();
                        in_cell = false;
                    }
                    "tr" if in_table => {
                        if cur_row.iter().any(|c| !c.is_empty()) {
                            table_rows.push(std::mem::take(&mut cur_row));
                        } else {
                            cur_row.clear();
                        }
                    }
                    "tbl" if in_table => {
                        let rendered = render_markdown_table(&table_rows);
                        if !rendered.is_empty() {
                            out.push_str(&rendered);
                            out.push('\n');
                        }
                        table_rows.clear();
                        in_table = false;
                    }
                    _ => {}
                }
            }
        }
    }
    out.trim().to_owned()
}

/// Extracts structured Markdown text (headings, paragraphs, tables, headers/footers) from a `.docx`.
pub fn extract_docx_text(bytes: &[u8]) -> Result<String> {
    extract_docx_text_with_progress(bytes, |_, _| {})
}

fn extract_docx_text_with_progress<F>(bytes: &[u8], mut on_progress: F) -> Result<String>
where
    F: FnMut(usize, usize),
{
    let entries = parse_zip_directory(bytes)?;
    let mut parts: Vec<(u8, String, &ZipEntryMeta)> = Vec::new();
    for entry in &entries {
        if entry.name == "word/document.xml" {
            parts.push((0, entry.name.clone(), entry));
        } else if entry.name.starts_with("word/header") && entry.name.ends_with(".xml") {
            parts.push((1, entry.name.clone(), entry));
        } else if entry.name.starts_with("word/footer") && entry.name.ends_with(".xml") {
            parts.push((2, entry.name.clone(), entry));
        } else if entry.name == "word/footnotes.xml" || entry.name == "word/endnotes.xml" {
            parts.push((3, entry.name.clone(), entry));
        }
    }
    if parts.is_empty() {
        return Err(RuntimeError::Http(
            "invalid .docx file: missing word/document.xml".to_owned(),
        ));
    }
    parts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let total = parts.len();
    let mut out = String::new();
    for (idx, (_prio, _name, entry)) in parts.iter().enumerate() {
        on_progress(idx + 1, total);
        let xml_bytes = read_zip_entry(bytes, entry)?;
        let xml_str = String::from_utf8_lossy(&xml_bytes);
        let text = parse_docx_xml_fragment(&xml_str);
        if !text.is_empty() {
            if !out.is_empty() {
                push_capped(&mut out, "\n\n");
            }
            push_capped(&mut out, &text);
        }
    }
    Ok(out.trim().to_owned())
}

// ============================================================================
// PowerPoint (.pptx)
// ============================================================================

fn parse_pptx_xml_fragment(xml: &str) -> String {
    let mut out = String::new();
    let mut para_buf = String::new();
    let mut in_text = false;
    let mut in_table = false;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut cur_row: Vec<String> = Vec::new();
    let mut cur_cell = String::new();
    let mut in_cell = false;

    for tok in tokenize_xml(xml) {
        match tok {
            XmlToken::Start {
                name,
                inner: _,
                self_closing,
            } => {
                let local = xml_local_name(name);
                match local {
                    "p" => para_buf.clear(),
                    "t" => {
                        if !self_closing {
                            in_text = true;
                        }
                    }
                    "br" => {
                        if in_cell {
                            cur_cell.push('\n');
                        } else {
                            para_buf.push('\n');
                        }
                    }
                    "tbl" => {
                        in_table = true;
                        table_rows.clear();
                    }
                    "tr" if in_table => cur_row.clear(),
                    "tc" if in_table => {
                        in_cell = true;
                        cur_cell.clear();
                    }
                    _ => {}
                }
            }
            XmlToken::Text(t) => {
                if in_text {
                    let clean = unescape_xml(t);
                    if in_cell {
                        cur_cell.push_str(&clean);
                    } else {
                        para_buf.push_str(&clean);
                    }
                }
            }
            XmlToken::End { name } => {
                let local = xml_local_name(name);
                match local {
                    "t" => in_text = false,
                    "p" => {
                        let trimmed = para_buf.trim();
                        if !trimmed.is_empty() {
                            if in_cell {
                                if !cur_cell.is_empty() && !cur_cell.ends_with('\n') {
                                    cur_cell.push(' ');
                                }
                            } else {
                                out.push_str(trimmed);
                                out.push('\n');
                            }
                        }
                        para_buf.clear();
                    }
                    "tc" if in_table => {
                        cur_row.push(cur_cell.trim().to_owned());
                        cur_cell.clear();
                        in_cell = false;
                    }
                    "tr" if in_table => {
                        if cur_row.iter().any(|c| !c.is_empty()) {
                            table_rows.push(std::mem::take(&mut cur_row));
                        } else {
                            cur_row.clear();
                        }
                    }
                    "tbl" if in_table => {
                        let rendered = render_markdown_table(&table_rows);
                        if !rendered.is_empty() {
                            out.push('\n');
                            out.push_str(&rendered);
                        }
                        table_rows.clear();
                        in_table = false;
                    }
                    _ => {}
                }
            }
        }
    }
    out.trim().to_owned()
}

/// Extracts slide-by-slide Markdown (`## Slide N`) and speaker notes from a `.pptx`.
pub fn extract_pptx_text(bytes: &[u8]) -> Result<String> {
    extract_pptx_text_with_progress(bytes, |_, _| {})
}

fn extract_pptx_text_with_progress<F>(bytes: &[u8], mut on_progress: F) -> Result<String>
where
    F: FnMut(usize, usize),
{
    let entries = parse_zip_directory(bytes)?;
    let mut slides: Vec<(usize, &ZipEntryMeta)> = Vec::new();
    let mut notes: HashMap<usize, &ZipEntryMeta> = HashMap::new();

    for entry in &entries {
        if entry.name.starts_with("ppt/slides/slide")
            && entry.name.ends_with(".xml")
            && let Some(num) = extract_trailing_number(&entry.name, "ppt/slides/slide")
        {
            slides.push((num, entry));
        } else if entry.name.starts_with("ppt/notesSlides/notesSlide")
            && entry.name.ends_with(".xml")
            && let Some(num) = extract_trailing_number(&entry.name, "ppt/notesSlides/notesSlide")
        {
            notes.insert(num, entry);
        }
    }

    if slides.is_empty() {
        return Err(RuntimeError::Http(
            "invalid .pptx file: no slide XML files found".to_owned(),
        ));
    }
    slides.sort_by_key(|(n, _)| *n);

    let total = slides.len();
    let mut out = String::new();
    for (idx, (num, entry)) in slides.iter().enumerate() {
        on_progress(idx + 1, total);
        let xml_bytes = read_zip_entry(bytes, entry)?;
        let slide_text = parse_pptx_xml_fragment(&String::from_utf8_lossy(&xml_bytes));
        let note_text = if let Some(note_entry) = notes.get(num) {
            if let Ok(nb) = read_zip_entry(bytes, note_entry) {
                parse_pptx_xml_fragment(&String::from_utf8_lossy(&nb))
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        if !slide_text.is_empty() || !note_text.is_empty() {
            if !out.is_empty() {
                push_capped(&mut out, "\n\n");
            }
            push_capped(&mut out, &format!("## Slide {num}\n\n"));
            if !slide_text.is_empty() {
                push_capped(&mut out, &slide_text);
            }
            if !note_text.is_empty() {
                if !slide_text.is_empty() {
                    push_capped(&mut out, "\n\n");
                }
                push_capped(&mut out, &format!("### Notes (Slide {num})\n{note_text}"));
            }
        }
    }
    Ok(out.trim().to_owned())
}

// ============================================================================
// Excel (.xlsx)
// ============================================================================

fn parse_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut strings = Vec::new();
    let mut in_si = false;
    let mut in_t = false;
    let mut in_phonetic = false;
    let mut cur = String::new();

    for tok in tokenize_xml(xml) {
        match tok {
            XmlToken::Start {
                name,
                inner: _,
                self_closing,
            } => {
                let local = xml_local_name(name);
                match local {
                    "si" => {
                        in_si = true;
                        cur.clear();
                    }
                    "rPh" => in_phonetic = true,
                    "t" if in_si && !in_phonetic && !self_closing => in_t = true,
                    _ => {}
                }
            }
            XmlToken::Text(t) if in_t && !in_phonetic => {
                cur.push_str(&unescape_xml(t));
            }
            XmlToken::End { name } => {
                let local = xml_local_name(name);
                match local {
                    "t" => in_t = false,
                    "rPh" => in_phonetic = false,
                    "si" => {
                        strings.push(std::mem::take(&mut cur));
                        in_si = false;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    strings
}

fn parse_xlsx_rels(xml: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for tok in tokenize_xml(xml) {
        if let XmlToken::Start { name, inner, .. } = tok
            && xml_local_name(name) == "Relationship"
            && let (Some(id), Some(target)) = (
                extract_xml_attr(inner, "Id"),
                extract_xml_attr(inner, "Target"),
            )
        {
            let clean_target = target.trim_start_matches('/');
            let full = if clean_target.starts_with("xl/") {
                clean_target.to_owned()
            } else {
                format!("xl/{clean_target}")
            };
            map.insert(id.to_owned(), full);
        }
    }
    map
}

fn parse_xlsx_workbook_sheets(xml: &str) -> Vec<(String, String)> {
    let mut sheets = Vec::new();
    for tok in tokenize_xml(xml) {
        if let XmlToken::Start { name, inner, .. } = tok
            && xml_local_name(name) == "sheet"
            && let Some(sheet_name) = extract_xml_attr(inner, "name")
        {
            let rid = extract_xml_attr(inner, "id").unwrap_or("");
            sheets.push((unescape_xml(sheet_name), rid.to_owned()));
        }
    }
    sheets
}

fn col_ref_to_index(cell_ref: &str) -> Option<usize> {
    let mut col: usize = 0;
    let mut seen = false;
    for b in cell_ref.bytes() {
        if b.is_ascii_alphabetic() {
            seen = true;
            col = col * 26 + ((b.to_ascii_uppercase() - b'A') as usize + 1);
        } else {
            break;
        }
    }
    seen.then(|| col.saturating_sub(1))
}

fn parse_xlsx_sheet_xml(xml: &str, shared_strings: &[String]) -> String {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut cur_row: BTreeMap<usize, String> = BTreeMap::new();
    let mut next_col: usize = 0;
    let mut cell_col: usize = 0;
    let mut cell_type = String::new();
    let mut in_v = false;
    let mut in_is_t = false;
    let mut val_buf = String::new();

    for tok in tokenize_xml(xml) {
        match tok {
            XmlToken::Start {
                name,
                inner,
                self_closing,
            } => {
                let local = xml_local_name(name);
                match local {
                    "row" => {
                        cur_row.clear();
                        next_col = 0;
                    }
                    "c" => {
                        cell_col = extract_xml_attr(inner, "r")
                            .and_then(col_ref_to_index)
                            .unwrap_or(next_col);
                        next_col = cell_col + 1;
                        cell_type.clear();
                        if let Some(t) = extract_xml_attr(inner, "t") {
                            cell_type.push_str(t);
                        }
                        val_buf.clear();
                    }
                    "v" if !self_closing => {
                        in_v = true;
                        val_buf.clear();
                    }
                    "t" if cell_type == "inlineStr" && !self_closing => {
                        in_is_t = true;
                    }
                    _ => {}
                }
            }
            XmlToken::Text(t) => {
                if in_v || in_is_t {
                    val_buf.push_str(&unescape_xml(t));
                }
            }
            XmlToken::End { name } => {
                let local = xml_local_name(name);
                match local {
                    "v" => in_v = false,
                    "t" => in_is_t = false,
                    "c" => {
                        let rendered = match cell_type.as_str() {
                            "s" => val_buf
                                .trim()
                                .parse::<usize>()
                                .ok()
                                .and_then(|idx| shared_strings.get(idx))
                                .cloned()
                                .unwrap_or_default(),
                            "b" => match val_buf.trim() {
                                "1" => "TRUE".to_owned(),
                                "0" => "FALSE".to_owned(),
                                other => other.to_owned(),
                            },
                            _ => val_buf.trim().to_owned(),
                        };
                        if !rendered.is_empty() {
                            cur_row.insert(cell_col, rendered);
                        }
                        val_buf.clear();
                    }
                    "row" => {
                        if !cur_row.is_empty() {
                            let max_col = cur_row.keys().copied().max().unwrap_or(0).min(255);
                            let mut dense = vec![String::new(); max_col + 1];
                            for (c, v) in &cur_row {
                                if *c <= max_col {
                                    dense[*c] = v.clone();
                                }
                            }
                            rows.push(dense);
                        }
                        cur_row.clear();
                    }
                    _ => {}
                }
            }
        }
    }
    render_markdown_table(&rows).trim().to_owned()
}

/// Extracts sheet-by-sheet tables (`## Sheet: <Name>`) from an `.xlsx` workbook.
pub fn extract_xlsx_text(bytes: &[u8]) -> Result<String> {
    extract_xlsx_text_with_progress(bytes, |_, _| {})
}

fn extract_xlsx_text_with_progress<F>(bytes: &[u8], mut on_progress: F) -> Result<String>
where
    F: FnMut(usize, usize),
{
    let entries = parse_zip_directory(bytes)?;
    let by_name: HashMap<&str, &ZipEntryMeta> =
        entries.iter().map(|e| (e.name.as_str(), e)).collect();

    let shared_strings = if let Some(ss) = by_name.get("xl/sharedStrings.xml") {
        let raw = read_zip_entry(bytes, ss)?;
        parse_xlsx_shared_strings(&String::from_utf8_lossy(&raw))
    } else {
        Vec::new()
    };

    let rels = if let Some(r) = by_name.get("xl/_rels/workbook.xml.rels") {
        let raw = read_zip_entry(bytes, r)?;
        parse_xlsx_rels(&String::from_utf8_lossy(&raw))
    } else {
        HashMap::new()
    };

    let mut sheets: Vec<(String, &ZipEntryMeta)> = Vec::new();
    if let Some(wb) = by_name.get("xl/workbook.xml") {
        let raw = read_zip_entry(bytes, wb)?;
        let sheet_defs = parse_xlsx_workbook_sheets(&String::from_utf8_lossy(&raw));
        for (idx, (title, rid)) in sheet_defs.into_iter().enumerate() {
            if let Some(target_path) = rels.get(&rid)
                && let Some(entry) = by_name.get(target_path.as_str())
            {
                sheets.push((title, *entry));
                continue;
            }
            let fallback_path = format!("xl/worksheets/sheet{}.xml", idx + 1);
            if let Some(entry) = by_name.get(fallback_path.as_str()) {
                sheets.push((title, *entry));
            }
        }
    }

    if sheets.is_empty() {
        let mut numeric_sheets: Vec<(usize, &ZipEntryMeta)> = entries
            .iter()
            .filter_map(|e| {
                let n = extract_trailing_number(&e.name, "xl/worksheets/sheet")?;
                e.name.ends_with(".xml").then_some((n, e))
            })
            .collect();
        numeric_sheets.sort_by_key(|(n, _)| *n);
        for (n, e) in numeric_sheets {
            sheets.push((format!("Sheet {n}"), e));
        }
    }

    if sheets.is_empty() {
        return Err(RuntimeError::Http(
            "invalid .xlsx file: no worksheet XML files found".to_owned(),
        ));
    }

    let total = sheets.len();
    let mut out = String::new();
    for (idx, (name, entry)) in sheets.iter().enumerate() {
        on_progress(idx + 1, total);
        let raw = read_zip_entry(bytes, entry)?;
        let table = parse_xlsx_sheet_xml(&String::from_utf8_lossy(&raw), &shared_strings);
        if !table.is_empty() {
            if !out.is_empty() {
                push_capped(&mut out, "\n\n");
            }
            push_capped(&mut out, &format!("## Sheet: {name}\n\n{table}"));
        }
    }
    Ok(out.trim().to_owned())
}

/// Extracts UTF-8 text from `.docx`, `.pptx`, or `.xlsx` bytes based on filename/extension.
pub fn extract_office_text(filename_or_ext: &str, bytes: &[u8]) -> Result<String> {
    extract_office_text_with_progress(filename_or_ext, bytes, |_, _| {})
}

/// Extracts UTF-8 text from `.docx`, `.pptx`, or `.xlsx` bytes while reporting `(current, total)`
/// section/slide/sheet progress.
pub fn extract_office_text_with_progress<F>(
    filename_or_ext: &str,
    bytes: &[u8],
    on_progress: F,
) -> Result<String>
where
    F: FnMut(usize, usize),
{
    let kind = OfficeKind::from_extension(filename_or_ext).ok_or_else(|| {
        RuntimeError::Http(format!(
            "unsupported Office document extension `{filename_or_ext}` (expected .docx, .pptx, or .xlsx)"
        ))
    })?;
    match kind {
        OfficeKind::Docx => extract_docx_text_with_progress(bytes, on_progress),
        OfficeKind::Pptx => extract_pptx_text_with_progress(bytes, on_progress),
        OfficeKind::Xlsx => extract_xlsx_text_with_progress(bytes, on_progress),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid Stored (method 0) ZIP archive with Local Headers + Central Directory + EOCD.
    fn build_test_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in files {
            let lfh_offset = buf.len() as u32;
            let name_bytes = name.as_bytes();
            let size = data.len() as u32;

            // Local File Header
            buf.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
            buf.extend_from_slice(&20u16.to_le_bytes()); // version needed
            buf.extend_from_slice(&0u16.to_le_bytes()); // flags
            buf.extend_from_slice(&0u16.to_le_bytes()); // method Stored
            buf.extend_from_slice(&0u16.to_le_bytes()); // time
            buf.extend_from_slice(&0u16.to_le_bytes()); // date
            buf.extend_from_slice(&0u32.to_le_bytes()); // crc32
            buf.extend_from_slice(&size.to_le_bytes()); // compressed size
            buf.extend_from_slice(&size.to_le_bytes()); // uncompressed size
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // extra len
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(data);

            // Central Directory Header
            cd.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes()); // version made
            cd.extend_from_slice(&20u16.to_le_bytes()); // version needed
            cd.extend_from_slice(&0u16.to_le_bytes()); // flags
            cd.extend_from_slice(&0u16.to_le_bytes()); // method Stored
            cd.extend_from_slice(&0u16.to_le_bytes()); // time
            cd.extend_from_slice(&0u16.to_le_bytes()); // date
            cd.extend_from_slice(&0u32.to_le_bytes()); // crc32
            cd.extend_from_slice(&size.to_le_bytes());
            cd.extend_from_slice(&size.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk
            cd.extend_from_slice(&0u16.to_le_bytes()); // int attr
            cd.extend_from_slice(&0u32.to_le_bytes()); // ext attr
            cd.extend_from_slice(&lfh_offset.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_offset = buf.len() as u32;
        let cd_size = cd.len() as u32;
        let count = files.len() as u16;
        buf.extend_from_slice(&cd);

        // End of Central Directory
        buf.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&cd_size.to_le_bytes());
        buf.extend_from_slice(&cd_offset.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf
    }

    #[test]
    fn extracts_docx_headings_paragraphs_entities_and_tables() {
        let doc_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Nota Kuliah 1</w:t></w:r></w:p>
    <w:p><w:r><w:t>Kos &amp; Faedah &lt;2026&gt;</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Topik</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Jam</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>AI Tempatan</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>3</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let zip = build_test_zip(&[("word/document.xml", doc_xml.as_bytes())]);
        let extracted = extract_office_text("lecture.docx", &zip).unwrap();
        assert!(extracted.contains("# Nota Kuliah 1"));
        assert!(extracted.contains("Kos & Faedah <2026>"));
        assert!(extracted.contains("| Topik | Jam |"));
        assert!(extracted.contains("| AI Tempatan | 3 |"));
    }

    #[test]
    fn extracts_pptx_slides_in_numeric_order_with_notes() {
        let slide10 = r#"<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Kesimpulan Akhir</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let slide2 = r#"<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Metodologi Kajian</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let notes2 = r#"<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Terangkan sampel ujian.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>"#;
        let zip = build_test_zip(&[
            ("ppt/slides/slide10.xml", slide10.as_bytes()),
            ("ppt/slides/slide2.xml", slide2.as_bytes()),
            ("ppt/notesSlides/notesSlide2.xml", notes2.as_bytes()),
        ]);
        let extracted = extract_office_text("deck.pptx", &zip).unwrap();
        let pos2 = extracted.find("## Slide 2").unwrap();
        let pos10 = extracted.find("## Slide 10").unwrap();
        assert!(pos2 < pos10, "slide 2 must sort before slide 10:\n{extracted}");
        assert!(extracted.contains("Metodologi Kajian"));
        assert!(extracted.contains("### Notes (Slide 2)"));
        assert!(extracted.contains("Terangkan sampel ujian."));
    }

    #[test]
    fn extracts_xlsx_sheets_shared_strings_inline_and_sparse_columns() {
        let shared = r#"<sst><si><t>Pelajar</t></si><si><t>Markah</t></si><si><t>Aina</t></si></sst>"#;
        let wb = r#"<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Keputusan" sheetId="1" r:id="rId1"/><sheet name="Ringkasan" sheetId="2" r:id="rId2"/></sheets></workbook>"#;
        let rels = r#"<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>"#;
        let sheet1 = r#"<worksheet><sheetData>
            <row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="s"><v>1</v></c></row>
            <row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" t="inlineStr"><is><t>Lulus</t></is></c><c r="C2"><v>94.5</v></c></row>
        </sheetData></worksheet>"#;
        let sheet2 = r#"<worksheet><sheetData><row r="1"><c r="A1" t="b"><v>1</v></c></row></sheetData></worksheet>"#;
        let zip = build_test_zip(&[
            ("xl/sharedStrings.xml", shared.as_bytes()),
            ("xl/workbook.xml", wb.as_bytes()),
            ("xl/_rels/workbook.xml.rels", rels.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet2.as_bytes()),
        ]);
        let extracted = extract_office_text("grades.xlsx", &zip).unwrap();
        assert!(extracted.contains("## Sheet: Keputusan"));
        assert!(extracted.contains("| Pelajar |  | Markah |"));
        assert!(extracted.contains("| Aina | Lulus | 94.5 |"));
        assert!(extracted.contains("## Sheet: Ringkasan"));
        assert!(extracted.contains("| TRUE |"));
    }

    #[test]
    fn rejects_ole2_encrypted_or_legacy_office_cleanly() {
        let mut bad = OLE2_MAGIC.to_vec();
        bad.extend_from_slice(&[0u8; 64]);
        let err = extract_office_text("locked.docx", &bad).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("encrypted/password-protected"));
    }
}
