//! Pure-Rust zero-dependency **RFC 1950/1951 (zlib/DEFLATE)** decompressor and PDF text
//! extractor supporting `/FlateDecode` content streams, `/ToUnicode` CMap decoding, WinAnsi
//! encoding, UTF-16BE strings, and live progress reporting.
//!
//! Used directly by `cipanion-runtime` (`cipanion ui` & CLI folder sync) and as a resilient
//! fallback in `cipanion-desktop` alongside `lopdf`.

use std::collections::HashMap;

use crate::error::{Result, RuntimeError};
use crate::rag::is_readable_grounding_text;

/// Maximum inflated size per individual PDF stream (16 MiB) to prevent zip-bomb OOMs.
const MAX_INFLATED_STREAM_BYTES: usize = 16 * 1024 * 1024;
/// Maximum total extracted UTF-8 characters per PDF document (12M chars).
const MAX_TOTAL_EXTRACTED_CHARS: usize = 12 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Pure-Rust RFC 1950 (zlib) + RFC 1951 (DEFLATE) Inflater
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self, needed: u32) {
        while self.bit_cnt < needed && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            return None;
        }
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Some(val)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        self.read_bits(1)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_aligned_u16(&mut self) -> Option<u16> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Some(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Option<()> {
        if out.len().saturating_add(len) > MAX_INFLATED_STREAM_BYTES {
            return None;
        }
        let mut remaining = len;
        while remaining > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            remaining -= 1;
        }
        if remaining > 0 {
            if self.byte_pos + remaining > self.data.len() {
                return None;
            }
            out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + remaining]);
            self.byte_pos += remaining;
        }
        Some(())
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    first_code: [u32; 16],
    first_sym: [u16; 16],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            if len > 15 {
                return None;
            }
            if len > 0 {
                let l = len as usize;
                counts[l] = counts[l].checked_add(1)?;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        if max_bits == 0 {
            return Some(Self {
                counts,
                first_code: [0; 16],
                first_sym: [0; 16],
                symbols: Vec::new(),
                max_bits: 0,
            });
        }

        let mut first_code = [0u32; 16];
        let mut first_sym = [0u16; 16];
        let mut code = 0u32;
        let mut sym_idx = 0u16;
        for bits in 1..=15 {
            first_code[bits] = code;
            first_sym[bits] = sym_idx;
            code = code.checked_add(counts[bits] as u32)?;
            if code > (1u32 << bits) {
                return None;
            }
            code <<= 1;
            sym_idx = sym_idx.checked_add(counts[bits])?;
        }

        let mut offsets = first_sym;
        let mut symbols = vec![0u16; sym_idx as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                let dst = offsets[l] as usize;
                symbols[dst] = sym as u16;
                offsets[l] += 1;
            }
        }

        Some(Self {
            counts,
            first_code,
            first_sym,
            symbols,
            max_bits,
        })
    }

    #[inline]
    fn decode(&self, reader: &mut BitReader<'_>) -> Option<u16> {
        let mut code = 0u32;
        for len in 1..=self.max_bits {
            code = (code << 1) | reader.read_bit()?;
            let count = self.counts[len] as u32;
            if count > 0 {
                let fc = self.first_code[len];
                if code >= fc && code - fc < count {
                    let idx = self.first_sym[len] as usize + (code - fc) as usize;
                    return self.symbols.get(idx).copied();
                }
            }
        }
        None
    }
}

/// Decompresses a raw RFC 1951 DEFLATE bitstream.
pub fn inflate_raw_deflate(input: &[u8]) -> Option<Vec<u8>> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut reader = BitReader::new(input);
    let mut out = Vec::with_capacity(input.len().saturating_mul(2).min(65536));

    loop {
        let bfinal = reader.read_bit()?;
        let btype = reader.read_bits(2)?;

        match btype {
            0 => {
                // Uncompressed stored block.
                reader.align_byte();
                let len = reader.read_aligned_u16()?;
                let nlen = reader.read_aligned_u16()?;
                if len != !nlen {
                    return None;
                }
                reader.read_aligned_bytes(len as usize, &mut out)?;
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    for b in &mut lit_lens[0..=143] {
                        *b = 8;
                    }
                    for b in &mut lit_lens[144..=255] {
                        *b = 9;
                    }
                    for b in &mut lit_lens[256..=279] {
                        *b = 7;
                    }
                    for b in &mut lit_lens[280..=287] {
                        *b = 8;
                    }
                    let dist_lens = [5u8; 32];
                    (
                        HuffmanTree::from_lengths(&lit_lens)?,
                        HuffmanTree::from_lengths(&dist_lens)?,
                    )
                } else {
                    let hlit = reader.read_bits(5)? as usize + 257;
                    let hdist = reader.read_bits(5)? as usize + 1;
                    let hclen = reader.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 32 {
                        return None;
                    }
                    let mut cl_lens = [0u8; 19];
                    for &idx in &CL_ORDER[..hclen] {
                        cl_lens[idx] = reader.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lengths = Vec::with_capacity(total);
                    while lengths.len() < total {
                        let sym = cl_tree.decode(&mut reader)?;
                        match sym {
                            0..=15 => lengths.push(sym as u8),
                            16 => {
                                let prev = *lengths.last()?;
                                let rep = reader.read_bits(2)? as usize + 3;
                                if lengths.len() + rep > total {
                                    return None;
                                }
                                lengths.resize(lengths.len() + rep, prev);
                            }
                            17 => {
                                let rep = reader.read_bits(3)? as usize + 3;
                                if lengths.len() + rep > total {
                                    return None;
                                }
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            18 => {
                                let rep = reader.read_bits(7)? as usize + 11;
                                if lengths.len() + rep > total {
                                    return None;
                                }
                                lengths.resize(lengths.len() + rep, 0);
                            }
                            _ => return None,
                        }
                    }
                    (
                        HuffmanTree::from_lengths(&lengths[..hlit])?,
                        HuffmanTree::from_lengths(&lengths[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tree.decode(&mut reader)?;
                    match sym {
                        0..=255 => {
                            if out.len() >= MAX_INFLATED_STREAM_BYTES {
                                return None;
                            }
                            out.push(sym as u8);
                        }
                        256 => break,
                        257..=285 => {
                            let idx = (sym - 257) as usize;
                            let length = LEN_BASE[idx] + reader.read_bits(LEN_EXTRA[idx])? as usize;
                            let dist_sym = dist_tree.decode(&mut reader)? as usize;
                            if dist_sym >= DIST_BASE.len() {
                                return None;
                            }
                            let dist =
                                DIST_BASE[dist_sym] + reader.read_bits(DIST_EXTRA[dist_sym])? as usize;
                            if dist == 0 || dist > out.len() {
                                return None;
                            }
                            if out.len().saturating_add(length) > MAX_INFLATED_STREAM_BYTES {
                                return None;
                            }
                            let start = out.len() - dist;
                            if dist >= length {
                                out.extend_from_within(start..start + length);
                            } else {
                                for i in 0..length {
                                    let b = out[start + (i % dist)];
                                    out.push(b);
                                }
                            }
                        }
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }

        if bfinal != 0 {
            break;
        }
    }

    Some(out)
}

/// Decompresses an RFC 1950 zlib stream (PDF `/FlateDecode`), automatically falling back to raw
/// RFC 1951 DEFLATE when a PDF omits the 2-byte zlib header.
pub fn inflate_zlib_or_deflate(input: &[u8]) -> Option<Vec<u8>> {
    // Trim any leading CR/LF padding left by non-conforming PDF writers.
    let trimmed = trim_leading_stream_ws(input);
    if trimmed.len() >= 2 {
        let cmf = trimmed[0];
        let flg = trimmed[1];
        let cm = cmf & 0x0F;
        let check = ((cmf as u16) << 8) | (flg as u16);
        if cm == 8 && check % 31 == 0 {
            let mut offset = 2usize;
            if (flg & 0x20) != 0 {
                // Preset dictionary Adler-32 follows header.
                offset += 4;
            }
            if offset < trimmed.len()
                && let Some(decoded) = inflate_raw_deflate(&trimmed[offset..])
            {
                return Some(decoded);
            }
        }
    }
    inflate_raw_deflate(trimmed)
}

fn trim_leading_stream_ws(input: &[u8]) -> &[u8] {
    let mut i = 0usize;
    while i < input.len() && matches!(input[i], b'\r' | b'\n') {
        i += 1;
    }
    &input[i..]
}

// ---------------------------------------------------------------------------
// Pure-Rust PDF Stream Scanner, ToUnicode CMap & Text Operator Extractor
// ---------------------------------------------------------------------------

struct RawPdfStream<'a> {
    data: &'a [u8],
    is_flate: bool,
}

fn find_subslice(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let mut i = start;
    let end = haystack.len() - needle.len();
    while i <= end {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    find_subslice(haystack, needle, 0).is_some()
}

fn is_skippable_binary_stream(dict: &[u8]) -> bool {
    // Skip raster images, embedded font binaries, ICC color profiles, and XRef streams so we never
    // waste CPU inflating multi-megabyte textbook illustrations or fonts.
    contains_bytes(dict, b"/Subtype /Image")
        || contains_bytes(dict, b"/Subtype/Image")
        || contains_bytes(dict, b"/DCTDecode")
        || contains_bytes(dict, b"/JPXDecode")
        || contains_bytes(dict, b"/JBIG2Decode")
        || contains_bytes(dict, b"/CCITTFaxDecode")
        || contains_bytes(dict, b"/Type /XRef")
        || contains_bytes(dict, b"/Type/XRef")
        || contains_bytes(dict, b"/Subtype /Type1C")
        || contains_bytes(dict, b"/Subtype/Type1C")
        || contains_bytes(dict, b"/Subtype /CIDFontType0C")
        || contains_bytes(dict, b"/Subtype/CIDFontType0C")
        || contains_bytes(dict, b"/Length1 ")
        || contains_bytes(dict, b"/Length1/")
        || contains_bytes(dict, b"/N 3") && contains_bytes(dict, b"/Alternate")
        || contains_bytes(dict, b"/N 4") && contains_bytes(dict, b"/Alternate")
}

fn scan_pdf_streams(bytes: &[u8]) -> (Vec<RawPdfStream<'_>>, bool, bool) {
    let is_encrypted = contains_bytes(bytes, b"/Encrypt ") || contains_bytes(bytes, b"/Encrypt<");
    let mut has_images = false;
    let mut streams = Vec::new();
    let mut pos = 0usize;

    while let Some(s_pos) = find_subslice(bytes, b"stream", pos) {
        // Ensure `stream` is a standalone keyword (not `endstream` or `/SomeStream`).
        let prev_ok = s_pos == 0
            || matches!(
                bytes[s_pos - 1],
                b' ' | b'\t' | b'\r' | b'\n' | b'>' | b']' | b')'
            );
        let after = s_pos + 6;
        if !prev_ok || after >= bytes.len() {
            pos = after;
            continue;
        }
        let data_start = if bytes[after] == b'\r' && after + 1 < bytes.len() && bytes[after + 1] == b'\n' {
            after + 2
        } else if bytes[after] == b'\n' || bytes[after] == b'\r' {
            after + 1
        } else {
            pos = after;
            continue;
        };

        let Some(end_pos) = find_subslice(bytes, b"endstream", data_start) else {
            break;
        };
        let mut data_end = end_pos;
        while data_end > data_start && matches!(bytes[data_end - 1], b'\r' | b'\n') {
            data_end -= 1;
        }

        let dict_start = s_pos.saturating_sub(420);
        let dict = &bytes[dict_start..s_pos];
        if contains_bytes(dict, b"/Subtype /Image") || contains_bytes(dict, b"/Subtype/Image") {
            has_images = true;
        }

        if !is_skippable_binary_stream(dict) && data_end > data_start {
            let is_flate = contains_bytes(dict, b"/FlateDecode") || contains_bytes(dict, b"/Fl");
            streams.push(RawPdfStream {
                data: &bytes[data_start..data_end],
                is_flate,
            });
        }
        pos = end_pos + 9;
    }

    (streams, is_encrypted, has_images)
}

#[derive(Default)]
struct ToUnicodeMap {
    map_1byte: HashMap<u8, String>,
    map_2byte: HashMap<u16, String>,
}

impl ToUnicodeMap {
    fn ingest_cmap(&mut self, data: &[u8]) {
        let Ok(text) = std::str::from_utf8(data) else {
            let latin: String = data.iter().map(|&b| b as char).collect();
            self.ingest_cmap_str(&latin);
            return;
        };
        self.ingest_cmap_str(text);
    }

    fn ingest_cmap_str(&mut self, text: &str) {
        // Parse `beginbfchar ... endbfchar`
        let mut rest = text;
        while let Some(start) = rest.find("beginbfchar") {
            let after = &rest[start + "beginbfchar".len()..];
            let Some(end) = after.find("endbfchar") else {
                break;
            };
            let block = &after[..end];
            let hexes = extract_hex_tokens(block);
            let mut i = 0;
            while i + 1 < hexes.len() {
                let src = &hexes[i];
                let dst = &hexes[i + 1];
                if let Some(unicode) = decode_utf16be_hex(dst) {
                    self.insert_hex_key(src, unicode);
                }
                i += 2;
            }
            rest = &after[end + "endbfchar".len()..];
        }

        // Parse `beginbfrange ... endbfrange`
        let mut rest = text;
        while let Some(start) = rest.find("beginbfrange") {
            let after = &rest[start + "beginbfrange".len()..];
            let Some(end) = after.find("endbfrange") else {
                break;
            };
            let block = &after[..end];
            for line in block.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let hexes = extract_hex_tokens(trimmed);
                if hexes.len() < 3 {
                    continue;
                }
                let src_start = parse_hex_u32(&hexes[0]);
                let src_end = parse_hex_u32(&hexes[1]);
                let (Some(lo), Some(hi)) = (src_start, src_end) else {
                    continue;
                };
                if hi < lo || hi - lo > 512 {
                    continue;
                }
                let is_1byte = hexes[0].len() <= 2;
                if trimmed.contains('[') {
                    for (offset, dst_hex) in hexes[2..].iter().enumerate() {
                        let code = lo + offset as u32;
                        if code > hi {
                            break;
                        }
                        if let Some(u) = decode_utf16be_hex(dst_hex) {
                            self.insert_code(code, is_1byte, u);
                        }
                    }
                } else if let Some(base_u) = parse_hex_u32(&hexes[2]) {
                    for code in lo..=hi {
                        let target = base_u + (code - lo);
                        if let Some(ch) = char::from_u32(target) {
                            self.insert_code(code, is_1byte, ch.to_string());
                        }
                    }
                }
            }
            rest = &after[end + "endbfrange".len()..];
        }
    }

    fn insert_hex_key(&mut self, src_hex: &str, unicode: String) {
        if let Some(code) = parse_hex_u32(src_hex) {
            self.insert_code(code, src_hex.len() <= 2, unicode);
        }
    }

    fn insert_code(&mut self, code: u32, is_1byte: bool, unicode: String) {
        if is_1byte && code <= 0xFF {
            self.map_1byte.entry(code as u8).or_insert(unicode);
        } else if code <= 0xFFFF {
            self.map_2byte.entry(code as u16).or_insert(unicode);
        }
    }
}

fn extract_hex_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            i += 1;
            let mut hex = String::new();
            while i < bytes.len() && bytes[i] != b'>' {
                if bytes[i].is_ascii_hexdigit() {
                    hex.push(bytes[i] as char);
                }
                i += 1;
            }
            if !hex.is_empty() {
                out.push(hex);
            }
        }
        i += 1;
    }
    out
}

fn parse_hex_u32(hex: &str) -> Option<u32> {
    u32::from_str_radix(hex, 16).ok()
}

fn decode_utf16be_hex(hex: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(hex.len() / 2 + 1);
    let chars: Vec<u8> = hex.bytes().collect();
    let mut i = 0;
    while i < chars.len() {
        let hi = hex_val(chars[i])?;
        let lo = if i + 1 < chars.len() {
            hex_val(chars[i + 1])?
        } else {
            0
        };
        bytes.push((hi << 4) | lo);
        i += 2;
    }
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() == 1 {
        return Some(winansi_byte_to_char(bytes[0]).to_string());
    }
    let mut u16s = Vec::with_capacity(bytes.len() / 2);
    let mut j = 0;
    while j + 1 < bytes.len() {
        u16s.push(u16::from_be_bytes([bytes[j], bytes[j + 1]]));
        j += 2;
    }
    let decoded: String = std::char::decode_utf16(u16s)
        .filter_map(std::result::Result::ok)
        .filter(|&c| c != '\0')
        .collect();
    if decoded.is_empty() {
        None
    } else {
        Some(decoded)
    }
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

#[inline]
fn winansi_byte_to_char(b: u8) -> char {
    match b {
        0x80 => '\u{20AC}',
        0x82 => '\u{201A}',
        0x83 => '\u{0192}',
        0x84 => '\u{201E}',
        0x85 => '\u{2026}',
        0x86 => '\u{2020}',
        0x87 => '\u{2021}',
        0x88 => '\u{02C6}',
        0x89 => '\u{2030}',
        0x8A => '\u{0160}',
        0x8B => '\u{2039}',
        0x8C => '\u{0152}',
        0x8E => '\u{017D}',
        0x91 => '\u{2018}',
        0x92 => '\u{2019}',
        0x93 => '\u{201C}',
        0x94 => '\u{201D}',
        0x95 => '\u{2022}',
        0x96 => '\u{2013}',
        0x97 => '\u{2014}',
        0x98 => '\u{02DC}',
        0x99 => '\u{2122}',
        0x9A => '\u{0161}',
        0x9B => '\u{203A}',
        0x9C => '\u{0153}',
        0x9E => '\u{017E}',
        0x9F => '\u{0178}',
        other => other as char,
    }
}

fn decode_pdf_literal_bytes(raw: &[u8], cmap: &ToUnicodeMap) -> String {
    // Check UTF-16BE BOM (`FE FF`).
    if raw.len() >= 4 && raw[0] == 0xFE && raw[1] == 0xFF {
        let mut u16s = Vec::with_capacity((raw.len() - 2) / 2);
        let mut i = 2;
        while i + 1 < raw.len() {
            u16s.push(u16::from_be_bytes([raw[i], raw[i + 1]]));
            i += 2;
        }
        return std::char::decode_utf16(u16s)
            .filter_map(std::result::Result::ok)
            .filter(|&c| c != '\0')
            .collect();
    }

    // If raw contains mostly printable ASCII, decode directly via WinAnsi (fast & avoids false
    // 1-byte CMap collisions across multiple fonts).
    let ascii_printable = raw
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\t' || b == b'\n' || b == b'\r')
        .count();
    if !raw.is_empty() && ascii_printable * 10 >= raw.len() * 8 {
        return raw
            .iter()
            .filter_map(|&b| {
                if b == b'\n' || b == b'\r' || b == b'\t' || b >= 0x20 {
                    Some(winansi_byte_to_char(b))
                } else {
                    None
                }
            })
            .collect();
    }

    // Try 2-byte ToUnicode CMap when length is even and non-ASCII.
    if !cmap.map_2byte.is_empty() && raw.len() >= 2 && raw.len() % 2 == 0 {
        let mut out = String::new();
        let mut hits = 0usize;
        let total = raw.len() / 2;
        let mut i = 0;
        while i + 1 < raw.len() {
            let code = u16::from_be_bytes([raw[i], raw[i + 1]]);
            if let Some(s) = cmap.map_2byte.get(&code) {
                out.push_str(s);
                hits += 1;
            }
            i += 2;
        }
        if hits * 2 >= total {
            return out;
        }
    }

    // Try 1-byte ToUnicode CMap.
    if !cmap.map_1byte.is_empty() {
        let mut out = String::new();
        let mut hits = 0usize;
        for &b in raw {
            if let Some(s) = cmap.map_1byte.get(&b) {
                out.push_str(s);
                hits += 1;
            } else if (0x20..=0x7E).contains(&b) {
                out.push(b as char);
            }
        }
        if hits * 2 >= raw.len() {
            return out;
        }
    }

    raw.iter()
        .filter_map(|&b| {
            if b == b'\n' || b == b'\r' || b == b'\t' || b >= 0x20 {
                Some(winansi_byte_to_char(b))
            } else {
                None
            }
        })
        .collect()
}

fn decode_pdf_hex_string(hex_bytes: &[u8], cmap: &ToUnicodeMap) -> String {
    let mut nibbles = Vec::with_capacity(hex_bytes.len());
    for &b in hex_bytes {
        if let Some(v) = hex_val(b) {
            nibbles.push(v);
        }
    }
    if nibbles.is_empty() {
        return String::new();
    }
    if nibbles.len() % 2 == 1 {
        nibbles.push(0);
    }
    let mut raw = Vec::with_capacity(nibbles.len() / 2);
    let mut i = 0;
    while i + 1 < nibbles.len() {
        raw.push((nibbles[i] << 4) | nibbles[i + 1]);
        i += 2;
    }

    // Prefer 2-byte ToUnicode CMap for CID hex strings (e.g. `<00410042>`).
    if !cmap.map_2byte.is_empty() && raw.len() >= 2 && raw.len() % 2 == 0 {
        let mut out = String::new();
        let mut hits = 0usize;
        let total = raw.len() / 2;
        let mut j = 0;
        while j + 1 < raw.len() {
            let code = u16::from_be_bytes([raw[j], raw[j + 1]]);
            if let Some(s) = cmap.map_2byte.get(&code) {
                out.push_str(s);
                hits += 1;
            }
            j += 2;
        }
        if hits * 2 >= total {
            return out;
        }
    }
    decode_pdf_literal_bytes(&raw, cmap)
}

fn extract_text_from_content_stream(stream: &[u8], cmap: &ToUnicodeMap) -> String {
    let mut out = String::new();
    let mut pos = 0usize;

    while let Some(bt_rel) = find_subslice(stream, b"BT", pos) {
        let prev_ok = bt_rel == 0 || !stream[bt_rel - 1].is_ascii_alphanumeric();
        let after_bt = bt_rel + 2;
        let next_ok = after_bt >= stream.len() || !stream[after_bt].is_ascii_alphanumeric();
        if !prev_ok || !next_ok {
            pos = after_bt;
            continue;
        }
        let Some(et_pos) = find_subslice(stream, b"ET", after_bt) else {
            break;
        };
        let block = &stream[after_bt..et_pos];
        let block_text = parse_bt_block(block, cmap);
        if !block_text.is_empty() {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&block_text);
        }
        pos = et_pos + 2;
    }

    normalize_extracted_pdf_text(&out)
}

fn parse_bt_block(block: &[u8], cmap: &ToUnicodeMap) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let mut in_array = false;

    while i < block.len() {
        let b = block[i];
        match b {
            b'(' => {
                let (lit, next_i) = read_pdf_paren_string(block, i);
                i = next_i;
                let decoded = decode_pdf_literal_bytes(&lit, cmap);
                out.push_str(&decoded);
            }
            b'<' => {
                if i + 1 < block.len() && block[i + 1] == b'<' {
                    // Dictionary `<< ... >>`, skip `<<`.
                    i += 2;
                    continue;
                }
                i += 1;
                let start = i;
                while i < block.len() && block[i] != b'>' {
                    i += 1;
                }
                let decoded = decode_pdf_hex_string(&block[start..i], cmap);
                out.push_str(&decoded);
                if i < block.len() {
                    i += 1;
                }
            }
            b'[' => {
                in_array = true;
                i += 1;
            }
            b']' => {
                in_array = false;
                i += 1;
            }
            b'-' | b'0'..=b'9' if in_array => {
                // Kerning adjustment in `TJ` arrays: negative value <= -130 typically denotes a
                // word space in PDF typography.
                let start = i;
                if block[i] == b'-' {
                    i += 1;
                }
                while i < block.len() && (block[i].is_ascii_digit() || block[i] == b'.') {
                    i += 1;
                }
                if let Ok(num_str) = std::str::from_utf8(&block[start..i])
                    && let Ok(val) = num_str.parse::<f32>()
                    && val <= -130.0
                    && !out.is_empty()
                    && !out.ends_with([' ', '\n', '\t'])
                {
                    out.push(' ');
                }
            }
            b'T' => {
                // `Td`, `TD`, `T*`, `Tm` often signal line moves.
                if i + 1 < block.len()
                    && matches!(block[i + 1], b'd' | b'D' | b'*' | b'm')
                    && (i == 0 || !block[i - 1].is_ascii_alphanumeric())
                    && (i + 2 >= block.len() || !block[i + 2].is_ascii_alphanumeric())
                {
                    if block[i + 1] == b'*' {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                    } else if !out.is_empty() && !out.ends_with([' ', '\n']) {
                        out.push(' ');
                    }
                    i += 2;
                    continue;
                }
                i += 1;
            }
            b'\'' => {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    out.trim().to_owned()
}

fn read_pdf_paren_string(block: &[u8], open_pos: usize) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut i = open_pos + 1;
    let mut depth = 1usize;
    while i < block.len() && depth > 0 {
        let b = block[i];
        if b == b'\\' && i + 1 < block.len() {
            let next = block[i + 1];
            match next {
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'b' => {
                    out.push(0x08);
                    i += 2;
                }
                b'f' => {
                    out.push(0x0C);
                    i += 2;
                }
                b'(' | b')' | b'\\' => {
                    out.push(next);
                    i += 2;
                }
                b'\r' => {
                    i += if i + 2 < block.len() && block[i + 2] == b'\n' {
                        3
                    } else {
                        2
                    };
                }
                b'\n' => {
                    i += 2;
                }
                b'0'..=b'7' => {
                    let mut val = (next - b'0') as u16;
                    let mut consumed = 1;
                    while consumed < 3 && i + 1 + consumed < block.len() {
                        let d = block[i + 1 + consumed];
                        if (b'0'..=b'7').contains(&d) {
                            val = (val << 3) | (d - b'0') as u16;
                            consumed += 1;
                        } else {
                            break;
                        }
                    }
                    out.push((val & 0xFF) as u8);
                    i += 1 + consumed;
                }
                _ => {
                    out.push(next);
                    i += 2;
                }
            }
            continue;
        }
        if b == b'(' {
            depth += 1;
            out.push(b'(');
        } else if b == b')' {
            depth -= 1;
            if depth > 0 {
                out.push(b')');
            }
        } else {
            out.push(b);
        }
        i += 1;
    }
    (out, i)
}

fn normalize_extracted_pdf_text(raw: &str) -> String {
    let mut lines = Vec::new();
    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let collapsed: String = line
            .chars()
            .map(|c| if c.is_control() && c != '\t' { ' ' } else { c })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
    }
    lines.join("\n")
}

fn clean_pdf_meta_value(raw: &str) -> Option<String> {
    let collapsed: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trim = collapsed.trim();
    if trim.is_empty() || !is_readable_grounding_text(trim) {
        return None;
    }
    if trim.chars().count() > 200 {
        let trunc: String = trim.chars().take(199).collect();
        Some(format!("{trunc}…"))
    } else {
        Some(trim.to_owned())
    }
}

fn scan_slice_for_pdf_info_key(slice: &[u8], key: &[u8]) -> Option<String> {
    let empty_cmap = ToUnicodeMap::default();
    let mut pos = 0usize;
    while let Some(found) = find_subslice(slice, key, pos) {
        let after = found + key.len();
        if let Some(&next_b) = slice.get(after)
            && (next_b.is_ascii_whitespace() || next_b == b'(' || next_b == b'<')
        {
            let mut val_pos = after;
            while val_pos < slice.len() && slice[val_pos].is_ascii_whitespace() {
                val_pos += 1;
            }
            if val_pos < slice.len() {
                if slice[val_pos] == b'(' {
                    let (lit, _) = read_pdf_paren_string(slice, val_pos);
                    let decoded = decode_pdf_literal_bytes(&lit, &empty_cmap);
                    if let Some(clean) = clean_pdf_meta_value(&decoded) {
                        return Some(clean);
                    }
                } else if slice[val_pos] == b'<'
                    && slice.get(val_pos + 1).copied() != Some(b'<')
                {
                    let hex_start = val_pos + 1;
                    let mut hex_end = hex_start;
                    while hex_end < slice.len() && slice[hex_end] != b'>' {
                        hex_end += 1;
                    }
                    let decoded = decode_pdf_hex_string(&slice[hex_start..hex_end], &empty_cmap);
                    if let Some(clean) = clean_pdf_meta_value(&decoded) {
                        return Some(clean);
                    }
                }
            }
        }
        pos = after;
    }
    None
}

/// Extracts `/Title`, `/Author`, and `/Subject` from a PDF `/Info` dictionary outside compressed
/// content streams and formats them as a compact `## Document Metadata` Markdown block.
pub fn extract_pdf_info_metadata(bytes: &[u8]) -> String {
    let mut title: Option<String> = None;
    let mut author: Option<String> = None;
    let mut subject: Option<String> = None;

    let mut pos = 0usize;
    while pos < bytes.len() && (title.is_none() || author.is_none() || subject.is_none()) {
        // Locate the next `stream` keyword so binary stream payloads are skipped.
        let mut scan_from = pos;
        let mut stream_kw_pos = None;
        while let Some(cand) = find_subslice(bytes, b"stream", scan_from) {
            let not_endstream = cand < 3 || &bytes[cand - 3..cand] != b"end";
            let prev_ok = cand == 0
                || bytes[cand - 1].is_ascii_whitespace()
                || bytes[cand - 1] == b'>';
            let after_kw = cand + 6;
            let next_ok = bytes
                .get(after_kw)
                .is_some_and(|&b| b == b'\r' || b == b'\n');
            if not_endstream && prev_ok && next_ok {
                stream_kw_pos = Some(cand);
                break;
            }
            scan_from = after_kw;
        }

        let slice_end = stream_kw_pos.unwrap_or(bytes.len());
        let slice = &bytes[pos..slice_end];
        if title.is_none() {
            title = scan_slice_for_pdf_info_key(slice, b"/Title");
        }
        if author.is_none() {
            author = scan_slice_for_pdf_info_key(slice, b"/Author");
        }
        if subject.is_none() {
            subject = scan_slice_for_pdf_info_key(slice, b"/Subject");
        }

        if let Some(kw) = stream_kw_pos {
            if let Some(end_kw) = find_subslice(bytes, b"endstream", kw + 6) {
                pos = end_kw + "endstream".len();
            } else {
                break;
            }
        } else {
            break;
        }
    }

    if title.is_none() && author.is_none() {
        return String::new();
    }

    let mut lines = vec!["## Document Metadata".to_owned()];
    if let Some(t) = title {
        lines.push(format!("- Title: {t}"));
    }
    if let Some(a) = author {
        lines.push(format!("- Author: {a}"));
    }
    if let Some(s) = subject {
        lines.push(format!("- Subject: {s}"));
    }
    lines.join("\n")
}

/// Extracts UTF-8 text from raw PDF bytes using pure-Rust RFC 1950/1951 `/FlateDecode`
/// decompression, `/ToUnicode` CMap resolution, and PDF text operator parsing, reporting live
/// progress as `(current_stream, total_streams)`.
pub fn extract_pdf_text_with_progress<F>(bytes: &[u8], mut on_progress: F) -> Result<String>
where
    F: FnMut(usize, usize),
{
    let (streams, is_encrypted, has_images) = scan_pdf_streams(bytes);
    if is_encrypted && streams.is_empty() {
        return Err(RuntimeError::Http(
            "PDF is password-protected / encrypted; remove encryption or export an unlocked PDF before indexing".to_owned(),
        ));
    }

    let total_streams = streams.len().max(1);
    let mut cmap = ToUnicodeMap::default();
    let mut content_blobs: Vec<Vec<u8>> = Vec::new();

    // Pass 1: Inflate candidate streams, gather ToUnicode CMaps, and queue text content streams.
    for (idx, st) in streams.iter().enumerate() {
        if idx % 4 == 0 || idx + 1 == streams.len() {
            on_progress(idx + 1, total_streams * 2);
        }
        let decoded_owned: Vec<u8>;
        let payload: &[u8] = if st.is_flate {
            match inflate_zlib_or_deflate(st.data) {
                Some(d) => {
                    decoded_owned = d;
                    &decoded_owned
                }
                None => continue,
            }
        } else {
            st.data
        };

        if contains_bytes(payload, b"begincmap")
            || contains_bytes(payload, b"beginbfchar")
            || contains_bytes(payload, b"beginbfrange")
        {
            cmap.ingest_cmap(payload);
        } else if contains_bytes(payload, b"BT") && contains_bytes(payload, b"ET") {
            content_blobs.push(payload.to_vec());
        }
    }

    // Pass 2: Extract text from each content stream with live progress updates.
    let mut out = String::new();
    let mut page_num = 0usize;
    let total_blobs = content_blobs.len().max(1);
    for (idx, blob) in content_blobs.iter().enumerate() {
        if idx % 2 == 0 || idx + 1 == content_blobs.len() {
            on_progress(total_streams + ((idx + 1) * total_streams) / total_blobs, total_streams * 2);
        }
        let text = extract_text_from_content_stream(blob, &cmap);
        if text.is_empty() || !is_readable_grounding_text(&text) {
            continue;
        }
        page_num += 1;
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        if content_blobs.len() > 1 {
            out.push_str(&format!("## Page {page_num}\n\n"));
        }
        out.push_str(&text);
        if out.len() >= MAX_TOTAL_EXTRACTED_CHARS {
            break;
        }
    }

    // Fallback: uncompressed inline `BT ... ET` only for headerless/streamless legacy PDFs.
    // Never scan raw `bytes` across `stream ... endstream` payloads (raster `/Image` streams
    // often contain accidental `BT`/`ET` byte sequences that turn into WinAnsi mojibake).
    if out.trim().is_empty()
        && streams.is_empty()
        && !has_images
        && !contains_bytes(bytes, b"stream")
    {
        let inline = extract_text_from_content_stream(bytes, &cmap);
        if !inline.trim().is_empty() && is_readable_grounding_text(&inline) {
            out = inline;
        }
    }

    if out.trim().is_empty() {
        if is_encrypted {
            return Err(RuntimeError::Http(
                "PDF is password-protected / encrypted; export an unlocked PDF before indexing"
                    .to_owned(),
            ));
        }
        if has_images {
            return Err(RuntimeError::Http(
                "PDF appears to be a scanned image document with no selectable text layer. Run OCR (e.g. OCRmyPDF/NAPS2) to add selectable text, export as TXT/Markdown, or paste page screenshots into Chat using a Vision model."
                    .to_owned(),
            ));
        }
        return Err(RuntimeError::Http(
            "PDF contains no extractable Unicode text (it may use custom font glyph encoding or vector outlines). Try opening with Cipanion Studio Desktop or exporting as Markdown/TXT."
                .to_owned(),
        ));
    }

    let info_meta = extract_pdf_info_metadata(bytes);
    if !info_meta.is_empty() {
        out = format!("{info_meta}\n\n{out}");
    }

    on_progress(total_streams * 2, total_streams * 2);
    Ok(out)
}

/// Convenience wrapper without a progress callback.
pub fn extract_pdf_text(bytes: &[u8]) -> Result<String> {
    extract_pdf_text_with_progress(bytes, |_, _| {})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in data {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        // Valid RFC 1950 zlib wrapper around a single uncompressed RFC 1951 DEFLATE stored block.
        assert!(data.len() <= u16::MAX as usize);
        let mut out = vec![0x78, 0x01]; // CMF=0x78, FLG=0x01 (check divisible by 31)
        out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        let len = data.len() as u16;
        let nlen = !len;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(&adler32(data).to_be_bytes());
        out
    }

    #[test]
    fn inflate_zlib_stored_and_fixed_huffman_streams() {
        let payload = b"BT /F1 12 Tf (Matematik Tambahan Tingkatan 4: Fungsi Kuadratik) Tj ET";
        let z = zlib_stored(payload);
        let decoded = inflate_zlib_or_deflate(&z).expect("stored zlib should inflate");
        assert_eq!(decoded, payload);

        // Verified RFC 1950/1951 fixed-Huffman (BTYPE=01) zlib stream for "hello hello hello world!".
        let fixed_zlib: &[u8] = &[
            0x78, 0x9C, 0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x57, 0xC8, 0x40, 0x22, 0xCB, 0xF3, 0x8B,
            0x72, 0x52, 0x14, 0x01, 0x71, 0x63, 0x08, 0xE6,
        ];
        let decoded2 = inflate_zlib_or_deflate(fixed_zlib).expect("fixed huffman zlib");
        assert_eq!(decoded2, b"hello hello hello world!");

        // Verified RFC 1950/1951 dynamic-Huffman (BTYPE=10) zlib stream for a PDF content stream.
        let dynamic_zlib: &[u8] = &[
            0x78, 0x9C, 0x5D, 0xCE, 0xCB, 0x0A, 0xC2, 0x30, 0x14, 0x84, 0xE1, 0x57, 0x99, 0xA5,
            0x82, 0x28, 0xAD, 0x75, 0xE3, 0xCE, 0x82, 0x15, 0x6F, 0x20, 0x98, 0x17, 0x98, 0x92,
            0x63, 0x4D, 0x4B, 0x4E, 0x21, 0x49, 0xDF, 0x5F, 0x62, 0x37, 0xE2, 0x76, 0xFE, 0x6F,
            0x31, 0xB5, 0xC1, 0xA6, 0x29, 0x50, 0x94, 0x30, 0x2F, 0x2C, 0xEE, 0x4C, 0xE2, 0x99,
            0xDC, 0x00, 0x43, 0xDF, 0xF2, 0x4D, 0x85, 0x71, 0xDA, 0x0D, 0x4C, 0x54, 0x54, 0x7B,
            0xD4, 0x6C, 0x51, 0xA0, 0x99, 0xB4, 0x8B, 0x0E, 0xD7, 0x89, 0x36, 0x64, 0xBC, 0xFA,
            0xEE, 0x25, 0x1E, 0x12, 0x22, 0x3D, 0xA9, 0xFF, 0x69, 0x8B, 0xA7, 0x8B, 0x49, 0xFC,
            0x8F, 0xB8, 0x39, 0x15, 0x86, 0x39, 0x57, 0x38, 0xAB, 0x95, 0x21, 0xE2, 0x39, 0x05,
            0x0B, 0x9B, 0xEB, 0xD8, 0x31, 0xB8, 0xE4, 0x39, 0x83, 0x1D, 0x2E, 0xD4, 0x9E, 0xDA,
            0xE1, 0x90, 0x57, 0xC9, 0x07, 0x33, 0x3B, 0xC9, 0xE8, 0x25, 0x05, 0xB7, 0x5E, 0xC2,
            0xF4, 0x38, 0x9A, 0x0F, 0xA8, 0x47, 0x43, 0x4D,
        ];
        let decoded3 = inflate_zlib_or_deflate(dynamic_zlib).expect("dynamic huffman zlib");
        assert_eq!(
            decoded3,
            b"BT /F1 12 Tf (Matematik Tambahan Tingkatan 4: Bab 1 Fungsi Kuadratik, Bab 2 Persamaan Kuadratik, Bab 3 Sistem Persamaan Linear, Bab 4 Indeks Surd dan Logaritma, Bab 5 Janjang Aritmetik dan Geometri.) Tj ET"
        );
    }

    #[test]
    fn extract_pdf_text_handles_flate_stream_and_tounicode_cmap() {
        let cmap_stream = b"/CIDInit /ProcSet findresource begin\n\
            1 begincmap\n\
            3 beginbfchar\n\
            <0001> <0041>\n\
            <0002> <0064>\n\
            <0003> <0064>\n\
            endbfchar\n\
            endcmap";
        let page_stream = b"BT /F1 12 Tf (Bab 1: Fungsi dan Persamaan Kuadratik dalam Matematik Tambahan.) Tj \
            [<000100020003> -200 (Math DLP)] TJ ET";

        let cmap_z = zlib_stored(cmap_stream);
        let page_z = zlib_stored(page_stream);

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n");
        pdf.extend_from_slice(&cmap_z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n2 0 obj\n<< /Filter /FlateDecode >>\nstream\n");
        pdf.extend_from_slice(&page_z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF");

        let mut updates = 0usize;
        let extracted = extract_pdf_text_with_progress(&pdf, |cur, tot| {
            assert!(cur <= tot);
            updates += 1;
        })
        .expect("FlateDecode PDF should extract cleanly");

        assert!(updates >= 2, "expected progress callbacks");
        assert!(
            extracted.contains("Fungsi dan Persamaan Kuadratik"),
            "missing literal text: {extracted}"
        );
        assert!(
            extracted.contains("Add Math DLP"),
            "missing CMap + TJ kerning text: {extracted}"
        );
    }

    #[test]
    fn scanned_image_pdf_returns_clear_ocr_guidance() {
        let scanned_pdf =
            b"%PDF-1.7\n1 0 obj\n<< /Type /XObject /Subtype /Image /Filter /DCTDecode /Length 4 >>\nstream\n\xFF\xD8\xFF\xD9\nendstream\nendobj\n%%EOF";
        let err = extract_pdf_text(scanned_pdf).expect_err("image-only PDF should fail");
        let msg = err.to_string();
        assert!(
            msg.contains("scanned image") && msg.contains("OCR"),
            "expected scanned OCR guidance, got: {msg}"
        );
    }

    #[test]
    fn image_stream_with_accidental_bt_et_bytes_is_rejected() {
        // Simulate compressed `/Subtype /Image` bytes that happen to contain accidental `BT ... ET`
        // markers around binary WinAnsi bytes: must NOT leak into extracted grounding text.
        let fake_image_pdf = b"%PDF-1.4\n1 0 obj\n<< /Subtype /Image /Width 2481 /Height 3509 /Filter /FlateDecode >>\nstream\n\
            BT (\xa2i\xc9\xe3\xc0\x94\xc2ft1\xab\xd3y/\xf8\xb1\x82\xe6o^C\xec)\xa81\x8b\xd1x1b\x95\xc2j) Tj ET\n\
            endstream\nendobj\n%%EOF";
        let err = extract_pdf_text(fake_image_pdf).expect_err("accidental BT/ET inside image stream must fail");
        assert!(err.to_string().contains("scanned image"));
    }

    #[test]
    fn extracts_pdf_info_title_and_author_metadata() {
        let page_stream = b"BT /F1 12 Tf (Embedded quad-model database architecture overview.) Tj ET";
        let page_z = zlib_stored(page_stream);

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n");
        pdf.extend_from_slice(&page_z);
        pdf.extend_from_slice(
            b"\nendstream\nendobj\n2 0 obj\n<< /Title (TapirusDB Whitepaper) /Author (Ahmad Faiz) /Subject (SQL & Vector Engine) >>\nendobj\n%%EOF",
        );

        let extracted = extract_pdf_text(&pdf).expect("PDF with /Info should extract");
        assert!(extracted.starts_with("## Document Metadata\n"));
        assert!(extracted.contains("- Title: TapirusDB Whitepaper"));
        assert!(extracted.contains("- Author: Ahmad Faiz"));
        assert!(extracted.contains("- Subject: SQL & Vector Engine"));
        assert!(extracted.contains("Embedded quad-model database architecture overview."));
    }
}
