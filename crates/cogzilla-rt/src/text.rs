//! Shared zero-dependency text, percent-encoding, XML escaping, and path-normalization helpers.

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

fn percent_encode_with(s: &str, preserve_slash: bool, space_as_plus: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~')
            || (preserve_slash && b == b'/')
        {
            out.push(b as char);
        } else if space_as_plus && b == b' ' {
            out.push('+');
        } else {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// RFC 3986 percent-encode a URI query or form component (uppercase `%XX`).
///
/// Leaves ASCII alphanumerics and `- _ . ~` unescaped.
pub fn percent_encode_component(s: &str) -> String {
    percent_encode_with(s, false, false)
}

/// RFC 3986 percent-encode a URI path (preserving `/`, uppercase `%XX`).
pub fn percent_encode_path(s: &str) -> String {
    percent_encode_with(s, true, false)
}

/// Python `urllib.parse.quote_plus` percent-encoding (spaces as `+`, uppercase `%XX`).
pub fn percent_encode_plus(s: &str) -> String {
    percent_encode_with(s, false, true)
}

/// Decode `%XX` sequences into raw bytes, optionally mapping `+` to ASCII space.
pub fn percent_decode_bytes(input: &str, plus_as_space: bool) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            )
        {
            out.push(((hi << 4) | lo) as u8);
            i += 3;
            continue;
        }
        if plus_as_space && bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    out
}

/// Percent-decode into a `String`, replacing invalid UTF-8 byte sequences with U+FFFD.
pub fn percent_decode_lossy(input: &str, plus_as_space: bool) -> String {
    String::from_utf8_lossy(&percent_decode_bytes(input, plus_as_space)).into_owned()
}

/// Percent-decode into a `String`, returning an error on invalid UTF-8.
pub fn percent_decode_utf8(
    input: &str,
    plus_as_space: bool,
) -> Result<String, std::string::FromUtf8Error> {
    String::from_utf8(percent_decode_bytes(input, plus_as_space))
}

/// Decode only `%XX` escapes that yield an ASCII byte; everything else (including
/// non-ASCII escapes like `%C3` and literal multi-byte UTF-8) is copied verbatim.
/// Each decoded escape replaces three ASCII bytes with one, so every slice boundary
/// is a char boundary and the result is always valid UTF-8.
fn decode_percent_once(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut copied = 0;
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h1), Some(h2)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            )
        {
            let byte = ((h1 << 4) | h2) as u8;
            if byte.is_ascii() {
                out.push_str(&s[copied..i]);
                out.push(byte as char);
                i += 3;
                copied = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&s[copied..]);
    out
}

/// Inspect the input and up to two successive ASCII percent-decodings for control
/// characters, encoded dots or separators, and parent segments. Both slash styles
/// delimit segments. Set `reject_backslash` to reject any literal backslash as well.
pub fn has_encoded_traversal_or_control(inspect: &str, reject_backslash: bool) -> bool {
    let mut cur = inspect.to_string();
    for _ in 0..3 {
        if cur.bytes().any(|b| b <= 0x1f || b == 0x7f) || (reject_backslash && cur.contains('\\')) {
            return true;
        }
        let lower = cur.to_ascii_lowercase();
        if lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c") {
            return true;
        }
        if cur.split(['/', '\\']).any(|seg| seg == "..") {
            return true;
        }
        let next = decode_percent_once(&cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    false
}

/// Format an `f64` as Python does (shortest digits, scientific notation outside `1e-4..1e16`).
pub fn python_float(c: f64) -> String {
    let c = c + 0.0;
    let short = format!("{c:e}");
    let Some((digits, power)) = short.split_once('e') else {
        return short;
    };
    match power.parse::<i32>() {
        Ok(power) if c.is_finite() && !(-4..16).contains(&power) => {
            format!(
                "{digits}e{}{:02}",
                if power < 0 { '-' } else { '+' },
                power.abs()
            )
        }
        _ => format!("{c:?}"),
    }
}

/// Drop characters outside XML 1.0 Char and escape text/attribute delimiters (`&`, `<`, `>`, `"`, `'`).
pub fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\0'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{fffe}' | '\u{ffff}' => {
                continue;
            }
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// Normalize a slash-separated relative path against `base_dir`, collapsing `.` and `..` segments.
///
/// When `clamp_at_root` is `true`, `..` segments above the root are dropped (appropriate for
/// URI paths and absolute filesystem paths); when `false`, leading `..` segments are preserved
/// (appropriate for relative filesystem paths).
pub fn normalize_path_segments(base_dir: &str, rel_path: &str, clamp_at_root: bool) -> String {
    let mut stack: Vec<&str> = base_dir.split('/').filter(|s| !s.is_empty()).collect();
    for seg in rel_path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = stack.last() {
                    if last == ".." {
                        stack.push("..");
                    } else {
                        stack.pop();
                    }
                } else if !clamp_at_root {
                    stack.push("..");
                }
            }
            other => stack.push(other),
        }
    }
    stack.join("/")
}

#[cfg(test)]
mod tests;
