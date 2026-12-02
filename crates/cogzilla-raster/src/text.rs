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

/// Minimal XML text/attribute escaping (`&`, `<`, `>`, `"`, `'`).
pub fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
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
mod tests {
    use super::*;

    #[test]
    fn percent_encode_variants() {
        assert_eq!(percent_encode_component("a/b c+d~1"), "a%2Fb%20c%2Bd~1");
        assert_eq!(percent_encode_path("a/b c+d~1"), "a/b%20c%2Bd~1");
        assert_eq!(percent_encode_plus("a/b c+d~1"), "a%2Fb+c%2Bd~1");
    }

    #[test]
    fn percent_decode_variants() {
        assert_eq!(percent_decode_lossy("a+b%20c%2Fd", true), "a b c/d");
        assert_eq!(percent_decode_lossy("a+b%20c%2Fd", false), "a+b c/d");
        assert_eq!(percent_decode_utf8("hello%20world", false).unwrap(), "hello world");
        assert!(percent_decode_utf8("%FF", false).is_err());
    }

    #[test]
    fn xml_escape_all_specials() {
        assert_eq!(xml_escape(r#"a&b<c>d"e'f"#), "a&amp;b&lt;c&gt;d&quot;e&apos;f");
    }

    #[test]
    fn python_float_formatting() {
        assert_eq!(python_float(-0.0), "0.0");
        assert_eq!(python_float(1e-5), "1e-05");
        assert_eq!(python_float(1e16), "1e+16");
        assert_eq!(python_float(12.5), "12.5");
    }

    #[test]
    fn normalize_path_segments_clamping() {
        assert_eq!(normalize_path_segments("a/b", "../c/./d", true), "a/c/d");
        assert_eq!(normalize_path_segments("a", "../../c", true), "c");
        assert_eq!(normalize_path_segments("a", "../../c", false), "../c");
    }

    #[test]
    fn percent_encode_decode_edge_cases_and_utf8_roundtrip() {
        assert_eq!(percent_encode_component(""), "");
        assert_eq!(
            percent_encode_component("AZaz09-_.~"),
            "AZaz09-_.~"
        );
        // Multi-byte UTF-8 roundtrip
        let unicode = "café/🌍?a=1&b=2";
        let enc = percent_encode_component(unicode);
        assert_eq!(enc, "caf%C3%A9%2F%F0%9F%8C%8D%3Fa%3D1%26b%3D2");
        assert_eq!(percent_decode_utf8(&enc, false).unwrap(), unicode);

        // Lowercase hex, truncated % sequences, and invalid hex digits pass through literally
        assert_eq!(percent_decode_utf8("%2f%2F", false).unwrap(), "//");
        assert_eq!(percent_decode_utf8("abc%", false).unwrap(), "abc%");
        assert_eq!(percent_decode_utf8("abc%2", false).unwrap(), "abc%2");
        assert_eq!(percent_decode_utf8("%ZZ%2G", false).unwrap(), "%ZZ%2G");
        assert_eq!(percent_decode_bytes("%00%ff", false), vec![0x00, 0xFF]);
        assert_eq!(percent_decode_lossy("ok%FFend", false), "ok\u{FFFD}end");
    }

    #[test]
    fn python_float_boundaries_and_specials() {
        assert_eq!(python_float(0.0), "0.0");
        assert_eq!(python_float(1e-4), "0.0001");
        assert_eq!(python_float(9.9e-5), "9.9e-05");
        assert_eq!(python_float(-1e-5), "-1e-05");
        assert_eq!(python_float(1e15), "1000000000000000.0");
        assert_eq!(python_float(-1e16), "-1e+16");
        assert_eq!(python_float(1e100), "1e+100");
        assert_eq!(python_float(f64::NAN), "NaN");
        assert_eq!(python_float(f64::INFINITY), "inf");
        assert_eq!(python_float(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn xml_escape_and_normalize_path_edge_cases() {
        assert_eq!(xml_escape(""), "");
        assert_eq!(xml_escape("plain text 123"), "plain text 123");

        assert_eq!(normalize_path_segments("", "", true), "");
        assert_eq!(normalize_path_segments("/a//b/", ".//c///d/", true), "a/b/c/d");
        assert_eq!(normalize_path_segments("", "../../x", true), "x");
        assert_eq!(normalize_path_segments("", "../../x", false), "../../x");
        assert_eq!(normalize_path_segments("..", "../x", false), "../../x");
    }
}
