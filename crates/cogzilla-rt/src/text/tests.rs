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
    assert_eq!(
        percent_decode_utf8("hello%20world", false).unwrap(),
        "hello world"
    );
    assert!(percent_decode_utf8("%FF", false).is_err());
}

#[test]
fn xml_escape_all_specials() {
    assert_eq!(
        xml_escape(r#"a&b<c>d"e'f"#),
        "a&amp;b&lt;c&gt;d&quot;e&apos;f"
    );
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
    assert_eq!(normalize_path_segments("a/./b/../c", "../d", true), "a/d");
    assert_eq!(normalize_path_segments("a/../../b", "c", true), "b/c");
    assert_eq!(normalize_path_segments("a/../../b", "c", false), "../b/c");
    assert_eq!(normalize_path_segments("a/b", "../c/./d", true), "a/c/d");
    assert_eq!(normalize_path_segments("a", "../../c", true), "c");
    assert_eq!(normalize_path_segments("a", "../../c", false), "../c");
}

#[test]
fn percent_encode_decode_edge_cases_and_utf8_roundtrip() {
    assert_eq!(percent_encode_component(""), "");
    assert_eq!(percent_encode_component("AZaz09-_.~"), "AZaz09-_.~");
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
    assert_eq!(python_float(f64::INFINITY), "inf");
    assert_eq!(python_float(f64::NEG_INFINITY), "-inf");
}

#[test]
fn xml_escape_and_normalize_path_edge_cases() {
    assert_eq!(xml_escape(""), "");
    assert_eq!(xml_escape("plain text 123"), "plain text 123");

    assert_eq!(normalize_path_segments("", "", true), "");
    assert_eq!(
        normalize_path_segments("/a//b/", ".//c///d/", true),
        "a/b/c/d"
    );
    assert_eq!(normalize_path_segments("", "../../x", true), "x");
    assert_eq!(normalize_path_segments("", "../../x", false), "../../x");
    assert_eq!(normalize_path_segments("..", "../x", false), "../../x");
}

#[test]
fn traversal_guard_backslash_policy() {
    let path = r"folder\file";
    assert!(!has_encoded_traversal_or_control(path, false));
    assert!(has_encoded_traversal_or_control(path, true));
    for reject_backslash in [false, true] {
        for rejected in [r"folder\..\file", "%5C", "%25252E", "%2F", "%250a", "%7f"] {
            assert!(
                has_encoded_traversal_or_control(rejected, reject_backslash),
                "{rejected}"
            );
        }
        for accepted in ["file..name", "%zz", "%ff", "%2525252e", "%252500"] {
            assert!(
                !has_encoded_traversal_or_control(accepted, reject_backslash),
                "{accepted}"
            );
        }
    }
}

/// Byte-level oracle: decode `%XX` (RFC 3986 hex pair) only when the byte is ASCII,
/// copy every other byte verbatim.
fn ascii_percent_decode_oracle(s: &str) -> String {
    fn hex(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2]))
            && h < 8
        {
            out.push(h << 4 | l);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).expect("ASCII-only decoding preserves UTF-8")
}

#[test]
fn decode_percent_once_preserves_utf8_2848() {
    let cases = [
        ("café/中/🛰️", "café/中/🛰️"),
        ("caf%C3%A9", "caf%C3%A9"),
        ("%F0%9F%9B%B0%EF%B8%8F", "%F0%9F%9B%B0%EF%B8%8F"),
        ("%80%FF%C0%AF", "%80%FF%C0%AF"),
        ("%ZZ %2 %", "%ZZ %2 %"),
        ("%2e%2E%2f", "../"),
        ("%252e", "%2e"),
        ("é%41ü%00", "éAü\0"),
        ("日本語/%2e%2e/etc", "日本語/../etc"),
        ("caf%C3%A9/%2e%2e", "caf%C3%A9/.."),
        ("%é%41", "%éA"),
    ];
    for (input, want) in cases {
        assert_eq!(decode_percent_once(input), want, "{input}");
        assert_eq!(ascii_percent_decode_oracle(input), want, "{input}");
    }
    let alphabet = [
        "%", "2", "e", "F", "f", "0", "8", "/", ".", "é", "中", "🛰", "G", "a", "%2e", "%00", "%C3",
    ];
    let mut seed = 0x2848_u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let mut decoded_count = 0usize;
    let mut unchanged_count = 0usize;
    for _ in 0..5000 {
        let mut s = String::new();
        let len = (next_u64() >> 33) as usize % 12;
        for _ in 0..len {
            let r = (next_u64() >> 33) as usize;
            s.push_str(alphabet[r % alphabet.len()]);
        }
        let got = decode_percent_once(&s);
        assert_eq!(got, ascii_percent_decode_oracle(&s), "{s:?}");
        if got.len() == s.len() {
            unchanged_count += 1;
            assert_eq!(
                got, s,
                "no escape decoded, so output must equal input: {s:?}"
            );
        } else {
            decoded_count += 1;
        }
    }
    assert!(
        decoded_count > 100 && unchanged_count > 1000,
        "generator coverage too narrow: decoded={decoded_count}, unchanged={unchanged_count}"
    );
}

#[test]
fn traversal_guard_non_ascii_paths_2848() {
    for benign in [
        "datos/españa/café.tif",
        "日本語/データ.tif",
        "🛰️/scene.tif",
        "caf%C3%A9.tif",
        "%FF%C0%AF",
    ] {
        assert!(!has_encoded_traversal_or_control(benign, true), "{benign}");
    }
    for bad in [
        "café/../secret",
        "café/%2e%2e/secret",
        "café/%252e%252e/secret",
        "日本語/%2e%2e/etc",
        "caf%C3%A9/%2e%2e",
        "é%00",
        "é%0a",
        "é%2500",
    ] {
        assert!(has_encoded_traversal_or_control(bad, false), "{bad}");
    }
}

#[test]
fn xml_escape_keeps_only_xml_10_characters() {
    let controls: String = (0..32).map(char::from).collect();
    assert_eq!(xml_escape(&controls), "\t\n\r");
    assert_eq!(
        xml_escape("a\u{fffe}中\u{ffff}&\u{10000}\u{10ffff}"),
        "a中&amp;\u{10000}\u{10ffff}"
    );
}
