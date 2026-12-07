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
