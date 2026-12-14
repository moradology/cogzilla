use super::build_map_html;

#[test]
fn embeds_tilejson_url_as_js_string() {
    let html = build_map_html("https://example.com/cog/WebMercatorQuad/tilejson.json?url=a&b=1");
    assert!(
        html.contains(
            r#"fetch("https://example.com/cog/WebMercatorQuad/tilejson.json?url=a&b=1")"#
        )
    );
}

#[test]
fn escapes_script_close_and_quotes_against_xss() {
    let malicious =
        r#"https://example.com/tilejson.json?q=")</script><!--<script>alert(1)</script>"#;
    let html = build_map_html(malicious);

    // Must not contain a raw `</script>` or `<!--<script>` injected from the URL (only the two template script tags).
    assert_eq!(html.matches("</script>").count(), 2);
    assert!(!html.contains("<!--<script>"));
    assert!(html.contains(
        r#"fetch("https://example.com/tilejson.json?q=\")\u003c/script>\u003c!--\u003cscript>alert(1)\u003c/script>")"#
    ));
}
