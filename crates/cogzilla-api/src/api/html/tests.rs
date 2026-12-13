use super::*;
use serde_json::json;

#[test]
fn routes_that_offer_html() {
    for path in [
        "/cog/tiles",
        "/cog/tiles/WebMercatorQuad",
        "/searches/abc/tiles",
        "/collections/c/items/i/tiles/WGS1984Quad",
        "/tileMatrixSets",
        "/tileMatrixSets/WebMercatorQuad",
        "/colorMaps",
        "/colorMaps/viridis",
        "/algorithms",
        "/algorithms/hillshade",
        "/conformance",
    ] {
        assert!(offers_html(path), "{path}");
    }
    for path in [
        "/cog/tiles/WebMercatorQuad/1/2/3",
        "/cog/tiles/1/2/3.png",
        "/tiles",
        "/cog/info",
        "/cog/tiles/x.png",
    ] {
        assert!(!offers_html(path), "{path}");
    }
    assert!(wants_html("url=a&f=html", None));
    assert!(wants_html("format=html", None));
    assert!(!wants_html(
        "url=a&f=json",
        Some("text/html,application/xhtml+xml,*/*;q=0.8")
    ));
    assert!(!wants_html(
        "format=json",
        Some("text/html,application/xhtml+xml,*/*;q=0.8")
    ));
    assert!(!wants_html("f=html&f=json", None));
    assert!(wants_html("f=json&f=html", None));
    assert!(wants_html("f=%68tml", None));
    assert!(wants_html(
        "",
        Some("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
    ));
    assert!(!wants_html("", Some("application/json")));
    assert!(!wants_html("", Some("*/*")));
    assert!(!wants_html("", Some("application/json, text/html;q=0.9")));
    assert!(!wants_html("", Some("application/*, text/html;q=0.5")));
    assert!(!wants_html("", Some("text/html;q=0.8, */*;q=0.9")));
    assert!(!wants_html("", Some("text/html;q=0, */*;q=0.8")));
    assert!(wants_html(
        "",
        Some("text/html;q=0.9, application/json;q=0.5")
    ));
}

#[test]
fn colormap_accept_negotiation() {
    assert_eq!(negotiate_colormap_accept("*/*"), None);
    assert_eq!(negotiate_colormap_accept("application/json"), None);
    assert_eq!(negotiate_colormap_accept("text/plain"), None);
    assert_eq!(negotiate_colormap_accept("image/png"), Some("png"));
    assert_eq!(negotiate_colormap_accept("image/jpeg"), Some("jpg"));
    assert_eq!(negotiate_colormap_accept("image/webp"), Some("webp"));
    assert_eq!(negotiate_colormap_accept("image/*"), Some("png"));
    assert_eq!(
        negotiate_colormap_accept("image/png, */*;q=0.8"),
        Some("png")
    );
    assert_eq!(negotiate_colormap_accept("image/png;q=0, */*"), None);
    assert_eq!(
        negotiate_colormap_accept("image/png;q=0, image/*"),
        Some("jpg")
    );
    assert_eq!(
        negotiate_colormap_accept("image/webp, image/png"),
        Some("webp")
    );
    assert_eq!(
        negotiate_colormap_accept("image/png, text/html;q=0.5"),
        Some("png")
    );
    assert_eq!(
        negotiate_colormap_accept("image/png;q=0.5, text/html;q=0.9"),
        None
    );
    // Browser page navigation prefers text/html over image/webp.
    assert_eq!(
        negotiate_colormap_accept(
            "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"
        ),
        None
    );
    // Browser <img> request prefers image/webp (or image/* -> png) over */*;q=0.8.
    assert_eq!(
        negotiate_colormap_accept("image/avif,image/webp,image/apng,image/*,*/*;q=0.8"),
        Some("webp")
    );
}

#[test]
fn a_page_of_a_document() {
    let doc = json!({
        "tilesets": [{
            "title": "WebMercatorQuad",
            "links": [{"href": "http://h/cog/tiles/WebMercatorQuad?url=a%26b", "rel": "self", "type": "application/json"}],
        }],
        "note": "<b>",
    });
    let page = page("/cog/tiles", "url=a%26b&f=html", &doc);
    assert!(page.contains("<title>Tilesets</title>"));
    assert!(page.contains("href=\"http://h/cog/tiles/WebMercatorQuad?url=a%26b&amp;f=html\""));
    assert!(page.contains("tileset tiled using WebMercatorQuad TileMatrixSet"));
    assert!(page.contains("href=\"tiles?url=a%26b&amp;f=json\""));
    assert!(page.contains("&lt;b&gt;"));
    assert!(!page.contains("<b>"));
    // The trail climbs from this page.
    assert!(page.contains("<a href=\"../\">Home</a>"));
    assert!(page.contains("<a href=\"../cog\">Cog</a>"));
    // A templated link stays as it is.
    assert_eq!(
        html_href("http://h/cog/tiles/WebMercatorQuad/{z}/{x}/{y}"),
        "http://h/cog/tiles/WebMercatorQuad/{z}/{x}/{y}"
    );
    assert_eq!(
        html_href("http://h/colorMaps/viridis"),
        "http://h/colorMaps/viridis?f=html"
    );
}
