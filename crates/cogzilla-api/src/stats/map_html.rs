//! Interactive MapLibre HTML viewer builder.

/// Interactive MapLibre HTML viewer (`/cog/{tms}/map.html`), matching TiTiler's built-in viewer.
pub fn build_map_html(tilejson_url: &str) -> String {
    // Escape `<` so an untrusted query string can never break out of the inline `<script>` tag
    // (covers both `</script>` and `<!--<script>` per the WHATWG HTML spec).
    let safe_url_js = serde_json::to_string(tilejson_url)
        .unwrap_or_else(|_| "\"\"".to_string())
        .replace('<', "\\u003c");
    format!(
        r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>cogzilla Map Viewer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet" integrity="sha384-MinO0mNliZ3vwppuPOUnGa+iq619pfMhLVUXfC4LHwSCvF9H+6P/KO4Q7qBOYV5V" crossorigin="anonymous" />
  <script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js" integrity="sha384-SYKAG6cglRMN0RVvhNeBY0r3FYKNOJtznwA0v7B5Vp9tr31xAHsZC0DqkQ/pZDmj" crossorigin="anonymous"></script>
  <style>body {{ margin: 0; padding: 0; }} #map {{ position: absolute; top: 0; bottom: 0; width: 100%; }}</style>
</head>
<body>
  <div id="map"></div>
  <script>
    fetch({safe_url_js}).then(r => r.json()).then(tj => {{
      const map = new maplibregl.Map({{
        container: 'map',
        style: {{
          version: 8,
          sources: {{
            osm: {{ type: 'raster', tiles: ['https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png'], tileSize: 256 }},
            cog: {{ type: 'raster', tiles: tj.tiles, tileSize: 256, bounds: tj.bounds }}
          }},
          layers: [
            {{ id: 'osm', type: 'raster', source: 'osm' }},
            {{ id: 'cog', type: 'raster', source: 'cog' }}
          ]
        }},
        center: [tj.center[0], tj.center[1]],
        zoom: tj.center[2]
      }});
      map.fitBounds([[tj.bounds[0], tj.bounds[1]], [tj.bounds[2], tj.bounds[3]]], {{ padding: 40 }});
    }});
  </script>
</body>
</html>"#
    )
}

#[cfg(test)]
mod tests {
    use super::build_map_html;

    #[test]
    fn embeds_tilejson_url_as_js_string() {
        let html = build_map_html("https://example.com/cog/WebMercatorQuad/tilejson.json?url=a&b=1");
        assert!(html.contains(
            r#"fetch("https://example.com/cog/WebMercatorQuad/tilejson.json?url=a&b=1")"#
        ));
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
}
