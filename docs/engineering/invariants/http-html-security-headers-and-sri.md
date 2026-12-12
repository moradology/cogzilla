---
title: HTML UI security headers, pinned CDN SRI hashes, and disable-html-ui toggle
kind: invariant
crates:
  - cogzilla-api
  - cogzilla-server
paths:
  - crates/cogzilla-api/src/http/html.rs
  - crates/cogzilla-api/src/landing.html
  - crates/cogzilla-server/tests/http_suite/html_security_headers_1218.rs
enforced_by:
  - crates/cogzilla-server/tests/http_suite/html_security_headers_1218.rs::html_pages_have_pinned_sri_and_security_headers
  - crates/cogzilla-server/tests/http_suite/html_security_headers_1218.rs::disable_html_ui_returns_404_on_html_pages_and_keeps_api_routes_200
---

# HTML UI security headers, pinned CDN SRI hashes, and `disable-html-ui` toggle

All built-in HTML surfaces (`/`, `/docs`, `/api.html`, `/cog/viewer`, `*/map.html`, and OGC `?f=html` pages) in [crates/cogzilla-api/src/http/html.rs](../../../crates/cogzilla-api/src/http/html.rs) must enforce supply-chain and clickjacking/XSS hardening (#1218).

## Invariants

1. **Exact pinned CDN versions + SHA-384 SRI + `crossorigin="anonymous"` (#1218):** Never use floating CDN tags (e.g. `swagger-ui-dist@5/`); every third-party `<script>` / `<link>` must pin an exact version (e.g. `swagger-ui-dist@5.36.0`, `maplibre-gl@4.7.1`) with a verified `integrity="sha384-..."` attribute and `crossorigin="anonymous"`.
2. **Mandatory security headers on every `text/html` response (#1218):** Attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and a restrictive `Content-Security-Policy` containing `default-src 'self'`, `frame-ancestors 'self'`, and `object-src 'none'`—never wildcard `script-src *`.
3. **Operator HTML kill-switch (#1218):** When `disable_html_ui = true` (`--disable-html-ui` / `COGZILLA_DISABLE_HTML_UI=true`), all HTML UI routes must return `404 Not Found` while `/openapi.json`, `/healthz`, and all JSON/tile API routes remain `200 OK`.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --locked --test http_suite html_security_headers_1218
```
