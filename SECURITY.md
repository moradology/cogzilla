# Security Policy

## Supported Versions

Security fixes are released on the latest `0.x` minor line and published as new patch or minor releases (GitHub release binaries, container images, and crates.io releases):

| Version | Supported |
| :--- | :--- |
| Latest `0.14.x` (current release) | Yes |
| Older `0.x` releases | No — please upgrade to the latest release |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.**

To report a security issue privately:

1. Use GitHub's private vulnerability reporting form at:
   `https://github.com/moradology/cogzilla/security/advisories/new`
2. Include as much detail as possible to help reproduce and scope the issue:
   - Affected component (`cogzilla-server`, `cogzilla-lambda`, `cogzilla-wasm`, or specific library crate) and version / commit SHA
   - Configuration flags or environment variables (for example `COGZILLA_ALLOWED_URL_PREFIXES`, `COGZILLA_ADMIN_TOKEN`, `--disable-html-ui`)
   - Minimal reproduction input (malformed TIFF/Parquet/Zarr/PMTiles payload, HTTP request, or query string) and observed impact (crash, OOM, SSRF/path traversal, auth bypass, etc.)

### What to Expect

- **Acknowledgement:** within 3 business days.
- **Triage & status update:** within 7 business days, including severity assessment and target fix timeline.
- **Coordinated disclosure:** once a fix is ready, we will publish a patched release and a GitHub Security Advisory (with CVE assignment where applicable) so operators of the container image, release binaries, and library crates can identify and upgrade affected versions.

## Deployment Hardening Notes

When exposing `cogzilla-server` on an untrusted network:

- Set `COGZILLA_ALLOWED_URL_PREFIXES` to restrict which origins or prefixes `url=` may access (by default, `cogzilla-server` opens any `url=` it is given, including local file paths).
- Set `COGZILLA_ADMIN_TOKEN` to protect administrative endpoints (`POST /admin/*`).
- Pass `--disable-html-ui` (or `COGZILLA_DISABLE_HTML_UI=true`) if you only need programmatic tile/raster endpoints and do not want Swagger UI or HTML map viewers served.
- See [docs/configuration.md](docs/configuration.md) for full hardening and resource-limit options.
