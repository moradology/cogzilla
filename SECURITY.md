# Security Policy

## Supported Versions

Security fixes are backported to the latest minor release line of `cogzilla` (Docker images, prebuilt binaries, and crates.io releases). Earlier minor versions are not supported.

| Version | Supported |
| --- | --- |
| Latest minor release (`0.14.x` / `main`) | Yes |
| Older minor releases | No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Report vulnerabilities privately through GitHub's private vulnerability reporting on this repository:

- Go to the [Security Advisories](https://github.com/moradology/cogzilla/security/advisories/new) page and click **Report a vulnerability**.

Include as much of the following as you can:

- Affected component (`cogzilla-server`, `cogzilla-api`, `cogzilla-io`, `cogzilla-wasm`, `cogzilla-ml`, container image, etc.) and version or commit SHA.
- Steps to reproduce, minimal request or input file, and observed impact (e.g., SSRF / allowlist bypass, local file read, unauthenticated control-plane access, remote panic/abort, or memory exhaustion).
- Any suggested mitigation or patch, if you have one.

## Response & Disclosure Process

- **Acknowledgment:** We aim to acknowledge new reports within **3 business days**.
- **Triage & fix:** Confirmed vulnerabilities are developed and verified in a private security advisory fork before public disclosure.
- **Advisories:** Once a fix is released, we publish a GitHub Security Advisory (and request a CVE where appropriate) so operators of Docker images, binaries, and library crates know when to upgrade.

## Deployment Hardening Notes

When exposing `cogzilla-server` to untrusted traffic:

- Restrict upstream URLs with `--allow-host` / `--allow-prefix` (and keep private-IP SSRF blocking enabled).
- Protect administrative or cache-control routes behind authentication or bind them to an internal interface.
- Keep container images and binaries updated to the latest patch release.
