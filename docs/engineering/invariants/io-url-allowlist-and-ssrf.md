---
title: URL allowlist, SSRF boundaries, and remote-to-local child URI blocking
kind: invariant
crates:
  - cogzilla-io
paths:
  - crates/cogzilla-io/src/allowlist.rs
  - crates/cogzilla-io/src/allowlist/native/tests.rs
enforced_by:
  - crates/cogzilla-io/src/allowlist/native/tests.rs::matches_only_at_a_path_boundary
  - crates/cogzilla-io/src/allowlist/native/tests.rs::rejects_parent_directory_segments
  - crates/cogzilla-io/src/allowlist/native/tests.rs::rejects_backslash_del_nul_and_triple_encoded_traversal
  - crates/cogzilla-io/src/allowlist/native/tests.rs::normalizes_file_uri_and_rejects_remote_file_hosts
  - crates/cogzilla-io/src/allowlist/native/tests.rs::opt_in_symlink_resolution_blocks_escape
  - crates/cogzilla-io/src/allowlist/native/tests.rs::local_root_prefix_rejects_vsi_remote_ssrf_and_vsicurl_prefix_allows_redirect
  - crates/cogzilla-io/src/allowlist/native/tests.rs::check_child_uri_blocks_remote_to_local_even_when_allow_all
  - crates/cogzilla-io/src/allowlist/native/tests.rs::distinct_url_allowlist_instances_enforce_independent_policies_without_env
---

# URL allowlist, SSRF boundaries, and remote-to-local child URI blocking

`UrlAllowlist` in [crates/cogzilla-io/src/allowlist.rs](../../../crates/cogzilla-io/src/allowlist.rs) enforces `COGZILLA_ALLOWED_URL_PREFIXES` and prevents SSRF / local-file disclosure across direct URLs, redirects, and child asset references (STAC items, MosaicJSON, Kerchunk, Zarr).

## Invariants

1. **Remote parents can NEVER open local child URIs—even under `allow_all()`:** `check_child_uri_allowed` must block any remote parent document from referencing a local filesystem or `file://` child URI even when no allowlist prefixes are configured.
2. **Prefix matching must align on path boundaries:** An allowlist prefix such as `https://example.com/pub` must never match sibling prefixes (`https://example.com/pub-secret/...`) or lookalike hostnames.
3. **Reject traversal, control bytes, and multi-encoded sequences before matching:** `..` segments, backslashes, `NUL`/`DEL` bytes, and single/double/triple percent-encoded traversals must be rejected unconditionally.
4. **Guard `/vsi*` prefixes, `file://` hosts, and symlinks:**
   - A local root prefix (`/`) must reject `/vsicurl/...` and `/vsis3/...` remote SSRF paths; only an explicit `/vsicurl/...` prefix permits them.
   - `file://` URIs with non-local hostnames must be rejected.
   - When `resolve_symlinks` is enabled, symlinks resolving outside the allowed prefix must be blocked.
5. **Instance-scoped policies:** Separate `UrlAllowlist` instances must enforce independent policies without leaking through process-wide environment globals.

## Verify

```bash
cargo test -p cogzilla-io --locked allowlist::
```
