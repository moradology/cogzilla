---
title: WKT and PROJ4 CRS parsing validation and rejection invariants
kind: invariant
crates:
  - cogzilla-proj
paths:
  - crates/cogzilla-proj/src/parse.rs
  - crates/cogzilla-proj/src/parse/tests.rs
enforced_by:
  - crates/cogzilla-proj/src/parse/tests.rs::wkt_ending_with_unit_9001_never_returns_9001
  - crates/cogzilla-proj/src/parse/tests.rs::wkt_non_ascii_utf8_never_panics_and_resolves_epsg
  - crates/cogzilla-proj/src/parse/tests.rs::wkt_refuses_contradicting_datum_ellipsoid_and_projection_issue_1267
  - crates/cogzilla-proj/src/parse/tests.rs::wkt_single_pass_rejects_malformed_syntax_and_trailing_garbage_issue_1700
  - crates/cogzilla-proj/src/parse/tests.rs::proj4_refuses_unsupported_datums_ellipsoids_shifts_and_pm
  - crates/cogzilla-proj/src/parse/tests.rs::proj4_init_overrides_and_unknown_params_issue_1700
  - crates/cogzilla-proj/src/parse/tests.rs::proj4_rejects_conflicting_repeated_params_and_accepts_identical_issue_1964
  - crates/cogzilla-proj/src/parse/tests.rs::epsg_4979_consistent_across_from_epsg_wkt2_and_proj_init
---

# WKT and PROJ4 CRS parsing validation and rejection invariants

User-supplied CRS strings (HTTP `crs=`, GeoTIFF WKT, Zarr/GeoParquet metadata) are parsed in [crates/cogzilla-proj/src/parse.rs](../../../crates/cogzilla-proj/src/parse.rs). Accepting an ambiguous or partially-understood CRS silently misplaces every pixel, so unsupported or contradictory definitions must fail loudly.

## Invariants

1. **Never misread unit authority `EPSG:9001` as the CRS code (#874):** A WKT ending with `UNIT["metre",1,AUTHORITY["EPSG","9001"]]` must never return `9001` as the CRS EPSG code.
2. **UTF-8 safe WKT scanning (#1265):** Non-ASCII multi-byte UTF-8 characters in datum or CRS names must never panic during WKT tokenization or EPSG extraction.
3. **Never blindly trust an EPSG tag over contradicting WKT (#1267, #1700):** WKT definitions whose datum, ellipsoid, or projection parameters contradict the declared EPSG code—or contain malformed syntax / trailing garbage—must be rejected in a single pass.
4. **Strict PROJ4 parameter validation (#1700, #1964):**
   - Repeated parameters with conflicting values must be rejected; identical repeated values are accepted.
   - Unknown parameters, unsupported datums/ellipsoids/prime-meridians/shifts, and unsupported `+init=` overrides must error rather than being silently ignored.
5. **EPSG:4979 parity across entry points:** `from_epsg(4979)`, WKT2, and `+init=epsg:4979` must resolve to the same `CrsModel`.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-proj --locked --lib parse::tests
```
