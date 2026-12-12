---
title: WKT and PROJ4 CRS parsing validation and rejection invariants
kind: invariant
crates:
  - cogzilla-proj
paths:
  - crates/cogzilla-proj/src/lib.rs
enforced_by:
  - unenforced
---

# WKT and PROJ4 CRS parsing validation and rejection invariants

User-supplied CRS strings (HTTP `crs=`, GeoTIFF WKT, Zarr/GeoParquet metadata) are parsed in [pure-proj/src/parse.rs](https://github.com/moradology/pure-proj/blob/main/src/parse.rs). Accepting an ambiguous or partially-understood CRS silently misplaces every pixel, so unsupported or contradictory definitions must fail loudly.

## Invariants

1. **Never misread unit authority `EPSG:9001` as the CRS code (#874):** A WKT ending with `UNIT["metre",1,AUTHORITY["EPSG","9001"]]` must never return `9001` as the CRS EPSG code.
2. **UTF-8 safe WKT scanning (#1265):** Non-ASCII multi-byte UTF-8 characters in datum or CRS names must never panic during WKT tokenization or EPSG extraction.
3. **Never blindly trust an EPSG tag over contradicting WKT (#1267, #1700):** WKT definitions whose datum, ellipsoid, or projection parameters contradict the declared EPSG code—or contain malformed syntax / trailing garbage—must be rejected in a single pass.
4. **Strict PROJ4 parameter validation (#1700, #1964):**
   - Repeated parameters with conflicting values must be rejected; identical repeated values are accepted.
   - Unknown parameters, unsupported datums/ellipsoids/prime-meridians/shifts, and unsupported `+init=` overrides must error rather than being silently ignored.
5. **EPSG:4979 parity across entry points:** `from_epsg(4979)`, WKT2, and `+init=epsg:4979` must resolve to the same `CrsModel`.

## Verify

The [upstream tests](https://github.com/moradology/pure-proj/tree/main/src/parse) run in the library repository.

```bash
# In the pure-proj checkout at the revision in Cogzilla Cargo.lock
RUST_MIN_STACK=16777216 cargo test --lib parse
```
