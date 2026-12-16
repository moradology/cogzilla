---
title: MosaicJSON and STAC scene selection parity across routes
kind: invariant
crates:
  - cogzilla-tiler
  - cogzilla-server
  - cogzilla-catalog
paths:
  - crates/cogzilla-server/tests/http_suite/multiband_3233.rs
  - crates/cogzilla-tiler/src/mosaic
  - crates/cogzilla-tiler/src/stac
  - crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs
enforced_by:
  - crates/cogzilla-server/tests/http_suite/multiband_3233.rs::first_fills_only_missing_bands
  - crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs::mosaic_selection_preserves_exact_scores_across_output_formats
  - crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs::mosaic_selection_uses_the_score_scenes_nodata
  - crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs::mosaic_selection_handles_mixed_band_counts_explicitly
  - crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs::mosaic_selection_uses_geographic_scene_metadata_for_explicit_bands
  - crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs::geographic_mosaic_selection_finds_supplied_metadata_after_failed_scenes
---

# MosaicJSON and STAC scene selection parity across routes

Changes to mosaic pixel-selection or scene scoring frequently pass unit tests in `cogzilla-tiler` while silently breaking one of the HTTP routes (format-specific encoding, mixed band counts, or geographic-CRS metadata fallback).

## Invariants that travel together

1. **Exact scores across output formats:** Selection scores must not be quantized or altered differently between PNG/JPEG/NPY/GeoTIFF output paths.
2. **Per-scene score nodata:** Nodata evaluation for a candidate scene must use that scene's own nodata metadata, not a global or first-scene fallback.
3. **Mixed band counts and folded bands:** When scenes have differing band counts or explicit `bidx`, image validation must check against the folded output bands and reject ambiguous or scoreless scenes consistently regardless of scene order.
4. **Geographic metadata fallback after failed scenes:** On geographic routes, if earlier candidate scenes fail, metadata lookup must continue to the supplied metadata of subsequent surviving scenes rather than aborting or reusing failed-scene state.
5. **First selection for numeric output** keeps the earliest valid sample independently for each band and pixel. A positive dataset mask can coexist with missing bands. Early exit requires every sample to be filled. The first contributing scene supplies continuous pixel alpha.

## Where to look

- HTTP regression suite: [mosaic_selection.rs](../../../crates/cogzilla-server/tests/http_suite/titiler_api/mosaic_selection.rs)
- Search across server tests after refactors:
  ```bash
  rg -n 'mosaic_selection_|geographic_mosaic_selection' crates/cogzilla-server/tests
  ```

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-server --test http_suite --locked -- mosaic_selection multiband_3233
```

Confirm the test runner reports multiple executed tests (not `0 passed`, which indicates a filter mismatch).
