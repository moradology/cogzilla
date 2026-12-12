---
title: TIFF/BigTIFF parser hostile-input bounds and multi-page IFD classification
kind: invariant
crates:
  - cogzilla-tiff
paths:
  - crates/cogzilla-tiff/src/parser.rs
  - crates/cogzilla-tiff/src/parser/tests.rs
enforced_by:
  - crates/cogzilla-tiff/src/parser/tests.rs::hostile_bigtiff_num_entries_overflow_is_rejected_cleanly
  - crates/cogzilla-tiff/src/parser/tests.rs::hostile_integer_array_type_and_amplification_are_rejected_before_alloc
  - crates/cogzilla-tiff/src/parser/tests.rs::hostile_duplicate_ifd_tags_are_rejected_immediately
  - crates/cogzilla-tiff/src/parser/tests.rs::unknown_field_type_on_ascii_tag_is_rejected_without_range_fetch
  - crates/cogzilla-tiff/src/parser/tests.rs::duplicate_lerc_parameters_rejected
  - crates/cogzilla-tiff/src/parser/tests.rs::multipage_tiff_ignores_non_overview_pages_and_keeps_ifd0_pinned
  - crates/cogzilla-tiff/src/parser/tests.rs::multipage_tiff_accepts_valid_reduced_resolution_overviews_and_masks
---

# TIFF/BigTIFF parser hostile-input bounds and multi-page IFD classification

## Invariant

`crates/cogzilla-tiff/src/parser.rs` parses untrusted TIFF/BigTIFF headers both from contiguous buffers (`parse_cog`) and sparse HTTP range fetches (`parse_cog_sparse*`). Two invariants guard against OOM/amplification attacks and silent multi-page corruption:

1. **Validate field types, duplicate tags, and output-size bounds before allocating or fetching out-of-line ranges:**
   - Every IFD entry count is checked with saturating/checked arithmetic and capped (`MAX_IFD_ENTRIES = 65_536`) so BigTIFF `num_entries` values like `1 << 62` cannot wrap `num_entries * 20` or abort in `Vec::with_capacity`.
   - Duplicate tag IDs within a single IFD (including `TAG_TILE_OFFSETS` and `TAG_LERC_PARAMETERS`) are rejected immediately with `TiffError::Corrupt("duplicate TIFF tag in IFD")`.
   - Field types for integer arrays, ASCII tags (`TAG_GDAL_NODATA`, `GeoAsciiParamsTag`), and RATIONAL tags are validated **before** reading out-of-line bytes or allocating. Integer arrays also cap the **expanded output size** (`MAX_TAG_ARRAY_BYTES = 32 MiB`), not just wire bytes, preventing `TYPE_SHORT` → `u64` 4x amplification past the cap.
   - Total metadata (`MAX_COG_METADATA_BYTES = 64 MiB`), JPEG tables (`MAX_JPEG_TABLES_BYTES = 64 KiB`), and `SamplesPerPixel` (`MAX_SAMPLES_PER_PIXEL = 1024`) are bounded up front.
2. **Pin IFD 0 as full-res and classify subsequent IFDs strictly by `NewSubfileType` (matching GDAL):**
   - Internal transparency masks are identified by bit 2 (`NewSubfileType & 4 != 0`) and attached to their matching resolution IFD (`4` → full-res, `5` → reduced-res overview).
   - After IFD 0, only IFDs with the reduced-resolution bit set (`NewSubfileType & 1 != 0`) are accepted as overviews (and sorted coarsest-last).
   - Additional full-resolution pages (`NewSubfileType` omitted/0 or page bit `2`, e.g. GDAL `APPEND_SUBDATASET=YES` or multi-page `tifffile`) are **ignored** and must never replace IFD 0, even if a later page has larger dimensions.

## Why

- **Hostile remote COGs:** Sparse parsers issue range requests directly from untrusted header fields; validating field types and expanded output sizes before issuing reads prevents both client OOMs and 32+ MiB amplification range fetches from a 12-byte classic IFD entry.
- **Multi-page TIFFs:** Sorting all IFDs by width without checking `NewSubfileType` silently turns unrelated pages into overviews or promotes a larger secondary page over IFD 0.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-tiff --locked
```
