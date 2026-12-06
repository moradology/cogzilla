---
title: Parquet untrusted-input bounds and pre-allocation checks
kind: invariant
crates:
  - cogzilla-parquet
paths:
  - crates/cogzilla-parquet/src/compact.rs
  - crates/cogzilla-parquet/src/encoding.rs
  - crates/cogzilla-parquet/src/file.rs
  - crates/cogzilla-parquet/src/compact/tests.rs
  - crates/cogzilla-parquet/src/encoding/tests.rs
enforced_by:
  - crates/cogzilla-parquet/src/compact/tests.rs::end_to_end_20_byte_parquet_footer_dos_fails_immediately
  - crates/cogzilla-parquet/src/encoding/tests.rs::rejects_tiny_parquet_with_huge_page_num_values_and_rle_repeat_run
  - crates/cogzilla-parquet/src/encoding/tests.rs::rejects_delta_binary_packed_huge_total_count_and_invalid_headers
  - crates/cogzilla-parquet/src/encoding/tests.rs::rejects_delta_byte_array_prefix_overflow_before_allocation
  - crates/cogzilla-parquet/src/encoding/tests.rs::rejects_plain_byte_array_and_fixed_len_oversized_counts
  - crates/cogzilla-parquet/src/encoding/tests.rs::cumulative_dict_byte_array_cap_and_uncompressed_len_check_1688
---

# Parquet untrusted-input bounds and pre-allocation checks

`cogzilla-parquet` parses remote STAC-GeoParquet and Kerchunk Parquet files from user-supplied URLs. Every Thrift, page, and value decoder must reject hostile counts before looping or allocating so tiny inputs cannot trigger OOM or CPU-spin DoS.

## Invariants

1. **Reject invalid Thrift wire types and oversized container counts immediately (#1182):** `LIST`, `SET`, and `MAP` headers with `Stop` element/key/value wire types or element counts exceeding remaining input bytes (e.g. a 20-byte footer claiming `u32::MAX` elements) must fail in O(1) without iterating or allocating.
2. **Validate counts and prefix lengths *before* `Vec::with_capacity` (#1180):**
   - `DELTA_BYTE_ARRAY` must check `plen <= prev.len()` before allocating `plen + suf.len()`.
   - `PLAIN` `BYTE_ARRAY` and `FIXED_LEN_BYTE_ARRAY` must bound declared counts against remaining payload bytes and reject `type_length` of `None` or `Some(0)` when `count > 0`.
   - RLE and `DELTA_BINARY_PACKED` decoders must cap `num_values` and repeat runs before materializing values.
3. **Enforce cumulative dictionary byte-array memory caps across pages (#1688):** `TypedValues::extend_from_dict` must account for `payload.len() + size_of::<Vec<u8>>()` against a *cumulative* decoded-bytes cap across all pages in the column chunk, not per page.
4. **Verify uncompressed page lengths and scalar row cardinality (#1688):** `CompressionCodec::Uncompressed` must reject payloads whose actual length differs from declared `uncompressed_len`, and scalar columns must reject decoded slot counts that do not match `row_group.num_rows`.

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-parquet --locked
```
