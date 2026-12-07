---
title: cogzilla-lz4
kind: crate
crates:
  - cogzilla-lz4
paths:
  - crates/cogzilla-lz4
---

# `cogzilla-lz4`

Safe, `no_std`, zero-allocation decoder for raw LZ4 blocks, matching `lz4` 1.10.0 `LZ4_decompress_safe` acceptance rules. It does not own the framed `.lz4` container format, compression, or output buffer allocation; callers pre-size `dst`.

## Module map

- `src/lib.rs` — the whole decoder: `decompress_into`, `DecodeError`, literal/match loops, `read_var_len`, and LZ4 constants (`MINMATCH`, `MFLIMIT`, `FASTLOOP_SAFE_DISTANCE`).
- `src/tests.rs` — unit tests for decoder edge cases (length extensions, overlap, bounds).
- `tests/grid.rs` — grid-style conformance cases over block sizes and content shapes.
- `tests/roundtrip_and_malformed.rs` — round-trips against `lz4_flex` (dev-dependency) and malformed-input rejection.

## Key types and entrypoints

- `decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError>` — decodes one raw block into `dst`, returns bytes written.
- `DecodeError` — unit error for any input that is not a valid block for the given output buffer; `Display` is `"invalid LZ4 block"`.
- `read_var_len` (private) — bounded reader for `255`-extended literal/match lengths.

## Verify

```bash
cargo test -p cogzilla-lz4
```
