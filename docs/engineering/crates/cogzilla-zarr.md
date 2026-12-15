---
title: cogzilla-zarr
kind: crate
crates:
  - cogzilla-zarr
paths:
  - crates/cogzilla-zarr
---

# `cogzilla-zarr`

Owns Zarr v2 and v3 array access: metadata and hierarchy parsing, chunk addressing and the codec pipeline, CF/GeoZarr georeferencing, N-D selection, and window/temporal reads that feed `cogzilla_kernel::BandSource`. It does not own remote transport (S3/GCS/Azure/HTTP live in `cogzilla-io`) or the render pipeline itself (resampling, colour maps, and so on live in the kernel).

## Module map

- `src/array.rs` — `ZarrArray`, `ZarrWindow`, `ZarrWindowData`, dimension pinning
- `src/meta.rs`, `src/hierarchy.rs` — array metadata, `.zarray`/`zarr.json`, group walking
- `src/dtype.rs`, `src/fill.rs`, `src/validity.rs` — dtype parsing, fill values, validity masks
- `src/codecs/stage_layout.rs` compiles numeric codec stages in encode order. The wire dtype at the `bytes` stage determines whether v3 requires an endian declaration. Shard indexes always use uint64.
- `src/codecs.rs`, `src/codec_primitives/` — codec chain, `SUPPORTED_CODECS`, CRC32C/shuffle
- `src/codec_primitives.rs` calls blosc-decode for LZ4 and shuffle filters. `src/scientific.rs` handles scientific filters.
- `src/sharding.rs` — v3 `sharding_indexed` configuration, index validation, ranged reads and index cache
- `src/codecs/shard.rs` — in-memory assembly of nested and wrapped shards for numeric and string arrays
- `src/decode_pool.rs` — parallel chunk decode pool
- `src/store.rs`, `src/kerchunk.rs`, `src/icechunk.rs`, `src/virtual_store.rs` — `ZarrStore`, Kerchunk and Icechunk virtual stores
- `src/sel.rs`, `src/select.rs` — `sel=` index/coordinate resolution, variable selection
- `src/reader.rs` — chunk window reads, `ZarrCaps` safety caps
- `src/temporal.rs` — streaming temporal reductions
- `src/crs.rs`, `src/geo.rs`, `src/curvilinear.rs` — CRS resolution, affine/rectilinear/curvilinear grids
- `src/multiscales.rs` — multiscale pyramids
- `src/error.rs`, `src/fixture.rs`, `src/tests.rs` — error kinds, fixtures, unit tests
- `tests/` — integration tests (Blosc, LZ4, window oracle, issue coherence)

## Key types and entrypoints

- `ZarrArray::open` — open a v2/v3 array inside any `ZarrStore`
- `ZarrArray::select_index` / `select_coord` — pin non-spatial dimensions
- `ZarrArray::read_window` / `read_cf_window` — 2-D pixel windows (raw or CF-masked)
- `ZarrStore` trait with `MemoryStore`, `FsStore`, `KerchunkStore`, `IcechunkStore`
- `decode_chunk_bytes`, `CodecSpec`, `SUPPORTED_CODECS` — codec pipeline
- `read_chunk_window`, `ChunkWindowRequest`, `ZarrCaps` — bounded window reads
- `read_temporal_window_with_caps`, `TemporalOp` — streaming temporal reductions
- `resolve_crs`, `resolve_geo`, `ZarrGrid` — georeferencing
- `ZarrError`, `ZarrErrorKind` — error classification

## Chunk planning and partial reads

Parsed numeric metadata shares an immutable `StagePlan` across clones. Manual `ArrayMeta` literals use `stage_plan: None`. Decoders check the stored dtype, endian, version, chunk shape and codec list before reusing a plan. The largest intermediate item size across all nested plans drives preflight limits.

A sole top-level `sharding_indexed` uses ranged reads and plans its inner payload. Wrapped and nested shards decode from complete buffers. Each shard splits the shape and dtype left by preceding array filters. Its encoded size is variable, so plane and prefix shortcuts decline these buffers. Index entries are checked against the index region and known object bounds before use. Holes take the storage fill cast to the shard dtype before reversing outer filters. The depth limit of 16 includes the ranged outer shard.

A prefix read can populate a plane cache only after the verified decoded range covers every requested sample. For Blosc this requires a matching decoded size and all intersecting blocks. A short prefix triggers a full read. External suffix reads use `ZarrStore::get_external_suffix_with_size` so the URI stays independent of the store root.

## Related invariants

- [Cooperative CancelProbe checkpoints, lease release, and singleflight isolation](../invariants/cooperative-cancel-probe.md)
- [PROJJSON CRS parameter extraction and unit normalization](../invariants/proj-projjson-crs-units.md)
- [Zarr v2 vs. v3 fill_value and nodata semantics](../invariants/zarr-fill-value-and-nodata.md)
- [Zarr coordinate selection index order and nearest tie-breaking](../invariants/zarr-sel-index-and-tie-breaking.md)

## Verify

```bash
RUST_MIN_STACK=8388608 cargo test -p cogzilla-zarr --locked
# Optional live comparison with python3, zarr==3.4.2 and NumPy >= 2
cargo test -p cogzilla-zarr --locked --test shard_oracle live_shard_oracle -- --ignored
```
