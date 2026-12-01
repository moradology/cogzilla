# zarrs differential oracle

Decodes every chunk of every Zarr array under a fixtures directory twice, once with
`cogzilla-zarr` and once with [`zarrs`](https://docs.rs/zarrs), and compares the bytes.

It is a standalone crate, not a workspace member: `zarrs` needs C libraries and a newer
Rust than the workspace declares. It is not run in CI.

```bash
uv run --no-project --python 3.12 --with "zarr>=3,<4" --with numcodecs --with numpy --with rasterio benches/generate_zarr_fixtures.py
uv run --no-project --python 3.12 --with "zarr>=3,<4" --with numcodecs --with numpy benches/zarrs_oracle/generate_extra_fixtures.py benches/fixtures/zarr
cargo run --manifest-path benches/zarrs_oracle/Cargo.toml -- benches/fixtures/zarr
```

One line per array: `equal`, `differ` (first differing chunk and offset),
`cogzilla error`, `zarrs error`, or `both error`. `zarrs` has no standalone `lz4`,
`bitshuffle`, `quantize`, `delta` or `astype` codec, so arrays using those report
`zarrs error`.
