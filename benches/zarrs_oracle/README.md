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

## Throughput

Two release binaries time decoding on generated stores (one 1024×1024 chunk per codec case,
two sharded cases, and one 4096×4096 array of 64 chunks):

```bash
uv run --no-project --python 3.12 --with "zarr>=3,<4" --with numcodecs --with numpy benches/zarrs_oracle/generate_bench_fixtures.py /tmp/zarr-bench
cargo run --release --manifest-path benches/zarrs_oracle/Cargo.toml --bin bench -- /tmp/zarr-bench
cargo run --release --manifest-path benches/zarrs_oracle/Cargo.toml --bin bench_load -- /tmp/zarr-bench
```

`bench` prints decoded MB/s per store for `cogzilla-zarr`, for `zarrs` held to one thread, and
for `zarrs` with its default concurrency; the 64-chunk row also has `cogzilla-zarr` at fetch
concurrency 1 and 8. An optional second argument limits the run to stores whose name contains
one of the comma-separated substrings (`whole_array` selects the 64-chunk row), for example
`02_zstd,whole_array`.

`bench_load` measures `cogzilla-zarr` alone under concurrent reads: on a Tokio runtime with one
worker per CPU, `K` tasks read in a loop for eight seconds, for `K` of 1, half the CPUs, the
CPUs, and four times the CPUs; first the whole 64-chunk array per read, then one chunk per
read. It prints reads per second, decoded MB/s, and p50, p95 and p99 latency per read. A change
to how chunks are decoded has to hold these numbers at `K` ≥ CPUs, not only raise the `K` = 1
row.

Both are sensitive to anything else running on the machine. Compare builds by alternating
them over several rounds.
