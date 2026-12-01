# Fuzz targets

Coverage-guided fuzzing of the code that parses bytes and strings a client controls. The server
opens any URL it is given and release builds abort on panic, so a panic, stack overflow, hang or
runaway allocation in these paths takes the whole process down.

The targets use [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) (libFuzzer) with
AddressSanitizer. They need a nightly toolchain and are not part of the workspace.

| Target | What it exercises |
| --- | --- |
| `parquet_footer` | Parquet footer, schema tree and page-header parsing |
| `parquet_column` | Parquet column-chunk decode: every physical type, encoding and compression codec |
| `zarr_chunk` | Zarr v2/v3 array metadata, the codec chain it declares, chunk decode, sharding indexes |
| `strings` | `sel=`, CF time units and calendars, dtype strings, Kerchunk URIs, Icechunk refs, WKT CRS |
| `tiff_block` | TIFF block decode: every compression, predictor, sample type and layout, with masks |
| `http_file` | A whole file through the real router: info, preview, tile, statistics (feature `http`) |

## Running

```bash
cargo install cargo-fuzz
cd fuzz
cargo +nightly fuzz run -O parquet_column seeds/parquet_column -- -max_total_time=300
cargo +nightly fuzz run -O tiff_block seeds/tiff_block -- -dict=dict/tiff.dict -max_total_time=300
cargo +nightly fuzz run -O --features http http_file seeds/http_file -- -max_total_time=300
```

`-O` builds without debug assertions, which matches the shipped binary. Without it, integer
overflow that release builds wrap is reported as a crash.

Useful libFuzzer options: `-rss_limit_mb=2048 -malloc_limit_mb=1024` report runaway allocation
as a finding, `-timeout=10` reports hangs, and `-fork=N` runs N processes.

If `cargo fuzz` picks a target triple you have not installed (the prebuilt musl binary does this
on Linux), pass `--target x86_64-unknown-linux-gnu`.

To replay the seed files without fuzzing, which is what CI does:

```bash
cargo +nightly fuzz run -O parquet_footer seeds/parquet_footer -- -runs=0
```

## Seeds

`seeds/<target>/` holds small valid inputs: files written by pyarrow, zarr, numcodecs and
rasterio, cut down to the form each target reads. `cargo fuzz` keeps what it discovers in
`corpus/`, which is not committed.

## When a target finds something

1. Minimise it: `cargo +nightly fuzz tmin -O <target> artifacts/<target>/<file>`.
2. Check the server can reach it. For `tiff_block`, `COGZILLA_FUZZ_DUMP=out.tif` writes the TIFF
   the input expands to, which can be given to `/cog/preview.png?url=`.
3. Fix it, then add the minimised input to `seeds/<target>/` in the same change, named for the
   issue. From then on CI replays it.

Inputs for bugs that are still open are deliberately not in `seeds/`: a file that takes down a
running server should not be published before the fix is.

## Known findings

These targets found, or rediscover within seconds, the following open issues. Until they are
fixed a fuzzing run of that target stops on them almost immediately.

| Issue | Target | Notes |
| --- | --- | --- |
| #1180 | `parquet_column` | page value counts size allocations |
| #1181 | `parquet_footer` | schema recursion overflows the stack |
| #1182 | `parquet_footer` | Thrift skip loop over zero-size elements |
| #1304 | `tiff_block`, `http_file` | JPEG XL tile decode does not return |

For #1304, set `COGZILLA_FUZZ_SKIP_JXL=1` to have `tiff_block` map JPEG XL tiles to Deflate so
the run can get past it.

Fixed, with the input kept as a seed: #1265 (`seeds/strings/issue-1265-wkt-char-boundary`, a WKT
string with a multi-byte character).
