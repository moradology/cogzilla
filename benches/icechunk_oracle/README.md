# Icechunk reader comparison

Compares cogzilla's `IcechunkStore` with the official `icechunk` Rust crate on repositories
written by the `icechunk` Python package. For every branch, tag and snapshot id it checks ref
resolution, each node's `zarr.json` (as parsed JSON), the encoded bytes of every chunk, and
that both readers report the same chunks as absent.

It is a standalone crate, not a workspace member and not built by CI: the `icechunk` crate
brings 342 packages into the lockfile.

## Fixtures

The generator needs the `icechunk` Python package with local filesystem storage. Run it once
per on-disk format: `icechunk` 2.x writes format 2, and 1.x writes format 1 (those cases get a
`_v1` suffix).

```bash
uv run --no-project --python 3.13 --with "icechunk>=2,<3" --with "zarr>=3,<4" --with numpy benches/icechunk_oracle/generate_fixtures.py target/icechunk-fixtures
uv run --no-project --python 3.13 --with "icechunk>=1,<2" --with "zarr>=3,<4" --with numpy benches/icechunk_oracle/generate_fixtures.py target/icechunk-fixtures
```

Cases: `basic`, `history` (three commits, a tag, a second branch), `inline_and_stored`,
`nested`, `split_manifest` (4,096 chunks over 16 manifests), `virtual` (ranges of a local
file) and `sharded`. Snapshot ids and file names change between runs; chunk bytes do not.

## Run

```bash
cargo run --release --manifest-path benches/icechunk_oracle/Cargo.toml -- target/icechunk-fixtures
```

- `RESULT`: one line per case and ref, with counts of keys equal, differing and returned by
  only one reader, whether the snapshot id matched, and how many metadata documents were
  byte-identical (ours are compact JSON, the official crate's are indented, so that count is
  normally zero and is not a failure).
- `KEY`: one line per key that differs, with what each reader returned.
- `NEGATIVE`: what each reader does for a missing branch, tag or snapshot and for a truncated
  manifest.

Exit status is 1 if any key differs, a snapshot id differs, or the node lists differ.

`icechunk` 2.4.1 does not build with `object-store-fs` alone; `object-store-http` is enabled
only to satisfy a module gate. All fixtures use filesystem storage.
