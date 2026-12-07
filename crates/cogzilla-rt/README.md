# cogzilla-rt

Zero-dependency runtime primitives shared across all [Cogzilla](https://github.com/moradology/cogzilla) crates.

`cogzilla-rt` holds the small cross-cutting pieces every other crate needs without pulling in a dependency: error classification, working-memory budgets with cooperative cancellation, text/URI helpers, local file identity, and target-portable async markers.

## Main Public Entry Points

- **Error classification**: `ErrorKind` (high-level cause shared by all Cogzilla library error types), `is_local_or_non_remote_uri`.
- **Working memory & cancellation**: `WorkingMemoryBudget`, `WorkingMemoryLease`, `WorkingMemorySite`, `WorkingMemorySnapshot`, `WorkingMemoryDenialSnapshot`, `WorkError`, `checked_working_bytes`, `work::CancelProbe`.
- **Text helpers**: `text` (`percent_encode_component`, `percent_encode_path`, `percent_decode_utf8`, `xml_escape`, `normalize_path_segments`).
- **File identity**: `LocalFileIdentity` for cache invalidation of local files.
- **Async portability**: `MaybeSend`, `MaybeSync`, `BoxFuture` (`Send` on native, relaxed on `wasm32`).

## Installation

```sh
cargo add cogzilla-rt
```

Requires Rust **1.88+**.

## Features & Toolchain Requirements

- **No Cargo features**: pure Rust with zero external dependencies.
- **No native C toolchain required**: works out of the box on native targets and `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-rt` is in the `0.x` pre-1.0 release series. Public types and traits may evolve between minor `0.x` versions; pin to a minor series (for example `0.14`) when embedding.

## Links

- Documentation: https://docs.rs/cogzilla-rt
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
