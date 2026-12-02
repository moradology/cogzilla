# cogzilla-lz4

Safe, `#![no_std]`, `#![forbid(unsafe_code)]` raw LZ4 block decoder matching `lz4` 1.10.0 `LZ4_decompress_safe` acceptance rules 1:1.

Part of the [Cogzilla](https://github.com/moradology/cogzilla) geospatial raster workspace, where it powers safe, zero-allocation LZ4 block decompression without pulling in C bindings or `unsafe` code. Decodes raw LZ4 blocks (not the framed `.lz4` container format).

## Main Public Entry Points

- `decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError>` — decompress a raw LZ4 block into a caller-provided output buffer, returning the number of bytes written.
- `DecodeError` — error returned when the input stream is truncated, malformed, or overflows `dst`.

## Installation

```sh
cargo add cogzilla-lz4
```

Requires Rust **1.88+**.

## Usage

```rust
use cogzilla_lz4::{DecodeError, decompress_into};

// Literal-only LZ4 block encoding b"hello" (token 0x50 = 5 literals, 0 match).
let literal_block = [0x50, b'h', b'e', b'l', b'l', b'o'];
let mut out = [0u8; 5];
let n = decompress_into(&literal_block, &mut out)?;
assert_eq!(&out[..n], b"hello");

// Back-reference block: 4 literals ("abcd"), overlapping 8-byte match at offset 4,
// followed by 5 trailing literals ("!done") -> 17 bytes from 13 compressed bytes.
let match_block = [
    0x44, b'a', b'b', b'c', b'd', 4, 0,
    0x50, b'!', b'd', b'o', b'n', b'e',
];
let mut decoded = [0u8; 17];
let n = decompress_into(&match_block, &mut decoded)?;
assert_eq!(&decoded[..n], b"abcdabcdabcd!done");

assert_eq!(decompress_into(&[0x50, b'h'], &mut out), Err(DecodeError));
# Ok::<(), DecodeError>(())
```

## Features & Toolchain Requirements

- **No Cargo features**: zero dependencies, `#![no_std]`, and `#![forbid(unsafe_code)]` by default.
- **No native C toolchain required**: builds anywhere Rust builds, including `wasm32-unknown-unknown`.

## Pre-1.0 Compatibility

`cogzilla-lz4` is currently in the `0.x` pre-1.0 release series. Public APIs may change between minor `0.x` releases while the workspace stabilizes; depend on a specific minor series (for example `0.14`) and check release notes before upgrading.

## Links

- Documentation: https://docs.rs/cogzilla-lz4
- Repository: https://github.com/moradology/cogzilla
- License: [MIT](https://github.com/moradology/cogzilla/blob/main/LICENSE)
