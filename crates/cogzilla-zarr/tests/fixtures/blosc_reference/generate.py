"""Blosc 1.x reference chunks for tests/blosc_reference.rs.

Each case writes `<name>.blosc` (the bytes `numcodecs.Blosc(...).encode` produced) and
`<name>.raw` (the bytes that went in). numcodecs bundles c-blosc, so the pair pins what
c-blosc does for element counts that are not a multiple of 8, for a partial last block
and for bytes left over after the last whole element.

    uv run --no-project --python 3.12 --with numcodecs==0.17.1 --with numpy \
        crates/cogzilla-zarr/tests/fixtures/blosc_reference/generate.py
"""

from pathlib import Path

import numcodecs
import numpy as np

HERE = Path(__file__).parent
NOSHUFFLE, SHUFFLE, BITSHUFFLE = 0, 1, 2

# (name, cname, shuffle, dtype, element count, blocksize, typesize override, extra bytes)
CASES = [
    # one block, element count a multiple of 8 (control: c-blosc bit-shuffles it)
    ("zstd_bitshuffle_f4_4096", "zstd", BITSHUFFLE, "<f4", 4096, 0, None, 0),
    # one block, element count not a multiple of 8 (c-blosc stores the block as-is)
    ("zstd_bitshuffle_f4_2500", "zstd", BITSHUFFLE, "<f4", 2500, 0, None, 0),
    ("zstd_bitshuffle_u1_4099", "zstd", BITSHUFFLE, "u1", 4099, 0, None, 0),
    ("zstd_bitshuffle_u2_3001", "zstd", BITSHUFFLE, "<u2", 3001, 0, None, 0),
    ("zstd_bitshuffle_i4_365", "zstd", BITSHUFFLE, "<i4", 365, 0, None, 0),
    ("zstd_bitshuffle_f8_1001", "zstd", BITSHUFFLE, "<f8", 1001, 0, None, 0),
    # full blocks of 1024 elements (bit-shuffled) and a last block of 955 (stored as-is)
    ("zstd_bitshuffle_i4_3003_bs4096", "zstd", BITSHUFFLE, "<i4", 3003, 4096, None, 0),
    # full blocks of 1001 elements: no block is bit-shuffled
    ("zstd_bitshuffle_i4_2500_bs4004", "zstd", BITSHUFFLE, "<i4", 2500, 4004, None, 0),
    # last block of 8 elements and 3 more bytes: 8 elements bit-shuffled, 3 bytes copied
    ("zstd_bitshuffle_t4_2056_plus3_bs4096", "zstd", BITSHUFFLE, "<i4", 2056, 4096, 4, 3),
    # last block of 9 elements and 3 more bytes: stored as-is
    ("zstd_bitshuffle_t4_2057_plus3_bs4096", "zstd", BITSHUFFLE, "<i4", 2057, 4096, 4, 3),
    # last block shorter than one element (c-blosc rounds the block size down to whole elements)
    ("zstd_bitshuffle_t4_4096_plus3", "zstd", BITSHUFFLE, "<i4", 4096, 0, 4, 3),
    ("zstd_bitshuffle_t4_2501_plus3", "zstd", BITSHUFFLE, "<i4", 2501, 0, 4, 3),
    ("zstd_bitshuffle_t8_192_plus5_bs512", "zstd", BITSHUFFLE, "<i8", 192, 512, 8, 5),
    # below c-blosc's 128-byte minimum: stored with the memcpy flag
    ("zstd_bitshuffle_i4_5", "zstd", BITSHUFFLE, "<i4", 5, 0, None, 0),
]


def values(dtype: str, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.integers(-3, 4, size=count)) + 1000
    dt = np.dtype(dtype)
    if dt.kind == "f":
        return (walk * 0.25).astype(dt)
    return walk.astype(dt)


def main() -> None:
    # Keep the block order deterministic in multi-block output.
    numcodecs.blosc.set_nthreads(1)
    for seed, (name, cname, shuffle, dtype, count, blocksize, typesize, extra) in enumerate(CASES):
        raw = values(dtype, count, seed).tobytes() + bytes(range(1, extra + 1))
        if typesize is None:
            buf = np.frombuffer(raw, dtype=dtype)
        else:
            buf = np.frombuffer(raw, dtype="u1")
        codec = numcodecs.Blosc(
            cname=cname, clevel=5, shuffle=shuffle, blocksize=blocksize, typesize=typesize
        )
        enc = bytes(codec.encode(buf))
        assert bytes(numcodecs.Blosc().decode(enc)) == raw, name
        (HERE / f"{name}.blosc").write_bytes(enc)
        (HERE / f"{name}.raw").write_bytes(raw)
        nbytes = int.from_bytes(enc[4:8], "little")
        bs = int.from_bytes(enc[8:12], "little")
        print(
            f"{name}: flags=0x{enc[2]:02x} typesize={enc[3]} nbytes={nbytes} "
            f"blocksize={bs} blocks={-(-nbytes // bs)} cbytes={len(enc)}"
        )


if __name__ == "__main__":
    main()
