"""Blosc 1.x reference chunks for tests/blosc_reference.rs.

Each case writes `<name>.blosc` (the bytes `numcodecs.Blosc(...).encode` produced) and
`<name>.raw` (the bytes that went in). numcodecs bundles c-blosc, so the pair pins what
c-blosc does for element counts that are not a multiple of 8, for a partial last block
and for bytes left over after the last whole element.

    uv run --no-project --python 3.12 --with numcodecs==0.17.1 --with numpy \
        crates/cogzilla-zarr/tests/fixtures/blosc_reference/generate.py
"""

import struct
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
    # zlib leaves the no-split bit clear: full blocks are split into `typesize` streams
    ("zlib_noshuffle_f4_4096", "zlib", NOSHUFFLE, "<f4", 4096, 0, None, 0),
    ("zlib_shuffle_f4_4096", "zlib", SHUFFLE, "<f4", 4096, 0, None, 0),
    ("zlib_bitshuffle_f4_4096", "zlib", BITSHUFFLE, "<f4", 4096, 0, None, 0),
    ("zlib_bitshuffle_f4_2500", "zlib", BITSHUFFLE, "<f4", 2500, 0, None, 0),
    ("zlib_shuffle_i4_3003", "zlib", SHUFFLE, "<i4", 3003, 0, None, 0),
    # split blocks with the bitshuffle flag and an element count that is not a multiple of 8:
    # the block is stored as-is and still split into `typesize` streams
    ("lz4_bitshuffle_f4_2500", "lz4", BITSHUFFLE, "<f4", 2500, 0, None, 0),
    ("lz4_bitshuffle_u1_4099", "lz4", BITSHUFFLE, "u1", 4099, 0, None, 0),
    # a full block of 16384 elements (bit-shuffled, split) and a last block of 3003 (stored
    # as-is, one stream); c-blosc multiplies the requested block size by `typesize` here
    ("lz4_bitshuffle_i4_19387_bs65536", "lz4", BITSHUFFLE, "<i4", 19387, 16384, None, 0),
    ("lz4hc_bitshuffle_u2_3001", "lz4hc", BITSHUFFLE, "<u2", 3001, 0, None, 0),
    ("blosclz_bitshuffle_f8_1001", "blosclz", BITSHUFFLE, "<f8", 1001, 0, None, 0),
    # 100 elements per block: below the 128-element minimum, so c-blosc sets the no-split bit
    ("lz4_shuffle_i4_365_bs400", "lz4", SHUFFLE, "<i4", 365, 400, None, 0),
    # bit-shuffled and byte-shuffled blocks for each typesize the reader has its own loop for
    # (1, 2, 4, 8, 16) and two it handles with the general loop (3, 12)
    ("zstd_bitshuffle_u1_4096", "zstd", BITSHUFFLE, "u1", 4096, 0, None, 0),
    ("zstd_bitshuffle_u2_4096", "zstd", BITSHUFFLE, "<u2", 4096, 0, None, 0),
    ("zstd_bitshuffle_f8_1024", "zstd", BITSHUFFLE, "<f8", 1024, 0, None, 0),
    ("zstd_bitshuffle_c16_512", "zstd", BITSHUFFLE, "<c16", 512, 0, None, 0),
    ("zstd_bitshuffle_t3_1024", "zstd", BITSHUFFLE, "<i4", 768, 0, 3, 0),
    ("zstd_bitshuffle_t12_256", "zstd", BITSHUFFLE, "<i4", 768, 0, 12, 0),
    ("zstd_shuffle_u2_3001", "zstd", SHUFFLE, "<u2", 3001, 0, None, 0),
    ("zstd_shuffle_f4_2500", "zstd", SHUFFLE, "<f4", 2500, 0, None, 0),
    ("zstd_shuffle_f8_1001", "zstd", SHUFFLE, "<f8", 1001, 0, None, 0),
    ("zstd_shuffle_c16_513", "zstd", SHUFFLE, "<c16", 513, 0, None, 0),
    ("zstd_shuffle_t3_1024_plus2", "zstd", SHUFFLE, "<i4", 768, 0, 3, 2),
    ("zstd_shuffle_t12_256", "zstd", SHUFFLE, "<i4", 768, 0, 12, 0),
    ("lz4_shuffle_c16_513", "lz4", SHUFFLE, "<c16", 513, 0, None, 0),
]


def values(dtype: str, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.integers(-3, 4, size=count)) + 1000
    dt = np.dtype(dtype)
    if dt.kind == "f":
        return (walk * 0.25).astype(dt)
    if dt.kind == "c":
        return (walk * 0.25 + 1j * walk[::-1]).astype(dt)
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


def frame(flags: int, typesize: int, raw_len: int, blocksize: int, blocks: list[list[bytes]]) -> bytes:
    """A Blosc 1.x chunk built by hand from stored (uncompressed) streams."""
    header_len = 16 + 4 * len(blocks)
    body, starts = b"", []
    for streams in blocks:
        starts.append(header_len + len(body))
        for stream in streams:
            body += struct.pack("<i", len(stream)) + stream
    header = struct.pack("<BBBBIII", 2, 1, flags, typesize, raw_len, blocksize, header_len + len(body))
    return header + b"".join(struct.pack("<i", start) for start in starts) + body


def byte_shuffle(raw: bytes, typesize: int) -> bytes:
    return np.frombuffer(raw, dtype="u1").reshape(-1, typesize).T.tobytes()


def legacy() -> None:
    """Hand-built chunks, mostly with the no-split bit clear but one stream per block.

    c-blosc writers older than the no-split bit left it clear, so `blosc_d` also requires
    `typesize <= 16` and at least 128 elements in the block before it splits. numcodecs cannot
    write these, so they are built by hand and accepted only if c-blosc decodes them.
    """
    lz4_shuffle = 0x21  # byte-shuffle, lz4, no-split bit clear
    cases = []
    raw = bytes((i * 7) % 251 for i in range(4 * 127))
    cases.append(("legacy_nosplit_bit_clear_127_elems", frame(lz4_shuffle, 4, len(raw), len(raw), [[byte_shuffle(raw, 4)]]), raw))
    raw = bytes((i * 7) % 251 for i in range(32 * 128))
    cases.append(("legacy_nosplit_bit_clear_typesize_32", frame(lz4_shuffle, 32, len(raw), len(raw), [[byte_shuffle(raw, 32)]]), raw))
    # the smallest block that is split: 128 elements, here 4 stored streams of 128 bytes
    raw = bytes((i * 7) % 251 for i in range(4 * 128))
    shuffled = byte_shuffle(raw, 4)
    cases.append(("legacy_split_128_elems", frame(lz4_shuffle, 4, len(raw), len(raw), [[shuffled[i * 128 : (i + 1) * 128] for i in range(4)]]), raw))
    # byte-shuffle and bitshuffle flags both set: c-blosc applies byte-shuffle only
    raw = bytes((i * 7) % 251 for i in range(4 * 64))
    both = 0x01 | 0x04 | 0x10 | 0x20  # shuffle, bitshuffle, no-split, lz4
    cases.append(("both_shuffle_flags_typesize_4", frame(both, 4, len(raw), len(raw), [[byte_shuffle(raw, 4)]]), raw))
    for name, enc, raw in cases:
        assert bytes(numcodecs.Blosc().decode(enc)) == raw, name
        (HERE / f"{name}.blosc").write_bytes(enc)
        (HERE / f"{name}.raw").write_bytes(raw)
        print(f"{name}: flags=0x{enc[2]:02x} typesize={enc[3]} nbytes={len(raw)} cbytes={len(enc)}")


if __name__ == "__main__":
    main()
    legacy()
