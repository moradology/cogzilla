import argparse
import gzip
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numcodecs
import numpy as np
import zarr
from zarr.codecs import (
    BloscCodec,
    BytesCodec,
    Crc32cCodec,
    GzipCodec,
    ShardingCodec,
    TransposeCodec,
    ZstdCodec,
)


def f32_smooth(size):
    axis = np.arange(size, dtype=np.float64)
    rng = np.random.default_rng(1055)
    surface = 1000 + 50 * np.sin(axis[None, :] / 97) + 5 * np.sin(axis[:, None] / 13)
    return (surface + rng.uniform(-0.01, 0.01, size=surface.shape)).astype(np.float32)


def u16_dem(size):
    rng = np.random.default_rng(1056)
    steps = rng.integers(-2, 3, size=(size, size), dtype=np.int16)
    surface = steps.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)
    surface -= surface.min()
    assert surface.max() <= np.iinfo(np.uint16).max
    return surface.astype(np.uint16)


def block_sizes(remaining, rng):
    while remaining > 200:
        length = int(rng.integers(4, min(200, remaining - 4) + 1))
        yield length
        remaining -= length
    yield remaining


def u8_classes(size):
    rng = np.random.default_rng(1057)
    classes = np.empty((size, size), dtype=np.uint8)
    y = 0
    for height in block_sizes(size, rng):
        x = 0
        for width in block_sizes(size, rng):
            classes[y : y + height, x : x + width] = rng.integers(0, 6)
            x += width
        y += height
    return classes


def write_array(path, data, chunks, *, filters=(), serializer=None, compressors=()):
    if serializer is None:
        serializer = BytesCodec(endian="little")
    array = zarr.create_array(
        store=path,
        shape=data.shape,
        dtype=data.dtype,
        chunks=chunks,
        filters=filters,
        serializer=serializer,
        compressors=compressors,
        config={"write_empty_chunks": True},
        zarr_format=3,
        overwrite=True,
    )
    array[:] = data


def write_single_chunk_cases(directory, kind, data):
    def blosc(cname, shuffle):
        return BloscCodec(cname=cname, clevel=5, shuffle=shuffle, typesize=data.itemsize)

    def sharding(compressor):
        return ShardingCodec(
            chunk_shape=(256, 256),
            codecs=(BytesCodec(endian="little"), compressor),
            index_codecs=(BytesCodec(endian="little"), Crc32cCodec()),
        )

    zstd = ZstdCodec(level=3)
    cases = (
        ("01_bytes", True, {}),
        ("02_zstd", True, {"compressors": (zstd,)}),
        ("03_gzip", True, {"compressors": (GzipCodec(level=5),)}),
        ("04_zstd_crc32c", False, {"compressors": (zstd, Crc32cCodec())}),
        ("05_blosc_zstd_shuffle", False, {"compressors": (blosc("zstd", "shuffle"),)}),
        ("06_blosc_lz4_shuffle", True, {"compressors": (blosc("lz4", "shuffle"),)}),
        ("07_blosc_lz4_bitshuffle", False, {"compressors": (blosc("lz4", "bitshuffle"),)}),
        ("08_blosc_lz4_noshuffle", True, {"compressors": (blosc("lz4", "noshuffle"),)}),
        ("09_blosc_blosclz_shuffle", False, {"compressors": (blosc("blosclz", "shuffle"),)}),
        ("10_transpose_zstd", False, {"filters": (TransposeCodec(order=(1, 0)),), "compressors": (zstd,)}),
        ("11_sharding_zstd", False, {"serializer": sharding(zstd)}),
        ("12_sharding_blosc", False, {"serializer": sharding(blosc("lz4", "shuffle"))}),
    )
    for name, includes_classes, options in cases:
        if kind != "u8_classes" or includes_classes:
            write_array(directory / f"{kind}__{name}.zarr", data, data.shape, **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    args.fixtures.mkdir(parents=True, exist_ok=True)

    numcodecs.blosc.set_nthreads(1)
    # Keep the reference GZip encoder's header timestamp fixed across runs.
    with patch.object(gzip, "GzipFile", partial(gzip.GzipFile, mtime=0)):
        for data_kind in (f32_smooth, u16_dem, u8_classes):
            write_single_chunk_cases(args.fixtures, data_kind.__name__, data_kind(1024))

    write_array(
        args.fixtures / "f32_smooth__whole_array.zarr",
        f32_smooth(4096),
        (512, 512),
        compressors=(ZstdCodec(level=3),),
    )
    print("Wrote 29 single-chunk or shard stores and 1 whole-array store")


if __name__ == "__main__":
    main()
