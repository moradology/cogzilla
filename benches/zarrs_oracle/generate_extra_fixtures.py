import argparse
from pathlib import Path

import numcodecs
import numpy as np
import zarr
from zarr.codecs import BloscCodec, BytesCodec, Crc32cCodec, GzipCodec, TransposeCodec, ZstdCodec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()

    axis = np.linspace(-np.pi, np.pi, 128, dtype=np.float32)
    y, x = axis[:, None], axis[None, :]
    field = (np.sin(x) * np.cos(y) + 0.25 * np.sin(x + 2 * y)).astype(np.float32)
    common = {"shape": field.shape, "chunks": (64, 64), "fill_value": float("nan")}

    v2 = zarr.open_group(args.fixtures / "extra_v2.zarr", mode="w", zarr_format=2)
    for cname in ("lz4", "lz4hc", "blosclz"):
        for mode in ("NOSHUFFLE", "SHUFFLE", "BITSHUFFLE"):
            array = v2.create_array(
                f"blosc_{cname}_{mode.lower()}",
                **common,
                dtype="<f4",
                compressors=numcodecs.Blosc(cname=cname, clevel=5, shuffle=getattr(numcodecs.Blosc, mode)),
            )
            array[:] = field

    for name, compressor, filters in (
        ("lz4", numcodecs.LZ4(), None),
        ("delta_zstd", numcodecs.Zstd(level=3), [numcodecs.Delta(dtype="<f4")]),
        ("shuffle_zlib", numcodecs.Zlib(level=5), [numcodecs.Shuffle(elementsize=4)]),
    ):
        array = v2.create_array(name, **common, dtype="<f4", compressors=compressor, filters=filters)
        array[:] = field

    v3 = zarr.open_group(args.fixtures / "extra_v3.zarr", mode="w", zarr_format=3)
    for name, filters, compressors, shards in (
        ("sharded_blosc", None, [BloscCodec(cname="lz4", clevel=5, shuffle="bitshuffle")], (128, 128)),
        ("transpose_zstd", [TransposeCodec(order=(1, 0))], [ZstdCodec(level=3)], None),
        ("gzip", None, [GzipCodec(level=5)], None),
        ("zstd_crc32c", None, [ZstdCodec(level=3), Crc32cCodec()], None),
    ):
        array = v3.create_array(
            name,
            **common,
            dtype="float32",
            filters=filters,
            serializer=BytesCodec(endian="little"),
            compressors=compressors,
            shards=shards,
        )
        array[:] = field

    sharded = v3["sharded_blosc"].metadata.to_dict()["codecs"][0]
    assert sharded["name"] == "sharding_indexed"
    assert [codec["name"] for codec in sharded["configuration"]["index_codecs"]] == ["bytes", "crc32c"]
    print("Generated 12 v2 and 4 v3 arrays")


if __name__ == "__main__":
    main()
