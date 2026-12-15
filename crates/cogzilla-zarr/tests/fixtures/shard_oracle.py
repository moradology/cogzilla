"""Generate shard_oracle.jsonl with zarr-python 3.4.2. Run from this directory
with python3 shard_oracle.py > shard_oracle.jsonl, or run the ignored live Rust test.
"""
import base64
import json
import warnings

import numpy as np
import zarr
from zarr import codecs as c

assert zarr.__version__ == "3.4.2"
warnings.filterwarnings("ignore", category=zarr.errors.ZarrUserWarning)


def b64(data):
    return base64.b64encode(data).decode("ascii")


def emit(name, codecs, data, fill=7, chunks=None):
    store = zarr.storage.MemoryStore()
    array = zarr.create(
        store=store, zarr_format=3, shape=data.shape, chunks=chunks or data.shape,
        dimension_names=("time", "y", "x")[-data.ndim:],
        dtype=data.dtype, fill_value=fill, codecs=codecs,
    )
    array[:] = data
    result = zarr.open_array(store, mode="r")[:]
    np.testing.assert_array_equal(result, data)
    objects = {key: value.to_bytes() for key, value in store._store_dict.items()}
    meta = json.loads(objects.pop("zarr.json"))
    # Match benches/generate_zarr_fixtures.py by clearing the gzip timestamp.
    if meta["codecs"][-1]["name"] == "gzip":
        objects = {k: v[:4] + bytes(4) + v[8:] for k, v in objects.items()}
    expected = result.tolist() if meta["data_type"] == "string" else b64(result.tobytes())
    print(json.dumps(dict(name=name, meta=meta, chunks={k: b64(v) for k, v in sorted(objects.items())},
                          expected=expected), separators=(",", ":")))


little = c.BytesCodec(endian="little")
big = c.BytesCodec(endian="big")
crc = c.Crc32cCodec()
zstd = c.ZstdCodec()
transpose = c.TransposeCodec(order=(1, 0))


def shard(shape, *codecs, start=False):
    return c.ShardingCodec(chunk_shape=shape, codecs=codecs,
                           index_codecs=[big if start else little, crc],
                           index_location="start" if start else "end")


pixels = np.arange(24, dtype="<u4").reshape(4, 6) + 0x10203040
pixels[:2, :2] = 7
tiles = shard((2, 2), big, zstd)
emit("nested", [shard((4, 2), tiles, start=True)], pixels)
leaf = shard((1, 2), little, c.BloscCodec(cname="lz4"), crc)
middle = shard((2, 2), leaf, start=True)
emit("three_levels", [shard((4, 2), middle)], pixels)
emit("inner_wrapped", [shard((4, 2), transpose, tiles, zstd, crc)], pixels)
# The nested validator uses the post-transpose grid. (3, 2) divides (6, 4) only.
emit("post_transpose_grid", [shard((4, 6), transpose, shard((3, 2), little))], pixels)
emit("transpose", [transpose, tiles], pixels)
for name, filters in [("zstd", [zstd]), ("crc", [crc]), ("zstd_crc", [zstd, crc]),
                      ("gzip", [c.GzipCodec()])]:
    emit(name, [tiles, *filters], pixels)
emit("combined", [transpose, tiles, zstd, crc], pixels)
emit("combined_nested", [transpose, shard((2, 2), leaf, start=True), zstd], pixels)
emit("astype", [c.AsType(encode_dtype="<u8", decode_dtype="<u4"), tiles], pixels)
wide = shard((1, 2), c.AsType(encode_dtype="<u8", decode_dtype="<u4"), big)
emit("inner_widening", [shard((2, 2), wide), zstd], pixels)
emit("nested_astype", [shard((2, 6), c.AsType(encode_dtype="<u8", decode_dtype="<u4"),
                             tiles, zstd)], pixels)
emit("partial_edges", [shard((2, 2), leaf)], pixels[:3, :5], chunks=(4, 4))
cube = np.stack([pixels, pixels + 1, pixels + 2])
emit("transpose_3d", [c.TransposeCodec(order=(2, 0, 1)),
                      shard((3, 1, 2), big, start=True)], cube)

# Omitted wire values equal 7. The inverse filters must run across the holes.
emit("fixedscaleoffset", [c.FixedScaleOffset(astype="<i2", dtype="<f4", scale=2, offset=1),
                          shard((2,), little)], np.array([4.5, 4.5, 8, 9], dtype="<f4"))
emit("nested_scale", [shard((4,), c.FixedScaleOffset(astype="<i2", dtype="<f4",
                                                    scale=2, offset=1), shard((2,), big))],
     np.array([4.5, 4.5, 8, 9], dtype="<f4"))
emit("delta", [c.Delta(dtype="<i2"), shard((2,), little)],
     np.array([7, 14, 18, 21], dtype="<i2"))
fill64 = 2**63 + 5
emit("exact_fill", [shard((4,), shard((2,), big))],
     np.array([fill64, fill64, 3, 4], dtype="<u8"), fill64)
labels = np.array(["ø", "ø", "β", "東京", "é"], dtype=np.dtypes.StringDType())
strings = shard((4,), shard((2,), c.VLenUTF8Codec(), zstd, start=True))
emit("string_nested", [strings], labels, "ø", chunks=(8,))
emit("string_wrapped", [strings, zstd, crc], labels, "ø", chunks=(8,))
