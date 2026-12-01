"""Generate the LZ4 interoperability fixtures with the reference encoders."""

from math import sin
from pathlib import Path

import lz4.frame
import numcodecs
import numpy as np


def main():
    directory = Path(__file__).resolve().parent
    values = np.array(
        [1000 + 50 * sin(i / 97) + 5 * sin(i / 13) for i in range(4096)],
        dtype="<f4",
    )
    raw = values.tobytes()
    shuffled = numcodecs.Shuffle(elementsize=4).encode(raw)
    raw_x5 = raw * 5

    # Keep the block order deterministic in multi-block Blosc output.
    numcodecs.blosc.set_nthreads(1)
    fixtures = {
        "raw.bin": raw,
        "numcodecs_lz4.bin": numcodecs.LZ4(acceleration=1).encode(raw),
        "shuffled.bin": shuffled,
        "numcodecs_lz4_shuffled.bin": numcodecs.LZ4().encode(shuffled),
        "frame_default.bin": lz4.frame.compress(raw),
        "frame_content_checksum.bin": lz4.frame.compress(
            raw, content_checksum=True, block_checksum=True, store_size=True
        ),
        "raw_x5.bin": raw_x5,
        "frame_linked_small_blocks.bin": lz4.frame.compress(
            raw_x5, block_size=lz4.frame.BLOCKSIZE_MAX64KB, block_linked=True
        ),
    }
    # 70,000 bytes LZ4 cannot compress, then the last 10,000 of them twice more. The first
    # 64 KiB block is stored uncompressed; the second is compressed and its matches reach back
    # into the first, which needs linked blocks. Every optional field is on. The test rebuilds
    # the payload from the same generator instead of reading it from a file.
    state, noise = 0x9E3779B97F4A7C15, bytearray()
    for _ in range(70_000):
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        noise.append(state & 0xFF)
    fixtures["frame_stored_then_linked.bin"] = lz4.frame.compress(
        bytes(noise + noise[60_000:] * 2),
        block_size=lz4.frame.BLOCKSIZE_MAX64KB,
        block_linked=True,
        content_checksum=True,
        block_checksum=True,
        store_size=True,
    )
    # Barely compressible, as unshuffled floats are: long literal runs with two matches between.
    fixtures["numcodecs_lz4_sparse_matches.bin"] = numcodecs.LZ4().encode(
        bytes(noise[:8000] + noise[2000:2400] + noise[8000:11000] + noise[9000:9100])
    )
    # No optional field: no content size, no checksums.
    fixtures["frame_no_content_size.bin"] = lz4.frame.compress(raw, store_size=False)
    fixtures["frame_empty.bin"] = lz4.frame.compress(b"")

    for name, cname, shuffle, blocksize in (
        ("blosc_lz4_noshuffle.bin", "lz4", 0, 0),
        ("blosc_lz4_shuffle.bin", "lz4", 1, 0),
        ("blosc_lz4hc_shuffle.bin", "lz4hc", 1, 0),
    ):
        fixtures[name] = numcodecs.Blosc(
            cname=cname, clevel=5, shuffle=shuffle, blocksize=blocksize
        ).encode(values)

    for name, contents in fixtures.items():
        (directory / name).write_bytes(contents)


if __name__ == "__main__":
    main()
