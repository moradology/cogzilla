"""Blosc 1.x chunks whose blocks are split into `typesize` streams without byte-shuffle.

Written with numcodecs (c-blosc 1.x). Run from this directory:
    python generate.py
"""
from pathlib import Path

import numcodecs
import numpy as np

here = Path(__file__).parent
i = np.arange(4096, dtype=np.float64)
smooth = (1000 + 50 * np.sin(i / 97) + 5 * np.sin(i / 13)).astype("<f4")
steps = (np.arange(4096, dtype="<i4") // 64) * 3

cases = {
    "smooth_f32": smooth,
    "steps_i32": steps,
}
for name, values in cases.items():
    (here / f"{name}.raw.bin").write_bytes(values.tobytes())
    for cname in ("lz4", "lz4hc", "blosclz"):
        for label, shuffle in (("noshuffle", 0), ("shuffle", 1), ("bitshuffle", 2)):
            codec = numcodecs.Blosc(cname=cname, clevel=5, shuffle=shuffle, blocksize=0)
            (here / f"{name}.{cname}_{label}.blosc").write_bytes(codec.encode(values))
