"""Regenerate with rasterio 1.5.2 (GDAL 3.12.2) and libjpeg-turbo 3.2.1."""
import os
import subprocess
from pathlib import Path

import numpy as np
import rasterio

os.chdir(Path(__file__).resolve().parent)

for w, h in [(16, 16), (53, 37)]:
    y, x = np.indices((h, w))
    rgb = np.stack([(x * 7 + y * 3) % 256, y * 6, x * 4], axis=-1).astype('uint8')
    for col, color in enumerate([(255, 255, 0), (0, 0, 255), (0, 80, 255)], 13):
        rgb[x % 16 == col] = color
    path = Path(f'{w}x{h}')
    with rasterio.open(path.with_suffix('.tif'), 'w', driver='GTiff', width=w,
                       height=h, count=3, dtype='uint8', compress='jpeg',
                       photometric='YCBCR', tiled=True, blockxsize=16, blockysize=16) as dst:
        dst.write(rgb.transpose(2, 0, 1))
    with rasterio.open(path.with_suffix('.tif')) as src:
        path.with_suffix('.rgb').write_bytes(src.read().transpose(1, 2, 0).tobytes())
    if w == 53:
        jpg = subprocess.check_output(['cjpeg', '-sample', '2x2', '-restart', '1B'],
                                      input=b'P6\n53 37\n255\n' + rgb.tobytes())
        path.with_suffix('.jpg').write_bytes(jpg)
        Path('standalone.rgb').write_bytes(subprocess.check_output(['djpeg'], input=jpg).split(b'\n', 3)[3])
