/** Tiled EPSG:3857 GeoTIFF writer for the synthetic fixtures of the benches in this directory. */

/** Encode an interleaved tile in place: predictor 2 applies to u8 samples, predictor 3 to f32. */
export function applyPredictor(tileBytes, { predictor, isF32, tileSize, bands }) {
  if (isF32 && predictor === 3) {
    // Per-row big-endian byte-plane shuffle + horizontal byte diff
    const rowSamples = tileSize * bands;
    const rowBytes = rowSamples * 4;
    const shuffled = new Uint8Array(rowBytes);
    for (let rowOff = 0; rowOff < tileBytes.length; rowOff += rowBytes) {
      for (let s = 0; s < rowSamples; s++) {
        // little-endian bytes [b0,b1,b2,b3] -> big-endian planes [b3,b2,b1,b0]
        const base = rowOff + s * 4;
        shuffled[s] = tileBytes[base + 3];
        shuffled[rowSamples + s] = tileBytes[base + 2];
        shuffled[2 * rowSamples + s] = tileBytes[base + 1];
        shuffled[3 * rowSamples + s] = tileBytes[base];
      }
      tileBytes[rowOff] = shuffled[0];
      for (let i = 1; i < rowBytes; i++) tileBytes[rowOff + i] = (shuffled[i] - shuffled[i - 1]) & 0xff;
    }
  } else if (!isF32 && predictor === 2) {
    const rowBytes = tileSize * bands;
    for (let rowOff = 0; rowOff < tileBytes.length; rowOff += rowBytes) {
      for (let i = rowBytes - 1; i >= bands; i--) {
        tileBytes[rowOff + i] = (tileBytes[rowOff + i] - tileBytes[rowOff + i - bands]) & 0xff;
      }
    }
  }
}

/** Assemble encoded u8 or f32 tiles (row-major) into a GeoTIFF covering the WebMercator world. */
export function writeWorldGeoTiff({ width, height, tileSize, bands, isF32, compression, predictor, encodedTiles }) {
  const bps = isF32 ? 32 : 8;
  const sampleFormat = isF32 ? 3 : 1; // 3 = IEEE float, 1 = uint
  const photo = bands === 3 ? 2 : 1; // 2 = RGB, 1 = MinIsBlack
  const numTiles = encodedTiles.length;

  const HALF = 20037508.342789244;
  const pixelScale = new Float64Array([(2 * HALF) / width, (2 * HALF) / height, 0.0]);
  const tiepoint = new Float64Array([0, 0, 0, -HALF, HALF, 0]);
  // GeoKeyDirectory: version 1, rev 1.0, 3 keys:
  //   1024 GTModelTypeGeoKey = 1 (Projected)
  //   1025 GTRasterTypeGeoKey = 1 (PixelIsArea)
  //   3072 ProjectedCSTypeGeoKey = 3857
  const geoKeys = new Uint16Array([1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857]);

  const extraBuffers = [];
  const addExtra = (arr) => extraBuffers.push(new Uint8Array(arr.buffer)) - 1;
  // IFD entries, pushed in tag order as the TIFF spec requires
  const entries = [];
  const pushTag = (tag, type, count, val, isExtra = false) => entries.push({ tag, type, count, val, isExtra });
  const pushPerBand = (tag, val) => {
    if (bands === 1) pushTag(tag, 3, 1, val);
    else pushTag(tag, 3, bands, addExtra(new Uint16Array(bands).fill(val)), true);
  };

  pushTag(256, 4, 1, width); // ImageWidth
  pushTag(257, 4, 1, height); // ImageLength
  pushPerBand(258, bps); // BitsPerSample
  pushTag(259, 3, 1, compression); // Compression
  pushTag(262, 3, 1, photo); // PhotometricInterpretation
  pushTag(277, 3, 1, bands); // SamplesPerPixel
  pushTag(284, 3, 1, 1); // PlanarConfiguration = Chunky
  pushTag(317, 3, 1, predictor); // Predictor
  pushTag(322, 4, 1, tileSize); // TileWidth
  pushTag(323, 4, 1, tileSize); // TileLength
  const tileOffsets = new Uint32Array(numTiles); // filled in once the layout is known
  pushTag(324, 4, numTiles, addExtra(tileOffsets), true); // TileOffsets
  pushTag(325, 4, numTiles, addExtra(new Uint32Array(encodedTiles.map((t) => t.byteLength))), true); // TileByteCounts
  pushPerBand(339, sampleFormat); // SampleFormat
  pushTag(33550, 12, 3, addExtra(pixelScale), true); // ModelPixelScaleTag
  pushTag(33922, 12, 6, addExtra(tiepoint), true); // ModelTiepointTag
  pushTag(34735, 3, geoKeys.length, addExtra(geoKeys), true); // GeoKeyDirectoryTag

  // Layout: [Header 8B] [IFD: 2 + 12*N + 4] [extra tag payloads] [tile payloads], 4-byte aligned
  const ifdOffset = 8;
  let cursor = ifdOffset + 2 + entries.length * 12 + 4;
  const place = (buf) => {
    const off = (cursor + 3) & ~3;
    cursor = off + buf.byteLength;
    return off;
  };
  const extraOffsets = extraBuffers.map(place);
  tileOffsets.set(encodedTiles.map(place));

  const totalBytes = new Uint8Array(cursor);
  const dv = new DataView(totalBytes.buffer);
  totalBytes.fill(0x49, 0, 2); // "II": little-endian
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOffset, true);
  let p = ifdOffset;
  dv.setUint16(p, entries.length, true);
  p += 2;
  for (const e of entries) {
    dv.setUint16(p, e.tag, true);
    dv.setUint16(p + 2, e.type, true);
    dv.setUint32(p + 4, e.count, true);
    if (e.isExtra) dv.setUint32(p + 8, extraOffsets[e.val], true);
    else if (e.type === 3) dv.setUint16(p + 8, e.val, true);
    else dv.setUint32(p + 8, e.val, true);
    p += 12;
  }
  extraBuffers.forEach((buf, i) => totalBytes.set(buf, extraOffsets[i]));
  encodedTiles.forEach((tile, i) => totalBytes.set(tile, tileOffsets[i]));
  return totalBytes;
}
