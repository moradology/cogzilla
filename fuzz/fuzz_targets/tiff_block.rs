#![no_main]
//! TIFF block decode: every compression, predictor, sample type and layout the reader accepts,
//! plus mask and alpha application.
//!
//! Input: a 16-byte parameter header that `cogzilla_fuzz::build_tiff` turns into a small valid TIFF
//! around the fuzzed block bytes. Set `COGZILLA_FUZZ_DUMP=<path>` to write that TIFF out, which is
//! how a crashing input becomes a file the server can be pointed at.
use libfuzzer_sys::fuzz_target;
use cogzilla_codec::{apply_alpha_band_to_tile, apply_mask_to_tile, decode_mask_tile_rows, decode_tile_rows_exact, decode_tile_rows_exact_unmasked};

fn touch(t: &cogzilla_codec::DecodedTile) {
    for b in &t.bands {
        let n = (b.width as usize) * (b.height as usize);
        let mut acc = 0f64;
        for i in 0..n { acc += b.data.get_f64(i); }
        std::hint::black_box(acc);
        std::hint::black_box(&b.stats);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some(tiff) = cogzilla_fuzz::build_tiff(data) else { return };
    if let Some(p) = std::env::var_os("COGZILLA_FUZZ_DUMP") { std::fs::write(p, &tiff).unwrap(); }
    let Ok(idx) = cogzilla_tiff::parse_cog(&tiff) else { return };
    let nodata = idx.nodata_f64.or(idx.nodata.map(|v| v as f64));
    let Some(ifd) = idx.ifds.first() else { return };
    let n = ifd.tile_offsets.len().min(ifd.tile_byte_counts.len());
    if n == 0 { return; }
    let per_plane = ((ifd.tiles_across as usize) * (ifd.tiles_down as usize)).max(1);
    let mut seen_rows = 0u32;
    for tidx in [0usize, n - 1] {
        let (off, cnt) = (ifd.tile_offsets[tidx] as usize, ifd.tile_byte_counts[tidx] as usize);
        if cnt == 0 { continue; }
        let Some(bytes) = tiff.get(off..off.saturating_add(cnt)) else { continue };
        let rows = ifd.block_height(tidx as u32);
        if rows == seen_rows { continue; }
        seen_rows = rows;
        if let Ok(t) = decode_tile_rows_exact_unmasked(bytes, &ifd.layout, nodata, rows) { touch(&t) }
        if let Ok(mut t) = decode_tile_rows_exact(bytes, &ifd.layout, nodata, rows) {
            touch(&t);
            if let Some(m) = ifd.mask_ifd.as_deref().filter(|m| m.tile_width == ifd.tile_width && m.tile_height == ifd.tile_height) {
                let midx = tidx % per_plane;
                if let Some((moff, mlen)) = m.tile_byte_range(midx)
                    && let Some(mb) = tiff.get(moff as usize..(moff as usize).saturating_add(mlen as usize))
                    && let Ok(mask) = decode_mask_tile_rows(mb, &m.layout, m.block_height(midx))
                {
                    apply_mask_to_tile(&mut t, &mask);
                    touch(&t);
                }
            }
            // planar alpha plane: store decodes the alpha plane unmasked and applies it
            if let Ok(a) = decode_tile_rows_exact_unmasked(bytes, &ifd.layout, None, rows)
                && let Some(ab) = a.bands.first()
            {
                apply_alpha_band_to_tile(&mut t, ab);
                touch(&t);
            }
        }
    }
});
