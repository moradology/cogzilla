#![recursion_limit = "256"]
//! Shared helpers for the fuzz targets: a small TIFF builder and an in-process HTTP driver
//! for the cogzilla API (behind the `http` feature).

pub mod exprgen;
pub mod jxl_fuzz;

pub struct W {
    pub be: bool,
    pub big: bool,
}
impl W {
    pub fn u16(&self, v: u16) -> [u8; 2] { if self.be { v.to_be_bytes() } else { v.to_le_bytes() } }
    pub fn u32(&self, v: u32) -> [u8; 4] { if self.be { v.to_be_bytes() } else { v.to_le_bytes() } }
    pub fn u64(&self, v: u64) -> [u8; 8] { if self.be { v.to_be_bytes() } else { v.to_le_bytes() } }
}
pub struct Entry { pub tag: u16, pub typ: u16, pub count: u64, pub payload: Vec<u8> }

pub fn shorts(w: &W, tag: u16, v: &[u16]) -> Entry {
    Entry { tag, typ: 3, count: v.len() as u64, payload: v.iter().flat_map(|x| w.u16(*x)).collect() }
}
pub fn longs(w: &W, tag: u16, v: &[u32]) -> Entry {
    Entry { tag, typ: 4, count: v.len() as u64, payload: v.iter().flat_map(|x| w.u32(*x)).collect() }
}
pub fn bytes_e(tag: u16, typ: u16, v: &[u8]) -> Entry {
    Entry { tag, typ, count: v.len() as u64, payload: v.to_vec() }
}

/// Serialise one IFD at absolute offset `at`; returns bytes (IFD + out-of-line payloads).
pub fn write_ifd(w: &W, at: u64, mut entries: Vec<Entry>, next: u64) -> Vec<u8> {
    entries.sort_by_key(|e| e.tag);
    let n = entries.len() as u64;
    let (esz, inl, hdr, nxt) = if w.big { (20u64, 8usize, 8u64, 8u64) } else { (12, 4, 2, 4) };
    let ifd_len = hdr + n * esz + nxt;
    let mut out = Vec::new();
    let mut extra: Vec<u8> = Vec::new();
    if w.big { out.extend(w.u64(n)) } else { out.extend(w.u16(n as u16)) }
    for e in &entries {
        out.extend(w.u16(e.tag));
        out.extend(w.u16(e.typ));
        if w.big { out.extend(w.u64(e.count)) } else { out.extend(w.u32(e.count as u32)) }
        if e.payload.len() <= inl {
            let mut p = e.payload.clone();
            p.resize(inl, 0);
            out.extend(p);
        } else {
            let off = at + ifd_len + extra.len() as u64;
            if w.big { out.extend(w.u64(off)) } else { out.extend(w.u32(off as u32)) }
            extra.extend(&e.payload);
            if extra.len() % 2 == 1 { extra.push(0) }
        }
    }
    if w.big { out.extend(w.u64(next)) } else { out.extend(w.u32(next as u32)) }
    out.extend(extra);
    out
}

pub const COMPRESSIONS: [u16; 12] = [1, 5, 7, 8, 32946, 32773, 50000, 50001, 50002, 34887, 52546, 6];
// (bits, sample_format)
pub const SAMPLES: [(u16, u16); 20] = [
    (8, 1), (16, 1), (32, 1), (64, 1), (1, 1), (4, 1), (12, 1), (2, 1),
    (8, 2), (16, 2), (32, 2), (64, 2),
    (16, 3), (32, 3), (64, 3),
    (16, 5), (32, 5), (64, 6), (128, 6), (24, 1),
];
pub const DIMS: [u32; 16] = [1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 48, 64, 100, 128, 256];

/// Build a small TIFF from a 16-byte parameter header + fuzzed block payloads.
/// Returns None if the input is too short.
pub fn build_tiff(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 16 { return None; }
    let (p, rest) = data.split_at(16);
    let mut comp = COMPRESSIONS[p[0] as usize % COMPRESSIONS.len()];
    // JPEG XL tiles can hang the decoder (#1304). Until that is fixed, set this variable to map
    // them to Deflate so the fuzzer spends its time on the other codecs.
    if (comp == 50002 || comp == 52546) && std::env::var_os("COGZILLA_FUZZ_SKIP_JXL").is_some() { comp = 8; }
    let pred = 1 + (p[1] % 3) as u16;
    let (bits, fmt) = SAMPLES[p[2] as usize % SAMPLES.len()];
    let spp = 1 + (p[3] % 5) as u16;
    let fl = p[4];
    let planar = fl & 1 != 0;
    let be = fl & 2 != 0;
    let stripped = fl & 4 != 0;
    let big = fl & 8 != 0;
    let has_mask = fl & 16 != 0;
    let has_tables = fl & 32 != 0;
    let partial = fl & 64 != 0;
    let two = fl & 128 != 0;
    let tw = DIMS[(p[5] & 15) as usize];
    let th = DIMS[(p[6] & 15) as usize];
    let photo = [1u16, 2, 6, 3, 0, 4, 5, 8][(p[7] & 7) as usize];
    let extra_kind = (p[7] >> 3) & 3; // 0 none declared, 1 assoc, 2 unassoc, 3 unspecified(0)
    let sub = [(1u16, 1u16), (2, 1), (2, 2), (4, 1)][((p[7] >> 5) & 3) as usize];
    let lerc_add = (p[8] & 3) as u32;
    let lerc_ver = 2 + ((p[8] >> 2) & 3) as u32;
    let nodata = [None, Some("0"), Some("nan"), Some("-9999"), Some("255"), Some("1e40"), Some("-inf"), Some("65535")][(p[9] & 7) as usize];
    let mask_comp = [1u16, 8, 5, 32773][((p[9] >> 3) & 3) as usize];
    let mask_bits = if p[9] & 32 != 0 { 8u16 } else { 1 };
    let tl = (u16::from_le_bytes([p[10], p[11]]) as usize).min(rest.len());
    let (tables, rest) = rest.split_at(if has_tables { tl } else { 0 });
    let ml = (u16::from_le_bytes([p[12], p[13]]) as usize).min(rest.len());
    let (maskd, tile) = rest.split_at(if has_mask { ml } else { 0 });

    let w = W { be, big };
    let (nx, ny) = if two { (2u32, 2u32) } else { (1, 1) };
    let width = if stripped { tw } else { tw * nx };
    let mut height = th * ny;
    if stripped && partial && height > 1 { height -= (p[14] as u32 % th).min(height - 1); }
    let blocks_per_plane = if stripped { height.div_ceil(th) } else { nx * ny };
    let nblocks = blocks_per_plane * if planar { spp as u32 } else { 1 };

    let mut out = Vec::new();
    if big {
        out.extend(if be { *b"MM" } else { *b"II" });
        out.extend(w.u16(43)); out.extend(w.u16(8)); out.extend(w.u16(0));
        out.extend(w.u64(0)); // patched
    } else {
        out.extend(if be { *b"MM" } else { *b"II" });
        out.extend(w.u16(42));
        out.extend(w.u32(0)); // patched
    }
    let tile_off = out.len() as u32;
    out.extend(tile);
    let mask_off = out.len() as u32;
    out.extend(maskd);
    if out.len() % 2 == 1 { out.push(0) }
    let ifd0_at = out.len() as u64;

    let mut e = vec![
        longs(&w, 254, &[0]),
        longs(&w, 256, &[width]),
        longs(&w, 257, &[height]),
        shorts(&w, 258, &vec![bits; spp as usize]),
        shorts(&w, 259, &[comp]),
        shorts(&w, 262, &[photo]),
        shorts(&w, 277, &[spp]),
        shorts(&w, 284, &[if planar { 2 } else { 1 }]),
        shorts(&w, 339, &vec![fmt; spp as usize]),
    ];
    if pred != 1 { e.push(shorts(&w, 317, &[pred])); }
    let base = match photo { 2 | 6 | 8 => 3, 5 => 4, _ => 1 };
    if extra_kind != 0 && spp > base {
        let k = if extra_kind == 3 { 0 } else { extra_kind as u16 };
        e.push(shorts(&w, 338, &vec![k; (spp - base) as usize]));
    }
    let offs = vec![tile_off; nblocks as usize];
    let cnts = vec![tile.len() as u32; nblocks as usize];
    if stripped {
        e.push(longs(&w, 273, &offs));
        e.push(longs(&w, 278, &[th]));
        e.push(longs(&w, 279, &cnts));
    } else {
        e.push(longs(&w, 322, &[tw]));
        e.push(longs(&w, 323, &[th]));
        e.push(longs(&w, 324, &offs));
        e.push(longs(&w, 325, &cnts));
    }
    if has_tables { e.push(bytes_e(347, 7, tables)); }
    if photo == 6 { e.push(shorts(&w, 530, &[sub.0, sub.1])); }
    if photo == 3 && bits <= 8 {
        let n = 3usize << bits;
        let cm: Vec<u16> = (0..n).map(|i| (i as u16).wrapping_mul(257)).collect();
        e.push(shorts(&w, 320, &cm));
    }
    if comp == 34887 { e.push(longs(&w, 50674, &[lerc_ver, lerc_add])); }
    if let Some(nd) = nodata {
        let mut s = nd.as_bytes().to_vec(); s.push(0);
        e.push(bytes_e(42113, 2, &s));
    }
    // first pass to learn the size
    let probe = write_ifd(&w, ifd0_at, clone_entries(&e), 0);
    let ifd1_at = ifd0_at + probe.len() as u64 + (probe.len() as u64 & 1);
    let ifd0 = write_ifd(&w, ifd0_at, e, if has_mask { ifd1_at } else { 0 });
    out.extend(ifd0);
    if out.len() % 2 == 1 { out.push(0) }
    if has_mask {
        let mut m = vec![
            longs(&w, 254, &[4]),
            longs(&w, 256, &[width]),
            longs(&w, 257, &[height]),
            shorts(&w, 258, &[mask_bits]),
            shorts(&w, 259, &[mask_comp]),
            shorts(&w, 262, &[4]),
            shorts(&w, 277, &[1]),
        ];
        let moffs = vec![mask_off; blocks_per_plane as usize];
        let mcnts = vec![maskd.len() as u32; blocks_per_plane as usize];
        if stripped {
            m.push(longs(&w, 273, &moffs)); m.push(longs(&w, 278, &[th])); m.push(longs(&w, 279, &mcnts));
        } else {
            m.push(longs(&w, 322, &[tw])); m.push(longs(&w, 323, &[th]));
            m.push(longs(&w, 324, &moffs)); m.push(longs(&w, 325, &mcnts));
        }
        out.extend(write_ifd(&w, ifd1_at, m, 0));
    }
    if big {
        out[8..16].copy_from_slice(&w.u64(ifd0_at));
    } else {
        out[4..8].copy_from_slice(&w.u32(ifd0_at as u32));
    }
    Some(out)
}
fn clone_entries(e: &[Entry]) -> Vec<Entry> {
    e.iter().map(|x| Entry { tag: x.tag, typ: x.typ, count: x.count, payload: x.payload.clone() }).collect()
}

#[cfg(feature = "http")]
mod http_driver;
#[cfg(feature = "http")]
pub use http_driver::*;
