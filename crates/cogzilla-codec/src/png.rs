//! Pure-Rust bounded PNG decoder backed by `libdeflater` (`inflate_to_vec`) and `crc32fast`.
//!
//! Supports 1/2/4/8/16-bit Grayscale, RGB, Indexed (`PLTE` + `tRNS`), GrayAlpha, and RGBA
//! (both non-interlaced and Adam7 interlaced), enforcing `MAX_DECODED_TILE_BYTES` before
//! allocating scanline or pixel buffers.

use crate::{CodecError, DecodedImage, DeflateWrapper, MAX_DECODED_TILE_BYTES, inflate_to_vec};

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const MAX_PNG_DIM: u32 = 16_384;

const ADAM7_X0: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_Y0: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_XSTEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_YSTEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

#[derive(Clone, Copy)]
struct Ihdr {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
}

impl Ihdr {
    fn sample_channels(self) -> usize {
        match self.color_type {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 0,
        }
    }

    fn bits_per_pixel(self) -> usize {
        self.sample_channels() * (self.bit_depth as usize)
    }

    fn filter_bpp(self) -> usize {
        self.bits_per_pixel().div_ceil(8).max(1)
    }
}

#[inline(always)]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let da = b - c;
    let db = a - c;
    let pa = da.abs();
    let pb = db.abs();
    let pc = (da + db).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn paeth_step_sse2(
    a: std::arch::x86_64::__m128i,
    b: std::arch::x86_64::__m128i,
    c: std::arch::x86_64::__m128i,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is guaranteed on x86_64.
    unsafe {
        // Baseline SSE2: abs(x) = max(x, -x) in 4x i16 lanes.
        let da = _mm_sub_epi16(b, c);
        let db = _mm_sub_epi16(a, c);
        let dc = _mm_add_epi16(da, db);
        let zero = _mm_setzero_si128();
        let pa = _mm_max_epi16(da, _mm_sub_epi16(zero, da));
        let pb = _mm_max_epi16(db, _mm_sub_epi16(zero, db));
        let pc = _mm_max_epi16(dc, _mm_sub_epi16(zero, dc));

        // Exact PNG tie-breaking: pa <= pb && pa <= pc -> a; else pb <= pc -> b; else c.
        let min_ab = _mm_min_epi16(pa, pb);
        let min_abc = _mm_min_epi16(min_ab, pc);
        let mask_a = _mm_cmpeq_epi16(pa, min_abc);
        let mask_b = _mm_andnot_si128(mask_a, _mm_cmpeq_epi16(pb, min_abc));
        let mask_ab = _mm_or_si128(mask_a, mask_b);
        _mm_or_si128(
            _mm_or_si128(_mm_and_si128(mask_a, a), _mm_and_si128(mask_b, b)),
            _mm_andnot_si128(mask_ab, c),
        )
    }
}

#[cfg(target_arch = "x86_64")]
fn unfilter_sub4_sse2(row: &mut [u8]) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is guaranteed on x86_64; each 4-byte chunk is in-bounds of `row`.
    unsafe {
        let mut a = _mm_setzero_si128();
        for chunk in row.chunks_exact_mut(4) {
            let cur = _mm_cvtsi32_si128(i32::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ]));
            a = _mm_add_epi8(a, cur);
            chunk.copy_from_slice(&_mm_cvtsi128_si32(a).to_ne_bytes());
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn unfilter_avg4_sse2(row: &mut [u8], prev: &[u8]) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is guaranteed on x86_64; `row` and `prev` are zipped in 4-byte chunks.
    unsafe {
        let zero = _mm_setzero_si128();
        let mut a = zero;
        for (rc, pc) in row.chunks_exact_mut(4).zip(prev.chunks_exact(4)) {
            let b = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(i32::from_ne_bytes([pc[0], pc[1], pc[2], pc[3]])),
                zero,
            );
            let cur = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(i32::from_ne_bytes([rc[0], rc[1], rc[2], rc[3]])),
                zero,
            );
            let avg = _mm_srli_epi16(_mm_add_epi16(a, b), 1);
            let sum = _mm_add_epi8(cur, avg);
            a = _mm_and_si128(sum, _mm_set1_epi16(0x00FF));
            let packed = _mm_packus_epi16(a, zero);
            rc.copy_from_slice(&_mm_cvtsi128_si32(packed).to_ne_bytes());
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn unfilter_paeth4_sse2(row: &mut [u8], prev: &[u8]) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is guaranteed on x86_64; `row` and `prev` are zipped in 4-byte chunks.
    unsafe {
        let zero = _mm_setzero_si128();
        let mask_ff = _mm_set1_epi16(0x00FF);
        let mut a = zero;
        let mut c = zero;
        for (rc, pc) in row.chunks_exact_mut(4).zip(prev.chunks_exact(4)) {
            let b = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(i32::from_ne_bytes([pc[0], pc[1], pc[2], pc[3]])),
                zero,
            );
            let cur = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(i32::from_ne_bytes([rc[0], rc[1], rc[2], rc[3]])),
                zero,
            );
            let pred = paeth_step_sse2(a, b, c);
            a = _mm_and_si128(_mm_add_epi16(cur, pred), mask_ff);
            c = b;
            let packed = _mm_packus_epi16(a, zero);
            rc.copy_from_slice(&_mm_cvtsi128_si32(packed).to_ne_bytes());
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn unfilter_paeth3_sse2(row: &mut [u8], prev: &[u8]) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is guaranteed on x86_64; `row` and `prev` are zipped in 3-byte chunks.
    unsafe {
        let zero = _mm_setzero_si128();
        let mask_ff = _mm_set1_epi16(0x00FF);
        let mut a = zero;
        let mut c = zero;
        for (rc, pc) in row.chunks_exact_mut(3).zip(prev.chunks_exact(3)) {
            let b = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(i32::from_ne_bytes([pc[0], pc[1], pc[2], 0])),
                zero,
            );
            let cur = _mm_unpacklo_epi8(
                _mm_cvtsi32_si128(i32::from_ne_bytes([rc[0], rc[1], rc[2], 0])),
                zero,
            );
            let pred = paeth_step_sse2(a, b, c);
            a = _mm_and_si128(_mm_add_epi16(cur, pred), mask_ff);
            c = b;
            let packed = _mm_packus_epi16(a, zero);
            let out = _mm_cvtsi128_si32(packed).to_ne_bytes();
            rc[0] = out[0];
            rc[1] = out[1];
            rc[2] = out[2];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn paeth_step_neon(
    a: std::arch::aarch64::int16x4_t,
    b: std::arch::aarch64::int16x4_t,
    c: std::arch::aarch64::int16x4_t,
) -> std::arch::aarch64::int16x4_t {
    use std::arch::aarch64::*;
    // SAFETY: NEON is guaranteed on aarch64.
    unsafe {
        let da = vsub_s16(b, c);
        let db = vsub_s16(a, c);
        let pa = vabs_s16(da);
        let pb = vabs_s16(db);
        let pc = vabs_s16(vadd_s16(da, db));
        let min_abc = vmin_s16(vmin_s16(pa, pb), pc);
        let mask_a = vceq_s16(pa, min_abc);
        let mask_b = vceq_s16(pb, min_abc);
        vbsl_s16(mask_a, a, vbsl_s16(mask_b, b, c))
    }
}

#[cfg(target_arch = "aarch64")]
fn unfilter_paeth4_neon(row: &mut [u8], prev: &[u8]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is guaranteed on aarch64; `row` and `prev` are zipped in 4-byte chunks.
    unsafe {
        let mut a = vdup_n_s16(0);
        let mut c = vdup_n_s16(0);
        let mask_ff = vdup_n_s16(0x00FF);
        for (rc, pc) in row.chunks_exact_mut(4).zip(prev.chunks_exact(4)) {
            let b_u8 = vcreate_u8(u32::from_ne_bytes([pc[0], pc[1], pc[2], pc[3]]) as u64);
            let cur_u8 = vcreate_u8(u32::from_ne_bytes([rc[0], rc[1], rc[2], rc[3]]) as u64);
            let b = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(b_u8)));
            let cur = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(cur_u8)));
            let pred = paeth_step_neon(a, b, c);
            a = vand_s16(vadd_s16(cur, pred), mask_ff);
            c = b;
            let packed = vqmovun_s16(vcombine_s16(a, a));
            let out = (vget_lane_u32(vreinterpret_u32_u8(packed), 0)).to_ne_bytes();
            rc.copy_from_slice(&out);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn unfilter_paeth3_neon(row: &mut [u8], prev: &[u8]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is guaranteed on aarch64; `row` and `prev` are zipped in 3-byte chunks.
    unsafe {
        let mut a = vdup_n_s16(0);
        let mut c = vdup_n_s16(0);
        let mask_ff = vdup_n_s16(0x00FF);
        for (rc, pc) in row.chunks_exact_mut(3).zip(prev.chunks_exact(3)) {
            let b_u8 = vcreate_u8(u32::from_ne_bytes([pc[0], pc[1], pc[2], 0]) as u64);
            let cur_u8 = vcreate_u8(u32::from_ne_bytes([rc[0], rc[1], rc[2], 0]) as u64);
            let b = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(b_u8)));
            let cur = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(cur_u8)));
            let pred = paeth_step_neon(a, b, c);
            a = vand_s16(vadd_s16(cur, pred), mask_ff);
            c = b;
            let packed = vqmovun_s16(vcombine_s16(a, a));
            let out = (vget_lane_u32(vreinterpret_u32_u8(packed), 0)).to_ne_bytes();
            rc[0] = out[0];
            rc[1] = out[1];
            rc[2] = out[2];
        }
    }
}

fn unfilter_sub(row: &mut [u8], bpp: usize) {
    match bpp {
        1 => {
            let mut acc = 0u8;
            for b in row.iter_mut() {
                acc = acc.wrapping_add(*b);
                *b = acc;
            }
        }
        3 => {
            let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
            for c in row.chunks_exact_mut(3) {
                r = r.wrapping_add(c[0]);
                g = g.wrapping_add(c[1]);
                b = b.wrapping_add(c[2]);
                c[0] = r;
                c[1] = g;
                c[2] = b;
            }
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            {
                unfilter_sub4_sse2(row);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let (mut r, mut g, mut b, mut a) = (0u8, 0u8, 0u8, 0u8);
                for c in row.chunks_exact_mut(4) {
                    r = r.wrapping_add(c[0]);
                    g = g.wrapping_add(c[1]);
                    b = b.wrapping_add(c[2]);
                    a = a.wrapping_add(c[3]);
                    c[0] = r;
                    c[1] = g;
                    c[2] = b;
                    c[3] = a;
                }
            }
        }
        _ => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
    }
}

fn unfilter_avg(row: &mut [u8], prev: &[u8], bpp: usize) {
    if prev.is_empty() {
        match bpp {
            1 => {
                let mut a = 0u8;
                for dst in row.iter_mut() {
                    a = dst.wrapping_add(a >> 1);
                    *dst = a;
                }
            }
            3 => {
                let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
                for c in row.chunks_exact_mut(3) {
                    r = c[0].wrapping_add(r >> 1);
                    g = c[1].wrapping_add(g >> 1);
                    b = c[2].wrapping_add(b >> 1);
                    c[0] = r;
                    c[1] = g;
                    c[2] = b;
                }
            }
            4 => {
                let (mut r, mut g, mut b, mut a) = (0u8, 0u8, 0u8, 0u8);
                for c in row.chunks_exact_mut(4) {
                    r = c[0].wrapping_add(r >> 1);
                    g = c[1].wrapping_add(g >> 1);
                    b = c[2].wrapping_add(b >> 1);
                    a = c[3].wrapping_add(a >> 1);
                    c[0] = r;
                    c[1] = g;
                    c[2] = b;
                    c[3] = a;
                }
            }
            _ => {
                for i in bpp..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bpp] >> 1);
                }
            }
        }
        return;
    }

    match bpp {
        1 => {
            let mut a = 0u16;
            for (dst, &up) in row.iter_mut().zip(prev.iter()) {
                let v = dst.wrapping_add(((a + up as u16) >> 1) as u8);
                *dst = v;
                a = v as u16;
            }
        }
        3 => {
            let (mut r, mut g, mut b) = (0u16, 0u16, 0u16);
            for (rc, pc) in row.chunks_exact_mut(3).zip(prev.chunks_exact(3)) {
                let nr = rc[0].wrapping_add(((r + pc[0] as u16) >> 1) as u8);
                let ng = rc[1].wrapping_add(((g + pc[1] as u16) >> 1) as u8);
                let nb = rc[2].wrapping_add(((b + pc[2] as u16) >> 1) as u8);
                rc[0] = nr;
                rc[1] = ng;
                rc[2] = nb;
                r = nr as u16;
                g = ng as u16;
                b = nb as u16;
            }
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            {
                unfilter_avg4_sse2(row, prev);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let (mut r, mut g, mut b, mut a) = (0u16, 0u16, 0u16, 0u16);
                for (rc, pc) in row.chunks_exact_mut(4).zip(prev.chunks_exact(4)) {
                    let nr = rc[0].wrapping_add(((r + pc[0] as u16) >> 1) as u8);
                    let ng = rc[1].wrapping_add(((g + pc[1] as u16) >> 1) as u8);
                    let nb = rc[2].wrapping_add(((b + pc[2] as u16) >> 1) as u8);
                    let na = rc[3].wrapping_add(((a + pc[3] as u16) >> 1) as u8);
                    rc[0] = nr;
                    rc[1] = ng;
                    rc[2] = nb;
                    rc[3] = na;
                    r = nr as u16;
                    g = ng as u16;
                    b = nb as u16;
                    a = na as u16;
                }
            }
        }
        _ => {
            let head = bpp.min(row.len());
            for i in 0..head {
                row[i] = row[i].wrapping_add(prev[i] >> 1);
            }
            for i in head..row.len() {
                row[i] = row[i].wrapping_add(((row[i - bpp] as u16 + prev[i] as u16) >> 1) as u8);
            }
        }
    }
}

fn unfilter_paeth(row: &mut [u8], prev: &[u8], bpp: usize) {
    // Row 0 (`prev` empty): `b = c = 0`, so `paeth_predictor(a, 0, 0) == a` (identical to Sub).
    if prev.is_empty() {
        unfilter_sub(row, bpp);
        return;
    }

    match bpp {
        1 => {
            let mut a = 0u8;
            let mut c = 0u8;
            for (dst, &b) in row.iter_mut().zip(prev.iter()) {
                let v = dst.wrapping_add(paeth_predictor(a, b, c));
                *dst = v;
                a = v;
                c = b;
            }
        }
        3 => {
            #[cfg(target_arch = "x86_64")]
            {
                unfilter_paeth3_sse2(row, prev);
            }
            #[cfg(target_arch = "aarch64")]
            {
                unfilter_paeth3_neon(row, prev);
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                let (mut ar, mut ag, mut ab) = (0u8, 0u8, 0u8);
                let (mut cr, mut cg, mut cb) = (0u8, 0u8, 0u8);
                for (rc, pc) in row.chunks_exact_mut(3).zip(prev.chunks_exact(3)) {
                    let (br, bg, bb) = (pc[0], pc[1], pc[2]);
                    ar = rc[0].wrapping_add(paeth_predictor(ar, br, cr));
                    ag = rc[1].wrapping_add(paeth_predictor(ag, bg, cg));
                    ab = rc[2].wrapping_add(paeth_predictor(ab, bb, cb));
                    rc[0] = ar;
                    rc[1] = ag;
                    rc[2] = ab;
                    cr = br;
                    cg = bg;
                    cb = bb;
                }
            }
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            {
                unfilter_paeth4_sse2(row, prev);
            }
            #[cfg(target_arch = "aarch64")]
            {
                unfilter_paeth4_neon(row, prev);
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                let (mut ar, mut ag, mut ab, mut aa) = (0u8, 0u8, 0u8, 0u8);
                let (mut cr, mut cg, mut cb, mut ca) = (0u8, 0u8, 0u8, 0u8);
                for (rc, pc) in row.chunks_exact_mut(4).zip(prev.chunks_exact(4)) {
                    let (br, bg, bb, ba) = (pc[0], pc[1], pc[2], pc[3]);
                    ar = rc[0].wrapping_add(paeth_predictor(ar, br, cr));
                    ag = rc[1].wrapping_add(paeth_predictor(ag, bg, cg));
                    ab = rc[2].wrapping_add(paeth_predictor(ab, bb, cb));
                    aa = rc[3].wrapping_add(paeth_predictor(aa, ba, ca));
                    rc[0] = ar;
                    rc[1] = ag;
                    rc[2] = ab;
                    rc[3] = aa;
                    cr = br;
                    cg = bg;
                    cb = bb;
                    ca = ba;
                }
            }
        }
        _ => {
            let head = bpp.min(row.len());
            for i in 0..head {
                row[i] = row[i].wrapping_add(prev[i]);
            }
            for i in head..row.len() {
                row[i] = row[i].wrapping_add(paeth_predictor(row[i - bpp], prev[i], prev[i - bpp]));
            }
        }
    }
}

fn unfilter_scanline(
    filter: u8,
    row: &mut [u8],
    prev: &[u8],
    bpp: usize,
) -> Result<(), CodecError> {
    match filter {
        0 => Ok(()),
        1 => {
            unfilter_sub(row, bpp);
            Ok(())
        }
        2 => {
            if !prev.is_empty() {
                for (dst, &up) in row.iter_mut().zip(prev.iter()) {
                    *dst = dst.wrapping_add(up);
                }
            }
            Ok(())
        }
        3 => {
            unfilter_avg(row, prev, bpp);
            Ok(())
        }
        4 => {
            unfilter_paeth(row, prev, bpp);
            Ok(())
        }
        other => Err(CodecError::Png(format!("unsupported PNG row filter {other}"))),
    }
}

fn validate_ihdr(data: &[u8]) -> Result<Ihdr, CodecError> {
    if data.len() != 13 {
        return Err(CodecError::Png("invalid IHDR length".into()));
    }
    let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    let bit_depth = data[8];
    let color_type = data[9];
    let compression = data[10];
    let filter = data[11];
    let interlace = data[12];

    if width == 0 || height == 0 || width > MAX_PNG_DIM || height > MAX_PNG_DIM {
        return Err(CodecError::Png(format!(
            "PNG dimensions {width}x{height} out of allowed bounds"
        )));
    }
    let valid_combo = matches!(
        (color_type, bit_depth),
        (0, 1 | 2 | 4 | 8 | 16)
            | (2, 8 | 16)
            | (3, 1 | 2 | 4 | 8)
            | (4, 8 | 16)
            | (6, 8 | 16)
    );
    if !valid_combo {
        return Err(CodecError::Png(format!(
            "unsupported PNG color_type={color_type} bit_depth={bit_depth}"
        )));
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(CodecError::Png(format!(
            "unsupported PNG compression={compression} filter={filter} interlace={interlace}"
        )));
    }
    // Bound worst-case RGBA8 output buffer (`width * height * 4`).
    let out_bound = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
        .ok_or_else(|| CodecError::Png("PNG output size exceeds decoded tile limit".into()))?;
    let _ = out_bound;

    Ok(Ihdr {
        width,
        height,
        bit_depth,
        color_type,
        interlace,
    })
}

fn pass_filtered_bytes(pw: u32, ph: u32, bpp_bits: usize) -> Option<usize> {
    if pw == 0 || ph == 0 {
        return Some(0);
    }
    let row_bytes = (pw as usize).checked_mul(bpp_bits)?.div_ceil(8);
    (ph as usize).checked_mul(row_bytes.checked_add(1)?)
}

#[inline(always)]
fn read_packed_sample(row: &[u8], x: usize, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => (row[x >> 3] >> (7 - (x & 7))) & 1,
        2 => (row[x >> 2] >> (6 - ((x & 3) << 1))) & 3,
        4 => (row[x >> 1] >> (4 - ((x & 1) << 2))) & 0x0F,
        8 => row[x],
        _ => 0,
    }
}

#[inline(always)]
fn scale_subbyte_gray(val: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => val * 255,
        2 => val * 85,
        4 => val * 17,
        _ => val,
    }
}

/// Decode a PNG payload into a compact [`DecodedImage`] (`1` Gray, `3` RGB, or `4` RGBA channels).
pub fn decode_png_image(src: &[u8]) -> Result<DecodedImage, CodecError> {
    if src.len() < PNG_SIG.len() || src[..8] != PNG_SIG {
        return Err(CodecError::Png("invalid PNG signature".into()));
    }

    let mut pos = 8usize;
    let mut ihdr: Option<Ihdr> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat_single: Option<&[u8]> = None;
    let mut idat_multi: Option<Vec<u8>> = None;
    let mut saw_iend = false;

    while pos + 12 <= src.len() {
        let len = u32::from_be_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize;
        let ctype = [src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            return Err(CodecError::Png("PNG chunk length overflow".into()));
        };
        let Some(crc_end) = data_end.checked_add(4) else {
            return Err(CodecError::Png("PNG chunk CRC overflow".into()));
        };
        if crc_end > src.len() {
            return Err(CodecError::Png("truncated PNG chunk".into()));
        }
        let payload = &src[data_start..data_end];
        let expected_crc = u32::from_be_bytes([
            src[data_end],
            src[data_end + 1],
            src[data_end + 2],
            src[data_end + 3],
        ]);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&ctype);
        hasher.update(payload);
        if hasher.finalize() != expected_crc {
            return Err(CodecError::Png(format!(
                "PNG CRC mismatch in chunk {}",
                String::from_utf8_lossy(&ctype)
            )));
        }
        pos = crc_end;

        if ihdr.is_none() && &ctype != b"IHDR" {
            return Err(CodecError::Png("first PNG chunk must be IHDR".into()));
        }
        match &ctype {
            b"IHDR" => {
                if ihdr.is_some() {
                    return Err(CodecError::Png("duplicate IHDR chunk".into()));
                }
                ihdr = Some(validate_ihdr(payload)?);
            }
            b"PLTE" => {
                if ihdr.is_none() || idat_single.is_some() || idat_multi.is_some() {
                    return Err(CodecError::Png("misplaced PLTE chunk".into()));
                }
                if payload.is_empty() || !payload.len().is_multiple_of(3) || payload.len() > 768 {
                    return Err(CodecError::Png("invalid PLTE chunk length".into()));
                }
                let entries = payload
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                palette = Some(entries);
            }
            b"tRNS" => {
                if ihdr.is_none() || idat_single.is_some() || idat_multi.is_some() {
                    return Err(CodecError::Png("misplaced tRNS chunk".into()));
                }
                if payload.len() > 256 {
                    return Err(CodecError::Png("invalid tRNS chunk length".into()));
                }
                trns = Some(payload.to_vec());
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err(CodecError::Png("IDAT before IHDR".into()));
                }
                if let Some(ref mut buf) = idat_multi {
                    if buf.len().saturating_add(payload.len()) > MAX_DECODED_TILE_BYTES {
                        return Err(CodecError::Png("compressed IDAT exceeds tile limit".into()));
                    }
                    buf.extend_from_slice(payload);
                } else if let Some(first) = idat_single.take() {
                    let combined_len = first.len().saturating_add(payload.len());
                    if combined_len > MAX_DECODED_TILE_BYTES {
                        return Err(CodecError::Png("compressed IDAT exceeds tile limit".into()));
                    }
                    let mut buf = Vec::with_capacity(combined_len);
                    buf.extend_from_slice(first);
                    buf.extend_from_slice(payload);
                    idat_multi = Some(buf);
                } else {
                    idat_single = Some(payload);
                }
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }

    if !saw_iend {
        return Err(CodecError::Png("truncated PNG stream (missing IEND)".into()));
    }
    let ihdr = ihdr.ok_or_else(|| CodecError::Png("missing IHDR chunk".into()))?;
    if ihdr.color_type == 3 && palette.is_none() {
        return Err(CodecError::Png("indexed PNG missing PLTE chunk".into()));
    }
    let compressed_idat = match (idat_multi.as_deref(), idat_single) {
        (Some(m), _) => m,
        (None, Some(s)) => s,
        (None, None) => return Err(CodecError::Png("PNG missing IDAT chunk".into())),
    };

    let bpp_bits = ihdr.bits_per_pixel();
    let expected_filtered = if ihdr.interlace == 0 {
        pass_filtered_bytes(ihdr.width, ihdr.height, bpp_bits)
    } else {
        let mut sum = Some(0usize);
        for p in 0..7 {
            let pw = ihdr.width.saturating_sub(ADAM7_X0[p]).div_ceil(ADAM7_XSTEP[p]);
            let ph = ihdr.height.saturating_sub(ADAM7_Y0[p]).div_ceil(ADAM7_YSTEP[p]);
            sum = sum.and_then(|acc| acc.checked_add(pass_filtered_bytes(pw, ph, bpp_bits)?));
        }
        sum
    }
    .filter(|&b| b > 0 && b <= MAX_DECODED_TILE_BYTES)
    .ok_or_else(|| CodecError::Png("PNG filtered buffer size exceeds decoded tile limit".into()))?;

    let mut filtered = inflate_to_vec(compressed_idat, expected_filtered, DeflateWrapper::Zlib)?;
    if filtered.len() != expected_filtered {
        return Err(CodecError::Png(format!(
            "PNG IDAT length mismatch: expected {expected_filtered} bytes, got {}",
            filtered.len()
        )));
    }

    let has_trns = trns.as_ref().is_some_and(|t| match ihdr.color_type {
        3 => t.iter().any(|&a| a < 255),
        0 => t.len() >= 2,
        2 => t.len() >= 6,
        _ => false,
    });
    let out_channels: u8 = match ihdr.color_type {
        0 if !has_trns => 1,
        2 | 3 if !has_trns => 3,
        _ => 4,
    };
    let w = ihdr.width as usize;
    let h = ihdr.height as usize;
    let ch = out_channels as usize;
    let mut pixels = vec![0u8; w * h * ch];
    let filter_bpp = ihdr.filter_bpp();

    let trns_gray_key = trns
        .as_deref()
        .filter(|t| ihdr.color_type == 0 && t.len() >= 2)
        .map(|t| u16::from_be_bytes([t[0], t[1]]));
    let trns_rgb_key = trns
        .as_deref()
        .filter(|t| ihdr.color_type == 2 && t.len() >= 6)
        .map(|t| {
            [
                u16::from_be_bytes([t[0], t[1]]),
                u16::from_be_bytes([t[2], t[3]]),
                u16::from_be_bytes([t[4], t[5]]),
            ]
        });

    let write_pixel = |pixels: &mut [u8],
                       dst_x: usize,
                       dst_y: usize,
                       row: &[u8],
                       src_x: usize|
     -> Result<(), CodecError> {
        let out_off = (dst_y * w + dst_x) * ch;
        match (ihdr.color_type, ihdr.bit_depth) {
            (0, 8) => {
                let g = row[src_x];
                if ch == 1 {
                    pixels[out_off] = g;
                } else {
                    let a = if trns_gray_key == Some(g as u16) { 0 } else { 255 };
                    pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            (0, 1 | 2 | 4) => {
                let raw = read_packed_sample(row, src_x, ihdr.bit_depth);
                let g = scale_subbyte_gray(raw, ihdr.bit_depth);
                if ch == 1 {
                    pixels[out_off] = g;
                } else {
                    let a = if trns_gray_key == Some(raw as u16) {
                        0
                    } else {
                        255
                    };
                    pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            (0, 16) => {
                let v16 = u16::from_be_bytes([row[src_x * 2], row[src_x * 2 + 1]]);
                let g = (v16 >> 8) as u8;
                if ch == 1 {
                    pixels[out_off] = g;
                } else {
                    let a = if trns_gray_key == Some(v16) { 0 } else { 255 };
                    pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
            (2, 8) => {
                let off = src_x * 3;
                let (r, g, b) = (row[off], row[off + 1], row[off + 2]);
                if ch == 3 {
                    pixels[out_off..out_off + 3].copy_from_slice(&[r, g, b]);
                } else {
                    let a = if trns_rgb_key == Some([r as u16, g as u16, b as u16]) {
                        0
                    } else {
                        255
                    };
                    pixels[out_off..out_off + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
            (2, 16) => {
                let off = src_x * 6;
                let r16 = u16::from_be_bytes([row[off], row[off + 1]]);
                let g16 = u16::from_be_bytes([row[off + 2], row[off + 3]]);
                let b16 = u16::from_be_bytes([row[off + 4], row[off + 5]]);
                let (r, g, b) = ((r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8);
                if ch == 3 {
                    pixels[out_off..out_off + 3].copy_from_slice(&[r, g, b]);
                } else {
                    let a = if trns_rgb_key == Some([r16, g16, b16]) {
                        0
                    } else {
                        255
                    };
                    pixels[out_off..out_off + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
            (3, bd) => {
                let idx = read_packed_sample(row, src_x, bd) as usize;
                let pal = palette.as_deref().unwrap_or(&[]);
                let [r, g, b] = *pal.get(idx).ok_or_else(|| {
                    CodecError::Png(format!("PNG palette index {idx} out of range"))
                })?;
                if ch == 3 {
                    pixels[out_off..out_off + 3].copy_from_slice(&[r, g, b]);
                } else {
                    let a = trns
                        .as_deref()
                        .and_then(|t| t.get(idx).copied())
                        .unwrap_or(255);
                    pixels[out_off..out_off + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
            (4, 8) => {
                let off = src_x * 2;
                let (g, a) = (row[off], row[off + 1]);
                pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
            }
            (4, 16) => {
                let off = src_x * 4;
                let g = row[off];
                let a = row[off + 2];
                pixels[out_off..out_off + 4].copy_from_slice(&[g, g, g, a]);
            }
            (6, 8) => {
                let off = src_x * 4;
                pixels[out_off..out_off + 4].copy_from_slice(&row[off..off + 4]);
            }
            (6, 16) => {
                let off = src_x * 8;
                pixels[out_off..out_off + 4].copy_from_slice(&[
                    row[off],
                    row[off + 2],
                    row[off + 4],
                    row[off + 6],
                ]);
            }
            _ => unreachable!(),
        }
        Ok(())
    };

    let mut fpos = 0usize;
    if ihdr.interlace == 0 {
        let row_bytes = (w * bpp_bits).div_ceil(8);
        let stride = 1 + row_bytes;
        for y in 0..h {
            let cur_start = fpos + 1;
            let cur_end = cur_start + row_bytes;
            let filter = filtered[fpos];
            if y == 0 {
                unfilter_scanline(filter, &mut filtered[cur_start..cur_end], &[], filter_bpp)?;
            } else {
                let prev_start = fpos - row_bytes;
                let (before, cur_and_after) = filtered.split_at_mut(cur_start);
                let prev = &before[prev_start..prev_start + row_bytes];
                unfilter_scanline(filter, &mut cur_and_after[..row_bytes], prev, filter_bpp)?;
            }
            let row = &filtered[cur_start..cur_end];
            if ihdr.color_type == 6 && ihdr.bit_depth == 8 && ch == 4 {
                pixels[y * w * 4..(y + 1) * w * 4].copy_from_slice(row);
            } else if ihdr.color_type == 2 && ihdr.bit_depth == 8 && ch == 3 {
                pixels[y * w * 3..(y + 1) * w * 3].copy_from_slice(row);
            } else if ihdr.color_type == 0 && ihdr.bit_depth == 8 && ch == 1 {
                pixels[y * w..(y + 1) * w].copy_from_slice(row);
            } else {
                for x in 0..w {
                    write_pixel(&mut pixels, x, y, row, x)?;
                }
            }
            fpos += stride;
        }
    } else {
        for pass in 0..7 {
            let x0 = ADAM7_X0[pass] as usize;
            let y0 = ADAM7_Y0[pass] as usize;
            let xstep = ADAM7_XSTEP[pass] as usize;
            let ystep = ADAM7_YSTEP[pass] as usize;
            if x0 >= w || y0 >= h {
                continue;
            }
            let pw = (w - x0).div_ceil(xstep);
            let ph = (h - y0).div_ceil(ystep);
            let row_bytes = (pw * bpp_bits).div_ceil(8);
            let stride = 1 + row_bytes;
            for py in 0..ph {
                let cur_start = fpos + 1;
                let cur_end = cur_start + row_bytes;
                let filter = filtered[fpos];
                if py == 0 {
                    unfilter_scanline(filter, &mut filtered[cur_start..cur_end], &[], filter_bpp)?;
                } else {
                    let prev_start = fpos - row_bytes;
                    let (before, cur_and_after) = filtered.split_at_mut(cur_start);
                    let prev = &before[prev_start..prev_start + row_bytes];
                    unfilter_scanline(filter, &mut cur_and_after[..row_bytes], prev, filter_bpp)?;
                }
                let row = &filtered[cur_start..cur_end];
                let dst_y = y0 + py * ystep;
                for px in 0..pw {
                    write_pixel(&mut pixels, x0 + px * xstep, dst_y, row, px)?;
                }
                fpos += stride;
            }
        }
    }

    Ok(DecodedImage {
        width: ihdr.width,
        height: ihdr.height,
        channels: out_channels,
        pixels,
    })
}

/// Convenience wrapper decoding any PNG into RGBA8 `(width, height, rgba_bytes)`.
pub fn decode_png_rgba(src: &[u8]) -> Result<(u32, u32, Vec<u8>), CodecError> {
    let img = decode_png_image(src)?;
    let rgba = match img.channels {
        4 => img.pixels,
        3 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for c in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        1 => {
            let mut out = Vec::with_capacity((img.width as usize) * (img.height as usize) * 4);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => unreachable!(),
    };
    Ok((img.width, img.height, rgba))
}

#[cfg(test)]
mod unfilter_tests {
    use super::*;

    fn ref_unfilter(filter: u8, row: &mut [u8], prev: &[u8], bpp: usize) {
        match filter {
            0 => {}
            1 => {
                for i in bpp..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bpp]);
                }
            }
            2 => {
                if !prev.is_empty() {
                    for i in 0..row.len() {
                        row[i] = row[i].wrapping_add(prev[i]);
                    }
                }
            }
            3 => {
                for i in 0..row.len() {
                    let a = if i >= bpp { row[i - bpp] as u16 } else { 0 };
                    let b = if !prev.is_empty() { prev[i] as u16 } else { 0 };
                    row[i] = row[i].wrapping_add(((a + b) >> 1) as u8);
                }
            }
            4 => {
                for i in 0..row.len() {
                    let a = if i >= bpp { row[i - bpp] } else { 0 };
                    let b = if !prev.is_empty() { prev[i] } else { 0 };
                    let c = if i >= bpp && !prev.is_empty() {
                        prev[i - bpp]
                    } else {
                        0
                    };
                    row[i] = row[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn simd_and_specialized_unfilter_match_reference() {
        let mut x = 0xDEAD_BEEFu32;
        for bpp in [1usize, 2, 3, 4, 6] {
            let len = 64 * bpp;
            let mut prev = vec![0u8; len];
            let mut base = vec![0u8; len];
            for i in 0..len {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                prev[i] = if i < 16 { [0, 1, 127, 128, 255][i % 5] } else { (x >> 24) as u8 };
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                base[i] = if i < 16 { [0, 255, 128, 127, 1][i % 5] } else { (x >> 24) as u8 };
            }
            for filter in 0..=4u8 {
                for p in [&[][..], &prev[..]] {
                    let mut got = base.clone();
                    let mut want = base.clone();
                    unfilter_scanline(filter, &mut got, p, bpp).unwrap();
                    ref_unfilter(filter, &mut want, p, bpp);
                    assert_eq!(got, want, "mismatch for filter={filter} bpp={bpp} has_prev={}", !p.is_empty());
                }
            }
        }
    }
}
