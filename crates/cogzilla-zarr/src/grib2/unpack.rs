//! Pure-Rust WMO GRIB2 Section 5/6/7 decoders (`5.0`, `5.2`, `5.3`, `5.41`, `5.42`, `5.40` -> `501`)
//! and Section 3 scan-mode normalization.

use crate::ZarrError;
use crate::codecs::SUPPORTED_CODECS;
use crate::grib2::parser::{
    MAX_GRIB2_GRID_POINTS, MAX_GRIB2_GROUPS, ScanMode, extract_submessage, parse_section3,
    read_i16_sm, read_signed_mag_be,
};

const AEC_DATA_PREPROCESS: u8 = 0x08;
const AEC_RESTRICTED: u8 = 0x10;
const AEC_PAD_RSI: u8 = 0x20;

/// MSB-first bit reader with strict bounds checking and no panics.
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn total_bits(&self) -> usize {
        self.data.len().saturating_mul(8)
    }

    fn align_to_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos = self.bit_pos.saturating_add(8 - rem);
        }
    }

    fn read_bit(&mut self, context: &str) -> Result<u8, ZarrError> {
        if self.bit_pos >= self.total_bits() {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: "unexpected end of GRIB2 Section 7 bitstream".into(),
            });
        }
        let byte = self.data[self.bit_pos >> 3];
        let bit = (byte >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Ok(bit)
    }

    fn read_bits_u64(&mut self, n: u8, context: &str) -> Result<u64, ZarrError> {
        if n == 0 {
            return Ok(0);
        }
        if n > 56 {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: format!("unsupported GRIB2 bit width {n} (> 56)"),
            });
        }
        let need = self.bit_pos.checked_add(n as usize).ok_or(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: "bitstream offset overflow".into(),
        })?;
        if need > self.total_bits() {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: format!(
                    "truncated GRIB2 bitstream: need bit {need}, have {}",
                    self.total_bits()
                ),
            });
        }
        let mut acc = 0u64;
        let mut rem = n as usize;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_in_byte = self.bit_pos & 7;
            let avail = 8 - bit_in_byte;
            let take = rem.min(avail);
            let shift = avail - take;
            let mask = (1u8.checked_shl(take as u32).unwrap_or(0)).wrapping_sub(1);
            let bits = (self.data[byte_idx] >> shift) & mask;
            acc = (acc << take) | u64::from(bits);
            self.bit_pos += take;
            rem -= take;
        }
        Ok(acc)
    }

    /// Read a Fundamental Sequence (unary `0^{z}1`) codeword, returning `z`.
    fn read_fs(&mut self, max_zeros: u32, context: &str) -> Result<u32, ZarrError> {
        let mut zeros = 0u32;
        loop {
            if self.read_bit(context)? == 1 {
                return Ok(zeros);
            }
            zeros += 1;
            if zeros > max_zeros {
                return Err(ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: context.to_string(),
                    detail: format!("CCSDS FS codeword exceeded {max_zeros} consecutive zeros"),
                });
            }
        }
    }
}

/// Unpack a single GRIB2 message (or specific `submessage_index`) into normalized row-major `+i`
/// `f32` samples matching `(Ni, Nj)`.
pub fn unpack_grib2_submessage(
    msg: &[u8],
    submessage_index: usize,
    expected_ni_nj: Option<(u32, u32)>,
    chunk_key: &str,
) -> Result<Vec<f32>, ZarrError> {
    let sub = extract_submessage(msg, submessage_index, chunk_key)?;
    let geom = parse_section3(sub.sec3, chunk_key)?;
    let (ni, nj) = geom.dimensions();
    if let Some((exp_ni, exp_nj)) = expected_ni_nj
        && (ni != exp_ni || nj != exp_nj)
    {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: chunk_key.to_string(),
            detail: format!(
                "GRIB2 grid dimensions {ni}x{nj} do not match expected {exp_ni}x{exp_nj}"
            ),
        });
    }
    let total_points = (ni as usize)
        .checked_mul(nj as usize)
        .filter(|&p| p <= MAX_GRIB2_GRID_POINTS)
        .ok_or(ZarrError::CapExceeded {
            kind: "grib2_grid_points",
            computed: usize::MAX,
            cap: MAX_GRIB2_GRID_POINTS,
        })?;

    let sec5 = sub.sec5;
    if sec5.len() < 11 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: chunk_key.to_string(),
            detail: format!("truncated GRIB2 Section 5 ({} < 11 bytes)", sec5.len()),
        });
    }
    let n_packed = u32::from_be_bytes(sec5[5..9].try_into().unwrap()) as usize;
    if n_packed > total_points {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: chunk_key.to_string(),
            detail: format!(
                "Section 5 n_packed_points {n_packed} exceeds grid points {total_points}"
            ),
        });
    }
    let template = u16::from_be_bytes([sec5[9], sec5[10]]);
    if template == 40 {
        return Err(ZarrError::UnsupportedCodec {
            codec: "grib2:template_5.40_jpeg2000".into(),
            chunk_key: chunk_key.to_string(),
            supported: SUPPORTED_CODECS,
        });
    }

    if sec5.len() < 21 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: chunk_key.to_string(),
            detail: format!("truncated GRIB2 Section 5 template 5.{template} ({} < 21 bytes)", sec5.len()),
        });
    }
    let r_val = f32::from_be_bytes(sec5[11..15].try_into().unwrap()) as f64;
    let e_scale = read_i16_sm(&sec5[15..17]);
    let d_scale = read_i16_sm(&sec5[17..19]);
    let bits_per_value = sec5[19];
    let s7_payload = &sub.sec7[5..];

    let unpacked: Vec<Option<i64>> = match template {
        0 => unpack_simple_5_0(s7_payload, n_packed, bits_per_value, chunk_key)?,
        2 => unpack_complex_5_2(sec5, s7_payload, n_packed, bits_per_value, chunk_key)?,
        3 => unpack_complex_spatial_5_3(sec5, s7_payload, n_packed, bits_per_value, chunk_key)?,
        41 => unpack_png_5_41(s7_payload, n_packed, bits_per_value, chunk_key)?,
        42 => unpack_ccsds_5_42(sec5, s7_payload, n_packed, bits_per_value, chunk_key)?,
        other => {
            return Err(ZarrError::UnsupportedCodec {
                codec: format!("grib2:template_5.{other}"),
                chunk_key: chunk_key.to_string(),
                supported: SUPPORTED_CODECS,
            });
        }
    };

    if unpacked.len() != n_packed {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: chunk_key.to_string(),
            detail: format!(
                "unpacked {} samples, expected n_packed_points={n_packed}",
                unpacked.len()
            ),
        });
    }

    let bin_scale = 2.0_f64.powi(e_scale);
    let dec_scale = 10.0_f64.powi(-d_scale);
    let scale_sample = |opt: Option<i64>| -> f32 {
        match opt {
            Some(x) => ((r_val + (x as f64) * bin_scale) * dec_scale) as f32,
            None => f32::NAN,
        }
    };

    // Expand Section 6 bitmap (`MSB-first`: bit `k` = `bm[k >> 3] & (0x80 >> (k & 7))`).
    let raw_grid = if let Some(bitmap) = sub.active_bitmap {
        let need_bytes = total_points.div_ceil(8);
        if bitmap.len() < need_bytes {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: chunk_key.to_string(),
                detail: format!(
                    "truncated Section 6 bitmap: got {} bytes, need {need_bytes} for {total_points} points",
                    bitmap.len()
                ),
            });
        }
        let mut grid = Vec::with_capacity(total_points);
        let mut packed_iter = unpacked.into_iter();
        for k in 0..total_points {
            let present = (bitmap[k >> 3] & (0x80 >> (k & 7))) != 0;
            if present {
                let sample = packed_iter.next().ok_or_else(|| ZarrError::Codec {
                    codec: "grib2".into(),
                    chunk_key: chunk_key.to_string(),
                    detail: "Section 6 bitmap set bits exceed Section 5 n_packed_points".into(),
                })?;
                grid.push(scale_sample(sample));
            } else {
                grid.push(f32::NAN);
            }
        }
        if packed_iter.next().is_some() {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: chunk_key.to_string(),
                detail: "Section 6 bitmap set bits fewer than Section 5 n_packed_points".into(),
            });
        }
        grid
    } else {
        if n_packed != total_points {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: chunk_key.to_string(),
                detail: format!(
                    "no Section 6 bitmap present, but n_packed_points {n_packed} != grid size {total_points}"
                ),
            });
        }
        unpacked.into_iter().map(scale_sample).collect()
    };

    Ok(normalize_scan_order(raw_grid, ni as usize, nj as usize, geom.scan_mode()))
}

fn normalize_scan_order(raw: Vec<f32>, ni: usize, nj: usize, scan: ScanMode) -> Vec<f32> {
    if !scan.i_neg && !scan.col_major && !scan.boustrophedonic {
        return raw;
    }
    let mut out = vec![f32::NAN; raw.len()];
    if !scan.col_major {
        for r in 0..nj {
            let row_rev = scan.i_neg ^ (scan.boustrophedonic && (r & 1 == 1));
            let row_off = r * ni;
            if !row_rev {
                out[row_off..row_off + ni].copy_from_slice(&raw[row_off..row_off + ni]);
            } else {
                for c in 0..ni {
                    out[row_off + (ni - 1 - c)] = raw[row_off + c];
                }
            }
        }
    } else {
        for c in 0..ni {
            let col_rev = scan.boustrophedonic && (c & 1 == 1);
            let out_c = if scan.i_neg { ni - 1 - c } else { c };
            for r in 0..nj {
                let out_r = if col_rev { nj - 1 - r } else { r };
                out[out_r * ni + out_c] = raw[c * nj + r];
            }
        }
    }
    out
}

fn unpack_simple_5_0(
    s7_payload: &[u8],
    n_packed: usize,
    bits_per_value: u8,
    context: &str,
) -> Result<Vec<Option<i64>>, ZarrError> {
    if n_packed == 0 {
        return Ok(Vec::new());
    }
    if bits_per_value == 0 {
        return Ok(vec![Some(0); n_packed]);
    }
    let mut br = BitReader::new(s7_payload);
    let mut out = Vec::with_capacity(n_packed);
    for _ in 0..n_packed {
        out.push(Some(br.read_bits_u64(bits_per_value, context)? as i64));
    }
    Ok(out)
}

fn unpack_complex_5_2(
    sec5: &[u8],
    s7_payload: &[u8],
    n_packed: usize,
    bits_per_value: u8,
    context: &str,
) -> Result<Vec<Option<i64>>, ZarrError> {
    if sec5.len() < 47 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("truncated Template 5.2 Section 5 ({} < 47 bytes)", sec5.len()),
        });
    }
    unpack_complex_body(sec5, s7_payload, n_packed, bits_per_value, context)
}

fn unpack_complex_body(
    sec5: &[u8],
    s7_payload: &[u8],
    n_packed: usize,
    bits_per_value: u8,
    context: &str,
) -> Result<Vec<Option<i64>>, ZarrError> {
    if n_packed == 0 {
        return Ok(Vec::new());
    }
    let missing_mgmt = sec5[22];
    if missing_mgmt > 2 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("unsupported Template 5.2/5.3 missing_value_mgmt={missing_mgmt}"),
        });
    }
    let ng = u32::from_be_bytes(sec5[31..35].try_into().unwrap()) as usize;
    if ng > MAX_GRIB2_GROUPS {
        return Err(ZarrError::CapExceeded {
            kind: "grib2_complex_groups",
            computed: ng,
            cap: MAX_GRIB2_GROUPS,
        });
    }
    if ng == 0 {
        return if bits_per_value == 0 {
            Ok(vec![Some(0); n_packed])
        } else {
            Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: "Template 5.2/5.3 has NG=0 groups for non-empty field".into(),
            })
        };
    }

    let ref_group_width = u32::from(sec5[35]);
    let bits_group_width = sec5[36];
    let ref_group_length = u64::from(u32::from_be_bytes(sec5[37..41].try_into().unwrap()));
    let len_inc = u64::from(sec5[41]);
    let true_last_group_length = u64::from(u32::from_be_bytes(sec5[42..46].try_into().unwrap()));
    let bits_scaled_group_length = sec5[46];

    let mut br = BitReader::new(s7_payload);

    let mut group_refs = Vec::with_capacity(ng);
    for _ in 0..ng {
        group_refs.push(br.read_bits_u64(bits_per_value, context)?);
    }
    br.align_to_byte();

    let mut group_widths = Vec::with_capacity(ng);
    for _ in 0..ng {
        let w = ref_group_width + br.read_bits_u64(bits_group_width, context)? as u32;
        if w > 56 {
            return Err(ZarrError::Codec {
                codec: "grib2".into(),
                chunk_key: context.to_string(),
                detail: format!("Template 5.2/5.3 group width {w} exceeds 56 bits"),
            });
        }
        group_widths.push(w as u8);
    }
    br.align_to_byte();

    let mut group_lengths = Vec::with_capacity(ng);
    let mut total_group_pts = 0usize;
    for j in 0..ng {
        let stored = br.read_bits_u64(bits_scaled_group_length, context)?;
        let len = if j + 1 == ng {
            true_last_group_length
        } else {
            ref_group_length.saturating_add(len_inc.saturating_mul(stored))
        };
        let len_usize = usize::try_from(len).map_err(|_| ZarrError::CapExceeded {
            kind: "grib2_grid_points",
            computed: usize::MAX,
            cap: MAX_GRIB2_GRID_POINTS,
        })?;
        total_group_pts = total_group_pts
            .checked_add(len_usize)
            .filter(|&p| p <= MAX_GRIB2_GRID_POINTS)
            .ok_or(ZarrError::CapExceeded {
                kind: "grib2_grid_points",
                computed: usize::MAX,
                cap: MAX_GRIB2_GRID_POINTS,
            })?;
        group_lengths.push(len_usize);
    }
    br.align_to_byte();

    if total_group_pts != n_packed {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!(
                "Template 5.2/5.3 group length sum {total_group_pts} != n_packed_points {n_packed}"
            ),
        });
    }

    let ref_all_ones = if bits_per_value > 0 {
        (1u64 << bits_per_value) - 1
    } else {
        0
    };
    let mut out = Vec::with_capacity(n_packed);
    for j in 0..ng {
        let g_ref = group_refs[j];
        let w = group_widths[j];
        let len = group_lengths[j];
        if w == 0 {
            let is_missing = bits_per_value > 0
                && ((missing_mgmt >= 1 && g_ref == ref_all_ones)
                    || (missing_mgmt == 2 && g_ref == ref_all_ones - 1));
            let sample = (!is_missing).then_some(g_ref as i64);
            out.extend(std::iter::repeat_n(sample, len));
        } else {
            let val_all_ones = (1u64 << w) - 1;
            for _ in 0..len {
                let v = br.read_bits_u64(w, context)?;
                let is_missing = (missing_mgmt >= 1 && v == val_all_ones)
                    || (missing_mgmt == 2 && v == val_all_ones - 1);
                if is_missing {
                    out.push(None);
                } else {
                    out.push(Some((g_ref + v) as i64));
                }
            }
        }
    }
    Ok(out)
}

fn unpack_complex_spatial_5_3(
    sec5: &[u8],
    s7_payload: &[u8],
    n_packed: usize,
    bits_per_value: u8,
    context: &str,
) -> Result<Vec<Option<i64>>, ZarrError> {
    if sec5.len() < 49 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("truncated Template 5.3 Section 5 ({} < 49 bytes)", sec5.len()),
        });
    }
    if n_packed == 0 {
        return Ok(Vec::new());
    }
    let order = sec5[47];
    if order != 1 && order != 2 {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("unsupported Template 5.3 spatial differencing order {order}"),
        });
    }
    let nb = sec5[48] as usize;
    if !(1..=4).contains(&nb) {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!("invalid Template 5.3 order_diff_octets {nb} (expected 1..=4)"),
        });
    }
    let header_bytes = (order as usize + 1) * nb;
    if s7_payload.len() < header_bytes {
        return Err(ZarrError::Codec {
            codec: "grib2".into(),
            chunk_key: context.to_string(),
            detail: format!(
                "truncated Template 5.3 spatial differencing descriptors ({} < {header_bytes} bytes)",
                s7_payload.len()
            ),
        });
    }

    let read_unsigned = |bytes: &[u8]| -> i64 {
        let mut v = 0u64;
        for &b in bytes {
            v = (v << 8) | u64::from(b);
        }
        v as i64
    };
    let x1 = read_unsigned(&s7_payload[0..nb]);
    let (x2, g_min) = if order == 2 {
        (
            read_unsigned(&s7_payload[nb..2 * nb]),
            read_signed_mag_be(&s7_payload[2 * nb..3 * nb]),
        )
    } else {
        (0, read_signed_mag_be(&s7_payload[nb..2 * nb]))
    };

    let mut samples = unpack_complex_body(
        sec5,
        &s7_payload[header_bytes..],
        n_packed,
        bits_per_value,
        context,
    )?;

    // Reconstruct spatial differences strictly over non-missing samples (`Some(...)`).
    let mut non_missing_idx = 0usize;
    let mut prev1 = 0i64;
    let mut prev2 = 0i64;
    for slot in &mut samples {
        let Some(h) = *slot else {
            continue;
        };
        if non_missing_idx == 0 {
            *slot = Some(x1);
            prev1 = x1;
        } else if order == 2 && non_missing_idx == 1 {
            *slot = Some(x2);
            prev2 = prev1;
            prev1 = x2;
        } else if order == 1 {
            let val = prev1.wrapping_add(h.wrapping_add(g_min));
            *slot = Some(val);
            prev1 = val;
        } else {
            let val = prev1
                .wrapping_mul(2)
                .wrapping_sub(prev2)
                .wrapping_add(h.wrapping_add(g_min));
            *slot = Some(val);
            prev2 = prev1;
            prev1 = val;
        }
        non_missing_idx += 1;
    }

    Ok(samples)
}

fn unpack_png_5_41(
    s7_payload: &[u8],
    n_packed: usize,
    bits_per_value: u8,
    context: &str,
) -> Result<Vec<Option<i64>>, ZarrError> {
    if n_packed == 0 {
        return Ok(Vec::new());
    }
    if bits_per_value == 0 {
        return Ok(vec![Some(0); n_packed]);
    }
    let raw = cogzilla_codec::decode_png_raw_samples(s7_payload).map_err(|e| ZarrError::Codec {
        codec: "grib2:template_5.41_png".into(),
        chunk_key: context.to_string(),
        detail: e.to_string(),
    })?;
    let w = raw.width as usize;
    let h = raw.height as usize;
    let total_px = w.saturating_mul(h);
    if total_px < n_packed {
        return Err(ZarrError::Codec {
            codec: "grib2:template_5.41_png".into(),
            chunk_key: context.to_string(),
            detail: format!("PNG pixel count {total_px} < n_packed_points {n_packed}"),
        });
    }

    let mut out = Vec::with_capacity(n_packed);
    match (raw.color_type, raw.bit_depth) {
        (0, 1 | 2 | 4) => {
            let bd = raw.bit_depth as usize;
            let row_bytes = (w * bd).div_ceil(8);
            for y in 0..h {
                let row = &raw.data[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..w {
                    if out.len() == n_packed {
                        break;
                    }
                    let val = match raw.bit_depth {
                        1 => (row[x >> 3] >> (7 - (x & 7))) & 1,
                        2 => (row[x >> 2] >> (6 - ((x & 3) << 1))) & 3,
                        4 => (row[x >> 1] >> (4 - ((x & 1) << 2))) & 0x0F,
                        _ => unreachable!(),
                    };
                    out.push(Some(i64::from(val)));
                }
            }
        }
        (0, 8) => {
            for &b in raw.data.iter().take(n_packed) {
                out.push(Some(i64::from(b)));
            }
        }
        (0, 16) => {
            for px in raw.data.chunks_exact(2).take(n_packed) {
                out.push(Some(i64::from(u16::from_be_bytes([px[0], px[1]]))));
            }
        }
        (2, 8) => {
            for px in raw.data.chunks_exact(3).take(n_packed) {
                let v = (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]);
                out.push(Some(i64::from(v)));
            }
        }
        (6, 8) => {
            for px in raw.data.chunks_exact(4).take(n_packed) {
                let v = u32::from_be_bytes([px[0], px[1], px[2], px[3]]);
                out.push(Some(i64::from(v)));
            }
        }
        (ct, bd) => {
            return Err(ZarrError::Codec {
                codec: "grib2:template_5.41_png".into(),
                chunk_key: context.to_string(),
                detail: format!("unsupported PNG color_type={ct} bit_depth={bd} in Template 5.41"),
            });
        }
    }
    Ok(out)
}

/// Decode CCSDS 121.0-B-2 / AEC bitstream (WMO GRIB2 Template 5.42).
fn unpack_ccsds_5_42(
    sec5: &[u8],
    s7_payload: &[u8],
    n_packed: usize,
    bits_per_value: u8,
    context: &str,
) -> Result<Vec<Option<i64>>, ZarrError> {
    if sec5.len() < 25 {
        return Err(ZarrError::Codec {
            codec: "grib2:template_5.42_ccsds".into(),
            chunk_key: context.to_string(),
            detail: format!("truncated Template 5.42 Section 5 ({} < 25 bytes)", sec5.len()),
        });
    }
    if n_packed == 0 {
        return Ok(Vec::new());
    }
    if bits_per_value == 0 {
        return Ok(vec![Some(0); n_packed]);
    }
    if bits_per_value > 32 {
        return Err(ZarrError::Codec {
            codec: "grib2:template_5.42_ccsds".into(),
            chunk_key: context.to_string(),
            detail: format!("unsupported CCSDS bits_per_value {bits_per_value} (> 32)"),
        });
    }

    let flags = sec5[21];
    let block_size = usize::from(sec5[22]).max(1);
    let rsi = usize::from(u16::from_be_bytes([sec5[23], sec5[24]])).max(1);
    let preprocess = (flags & AEC_DATA_PREPROCESS) != 0;
    let restricted = (flags & AEC_RESTRICTED) != 0 && bits_per_value <= 4;
    let pad_rsi = (flags & AEC_PAD_RSI) != 0;

    let id_len: u8 = if restricted {
        if bits_per_value == 1 { 1 } else { 2 }
    } else if bits_per_value <= 8 {
        3
    } else if bits_per_value <= 16 {
        4
    } else {
        5
    };
    let no_comp_id = (1u64 << id_len) - 1;
    let x_max = (1u64 << bits_per_value) - 1;

    let mut br = BitReader::new(s7_payload);
    let mut out: Vec<Option<i64>> = Vec::with_capacity(n_packed);
    let mut block_in_rsi = 0usize;
    let mut prev_sample = 0u64;

    while out.len() < n_packed {
        let is_rsi_start = block_in_rsi == 0;
        let id = br.read_bits_u64(id_len, context)?;

        if id == no_comp_id {
            // Uncompressed block: raw n-bit samples (not differences).
            for _ in 0..block_size {
                let val = br.read_bits_u64(bits_per_value, context)?;
                prev_sample = val;
                if out.len() < n_packed {
                    out.push(Some(val as i64));
                }
            }
            block_in_rsi += 1;
        } else if id == 0 {
            let sub_bit = br.read_bit(context)?;
            if sub_bit == 0 {
                // Zero-Block: FS run length (`z = 0..3` -> z+1, `z = 4` -> ROS, `z >= 5` -> z).
                let fs = br.read_fs(64, context)?;
                let run_blocks = if fs < 4 {
                    (fs + 1) as usize
                } else if fs == 4 {
                    rsi - block_in_rsi
                } else {
                    fs as usize
                }
                .min(rsi - block_in_rsi);
                if is_rsi_start && preprocess {
                    prev_sample = br.read_bits_u64(bits_per_value, context)?;
                } else if !preprocess {
                    prev_sample = 0;
                }
                let emit = (run_blocks * block_size).min(n_packed - out.len());
                let fill_val = if preprocess { prev_sample as i64 } else { 0 };
                out.extend(std::iter::repeat_n(Some(fill_val), emit));
                block_in_rsi += run_blocks;
            } else {
                // Second-Extension (SE) block: pairs encoded via Cantor pairing.
                if is_rsi_start && preprocess {
                    prev_sample = br.read_bits_u64(bits_per_value, context)?;
                    if out.len() < n_packed {
                        out.push(Some(prev_sample as i64));
                    }
                }
                let n_pairs = block_size.div_ceil(2);
                let mut block_deltas = Vec::with_capacity(n_pairs * 2);
                for _ in 0..n_pairs {
                    let gamma = br.read_fs(65_536, context)? as u64;
                    let (a, b) = invert_cantor_pair(gamma);
                    block_deltas.push(a);
                    block_deltas.push(b);
                }
                let start_idx = usize::from(is_rsi_start && preprocess);
                for &delta in block_deltas.iter().take(block_size).skip(start_idx) {
                    let val = if preprocess {
                        prev_sample = ccsds_unmap_sample(prev_sample, delta, x_max);
                        prev_sample
                    } else {
                        delta
                    };
                    if out.len() < n_packed {
                        out.push(Some(val as i64));
                    }
                }
                block_in_rsi += 1;
            }
        } else {
            // Split-Sample block: k = id - 1.
            let k = (id - 1) as u8;
            if k >= bits_per_value {
                return Err(ZarrError::Codec {
                    codec: "grib2:template_5.42_ccsds".into(),
                    chunk_key: context.to_string(),
                    detail: format!(
                        "CCSDS split-sample k={k} invalid for bits_per_value={bits_per_value}"
                    ),
                });
            }
            let diff_count = if is_rsi_start && preprocess {
                prev_sample = br.read_bits_u64(bits_per_value, context)?;
                if out.len() < n_packed {
                    out.push(Some(prev_sample as i64));
                }
                block_size - 1
            } else {
                block_size
            };
            let mut qs = Vec::with_capacity(diff_count);
            for _ in 0..diff_count {
                qs.push(u64::from(br.read_fs(65_536, context)?));
            }
            for q in qs {
                let r = br.read_bits_u64(k, context)?;
                let delta = (q << k) | r;
                let val = if preprocess {
                    prev_sample = ccsds_unmap_sample(prev_sample, delta, x_max);
                    prev_sample
                } else {
                    delta
                };
                if out.len() < n_packed {
                    out.push(Some(val as i64));
                }
            }
            block_in_rsi += 1;
        }

        if block_in_rsi >= rsi {
            block_in_rsi = 0;
            if pad_rsi {
                br.align_to_byte();
            }
        }
    }

    Ok(out)
}

#[inline]
fn invert_cantor_pair(gamma: u64) -> (u64, u64) {
    let mut s = (((8.0 * (gamma as f64) + 1.0).sqrt() - 1.0) * 0.5).floor() as u64;
    while (s + 1).saturating_mul(s + 2) / 2 <= gamma {
        s += 1;
    }
    while s.saturating_mul(s + 1) / 2 > gamma {
        s -= 1;
    }
    let b = gamma - s * (s + 1) / 2;
    let a = s - b;
    (a, b)
}

#[inline]
fn ccsds_unmap_sample(prev: u64, delta: u64, x_max: u64) -> u64 {
    let theta = prev.min(x_max.saturating_sub(prev));
    let two_theta = theta.saturating_mul(2);
    if delta <= two_theta {
        if (delta & 1) == 0 {
            prev.saturating_add(delta >> 1)
        } else {
            prev.saturating_sub((delta + 1) >> 1)
        }
    } else if theta == prev {
        prev.saturating_add(delta.saturating_sub(theta))
    } else {
        prev.saturating_sub(delta.saturating_sub(theta))
    }
}
