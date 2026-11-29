//! Pure-Rust zero-dependency SafeTensors & POSIX UStar WebDataset serializers (#802).

use bytes::{BufMut, Bytes, BytesMut};

/// Two consecutive 512-byte zero blocks terminating a POSIX UStar tar archive.
pub const USTAR_EOF_BYTES: [u8; 1024] = [0u8; 1024];

/// Return the mandatory 1024-byte zero EOF trailer for a cleanly completed `.tar` stream.
#[inline]
pub fn ustar_eof_trailer() -> Bytes {
    Bytes::from_static(&USTAR_EOF_BYTES)
}

/// Compute a `[H, W]` `u8` validity mask (`1` where at least one band pixel is finite, `0` where
/// all bands are non-finite / nodata) and the nodata percentage (`0.0..=100.0`) from planar
/// little-endian `(C, H, W)` `f32` bytes.
pub fn compute_valid_mask_and_nodata_pct(
    raw_f32: &[u8],
    bands: usize,
    height: u32,
    width: u32,
) -> (Vec<u8>, f64) {
    let n_px = (height as usize).saturating_mul(width as usize);
    if n_px == 0 {
        return (Vec::new(), 100.0);
    }
    let plane_bytes = n_px.saturating_mul(4);
    let mut mask = vec![0u8; n_px];
    let mut nodata_px = 0usize;
    for px in 0..n_px {
        let px_off = px * 4;
        let mut any_valid = false;
        for b in 0..bands {
            let off = b * plane_bytes + px_off;
            if off + 4 <= raw_f32.len() {
                let v = f32::from_le_bytes([
                    raw_f32[off],
                    raw_f32[off + 1],
                    raw_f32[off + 2],
                    raw_f32[off + 3],
                ]);
                if v.is_finite() {
                    any_valid = true;
                    break;
                }
            }
        }
        if any_valid {
            mask[px] = 1;
        } else {
            nodata_px += 1;
        }
    }
    let nodata_pct = (nodata_px as f64 / n_px as f64) * 100.0;
    (mask, nodata_pct)
}

/// Compute the percentage (`0.0..=100.0`) of pixels where all requested bands are non-finite.
pub fn compute_nodata_pct(raw_f32: &[u8], bands: usize, height: u32, width: u32) -> f64 {
    let n_px = (height as usize).saturating_mul(width as usize);
    if n_px == 0 {
        return 100.0;
    }
    let plane_bytes = n_px.saturating_mul(4);
    let mut nodata_px = 0usize;
    for px in 0..n_px {
        let px_off = px * 4;
        let mut any_valid = false;
        for b in 0..bands {
            let off = b * plane_bytes + px_off;
            if off + 4 <= raw_f32.len() {
                let v = f32::from_le_bytes([
                    raw_f32[off],
                    raw_f32[off + 1],
                    raw_f32[off + 2],
                    raw_f32[off + 3],
                ]);
                if v.is_finite() {
                    any_valid = true;
                    break;
                }
            }
        }
        if !any_valid {
            nodata_px += 1;
        }
    }
    (nodata_px as f64 / n_px as f64) * 100.0
}

/// Encode planar `(C, H, W)` little-endian `f32` bytes into SafeTensors wire format:
/// `[u64_le header_len][JSON header padded with 0x20 to 8B]["data" F32 (C,H,W)][optional "valid_mask" U8 (H,W)]`.
pub fn encode_safetensors_f32(
    raw_f32: &[u8],
    bands: usize,
    height: u32,
    width: u32,
    return_mask: bool,
) -> Bytes {
    let n_px = (height as usize).saturating_mul(width as usize);
    let data_bytes = bands.saturating_mul(n_px).saturating_mul(4);
    let mut header_map = serde_json::Map::new();
    header_map.insert(
        "data".into(),
        serde_json::json!({
            "dtype": "F32",
            "shape": [bands, height, width],
            "data_offsets": [0, data_bytes],
        }),
    );
    let mask_vec = if return_mask {
        let (mask, _) = compute_valid_mask_and_nodata_pct(raw_f32, bands, height, width);
        header_map.insert(
            "valid_mask".into(),
            serde_json::json!({
                "dtype": "U8",
                "shape": [height, width],
                "data_offsets": [data_bytes, data_bytes + n_px],
            }),
        );
        Some(mask)
    } else {
        None
    };

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .expect("SafeTensors JSON header serialization cannot fail");
    let hdr_pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + hdr_pad, b' ');
    let header_len = header_bytes.len() as u64;

    let mask_len = mask_vec.as_ref().map_or(0, Vec::len);
    let mut out = BytesMut::with_capacity(8 + header_bytes.len() + data_bytes + mask_len);
    out.put_slice(&header_len.to_le_bytes());
    out.put_slice(&header_bytes);
    let copy_len = raw_f32.len().min(data_bytes);
    out.put_slice(&raw_f32[..copy_len]);
    if copy_len < data_bytes {
        out.put_bytes(0, data_bytes - copy_len);
    }
    if let Some(mask) = mask_vec {
        out.put_slice(&mask);
    }
    out.freeze()
}

/// Build a strict 512-byte POSIX.1-1988 UStar header for a regular file (`typeflag = b'0'`).
pub fn encode_ustar_header(name: &str, size: u64, mtime: u64) -> Result<[u8; 512], &'static str> {
    if name.is_empty() || name.len() > 99 || !name.is_ascii() {
        return Err("UStar entry name must be 1..=99 ASCII bytes");
    }
    if size > 0o777_7777_7777 {
        return Err("UStar entry size exceeds 8 GiB octal limit");
    }
    let mut hdr = [0u8; 512];
    hdr[..name.len()].copy_from_slice(name.as_bytes());
    hdr[100..108].copy_from_slice(b"0000644\0");
    hdr[108..116].copy_from_slice(b"0000000\0");
    hdr[116..124].copy_from_slice(b"0000000\0");
    let size_oct = format!("{size:011o}\0");
    hdr[124..136].copy_from_slice(size_oct.as_bytes());
    let mtime_oct = format!("{mtime:011o}\0");
    hdr[136..148].copy_from_slice(mtime_oct.as_bytes());
    hdr[148..156].fill(b' ');
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");

    let sum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
    let chksum = format!("{sum:06o}\0 ");
    hdr[148..156].copy_from_slice(chksum.as_bytes());
    Ok(hdr)
}

/// Append one UStar regular-file entry (`512`-byte header + payload + zero-pad to 512-byte boundary).
pub fn write_ustar_entry(
    out: &mut BytesMut,
    name: &str,
    payload: &[u8],
    mtime: u64,
) -> Result<(), &'static str> {
    let hdr = encode_ustar_header(name, payload.len() as u64, mtime)?;
    let pad = (512 - (payload.len() % 512)) % 512;
    out.reserve(512 + payload.len() + pad);
    out.put_slice(&hdr);
    out.put_slice(payload);
    if pad > 0 {
        out.put_bytes(0, pad);
    }
    Ok(())
}

/// Serialize one `(tensor, metadata.json)` WebDataset sample pair as two 512-byte-aligned UStar entries.
pub fn encode_ustar_sample_pair(
    tensor_name: &str,
    tensor_payload: &[u8],
    json_name: &str,
    json_payload: &[u8],
    mtime: u64,
) -> Result<Bytes, &'static str> {
    let t_pad = (512 - (tensor_payload.len() % 512)) % 512;
    let j_pad = (512 - (json_payload.len() % 512)) % 512;
    let mut out =
        BytesMut::with_capacity(1024 + tensor_payload.len() + t_pad + json_payload.len() + j_pad);
    write_ustar_entry(&mut out, tensor_name, tensor_payload, mtime)?;
    write_ustar_entry(&mut out, json_name, json_payload, mtime)?;
    Ok(out.freeze())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_encodes_aligned_header_contiguous_offsets_and_valid_mask() {
        // 2 bands x 2x2: pixel 0 valid in b0, pixel 1 NaN in both, pixel 2 valid in b1, pixel 3 NaN in both
        let vals = [
            1.5f32, f32::NAN, f32::NAN, f32::NAN, // b0
            f32::NAN, f32::NAN, -2.25f32, f32::NAN, // b1
        ];
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }

        let st = encode_safetensors_f32(&raw, 2, 2, 2, true);
        let hdr_len = u64::from_le_bytes(st[0..8].try_into().unwrap()) as usize;
        assert_eq!(hdr_len % 8, 0, "SafeTensors header length must be 8-byte aligned");
        let hdr_str = std::str::from_utf8(&st[8..8 + hdr_len]).unwrap();
        let hdr: serde_json::Value = serde_json::from_str(hdr_str.trim_end()).unwrap();
        assert_eq!(hdr["data"]["dtype"], "F32");
        assert_eq!(hdr["data"]["shape"], serde_json::json!([2, 2, 2]));
        assert_eq!(hdr["data"]["data_offsets"], serde_json::json!([0, 32]));
        assert_eq!(hdr["valid_mask"]["dtype"], "U8");
        assert_eq!(hdr["valid_mask"]["shape"], serde_json::json!([2, 2]));
        assert_eq!(hdr["valid_mask"]["data_offsets"], serde_json::json!([32, 36]));
        assert_eq!(st.len(), 8 + hdr_len + 32 + 4);
        assert_eq!(&st[8 + hdr_len + 32..], &[1u8, 0u8, 1u8, 0u8]);

        // Without mask
        let st_nomask = encode_safetensors_f32(&raw, 2, 2, 2, false);
        let hdr_len2 = u64::from_le_bytes(st_nomask[0..8].try_into().unwrap()) as usize;
        assert_eq!(hdr_len2 % 8, 0);
        let hdr2: serde_json::Value =
            serde_json::from_slice(&st_nomask[8..8 + hdr_len2]).unwrap();
        assert!(hdr2.get("valid_mask").is_none());
        assert_eq!(st_nomask.len(), 8 + hdr_len2 + 32);

        let nodata_pct = compute_nodata_pct(&raw, 2, 2, 2);
        assert!((nodata_pct - 50.0).abs() < 1e-9);
    }

    #[test]
    fn ustar_headers_checksums_padding_and_eof_trailer_are_strict() {
        let payload_a = vec![42u8; 700]; // needs 324 zero bytes padding to 1024
        let payload_b = br#"{"index":42}"#;
        let pair = encode_ustar_sample_pair("000042.safetensors", &payload_a, "000042.json", payload_b, 0)
            .unwrap();
        let mut archive = Vec::new();
        archive.extend_from_slice(&pair);
        archive.extend_from_slice(&ustar_eof_trailer());

        // Total size: 512 + 1024 + 512 + 512 + 1024 = 3584 bytes (exact multiple of 512)
        assert_eq!(archive.len(), 3584);
        assert_eq!(&archive[archive.len() - 1024..], &[0u8; 1024]);

        // Verify header 1 checksum & fields
        let h1 = &archive[0..512];
        assert!(h1.starts_with(b"000042.safetensors\0"));
        assert_eq!(&h1[257..265], b"ustar\x0000");
        assert_eq!(h1[156], b'0');
        let stored_sum = std::str::from_utf8(&h1[148..154]).unwrap();
        let parsed_sum = u32::from_str_radix(stored_sum, 8).unwrap();
        let mut chk_buf = [0u8; 512];
        chk_buf.copy_from_slice(h1);
        chk_buf[148..156].fill(b' ');
        let computed_sum: u32 = chk_buf.iter().map(|&b| u32::from(b)).sum();
        assert_eq!(parsed_sum, computed_sum);

        // Verify header 2 starts right at offset 512 + 1024 = 1536
        let h2 = &archive[1536..2048];
        assert!(h2.starts_with(b"000042.json\0"));
        assert_eq!(&archive[2048..2048 + payload_b.len()], payload_b);
    }
}
