use super::*;
use zune_jpeg::zune_core::bytestream::ZCursor;
#[test]
fn gpu_jpeg_encodes_valid_jfif_with_high_psnr() {
    let Some(ctx) = crate::context::test_gpu_context("gpu_jpeg_encodes_valid_jfif_with_high_psnr")
    else {
        return;
    };
    let mut enc = GpuJpegEncoder::new(&ctx);
    for &(w, h, q) in &[
        (256u32, 256u32, 85u8),
        (333, 217, 90),
        (512, 512, 85),
        (2048, 1024, 85),
    ] {
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (128.0 + 100.0 * (x as f32 * 0.04).sin()) as u8;
                let g = (128.0 + 90.0 * (y as f32 * 0.05).cos()) as u8;
                let b = (128.0 + 80.0 * ((x + y) as f32 * 0.03).sin()) as u8;
                let a = if x < 16 && y < 16 { 0 } else { 255 };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
        let jpg = enc.encode_rgba8(&rgba, w, h, q).expect("gpu jpeg encode");
        assert!(
            jpg.starts_with(&[0xff, 0xd8, 0xff, 0xe0]),
            "missing JFIF SOI/APP0"
        );
        assert!(jpg.ends_with(&[0xff, 0xd9]), "missing EOI");

        // Decode with zune-jpeg and verify PSNR against alpha-stripped RGB.
        let mut dec = zune_jpeg::JpegDecoder::new(ZCursor::new(&jpg));
        let decoded = dec.decode().expect("zune-jpeg decode of GPU JFIF");
        let info = dec.info().expect("jpeg info");
        assert_eq!((info.width as u32, info.height as u32), (w, h));
        assert_eq!(decoded.len(), (w * h * 3) as usize);

        let mut mse = 0.0f64;
        for i in 0..(w * h) as usize {
            let a = rgba[i * 4 + 3];
            let (er, eg, eb) = if a == 0 {
                (0.0, 0.0, 0.0)
            } else {
                (
                    rgba[i * 4] as f64,
                    rgba[i * 4 + 1] as f64,
                    rgba[i * 4 + 2] as f64,
                )
            };
            let dr = decoded[i * 3] as f64 - er;
            let dg = decoded[i * 3 + 1] as f64 - eg;
            let db = decoded[i * 3 + 2] as f64 - eb;
            mse += dr * dr + dg * dg + db * db;
        }
        mse /= w as f64 * h as f64 * 3.0;
        let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
        eprintln!(
            "GPU JPEG {w}x{h} Q={q}: {} bytes, PSNR={psnr:.2} dB",
            jpg.len()
        );
        assert!(psnr > 35.0, "PSNR too low for {w}x{h} Q={q}: {psnr:.2} dB");
    }
}

#[test]
fn zigzag_table_is_valid_64_element_permutation() {
    let mut seen = [false; 64];
    for &nat in &ZZ_TO_NAT {
        assert!(nat < 64, "zigzag index {nat} out of range");
        assert!(!seen[nat], "duplicate natural index {nat} in ZZ_TO_NAT");
        seen[nat] = true;
    }
    assert_eq!(ZZ_TO_NAT[0], 0);
    assert_eq!(ZZ_TO_NAT[63], 63);
    assert_eq!(&ZZ_TO_NAT[..6], &[0, 1, 8, 16, 9, 2]);
}

#[test]
fn scale_qtable_quality_50_returns_standard_tables_unchanged() {
    assert_eq!(scale_qtable(&STD_LUMA_Q, 50), STD_LUMA_Q);
    assert_eq!(scale_qtable(&STD_CHROMA_Q, 50), STD_CHROMA_Q);
}

#[test]
fn scale_qtable_quality_100_clamps_all_entries_to_1() {
    assert_eq!(scale_qtable(&STD_LUMA_Q, 100), [1u8; 64]);
    assert_eq!(scale_qtable(&STD_CHROMA_Q, 100), [1u8; 64]);
}

#[test]
fn scale_qtable_quality_1_saturates_all_standard_entries_to_255() {
    assert_eq!(scale_qtable(&STD_LUMA_Q, 1), [255u8; 64]);
    assert_eq!(scale_qtable(&STD_CHROMA_Q, 1), [255u8; 64]);
}

#[test]
fn scale_qtable_clamps_out_of_range_qualities() {
    assert_eq!(scale_qtable(&STD_LUMA_Q, 0), scale_qtable(&STD_LUMA_Q, 1));
    assert_eq!(
        scale_qtable(&STD_LUMA_Q, 101),
        scale_qtable(&STD_LUMA_Q, 100)
    );
    assert_eq!(
        scale_qtable(&STD_LUMA_Q, 255),
        scale_qtable(&STD_LUMA_Q, 100)
    );
    assert_eq!(
        scale_qtable(&STD_CHROMA_Q, 0),
        scale_qtable(&STD_CHROMA_Q, 1)
    );
    assert_eq!(
        scale_qtable(&STD_CHROMA_Q, 200),
        scale_qtable(&STD_CHROMA_Q, 100)
    );
}

#[test]
fn scale_qtable_is_monotonically_non_increasing_with_quality() {
    let mut prev = scale_qtable(&STD_LUMA_Q, 1);
    for q in 2u8..=100 {
        let cur = scale_qtable(&STD_LUMA_Q, q);
        for i in 0..64 {
            assert!(
                cur[i] <= prev[i],
                "q={q} entry[{i}]={} exceeded q={} entry={}",
                cur[i],
                q - 1,
                prev[i]
            );
            assert!(cur[i] >= 1, "quantization divisor must never be zero");
        }
        prev = cur;
    }
}

#[test]
fn scale_qtable_matches_ijg_formula_at_q25_and_q85() {
    let q25 = scale_qtable(&STD_LUMA_Q, 25);
    // q=25 => scale = 5000 / 25 = 200 => (base * 200 + 50) / 100 = 2 * base (clamped to 255)
    for i in 0..64 {
        let expected = ((STD_LUMA_Q[i] as u32 * 200 + 50) / 100).clamp(1, 255) as u8;
        assert_eq!(q25[i], expected, "q=25 mismatch at {i}");
    }

    let q85 = scale_qtable(&STD_LUMA_Q, 85);
    // q=85 => scale = 200 - 170 = 30
    for i in 0..64 {
        let expected = ((STD_LUMA_Q[i] as u32 * 30 + 50) / 100).clamp(1, 255) as u8;
        assert_eq!(q85[i], expected, "q=85 mismatch at {i}");
    }
}

#[test]
fn build_inv_qtables_computes_exact_reciprocals() {
    let (q_y, q_c, inv_q) = build_inv_qtables(75);
    assert_eq!(q_y, scale_qtable(&STD_LUMA_Q, 75));
    assert_eq!(q_c, scale_qtable(&STD_CHROMA_Q, 75));
    for i in 0..64 {
        assert_eq!(inv_q[i], 1.0 / (q_y[i] as f32));
        assert_eq!(inv_q[64 + i], 1.0 / (q_c[i] as f32));
    }
}

#[test]
fn huff_table_build_assigns_prefix_free_codes_matching_annex_k_lengths() {
    let tbls = std_huff_tables();
    let specs: [(&HuffTable, &[u8; 16], &[u8]); 4] = [
        (&tbls.dc_luma, &DC_LUMA_BITS, &DC_LUMA_VALS),
        (&tbls.dc_chroma, &DC_CHROMA_BITS, &DC_CHROMA_VALS),
        (&tbls.ac_luma, &AC_LUMA_BITS, &AC_LUMA_VALS),
        (&tbls.ac_chroma, &AC_CHROMA_BITS, &AC_CHROMA_VALS),
    ];
    for (tbl, bits, vals) in specs {
        let mut len_counts = [0u8; 16];
        let mut kraft_num = 0u32;
        for &sym in vals {
            let l = tbl.len[sym as usize];
            assert!(
                (1..=16).contains(&l),
                "symbol 0x{sym:02x} has invalid length {l}"
            );
            len_counts[(l - 1) as usize] += 1;
            kraft_num += 1u32 << (16 - l);
            // JPEG reserves the all-1s codeword of each length so no valid code is all 1s.
            let all_ones = (1u32 << l) - 1;
            assert_ne!(tbl.code[sym as usize] as u32, all_ones);
        }
        assert_eq!(&len_counts, bits);
        assert!(
            kraft_num < (1u32 << 16),
            "Kraft inequality violated: {kraft_num}"
        );
    }
}

#[test]
fn bit_size_and_code_zero_returns_empty() {
    assert_eq!(bit_size_and_code(0), (0, 0));
}

#[test]
fn bit_size_and_code_positive_values_match_jpeg_magnitude_categories() {
    assert_eq!(bit_size_and_code(1), (1, 0b1));
    assert_eq!(bit_size_and_code(2), (2, 0b10));
    assert_eq!(bit_size_and_code(3), (2, 0b11));
    assert_eq!(bit_size_and_code(4), (3, 0b100));
    assert_eq!(bit_size_and_code(7), (3, 0b111));
    assert_eq!(bit_size_and_code(2047), (11, 0x7ff));
}

#[test]
fn bit_size_and_code_negative_values_are_ones_complement_of_positive() {
    assert_eq!(bit_size_and_code(-1), (1, 0b0));
    assert_eq!(bit_size_and_code(-2), (2, 0b01));
    assert_eq!(bit_size_and_code(-3), (2, 0b00));
    assert_eq!(bit_size_and_code(-2047), (11, 0));
    for v in 1i32..=2047 {
        let (pb, pc) = bit_size_and_code(v);
        let (nb, nc) = bit_size_and_code(-v);
        assert_eq!(pb, nb);
        assert_eq!(
            pc ^ nc,
            (1u32 << pb) - 1,
            "ones-complement mismatch for {v}"
        );
    }
}

#[test]
fn bit_writer_stuffs_zero_byte_after_0xff_in_32bit_flush() {
    let mut out = Vec::new();
    let mut bw = BitWriter::new(&mut out);
    bw.write_bits(0xff12, 16);
    bw.write_bits(0x34ff, 16);
    bw.flush_align();
    assert_eq!(out, vec![0xff, 0x00, 0x12, 0x34, 0xff, 0x00]);
}

#[test]
fn bit_writer_flush_align_pads_with_ones_and_stuffs_resulting_0xff() {
    let mut out = Vec::new();
    let mut bw = BitWriter::new(&mut out);
    // Three 1-bits padded with five 1-bits become 0xff, which must be byte-stuffed.
    bw.write_bits(0b111, 3);
    bw.flush_align();
    assert_eq!(out, vec![0xff, 0x00]);

    let mut out2 = Vec::new();
    let mut bw2 = BitWriter::new(&mut out2);
    // 0b101 (3 bits) padded with five 1-bits => 0b1011_1111 = 0xbf (no stuffing).
    bw2.write_bits(0b101, 3);
    bw2.flush_align();
    assert_eq!(out2, vec![0xbf]);
}

/// Walk JPEG marker segments from SOI through SOS and return `(marker_byte, payload_slice)` pairs.
fn parse_header_markers(jpg: &[u8]) -> Vec<(u8, &[u8])> {
    let mut markers = Vec::new();
    assert!(
        jpg.len() >= 2 && jpg[0] == 0xff && jpg[1] == 0xd8,
        "missing SOI"
    );
    markers.push((0xd8, &[][..]));
    let mut pos = 2usize;
    while pos + 1 < jpg.len() {
        assert_eq!(jpg[pos], 0xff, "expected marker 0xff at offset {pos}");
        let m = jpg[pos + 1];
        pos += 2;
        let seg_len = u16::from_be_bytes([jpg[pos], jpg[pos + 1]]) as usize;
        assert!(seg_len >= 2, "invalid marker segment length {seg_len}");
        let payload = &jpg[pos + 2..pos + seg_len];
        markers.push((m, payload));
        pos += seg_len;
        if m == 0xda {
            break;
        }
    }
    markers
}

#[test]
fn write_jfif_headers_emits_valid_marker_sequence_without_dri() {
    let q_y = scale_qtable(&STD_LUMA_Q, 80);
    let q_c = scale_qtable(&STD_CHROMA_Q, 80);
    let mut buf = Vec::new();
    write_jfif_headers(&mut buf, 320, 240, &q_y, &q_c, 0);

    let markers = parse_header_markers(&buf);
    let ids: Vec<u8> = markers.iter().map(|&(m, _)| m).collect();
    assert_eq!(
        ids,
        vec![0xd8, 0xe0, 0xdb, 0xdb, 0xc0, 0xc4, 0xc4, 0xc4, 0xc4, 0xda]
    );

    // Verify DQT0 and DQT1 carry q_y and q_c in zigzag order.
    let dqt0 = markers[2].1;
    assert_eq!(dqt0[0], 0x00);
    for (zz, &nat) in ZZ_TO_NAT.iter().enumerate() {
        assert_eq!(dqt0[1 + zz], q_y[nat]);
    }
    let dqt1 = markers[3].1;
    assert_eq!(dqt1[0], 0x01);
    for (zz, &nat) in ZZ_TO_NAT.iter().enumerate() {
        assert_eq!(dqt1[1 + zz], q_c[nat]);
    }

    // Verify SOF0 encodes 8-bit, height=240, width=320, 3 components (4:2:0).
    let sof0 = markers[4].1;
    assert_eq!(sof0[0], 8);
    assert_eq!(u16::from_be_bytes([sof0[1], sof0[2]]), 240);
    assert_eq!(u16::from_be_bytes([sof0[3], sof0[4]]), 320);
    assert_eq!(sof0[5], 3);
}

#[test]
fn write_jfif_headers_emits_dri_marker_when_restart_interval_nonzero() {
    let q_y = scale_qtable(&STD_LUMA_Q, 80);
    let q_c = scale_qtable(&STD_CHROMA_Q, 80);
    let mut buf = Vec::new();
    write_jfif_headers(&mut buf, 64, 64, &q_y, &q_c, 1024);

    let markers = parse_header_markers(&buf);
    let dri = markers
        .iter()
        .find(|&&(m, _)| m == 0xdd)
        .expect("missing DRI marker");
    assert_eq!(dri.1, &1024u16.to_be_bytes());
}

#[test]
fn huffman_encode_coeffs_rejects_invalid_dimensions() {
    for (w, h) in [(65_500, 1), (65_501, 1), (1, 65_500), (1, 65_501)] {
        let pixels = vec![0; (w * h) as usize];
        let cpu = cogzilla_kernel::jpeg_fast::try_encode_jpeg_gray(w, h, &pixels, 85);
        assert_eq!(
            jpeg_dimensions_supported(w as usize, h as usize),
            cpu.is_ok()
        );
    }
    let dummy = vec![0u8; 384 * 2];
    assert!(huffman_encode_coeffs(&dummy, 0, 16, 85).is_empty());
    assert!(huffman_encode_coeffs(&dummy, 16, 0, 85).is_empty());
    assert!(huffman_encode_coeffs(&dummy, 65536, 16, 85).is_empty());
    assert!(huffman_encode_coeffs(&dummy, 16, 65536, 85).is_empty());
}

#[test]
fn huffman_encode_coeffs_rejects_truncated_coefficient_buffer() {
    // 17x17 rounds up to 2x2 = 4 MCUs -> 4 * 384 * 2 = 3072 bytes required.
    let short = vec![0u8; 4 * 384 * 2 - 1];
    assert!(huffman_encode_coeffs(&short, 17, 17, 85).is_empty());

    // 16x16 needs exactly 1 MCU = 768 bytes.
    let short_1mcu = vec![0u8; 767];
    assert!(huffman_encode_coeffs(&short_1mcu, 16, 16, 85).is_empty());
}

#[test]
fn huffman_encode_coeffs_all_zero_mcu_roundtrips_to_neutral_gray() {
    let coeffs = vec![0i16; 384];
    let jpg = huffman_encode_coeffs(bytemuck::cast_slice(&coeffs), 16, 16, 85);
    assert!(jpg.starts_with(&[0xff, 0xd8, 0xff, 0xe0]));
    assert!(jpg.ends_with(&[0xff, 0xd9]));

    let mut dec = zune_jpeg::JpegDecoder::new(ZCursor::new(&jpg));
    let rgb = dec
        .decode()
        .expect("zune-jpeg decode of zero-coeff 16x16 JFIF");
    let info = dec.info().expect("jpeg info");
    assert_eq!((info.width, info.height), (16, 16));
    assert_eq!(rgb.len(), 16 * 16 * 3);
    assert!(
        rgb.iter().all(|&p| p == 128),
        "all-zero DCT block must decode to RGB(128,128,128)"
    );
}

#[test]
fn huffman_encode_coeffs_handles_non_multiple_of_16_dimensions() {
    for &(w, h) in &[(1u32, 1u32), (8, 8), (17, 9), (24, 24), (33, 19)] {
        let mcus = w.div_ceil(16) as usize * h.div_ceil(16) as usize;
        let coeffs = vec![0i16; mcus * 384];
        let jpg = huffman_encode_coeffs(bytemuck::cast_slice(&coeffs), w, h, 80);
        let mut dec = zune_jpeg::JpegDecoder::new(ZCursor::new(&jpg));
        let rgb = dec.decode().expect("decode non-multiple-of-16 JFIF");
        let info = dec.info().expect("jpeg info");
        assert_eq!((info.width as u32, info.height as u32), (w, h));
        assert_eq!(rgb.len(), (w * h * 3) as usize);
    }
}

#[test]
fn huffman_encode_coeffs_unaligned_byte_slice_matches_aligned_output() {
    let mut coeffs = vec![0i16; 384];
    coeffs[0] = 24;
    coeffs[1] = -7;
    coeffs[20] = 5;
    let aligned = bytemuck::cast_slice::<i16, u8>(&coeffs);
    let mut shifted = Vec::with_capacity(aligned.len() + 1);
    shifted.push(0xaa);
    shifted.extend_from_slice(aligned);

    let jpg_aligned = huffman_encode_coeffs(aligned, 16, 16, 85);
    let jpg_unaligned = huffman_encode_coeffs(&shifted[1..], 16, 16, 85);
    assert_eq!(jpg_aligned, jpg_unaligned);
}

#[test]
fn huffman_encode_coeffs_encodes_zrl_runs_and_dc_diffs_cleanly() {
    // 2x1 MCUs (32x16): exercise positive/negative DC deltas, ZRL (>=16 zero run before idx 20),
    // and non-zero coefficient at the last zigzag slot (idx 63, which omits trailing EOB).
    let mut coeffs = vec![0i16; 2 * 384];
    // MCU 0, Y block 0: bright DC, ZRL run to idx 20, plus idx 63
    coeffs[0] = 40;
    coeffs[20] = -12;
    coeffs[63] = 3;
    // MCU 0, Y block 1: negative DC delta from 40 -> -30
    coeffs[64] = -30;
    coeffs[64 + 1] = 9;
    // MCU 1, Cb block (block 4) & Cr block (block 5)
    coeffs[384 + 4 * 64] = 15;
    coeffs[384 + 5 * 64] = -15;

    let jpg = huffman_encode_coeffs(bytemuck::cast_slice(&coeffs), 32, 16, 90);
    let mut dec = zune_jpeg::JpegDecoder::new(ZCursor::new(&jpg));
    let rgb = dec
        .decode()
        .expect("zune-jpeg decode with ZRL and DC diffs");
    let info = dec.info().expect("jpeg info");
    assert_eq!((info.width, info.height), (32, 16));
    assert_eq!(rgb.len(), 32 * 16 * 3);
    let min_v = *rgb.iter().min().unwrap();
    let max_v = *rgb.iter().max().unwrap();
    assert!(
        max_v - min_v > 50,
        "expected strong luminance contrast, got [{min_v}, {max_v}]"
    );
}

#[test]
fn huffman_encode_coeffs_parallel_dri_restart_markers_decode_cleanly() {
    // 1456x1456 => 91x91 = 8281 MCUs (>= 8192 threshold for parallel DRI/RST encoding).
    let w = 1456u32;
    let h = 1456u32;
    let total_mcus = (w.div_ceil(16) * h.div_ceil(16)) as usize;
    let coeffs_bytes = vec![0u8; total_mcus * 384 * 2];
    let jpg = huffman_encode_coeffs(&coeffs_bytes, w, h, 85);
    assert!(jpg.starts_with(&[0xff, 0xd8, 0xff, 0xe0]));
    assert!(jpg.ends_with(&[0xff, 0xd9]));

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    if n_threads >= 2 {
        let markers = parse_header_markers(&jpg);
        assert!(
            markers.iter().any(|&(m, _)| m == 0xdd),
            "expected DRI marker for {total_mcus} MCUs on {n_threads} threads"
        );
    }

    let mut dec = zune_jpeg::JpegDecoder::new(ZCursor::new(&jpg));
    let rgb = dec
        .decode()
        .expect("zune-jpeg decode of parallel DRI/RST JFIF");
    let info = dec.info().expect("jpeg info");
    assert_eq!((info.width as u32, info.height as u32), (w, h));
    assert_eq!(rgb.len(), (w * h * 3) as usize);
    assert_eq!(rgb[0], 128);
    assert_eq!(rgb[rgb.len() - 1], 128);
}

#[test]
fn jpeg_params_pod_layout_is_16_bytes() {
    assert_eq!(std::mem::size_of::<JpegParams>(), 16);
    let params = JpegParams {
        width: 320,
        height: 240,
        mcu_w: 20,
        mcu_h: 15,
    };
    let bytes = bytemuck::bytes_of(&params);
    let roundtrip: &JpegParams = bytemuck::from_bytes(bytes);
    assert_eq!(roundtrip.width, 320);
    assert_eq!(roundtrip.height, 240);
    assert_eq!(roundtrip.mcu_w, 20);
    assert_eq!(roundtrip.mcu_h, 15);
}

#[test]
fn jpeg_readback_ticket_reports_recorded_out_bytes() {
    let ticket = JpegReadbackTicket {
        encoder_id: 7,
        generation: 3,
        used_oversized: false,
        out_bytes: 12_288,
        width: 64,
        height: 64,
        quality: 85,
    };
    assert_eq!(ticket.out_bytes(), 12_288);
    assert!(format!("{ticket:?}").contains("12288"));
}
