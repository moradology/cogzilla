use super::*;

/// The IHDR of a PNG: width, height, bit depth, colour type.
fn header(png: &[u8]) -> (u32, u32, u8, u8) {
    assert_eq!(&png[..8], &PNG_SIG);
    assert_eq!(&png[12..16], b"IHDR");
    (
        u32::from_be_bytes([png[16], png[17], png[18], png[19]]),
        u32::from_be_bytes([png[20], png[21], png[22], png[23]]),
        png[24],
        png[25],
    )
}

#[test]
fn eight_bits_is_what_it_was() {
    // Two rows of three grey pixels, unfiltered.
    let rows = [0u8, 1, 2, 3, 0, 4, 5, 6];
    let plain = encode_filtered_png(3, 2, 0, &rows);
    assert_eq!(plain, encode_filtered_png_depth(3, 2, 0, 8, &rows));
    assert_eq!(header(&plain), (3, 2, 8, 0));
}

#[cfg(feature = "deflate")]
#[test]
fn sixteen_bits_says_so_and_holds_its_rows() {
    // One row of two grey-and-alpha pixels of 16 bits: 0x0102 opaque, 0xfffe clear.
    let rows = [0u8, 0x01, 0x02, 0xff, 0xff, 0xff, 0xfe, 0x00, 0x00];
    let png = encode_filtered_png_depth(2, 1, 4, 16, &rows);
    assert_eq!(header(&png), (2, 1, 16, 4));
    // IDAT follows IHDR: length, tag, a zlib stream that inflates to the rows.
    let at = 8 + 25;
    assert_eq!(&png[at + 4..at + 8], b"IDAT");
    let len = u32::from_be_bytes([png[at], png[at + 1], png[at + 2], png[at + 3]]) as usize;
    let mut out = vec![0u8; rows.len()];
    let n = cogzilla_codec::inflate_into(
        &png[at + 8..at + 8 + len],
        &mut out,
        cogzilla_codec::DeflateWrapper::Zlib,
    )
    .expect("a zlib stream");
    assert_eq!(&out[..n], &rows);
}

#[test]
fn direct_png_encoding_is_byte_identical_to_two_buffer_reference() {
    let mut filtered = Vec::with_capacity(16 * 17);
    for y in 0..16u8 {
        filtered.push(1);
        for x in 0..16u8 {
            filtered.push(y.wrapping_mul(13).wrapping_add(x.wrapping_mul(7)));
        }
    }
    let mut plte = vec![0u8; 256 * 3];
    for i in 0..256 {
        plte[i * 3] = i as u8;
        plte[i * 3 + 1] = (255 - i) as u8;
        plte[i * 3 + 2] = ((i * 3) & 0xFF) as u8;
    }

    let reference_zlib = |input: &[u8]| -> Vec<u8> {
        #[cfg(all(feature = "c-codecs", not(target_arch = "wasm32")))]
        {
            let mut c = Compressor::new(CompressionLvl::new(1).unwrap());
            let bound = c.zlib_compress_bound(input.len());
            let mut z = vec![0u8; bound];
            let n = c.zlib_compress(input, &mut z).unwrap();
            z.truncate(n);
            z
        }
        #[cfg(not(all(feature = "c-codecs", not(target_arch = "wasm32"))))]
        {
            use std::io::Write;
            let mut z = Vec::new();
            let mut enc = flate2::write::ZlibEncoder::new(&mut z, flate2::Compression::fast());
            enc.write_all(input).unwrap();
            enc.finish().unwrap();
            z
        }
    };

    let zlib = reference_zlib(&filtered);

    // 1. Gray8 filtered PNG
    let got_gray = encode_filtered_png(16, 16, 0, &filtered);
    let mut exp_gray = Vec::new();
    exp_gray.extend_from_slice(&PNG_SIG);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&16u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&16u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 0;
    write_chunk(&mut exp_gray, *b"IHDR", &ihdr);
    write_chunk(&mut exp_gray, *b"IDAT", &zlib);
    exp_gray.extend_from_slice(&PNG_IEND);
    assert_eq!(got_gray.as_ref(), exp_gray.as_slice());

    // 2. Indexed PNG with tRNS
    let got_idx = encode_indexed_png(16, 16, &plte, Some(&[0u8]), &filtered);
    let mut exp_idx = Vec::new();
    exp_idx.extend_from_slice(&PNG_SIG);
    ihdr[9] = 3;
    write_chunk(&mut exp_idx, *b"IHDR", &ihdr);
    write_chunk(&mut exp_idx, *b"PLTE", &plte);
    write_chunk(&mut exp_idx, *b"tRNS", &[0u8]);
    write_chunk(&mut exp_idx, *b"IDAT", &zlib);
    exp_idx.extend_from_slice(&PNG_IEND);
    assert_eq!(got_idx.as_ref(), exp_idx.as_slice());
}

#[cfg(feature = "deflate")]
#[test]
fn zlib_stored_roundtrips_all_block_boundaries() {
    for &len in &[
        0usize,
        1,
        5_552,
        65_534,
        65_535,
        65_536,
        256 * (1 + 256 * 4),
    ] {
        let src: Vec<u8> = (0..len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8)
            .collect();
        let mut z = Vec::new();
        write_zlib_stored(&mut z, &src);
        let mut decoded = vec![0u8; len];
        let n =
            cogzilla_codec::inflate_into(&z, &mut decoded, cogzilla_codec::DeflateWrapper::Zlib)
                .expect("valid stored-block zlib stream");
        assert_eq!(n, len);
        assert_eq!(decoded, src);
    }
}
