//! Codestream headers (image, frame, modular), bit depth, and the Level 10 ISOBMFF container.

use super::*;

#[inline]
pub(super) const fn requires_level10_container(
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    num_extra: usize,
) -> bool {
    const LEVEL5_MAX_DIM: u32 = 1 << 18; // 262_144
    const LEVEL5_MAX_PIXELS: u64 = 1u64 << 28; // 268_435_456
    const LEVEL5_MAX_EXTRA_CHANNELS: usize = 4;
    matches!(bit_depth, JxlBitDepth::Float32)
        || width > LEVEL5_MAX_DIM
        || height > LEVEL5_MAX_DIM
        || (width as u64) * (height as u64) > LEVEL5_MAX_PIXELS
        || num_extra > LEVEL5_MAX_EXTRA_CHANNELS
}

pub(super) fn wrap_jxl_level10_container(codestream: Vec<u8>) -> Vec<u8> {
    // ISO/IEC 18181-2 Annex A ISOBMFF container signaling Level 10 (`jxll` = 10):
    // 1. `JXL ` signature box (12 B)
    // 2. `ftyp` file type box (20 B)
    // 3. `jxll` level box (9 B, level = 10)
    // 4. `jxlc` codestream box (8 + N B, or 16 + N B for > 4 GiB extended box)
    const JXL_LEVEL10_PREFIX: [u8; 41] = [
        0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        0x00, 0x00, 0x00, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0x00, 0x00, 0x00,
        0x00, b'j', b'x', b'l', b' ',
        0x00, 0x00, 0x00, 0x09, b'j', b'x', b'l', b'l', 10,
    ];
    let use_compact_box = codestream
        .len()
        .checked_add(8)
        .is_some_and(|n| n <= u32::MAX as usize);
    let hdr_len = if use_compact_box { 8 } else { 16 };
    let mut out = Vec::with_capacity(JXL_LEVEL10_PREFIX.len() + hdr_len + codestream.len());
    out.extend_from_slice(&JXL_LEVEL10_PREFIX);
    if use_compact_box {
        let box_len = (8 + codestream.len()) as u32;
        out.extend_from_slice(&box_len.to_be_bytes());
        out.extend_from_slice(b"jxlc");
    } else {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"jxlc");
        let box_len = (16 + codestream.len()) as u64;
        out.extend_from_slice(&box_len.to_be_bytes());
    }
    out.extend_from_slice(&codestream);
    out
}

pub(super) fn write_bit_depth(bw: &mut LsbBitWriter, bd: JxlBitDepth) {
    match bd {
        JxlBitDepth::Uint8 => {
            bw.write_bool(false);
            bw.write_u32(8, [(8, 0), (10, 0), (12, 0), (1, 6)]);
        }
        JxlBitDepth::Uint12 => {
            bw.write_bool(false);
            bw.write_u32(12, [(8, 0), (10, 0), (12, 0), (1, 6)]);
        }
        JxlBitDepth::Uint16 => {
            bw.write_bool(false);
            bw.write_u32(16, [(8, 0), (10, 0), (12, 0), (1, 6)]);
        }
        JxlBitDepth::Float16 => {
            bw.write_bool(true);
            bw.write_u32(16, [(32, 0), (16, 0), (24, 0), (1, 6)]);
            bw.write_bits(5 - 1, 4); // exp_bits = 5
        }
        JxlBitDepth::Float32 => {
            bw.write_bool(true);
            bw.write_u32(32, [(32, 0), (16, 0), (24, 0), (1, 6)]);
            bw.write_bits(8 - 1, 4); // exp_bits = 8
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_image_header(
    bw: &mut LsbBitWriter,
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    modular_16bit_buffers: bool,
    is_gray: bool,
    num_extra: usize,
    has_alpha: bool,
) {
    // Bare codestream signature: 0xFF 0x0A -> 16-bit LSB integer 0x0AFF.
    bw.write_bits(0x0AFF, 16);

    // SizeHeader
    let can_div8 = width <= 256 && height <= 256 && (width & 7) == 0 && (height & 7) == 0;
    let size_specs = [(1, 9), (1, 13), (1, 18), (1, 30)];
    if can_div8 {
        bw.write_bool(true); // div8
        bw.write_bits((height / 8) - 1, 5);
        if width == height {
            bw.write_bits(1, 3); // ratio = 1 (1:1)
        } else {
            bw.write_bits(0, 3);
            bw.write_bits((width / 8) - 1, 5);
        }
    } else {
        bw.write_bool(false);
        bw.write_u32(height, size_specs);
        if width == height {
            bw.write_bits(1, 3);
        } else {
            bw.write_bits(0, 3);
            bw.write_u32(width, size_specs);
        }
    }

    // ImageMetadata (all_default = false so xyb_encoded = false!)
    bw.write_bool(false); // all_default = false
    bw.write_bool(false); // extra_fields = false
    write_bit_depth(bw, bit_depth);
    bw.write_bool(modular_16bit_buffers);

    // Extra channels
    bw.write_u32(num_extra as u32, [(0, 0), (1, 0), (2, 4), (1, 12)]);
    for ec_idx in 0..num_extra {
        let is_alpha_ch = has_alpha && ec_idx + 1 == num_extra;
        if is_alpha_ch && bit_depth == JxlBitDepth::Uint8 {
            // 1-bit default_alpha_channel = true -> unassociated 8-bit Alpha
            bw.write_bool(true);
        } else {
            bw.write_bool(false); // default_alpha_channel = false
            if is_alpha_ch {
                bw.write_enum(0); // ExtraChannelTypeRaw::Alpha
                write_bit_depth(bw, bit_depth);
                bw.write_u32(0, [(0, 0), (3, 0), (4, 0), (1, 3)]); // dim_shift = 0
                bw.write_u32(0, [(0, 0), (0, 4), (16, 5), (48, 10)]); // empty Name
                bw.write_bool(false); // alpha_associated = false (straight alpha)
            } else {
                bw.write_enum(16); // ExtraChannelTypeRaw::Optional (scientific extra band)
                write_bit_depth(bw, bit_depth);
                bw.write_u32(0, [(0, 0), (3, 0), (4, 0), (1, 3)]); // dim_shift = 0
                bw.write_u32(0, [(0, 0), (0, 4), (16, 5), (48, 10)]); // empty Name
            }
        }
    }

    bw.write_bool(false); // xyb_encoded = false

    // ColourEncoding
    if !is_gray {
        // Default sRGB D65 Relative
        bw.write_bool(true);
    } else {
        // Grey D65 sRGB transfer Relative
        bw.write_bool(false); // all_default = false
        bw.write_bool(false); // want_icc = false
        bw.write_enum(1); // ColourSpace::Grey = 1
        bw.write_enum(1); // WhitePoint::D65 = 1 (Primaries omitted for Grey!)
        bw.write_bool(false); // has_gamma = false
        bw.write_enum(13); // TransferFunction::Srgb = 13
        bw.write_enum(1); // RenderingIntent::Relative = 1
    }

    bw.write_u64_zero(); // Extensions = 0
    bw.write_bool(true); // default_m = true
}

pub(super) fn write_frame_header(bw: &mut LsbBitWriter, num_extra: usize) {
    bw.write_bool(false); // all_default = false (default encoding is VarDCT)
    bw.write_bits(0, 2); // FrameType::RegularFrame = 0
    bw.write_bits(1, 1); // Encoding::Modular = 1
    bw.write_u64_zero(); // FrameFlags = 0
    bw.write_bool(false); // do_ycbcr = false
    bw.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)]); // upsampling = 1
    for _ in 0..num_extra {
        bw.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)]); // ec_upsampling = 1
    }
    bw.write_bits(3, 2); // group_size_shift = 3 -> group_dim = 1024
    bw.write_u32(1, [(1, 0), (2, 0), (3, 0), (4, 3)]); // Passes: num_passes = 1
    bw.write_bool(false); // have_crop = false
    // BlendingInfo for color + each extra channel: BlendMode::Replace = 0 (resets_canvas = true)
    bw.write_u32(0, [(0, 0), (1, 0), (2, 0), (3, 2)]);
    for _ in 0..num_extra {
        bw.write_u32(0, [(0, 0), (1, 0), (2, 0), (3, 2)]);
    }
    bw.write_bool(true); // is_last = true
    bw.write_u32(0, [(0, 0), (0, 4), (16, 5), (48, 10)]); // Name = ""
    // RestorationFilter: MUST set all_default = false because Default enables Gaborish + EPF!
    bw.write_bool(false); // RestorationFilter.all_default = false
    bw.write_bool(false); // Gabor.gab_enabled = false
    bw.write_bits(0, 2); // EdgePreservingFilter.iters = 0 (Disabled)
    bw.write_u64_zero(); // RestorationFilter.extensions = 0
    bw.write_u64_zero(); // Extensions = 0
}

#[derive(Debug, Clone, Copy)]
pub(super) enum SubimageTransform {
    /// Reversible color / inter-band transform (`rct_type = 6` for `YCoCg-R`, `rct_type = 1` for
    /// lossless `(a, b, c - a)` spectral band decorrelation) starting at `begin_c`.
    Rct { begin_c: u32, rct_type: u32 },
    /// Lossless `Palette` (`nb_deltas = 0, d_pred = Zero`) on `begin_c = 0..num_c`.
    Palette { num_c: u32, nb_colours: u32 },
}

pub(super) fn write_modular_header(bw: &mut LsbBitWriter, transforms: &[SubimageTransform]) {
    bw.write_bool(false); // use_global_tree = false
    bw.write_bool(true); // WpHeader: default_wp = true
    bw.write_u32(
        transforms.len() as u32,
        [(0, 0), (1, 0), (2, 4), (18, 8)],
    );
    for &tr in transforms {
        match tr {
            SubimageTransform::Rct { begin_c, rct_type } => {
                bw.write_bits(0, 2); // TransformId::Rct = 0
                bw.write_u32(begin_c, [(0, 3), (8, 6), (72, 10), (1096, 13)]);
                bw.write_u32(rct_type, [(6, 0), (0, 2), (2, 4), (10, 6)]);
            }
            SubimageTransform::Palette { num_c, nb_colours } => {
                bw.write_bits(1, 2); // TransformId::Palette = 1
                bw.write_u32(0, [(0, 3), (8, 6), (72, 10), (1096, 13)]); // begin_c = 0
                bw.write_u32(num_c, [(1, 0), (3, 0), (4, 0), (1, 13)]);
                bw.write_u32(
                    nb_colours,
                    [(0, 8), (256, 10), (1280, 12), (5376, 16)],
                );
                bw.write_u32(0, [(0, 0), (1, 8), (257, 10), (1281, 16)]); // nb_deltas = 0
                bw.write_bits(0, 4); // d_pred = Predictor::Zero
            }
        }
    }
}

/// Minimal 1-leaf `MaConfig` using Prefix coding (0 stream bits on empty `gmodular` in multi-group).
pub(super) fn write_trivial_zero_ma_config(bw: &mut LsbBitWriter) {
    let leaf = MaTreeNode::Leaf {
        cluster: 0,
        predictor: PredictorId::Zero,
        offset: 0,
        mul_log: 0,
        mul_bits: 0,
    };
    write_ma_tree_header(bw, &leaf);
    // Data decoder: 1 distribution, LZ77 disabled, 1 cluster, Prefix single-symbol 0.
    bw.write_bool(false); // lz77 = false
    bw.write_bool(true); // use_prefix_code = true
    write_integer_config(bw, IntegerConfig::new(0, 0, 0), 15);
    bw.write_bool(false); // alphabet_size = 1 (0 histogram bits!)
}
