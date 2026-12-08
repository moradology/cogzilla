//! Pure-Rust Modular JPEG-XL (`.jxl`, ISO/IEC 18181-1) tile & raster encoder.
//!
//! Designed for both interactive 8-bit RGB/RGBA/Gray visual map tiles (lossless and
//! drift-free near-lossless quantization, straight alpha with RGB cleared under `a == 0`
//! and automatic opaque alpha omission) and bit-exact lossless scientific rasters
//! (`uint8`, `uint12`, `uint16`, `float16`, `float32`, 1 to 16+ bands).
//!
//! Compression pipeline:
//! 1. Constant-plane detection (0 bpp single-symbol fast path, ~25-byte empty tiles).
//! 2. Monotone-sorted `Palette` transform (`TransformId = 1`) for single-band scientific
//!    (`uint8`/`uint16`/`float16`/`float32` up to 24,576 distinct values) and categorical /
//!    colormapped RGB/RGBA tiles (up to 256 distinct tuples), eliminating IEEE-754 mantissa
//!    noise, exponent binade boundaries, and zero-crossing jumps when beneficial.
//! 3. Sampled adaptive `YCoCg-R` reversible color transform (`TransformId = 0`, `rct_type = 6`)
//!    for lossless 3+ channel integer imagery.
//! 4. Exact power-of-two trailing-zero leaf multipliers (`multiplier = 1 << tz`) per channel.
//! 5. Bit-exact `PredictorState` + 4-subpredictor `SelfCorrecting` (Weighted Predictor) /
//!    `Gradient` selection and variance-adaptive Meta-Adaptive (`MA`) decision trees, including
//!    dedicated IEEE-754 `Float32` `NaN`/`±Inf`/sign-boundary routing without `i64` overflow.
//! 6. Per-cluster hybrid `IntegerConfig` optimization, O(1) 1D/2D `LZ77` run/above matching,
//!    and 12-bit alias-table `rANS` entropy coding (with simple Brotli prefix fallback on tiny
//!    headers/streams), plus multi-group (`1024x1024`) framing for arbitrarily large rasters.

#![forbid(unsafe_code)]

use crate::CodecError;

/// Modular group dimension (`group_size_shift = 3` -> `128 << 3 = 1024`).
const GROUP_DIM: u32 = 1024;

/// ANS probability distribution table precision (`1 << 12 = 4096`).
const ANS_LOG_TAB_SIZE: u32 = 12;
const ANS_TAB_SIZE: usize = 1 << ANS_LOG_TAB_SIZE;
const ANS_SIGNATURE: u32 = 0x0013_0000;

/// LZ77 special token threshold (`min_symbol = 224`, leaving `0..224` for literal tokens).
const LZ77_MIN_SYMBOL: u32 = 224;
const LZ77_MIN_LENGTH: u32 = 3;

/// Supported sample types for Modular JPEG-XL encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JxlBitDepth {
    /// 8-bit unsigned integer (`0..=255`).
    Uint8,
    /// 12-bit unsigned integer (`0..=4095`).
    Uint12,
    /// 16-bit unsigned integer (`0..=65535`).
    Uint16,
    /// IEEE-754 binary16 floating-point (`bits_per_sample = 16, exp_bits = 5`).
    Float16,
    /// IEEE-754 binary32 floating-point (`bits_per_sample = 32, exp_bits = 8`).
    Float32,
}

impl JxlBitDepth {
    #[inline]
    pub const fn bits_per_sample(self) -> u32 {
        match self {
            Self::Uint8 => 8,
            Self::Uint12 => 12,
            Self::Uint16 | Self::Float16 => 16,
            Self::Float32 => 32,
        }
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::Float16 | Self::Float32)
    }
}

/// Options controlling Modular JPEG-XL encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JxlEncodeOptions {
    /// Optional visual quality in `1.0..=100.0` (used when `lossless == false` on `Uint8`).
    pub quality: Option<f32>,
    /// Bit-exact lossless mode (`true` forces `q_step = 1`).
    pub lossless: bool,
    /// Whether the last extra channel (`channel == num_channels - 1`, e.g. `channel 1` for 2-ch
    /// `LA`, `channel 3` for 4-ch `RGBA`, or trailing mask on `N+1`-band scientific rasters) is an
    /// unassociated straight-alpha channel (`ExtraChannelType::Alpha { alpha_associated: false }`).
    pub has_alpha: bool,
}

impl Default for JxlEncodeOptions {
    fn default() -> Self {
        Self::lossless()
    }
}

impl JxlEncodeOptions {
    /// Bit-exact lossless scientific configuration (no alpha semantics on extra bands).
    #[inline]
    pub const fn lossless() -> Self {
        Self {
            quality: None,
            lossless: true,
            has_alpha: false,
        }
    }

    /// Visual 8-bit configuration (straight alpha enabled when 2 or 4 channels are passed).
    #[inline]
    pub const fn visual(quality: Option<f32>, lossless: bool) -> Self {
        Self {
            quality,
            lossless,
            has_alpha: true,
        }
    }

    /// Near-lossless quantization step (`1` = bit-exact lossless).
    ///
    /// Scientific bit depths (`Uint12`, `Uint16`, `Float16`, `Float32`) are always encoded
    /// bit-exact (`q_step = 1`).
    #[inline]
    pub fn quant_step(self, bit_depth: JxlBitDepth) -> u32 {
        if self.lossless || bit_depth != JxlBitDepth::Uint8 {
            return 1;
        }
        let q = self.quality.filter(|v| v.is_finite()).unwrap_or(85.0).clamp(1.0, 100.0);
        if q >= 99.5 {
            1
        } else if q >= 75.0 {
            (1 + ((100.0 - q) * 0.20).round() as u32).max(2)
        } else {
            (6 + ((75.0 - q) * 0.35).round() as u32).clamp(6, 32)
        }
    }
}

/// Encode an 8-bit RGBA buffer (`width * height * 4` bytes, interleaved) as JPEG-XL.
///
/// - Alpha is straight (`alpha_associated = false`).
/// - Fully transparent pixels (`a == 0`) have their RGB channels zeroed to prevent dark fringes
///   and maximize spatial compressibility.
/// - When every pixel is opaque (`a == 255`), the alpha extra channel is omitted automatically.
/// - In near-lossless mode (`!lossless`), RGB uses closed-loop quantization while alpha remains
///   bit-exact lossless.
pub fn encode_jxl_rgba8(
    rgba: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, 4)?;
    let byte_len = npix
        .checked_mul(4)
        .ok_or_else(|| CodecError::Jxl("RGBA8 buffer size overflow".into()))?;
    if rgba.len() < byte_len {
        return Err(CodecError::SizeMismatch {
            expected: byte_len,
            got: rgba.len(),
        });
    }
    let src = &rgba[..byte_len];
    if src.chunks_exact(4).all(|p| p[3] == 0) {
        return encode_jxl_empty_rgba8(width, height);
    }
    let all_opaque = src.chunks_exact(4).all(|p| p[3] == 255);

    let mut r = Vec::with_capacity(npix);
    let mut g = Vec::with_capacity(npix);
    let mut b = Vec::with_capacity(npix);
    if all_opaque {
        for px in src.chunks_exact(4) {
            r.push(i32::from(px[0]));
            g.push(i32::from(px[1]));
            b.push(i32::from(px[2]));
        }
        encode_jxl_planar_i32(
            &[r, g, b],
            width,
            height,
            JxlBitDepth::Uint8,
            JxlEncodeOptions {
                quality,
                lossless,
                has_alpha: false,
            },
        )
    } else {
        let mut a = Vec::with_capacity(npix);
        for px in src.chunks_exact(4) {
            if px[3] == 0 {
                r.push(0);
                g.push(0);
                b.push(0);
                a.push(0);
            } else {
                r.push(i32::from(px[0]));
                g.push(i32::from(px[1]));
                b.push(i32::from(px[2]));
                a.push(i32::from(px[3]));
            }
        }
        encode_jxl_planar_i32(
            &[r, g, b, a],
            width,
            height,
            JxlBitDepth::Uint8,
            JxlEncodeOptions::visual(quality, lossless),
        )
    }
}

/// Encode a constant all-zero transparent `width x height` RGBA8 JPEG-XL image without allocating
/// pixel or residual buffers (`O(1)` memory for single-group tiles, `O(num_groups)` TOC for multi-group).
pub fn encode_jxl_empty_rgba8(width: u32, height: u32) -> Result<Vec<u8>, CodecError> {
    let _ = validate_dims(width, height, 4)?;
    let bit_depth = JxlBitDepth::Uint8;
    let is_gray = false;
    let num_extra = 1usize;
    let has_alpha = true;

    let mut bw = LsbBitWriter::with_capacity(256);
    write_image_header(
        &mut bw,
        width,
        height,
        bit_depth,
        true,
        is_gray,
        num_extra,
        has_alpha,
    );
    bw.zero_pad_to_byte();
    write_frame_header(&mut bw, num_extra);

    if width <= GROUP_DIM && height <= GROUP_DIM {
        let mut lf_bw = LsbBitWriter::with_capacity(32);
        lf_bw.write_bool(true); // LfChannelDequantization: all_default = true
        lf_bw.write_bool(false); // GlobalModular: has_global_tree = false
        write_modular_header(&mut lf_bw, &[]);
        write_trivial_zero_ma_config(&mut lf_bw);
        let section_bytes = lf_bw.finish();

        bw.write_bool(false); // permutated_toc = false
        bw.zero_pad_to_byte();
        write_toc_size(&mut bw, section_bytes.len() as u32);
        bw.zero_pad_to_byte();
        bw.append_aligned_bytes(&section_bytes);
    } else {
        let groups_x = width.div_ceil(GROUP_DIM);
        let groups_y = height.div_ceil(GROUP_DIM);
        let num_groups = groups_x * groups_y;
        let lf_group_dim = GROUP_DIM * 8;
        let num_lf_groups = width.div_ceil(lf_group_dim) * height.div_ceil(lf_group_dim);

        let mut lf_global_bw = LsbBitWriter::with_capacity(32);
        lf_global_bw.write_bool(true);
        lf_global_bw.write_bool(false);
        write_modular_header(&mut lf_global_bw, &[]);
        write_trivial_zero_ma_config(&mut lf_global_bw);
        let lf_global_bytes = lf_global_bw.finish();

        let mut zero_grp_bw = LsbBitWriter::with_capacity(32);
        write_modular_header(&mut zero_grp_bw, &[]);
        write_trivial_zero_ma_config(&mut zero_grp_bw);
        let zero_grp_bytes = zero_grp_bw.finish();

        bw.write_bool(false); // permutated_toc = false
        bw.zero_pad_to_byte();
        write_toc_size(&mut bw, lf_global_bytes.len() as u32);
        for _ in 0..num_lf_groups {
            write_toc_size(&mut bw, 0);
        }
        write_toc_size(&mut bw, 0); // HfGlobal
        for _ in 0..num_groups {
            write_toc_size(&mut bw, zero_grp_bytes.len() as u32);
        }
        bw.zero_pad_to_byte();

        bw.append_aligned_bytes(&lf_global_bytes);
        for _ in 0..num_groups {
            bw.append_aligned_bytes(&zero_grp_bytes);
        }
    }

    let codestream = bw.finish();
    if requires_level10_container(width, height, bit_depth, num_extra) {
        Ok(wrap_jxl_level10_container(codestream))
    } else {
        Ok(codestream)
    }
}

/// Encode an 8-bit RGB buffer (`width * height * 3` bytes, interleaved) as JPEG-XL.
pub fn encode_jxl_rgb8(
    rgb: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, 3)?;
    let byte_len = npix
        .checked_mul(3)
        .ok_or_else(|| CodecError::Jxl("RGB8 buffer size overflow".into()))?;
    if rgb.len() < byte_len {
        return Err(CodecError::SizeMismatch {
            expected: byte_len,
            got: rgb.len(),
        });
    }
    let src = &rgb[..byte_len];
    let mut r = Vec::with_capacity(npix);
    let mut g = Vec::with_capacity(npix);
    let mut b = Vec::with_capacity(npix);
    for px in src.chunks_exact(3) {
        r.push(i32::from(px[0]));
        g.push(i32::from(px[1]));
        b.push(i32::from(px[2]));
    }
    encode_jxl_planar_i32(
        &[r, g, b],
        width,
        height,
        JxlBitDepth::Uint8,
        JxlEncodeOptions {
            quality,
            lossless,
            has_alpha: false,
        },
    )
}

/// Encode an 8-bit Grayscale (`width * height` bytes) buffer as JPEG-XL.
pub fn encode_jxl_gray8(
    gray: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, 1)?;
    if gray.len() < npix {
        return Err(CodecError::SizeMismatch {
            expected: npix,
            got: gray.len(),
        });
    }
    let plane: Vec<i32> = gray[..npix].iter().map(|&v| i32::from(v)).collect();
    encode_jxl_planar_i32(
        &[plane],
        width,
        height,
        JxlBitDepth::Uint8,
        JxlEncodeOptions {
            quality,
            lossless,
            has_alpha: false,
        },
    )
}

/// Encode an 8-bit Grayscale + Alpha (`width * height * 2` bytes, interleaved `[Y, A]`) buffer
/// as JPEG-XL, omitting alpha if every pixel has `A == 255` and zeroing `Y` where `A == 0`.
pub fn encode_jxl_gray_alpha8(
    ga: &[u8],
    width: u32,
    height: u32,
    quality: Option<f32>,
    lossless: bool,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, 2)?;
    let byte_len = npix
        .checked_mul(2)
        .ok_or_else(|| CodecError::Jxl("GA8 buffer size overflow".into()))?;
    if ga.len() < byte_len {
        return Err(CodecError::SizeMismatch {
            expected: byte_len,
            got: ga.len(),
        });
    }
    let src = &ga[..byte_len];
    let all_opaque = src.chunks_exact(2).all(|p| p[1] == 255);
    let mut y_plane = Vec::with_capacity(npix);
    if all_opaque {
        for px in src.chunks_exact(2) {
            y_plane.push(i32::from(px[0]));
        }
        encode_jxl_planar_i32(
            &[y_plane],
            width,
            height,
            JxlBitDepth::Uint8,
            JxlEncodeOptions {
                quality,
                lossless,
                has_alpha: false,
            },
        )
    } else {
        let mut a_plane = Vec::with_capacity(npix);
        for px in src.chunks_exact(2) {
            if px[1] == 0 {
                y_plane.push(0);
                a_plane.push(0);
            } else {
                y_plane.push(i32::from(px[0]));
                a_plane.push(i32::from(px[1]));
            }
        }
        encode_jxl_planar_i32(
            &[y_plane, a_plane],
            width,
            height,
            JxlBitDepth::Uint8,
            JxlEncodeOptions::visual(quality, lossless),
        )
    }
}

/// Encode planar `u8` bands (`bands` slices, each `width * height` samples) losslessly as JPEG-XL.
pub fn encode_jxl_u8_planes(
    bands: &[&[u8]],
    width: u32,
    height: u32,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, bands.len())?;
    let mut planes = Vec::with_capacity(bands.len());
    for &b in bands {
        if b.len() < npix {
            return Err(CodecError::SizeMismatch {
                expected: npix,
                got: b.len(),
            });
        }
        planes.push(b[..npix].iter().map(|&v| i32::from(v)).collect());
    }
    encode_jxl_planar_i32(&planes, width, height, JxlBitDepth::Uint8, options)
}

/// Encode planar `u16` bands (`bands` slices, each `width * height` samples) losslessly as JPEG-XL.
pub fn encode_jxl_u16_planes(
    bands: &[&[u16]],
    width: u32,
    height: u32,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    encode_jxl_u16_planes_with_depth(bands, width, height, JxlBitDepth::Uint16, options)
}

/// Encode planar `u16` bands as either `Uint12` or `Uint16` Modular JPEG-XL.
pub fn encode_jxl_u16_planes_with_depth(
    bands: &[&[u16]],
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    if !matches!(
        bit_depth,
        JxlBitDepth::Uint12 | JxlBitDepth::Uint16 | JxlBitDepth::Float16
    ) {
        return Err(CodecError::Unsupported(format!(
            "expected 12- or 16-bit JxlBitDepth for u16 planes, got {bit_depth:?}"
        )));
    }
    let npix = validate_dims(width, height, bands.len())?;
    let max_val: u16 = if bit_depth == JxlBitDepth::Uint12 {
        0x0FFF
    } else {
        0xFFFF
    };
    let mut planes = Vec::with_capacity(bands.len());
    for &b in bands {
        if b.len() < npix {
            return Err(CodecError::SizeMismatch {
                expected: npix,
                got: b.len(),
            });
        }
        let mut plane = Vec::with_capacity(npix);
        for &v in &b[..npix] {
            if v > max_val {
                return Err(CodecError::Jxl(format!(
                    "sample {v} exceeds {bit_depth:?} maximum {max_val}"
                )));
            }
            plane.push(i32::from(v));
        }
        planes.push(plane);
    }
    encode_jxl_planar_i32(&planes, width, height, bit_depth, options)
}

/// Encode planar `f32` bands (`bands` slices, each `width * height` samples) bit-exact as
/// Modular `FloatSample { bits_per_sample: 32, exp_bits: 8 }` JPEG-XL.
pub fn encode_jxl_f32_planes(
    bands: &[&[f32]],
    width: u32,
    height: u32,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, bands.len())?;
    let mut planes = Vec::with_capacity(bands.len());
    for &b in bands {
        if b.len() < npix {
            return Err(CodecError::SizeMismatch {
                expected: npix,
                got: b.len(),
            });
        }
        planes.push(b[..npix].iter().map(|&v| v.to_bits() as i32).collect());
    }
    encode_jxl_planar_i32(&planes, width, height, JxlBitDepth::Float32, options)
}

/// Encode planar raw Modular `i32` channel grids (`channels.len()` in `1..=259`).
pub fn encode_jxl_planar_i32(
    channels: &[Vec<i32>],
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    let npix = validate_dims(width, height, channels.len())?;
    let sample_range: Option<(i32, i32)> = match bit_depth {
        JxlBitDepth::Uint8 => Some((0, 255)),
        JxlBitDepth::Uint12 => Some((0, 4095)),
        JxlBitDepth::Uint16 | JxlBitDepth::Float16 => Some((0, 65_535)),
        JxlBitDepth::Float32 => None,
    };
    for ch in channels {
        if ch.len() != npix {
            return Err(CodecError::SizeMismatch {
                expected: npix,
                got: ch.len(),
            });
        }
        if let Some((lo, hi)) = sample_range
            && let Some(&bad) = ch.iter().find(|&&v| v < lo || v > hi)
        {
            return Err(CodecError::Jxl(format!(
                "sample {bad} outside valid range {lo}..={hi} for {bit_depth:?}"
            )));
        }
    }

    let num_channels = channels.len();
    if options.has_alpha && num_channels < 2 {
        return Err(CodecError::Jxl(
            "JPEG-XL has_alpha requires at least 2 channels".into(),
        ));
    }
    let is_gray = num_channels <= 2 || (options.has_alpha && num_channels == 3);
    let color_channels = if is_gray { 1usize } else { 3usize };
    let num_extra = num_channels - color_channels;
    let q_step = options.quant_step(bit_depth);

    // 16-bit buffers are safe in jxl-oxide only when bit_depth is Uint8 (all samples in 0..=255,
    // YCoCg-R in -255..=255, and palette sizes <= 256 < 16384).
    let modular_16bit_buffers = bit_depth == JxlBitDepth::Uint8;

    let mut bw = LsbBitWriter::with_capacity(npix.min(65_536) + 256);
    write_image_header(
        &mut bw,
        width,
        height,
        bit_depth,
        modular_16bit_buffers,
        is_gray,
        num_extra,
        options.has_alpha,
    );

    // Frame begins at a byte boundary.
    bw.zero_pad_to_byte();
    write_frame_header(&mut bw, num_extra);

    let single_group = width <= GROUP_DIM && height <= GROUP_DIM;
    if single_group {
        let mut lf_bw = LsbBitWriter::with_capacity(npix.min(65_536) + 128);
        // LfChannelDequantization: all_default = true (1 bit)
        lf_bw.write_bool(true);
        // GlobalModular: has_global_tree = false (1 bit)
        lf_bw.write_bool(false);
        encode_subimage(
            &mut lf_bw,
            channels,
            width,
            height,
            bit_depth,
            color_channels,
            options.has_alpha,
            q_step,
        );
        let section_bytes = lf_bw.finish();

        // Single-entry TOC: permutated_toc = false
        bw.write_bool(false);
        bw.zero_pad_to_byte();
        write_toc_size(&mut bw, section_bytes.len() as u32);
        bw.zero_pad_to_byte();
        bw.append_aligned_bytes(&section_bytes);
    } else {
        let groups_x = width.div_ceil(GROUP_DIM);
        let groups_y = height.div_ceil(GROUP_DIM);
        let num_groups = groups_x * groups_y;
        let lf_group_dim = GROUP_DIM * 8;
        let num_lf_groups = width.div_ceil(lf_group_dim) * height.div_ceil(lf_group_dim);

        // LfGlobal section: LfChannelDequantization(all_default=true) + GlobalModular(no global
        // tree, ModularHeader with 0 transforms, dummy 1-leaf Prefix MaConfig whose empty stream
        // consumes 0 bits on begin()+finalize()).
        let mut lf_global_bw = LsbBitWriter::with_capacity(32);
        lf_global_bw.write_bool(true); // LfChannelDequantization all_default
        lf_global_bw.write_bool(false); // GlobalModular has_global_tree = false
        write_modular_header(&mut lf_global_bw, &[]);
        write_trivial_zero_ma_config(&mut lf_global_bw);
        let lf_global_bytes = lf_global_bw.finish();

        let mut pass_sections = Vec::with_capacity(num_groups as usize);
        for gy in 0..groups_y {
            let y0 = gy * GROUP_DIM;
            let gh = (height - y0).min(GROUP_DIM);
            for gx in 0..groups_x {
                let x0 = gx * GROUP_DIM;
                let gw = (width - x0).min(GROUP_DIM);
                let sub_npix = (gw as usize) * (gh as usize);
                let mut sub_channels = Vec::with_capacity(num_channels);
                for ch in channels {
                    let mut sub = Vec::with_capacity(sub_npix);
                    for row in 0..(gh as usize) {
                        let start = (y0 as usize + row) * (width as usize) + (x0 as usize);
                        sub.extend_from_slice(&ch[start..start + (gw as usize)]);
                    }
                    sub_channels.push(sub);
                }
                let mut grp_bw = LsbBitWriter::with_capacity(sub_npix + 128);
                encode_subimage(
                    &mut grp_bw,
                    &sub_channels,
                    gw,
                    gh,
                    bit_depth,
                    color_channels,
                    options.has_alpha,
                    q_step,
                );
                pass_sections.push(grp_bw.finish());
            }
        }

        // Multi-entry TOC: [LfGlobal, LfGroup * num_lf_groups, HfGlobal, PassGroup * num_groups]
        bw.write_bool(false); // permutated_toc = false
        bw.zero_pad_to_byte();
        write_toc_size(&mut bw, lf_global_bytes.len() as u32);
        for _ in 0..num_lf_groups {
            write_toc_size(&mut bw, 0);
        }
        write_toc_size(&mut bw, 0); // HfGlobal (empty for Modular)
        for sec in &pass_sections {
            write_toc_size(&mut bw, sec.len() as u32);
        }
        bw.zero_pad_to_byte();

        bw.append_aligned_bytes(&lf_global_bytes);
        for sec in &pass_sections {
            bw.append_aligned_bytes(sec);
        }
    }

    let codestream = bw.finish();
    if requires_level10_container(width, height, bit_depth, num_extra) {
        Ok(wrap_jxl_level10_container(codestream))
    } else {
        Ok(codestream)
    }
}

#[inline]
const fn requires_level10_container(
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

fn wrap_jxl_level10_container(codestream: Vec<u8>) -> Vec<u8> {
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

fn validate_dims(width: u32, height: u32, num_channels: usize) -> Result<usize, CodecError> {
    if width == 0 || height == 0 {
        return Err(CodecError::Jxl(
            "JPEG-XL dimensions must be non-zero".into(),
        ));
    }
    if width > (1 << 20) || height > (1 << 20) {
        return Err(CodecError::Jxl(format!(
            "JPEG-XL dimensions {width}x{height} exceed encoder limit"
        )));
    }
    if num_channels == 0 || num_channels > 259 {
        return Err(CodecError::Jxl(format!(
            "JPEG-XL channel count {num_channels} must be in 1..=259"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| CodecError::Jxl("JPEG-XL pixel count overflow".into()))
}

// ============================================================================
// LSB-first Bitstream Writer
// ============================================================================

struct LsbBitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl LsbBitWriter {
    #[inline]
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 32);
        let masked = if n == 32 {
            u64::from(val)
        } else {
            u64::from(val) & ((1u64 << n) - 1)
        };
        self.acc |= masked << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    fn write_bool(&mut self, b: bool) {
        self.write_bits(u32::from(b), 1);
    }

    #[inline]
    fn zero_pad_to_byte(&mut self) {
        if self.bits > 0 {
            self.buf.push(self.acc as u8);
            self.acc = 0;
            self.bits = 0;
        }
    }

    #[inline]
    fn append_aligned_bytes(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.bits, 0);
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    fn write_u32(&mut self, val: u32, specs: [(u32, u32); 4]) {
        for (sel, &(offset, nbits)) in specs.iter().enumerate() {
            if nbits == 0 {
                if val == offset {
                    self.write_bits(sel as u32, 2);
                    return;
                }
            } else if val >= offset {
                let delta = val - offset;
                if nbits == 32 || delta < (1u32 << nbits) {
                    self.write_bits(sel as u32, 2);
                    self.write_bits(delta, nbits);
                    return;
                }
            }
        }
        // Unreachable for valid spec ranges; saturate to selector 3.
        let (offset, nbits) = specs[3];
        self.write_bits(3, 2);
        self.write_bits(val.saturating_sub(offset), nbits);
    }

    #[inline]
    fn write_u64_zero(&mut self) {
        self.write_bits(0, 2);
    }

    #[inline]
    fn write_enum(&mut self, val: u32) {
        self.write_u32(val, [(0, 0), (1, 0), (2, 4), (18, 6)]);
    }

    #[inline]
    fn finish(mut self) -> Vec<u8> {
        self.zero_pad_to_byte();
        self.buf
    }
}

#[inline]
fn write_toc_size(bw: &mut LsbBitWriter, size: u32) {
    bw.write_u32(size, [(0, 10), (1024, 14), (17408, 22), (4_211_712, 30)]);
}

#[inline]
const fn pack_signed(v: i32) -> u32 {
    ((v as u32) << 1) ^ ((v >> 31) as u32)
}

#[inline]
const fn add_log2_ceil(x: u32) -> u32 {
    if x >= 0x8000_0000 {
        32
    } else {
        (x + 1).next_power_of_two().trailing_zeros()
    }
}

// ============================================================================
// JXL Codestream Headers (ImageHeader + FrameHeader + ModularHeader)
// ============================================================================

fn write_bit_depth(bw: &mut LsbBitWriter, bd: JxlBitDepth) {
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
fn write_image_header(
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

fn write_frame_header(bw: &mut LsbBitWriter, num_extra: usize) {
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
enum SubimageTransform {
    /// Reversible color / inter-band transform (`rct_type = 6` for `YCoCg-R`, `rct_type = 1` for
    /// lossless `(a, b, c - a)` spectral band decorrelation) starting at `begin_c`.
    Rct { begin_c: u32, rct_type: u32 },
    /// Lossless `Palette` (`nb_deltas = 0, d_pred = Zero`) on `begin_c = 0..num_c`.
    Palette { num_c: u32, nb_colours: u32 },
}

fn write_modular_header(bw: &mut LsbBitWriter, transforms: &[SubimageTransform]) {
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
fn write_trivial_zero_ma_config(bw: &mut LsbBitWriter) {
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

// ============================================================================
// Exact JXL Modular Predictors & Self-Correcting (WP) State
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum PredictorId {
    Zero = 0,
    West = 1,
    North = 2,
    Gradient = 5,
    SelfCorrecting = 6,
}

const DIV_LOOKUP: [u32; 65] = {
    let mut out = [0u32; 65];
    let mut i = 1usize;
    while i <= 64 {
        out[i] = (1u32 << 24) / (i as u32);
        i += 1;
    }
    out
};

#[derive(Clone, Copy)]
struct ScPrediction {
    prediction: i64,
    max_error: i32,
    subpred: [i64; 4],
}

/// Bit-for-bit replica of `jxl-modular`'s default `SelfCorrectingPredictor` (`default_wp = true`).
struct SelfCorrectingState {
    width: u32,
    x: u32,
    y: u32,
    true_err_row: Vec<i32>,
    subpred_err_row: Vec<[u32; 4]>,
    true_err_w: i32,
    true_err_nw: i32,
    true_err_n: i32,
    true_err_ne: i32,
    subpred_err_nw_ww: [u32; 4],
    subpred_err_n_w: [u32; 4],
    subpred_err_ne: [u32; 4],
}

impl SelfCorrectingState {
    fn new(width: u32) -> Self {
        Self {
            width,
            x: 0,
            y: 0,
            true_err_row: vec![0i32; width as usize],
            subpred_err_row: vec![[0u32; 4]; width as usize],
            true_err_w: 0,
            true_err_nw: 0,
            true_err_n: 0,
            true_err_ne: 0,
            subpred_err_nw_ww: [0; 4],
            subpred_err_n_w: [0; 4],
            subpred_err_ne: [0; 4],
        }
    }

    #[inline(always)]
    fn predict(&self, n: i32, nw: i32, ne: i32, w: i32, _nn: i32) -> ScPrediction {
        // Default WpHeader parameters: p1=16, p2=10, p3a=7, p3b=7, p3c=7, p3d=0, p3e=0,
        // w0=13, w1=12, w2=12, w3=12.
        let true_err_w = i64::from(self.true_err_w);
        let true_err_nw = i64::from(self.true_err_nw);
        let true_err_n = i64::from(self.true_err_n);
        let true_err_ne = i64::from(self.true_err_ne);

        let n3 = i64::from(n) << 3;
        let nw3 = i64::from(nw) << 3;
        let ne3 = i64::from(ne) << 3;
        let w3 = i64::from(w) << 3;

        let subpred = [
            w3 + ne3 - n3,
            n3 - (((true_err_w + true_err_n + true_err_ne) * 16) >> 5),
            w3 - (((true_err_w + true_err_n + true_err_nw) * 10) >> 5),
            n3 - (((true_err_nw + true_err_n + true_err_ne) * 7) >> 5),
        ];

        let mut subpred_err_sum = [0u32; 4];
        for i in 0..4 {
            subpred_err_sum[i] = self.subpred_err_nw_ww[i]
                .wrapping_add(self.subpred_err_n_w[i])
                .wrapping_add(self.subpred_err_ne[i]);
        }

        const WP_WN: [u32; 4] = [13, 12, 12, 12];
        let mut weight = [0u32; 4];
        for i in 0..4 {
            let err_sum = subpred_err_sum[i];
            let shift = ((u64::from(err_sum) + 1) >> 5).checked_ilog2().unwrap_or(0);
            weight[i] = 4 + ((WP_WN[i] * DIV_LOOKUP[((err_sum >> shift) as usize) + 1]) >> shift);
        }

        let sum_weights: u32 = weight[0] + weight[1] + weight[2] + weight[3];
        let log_weight = (u64::from(sum_weights) >> 4).ilog2();
        for w_i in &mut weight {
            *w_i >>= log_weight;
        }
        let sum_weights: u32 = weight[0] + weight[1] + weight[2] + weight[3];
        let mut s = (i64::from(sum_weights) >> 1) - 1;
        for i in 0..4 {
            s += subpred[i] * i64::from(weight[i]);
        }
        let mut prediction = (s * i64::from(DIV_LOOKUP[sum_weights as usize])) >> 24;
        if ((true_err_n ^ true_err_w) | (true_err_n ^ true_err_nw)) <= 0 {
            let min = n3.min(w3).min(ne3);
            let max = n3.max(w3).max(ne3);
            prediction = prediction.clamp(min, max);
        }

        let mut max_error = true_err_w;
        for err in [true_err_n, true_err_nw, true_err_ne] {
            if err.abs() > max_error.abs() {
                max_error = err;
            }
        }
        let _ = nw3;
        ScPrediction {
            prediction,
            max_error: max_error as i32,
            subpred,
        }
    }

    #[inline(always)]
    fn record(&mut self, pred: ScPrediction, sample: i32) {
        let sample64 = i64::from(sample) << 3;
        let true_err = pred.prediction - sample64;
        let mut subpred_err = [0u32; 4];
        for i in 0..4 {
            subpred_err[i] = ((pred.subpred[i].abs_diff(sample64) + 3) >> 3) as u32;
        }

        let xu = self.x as usize;
        self.true_err_row[xu] = true_err as i32;
        self.subpred_err_row[xu] = subpred_err;
        self.x += 1;

        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row[0];
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row[0];
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if self.width <= 1 {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row[1];
                self.subpred_err_ne = self.subpred_err_row[1];
            }
        } else {
            self.true_err_w = true_err as i32;
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for i in 0..4 {
                self.subpred_err_n_w[i] = self.subpred_err_n_w[i].wrapping_add(subpred_err[i]);
            }
            if self.x + 1 >= self.width {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if self.y != 0 {
                let nx = self.x as usize;
                self.true_err_ne = self.true_err_row[nx + 1];
                self.subpred_err_ne = self.subpred_err_row[nx + 1];
            }
        }
    }
}

/// Bit-for-bit replica of `jxl-modular`'s `PredictorState` + `Properties`.
struct ChannelPredictorState {
    width: u32,
    prev_row: Vec<i32>,
    curr_row: Vec<i32>,
    sc: Option<SelfCorrectingState>,
    y: u32,
    x: u32,
    w: i32,
    n: i32,
    nw: i32,
    prev_grad: i32,
}

impl ChannelPredictorState {
    fn new(width: u32, use_sc: bool) -> Self {
        Self {
            width,
            prev_row: Vec::with_capacity(width as usize),
            curr_row: Vec::with_capacity(width as usize),
            sc: use_sc.then(|| SelfCorrectingState::new(width)),
            y: 0,
            x: 0,
            w: 0,
            n: 0,
            nw: 0,
            prev_grad: 0,
        }
    }

    #[inline(always)]
    fn nn(&self) -> i32 {
        self.curr_row
            .get(self.x as usize)
            .copied()
            .unwrap_or(self.n)
    }

    #[inline(always)]
    fn ne(&self) -> i32 {
        if self.prev_row.is_empty() || self.x + 1 >= self.width {
            self.n
        } else {
            self.prev_row[(self.x as usize) + 1]
        }
    }

    #[inline(always)]
    fn ww(&self) -> i32 {
        if let Some(px) = self.x.checked_sub(2) {
            self.curr_row[px as usize]
        } else {
            self.w
        }
    }

    #[inline(always)]
    fn step_properties(&self, channel_idx: u32) -> ([i32; 16], Option<ScPrediction>) {
        let ne = self.ne();
        let nn = self.nn();
        let ww = self.ww();
        let sc_pred = self
            .sc
            .as_ref()
            .map(|sc| sc.predict(self.n, self.nw, ne, self.w, nn));
        let w_nw = self.w.wrapping_sub(self.nw);
        let props = [
            channel_idx as i32,
            0, // stream_idx (only static-pruned if split on prop 1, which we never use)
            self.y as i32,
            self.x as i32,
            self.n.unsigned_abs() as i32,
            self.w.unsigned_abs() as i32,
            self.n,
            self.w,
            self.w.wrapping_sub(self.prev_grad),
            w_nw.wrapping_add(self.n),
            w_nw,
            self.nw.wrapping_sub(self.n),
            self.n.wrapping_sub(ne),
            self.n.wrapping_sub(nn),
            self.w.wrapping_sub(ww),
            sc_pred.map(|p| p.max_error).unwrap_or(0),
        ];
        (props, sc_pred)
    }

    #[inline(always)]
    fn predict(&self, pred: PredictorId, sc_pred: Option<ScPrediction>) -> i32 {
        match pred {
            PredictorId::Zero => 0,
            PredictorId::West => self.w,
            PredictorId::North => self.n,
            PredictorId::Gradient => {
                let n = i64::from(self.n);
                let w = i64::from(self.w);
                let nw = i64::from(self.nw);
                (n + w - nw).clamp(w.min(n), w.max(n)) as i32
            }
            PredictorId::SelfCorrecting => {
                let p = sc_pred.map(|s| s.prediction).unwrap_or(0);
                ((p + 3) >> 3) as i32
            }
        }
    }

    #[inline(always)]
    fn record(&mut self, prop9: i32, sc_pred: Option<ScPrediction>, sample: i32) {
        if let (Some(sc), Some(sp)) = (&mut self.sc, sc_pred) {
            sc.record(sp, sample);
        }
        let xu = self.x as usize;
        if xu < self.curr_row.len() {
            self.curr_row[xu] = sample;
        } else {
            self.curr_row.push(sample);
        }
        self.x += 1;

        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            std::mem::swap(&mut self.prev_row, &mut self.curr_row);
            self.prev_grad = 0;
            let n = self.prev_row[0];
            self.n = n;
            self.w = n;
            self.nw = n;
        } else {
            self.prev_grad = prop9;
            self.w = sample;
            if self.prev_row.is_empty() {
                self.nw = sample;
                self.n = sample;
            } else {
                self.nw = self.n;
                self.n = self.prev_row[self.x as usize];
            }
        }
    }
}

// ============================================================================
// Meta-Adaptive (MA) Decision Tree Representation & Evaluation
// ============================================================================

#[derive(Debug, Clone)]
enum MaTreeNode {
    /// If `props[property] > value` -> `left`, else (`<= value`) -> `right`.
    Decision {
        property: u32,
        value: i32,
        left: Box<MaTreeNode>,
        right: Box<MaTreeNode>,
    },
    Leaf {
        cluster: u8,
        predictor: PredictorId,
        offset: i32,
        mul_log: u32,
        mul_bits: u32,
    },
}

#[derive(Debug, Clone, Copy)]
struct LeafEval {
    cluster: u8,
    predictor: PredictorId,
    offset: i32,
    multiplier: u32,
    mul_shift: Option<u32>,
}

impl MaTreeNode {
    fn decision(property: u32, value: i32, left: Self, right: Self) -> Self {
        Self::Decision {
            property,
            value,
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    fn leaf(cluster: u8, predictor: PredictorId, multiplier: u32) -> Self {
        let mul = multiplier.max(1);
        let mul_log = mul.trailing_zeros().min(30);
        let mul_bits = (mul >> mul_log) - 1;
        Self::Leaf {
            cluster,
            predictor,
            offset: 0,
            mul_log,
            mul_bits,
        }
    }

    #[inline(always)]
    fn eval(&self, props: &[i32; 16]) -> LeafEval {
        let mut cur = self;
        loop {
            match cur {
                Self::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    if props[*property as usize] > *value {
                        cur = left;
                    } else {
                        cur = right;
                    }
                }
                &Self::Leaf {
                    cluster,
                    predictor,
                    offset,
                    mul_log,
                    mul_bits,
                } => {
                    let multiplier = (mul_bits + 1) << mul_log;
                    let mul_shift = (mul_bits == 0).then_some(mul_log);
                    return LeafEval {
                        cluster,
                        predictor,
                        offset,
                        multiplier,
                        mul_shift,
                    };
                }
            }
        }
    }

    fn uses_self_correcting_for_channel(&self, channel_idx: u32) -> bool {
        match self {
            Self::Decision {
                property: 0,
                value,
                left,
                right,
            } => {
                if (channel_idx as i32) > *value {
                    left.uses_self_correcting_for_channel(channel_idx)
                } else {
                    right.uses_self_correcting_for_channel(channel_idx)
                }
            }
            Self::Decision {
                property,
                left,
                right,
                ..
            } => {
                *property == 15
                    || left.uses_self_correcting_for_channel(channel_idx)
                    || right.uses_self_correcting_for_channel(channel_idx)
            }
            Self::Leaf { predictor, .. } => *predictor == PredictorId::SelfCorrecting,
        }
    }

    fn node_count(&self) -> usize {
        match self {
            Self::Decision { left, right, .. } => 1 + left.node_count() + right.node_count(),
            Self::Leaf { .. } => 1,
        }
    }

    fn max_depth(&self) -> usize {
        match self {
            Self::Decision { left, right, .. } => 1 + left.max_depth().max(right.max_depth()),
            Self::Leaf { .. } => 1,
        }
    }
}

/// Serialize the `MaConfig` tree nodes in BFS (level-order) and return the per-leaf cluster map
/// (`leaf_ctx -> raw_cluster_id`).
fn write_ma_tree_header(bw: &mut LsbBitWriter, root: &MaTreeNode) -> Vec<u8> {
    let mut ctx_streams: [Vec<u32>; 6] = Default::default();
    let mut seq: Vec<(u8, u32)> = Vec::with_capacity(64);
    let mut leaf_clusters = Vec::with_capacity(16);

    let mut queue = std::collections::VecDeque::with_capacity(32);
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        match node {
            MaTreeNode::Decision {
                property,
                value,
                left,
                right,
            } => {
                let p_tok = property + 1;
                let v_tok = pack_signed(*value);
                ctx_streams[1].push(p_tok);
                seq.push((1, p_tok));
                ctx_streams[0].push(v_tok);
                seq.push((0, v_tok));
                queue.push_back(left);
                queue.push_back(right);
            }
            &MaTreeNode::Leaf {
                cluster,
                predictor,
                offset,
                mul_log,
                mul_bits,
            } => {
                ctx_streams[1].push(0);
                seq.push((1, 0));
                let pred_tok = predictor as u32;
                ctx_streams[2].push(pred_tok);
                seq.push((2, pred_tok));
                let off_tok = pack_signed(offset);
                ctx_streams[3].push(off_tok);
                seq.push((3, off_tok));
                ctx_streams[4].push(mul_log);
                seq.push((4, mul_log));
                ctx_streams[5].push(mul_bits);
                seq.push((5, mul_bits));
                leaf_clusters.push(cluster);
            }
        }
    }

    // Compact empty tree contexts with non-empty ones or assign identity clusters 0..6.
    let cluster_map: Vec<u8> = (0..6u8).collect();
    let configs = [IntegerConfig::new(0, 0, 0); 6];
    encode_entropy_stream_no_lz77(bw, &cluster_map, &configs, &seq);
    leaf_clusters
}

// ============================================================================
// Stage 1 & 2: Transforms (Constant Check, Monotone Palette, Adaptive YCoCg-R)
// ============================================================================

struct ChannelPlane {
    width: u32,
    height: u32,
    samples: Vec<i32>,
}

/// Total IEEE-754 / integer monotone ordering key so sorted `Palette` entries form a smooth
/// monotonic curve (`-Inf < -finite < -0.0 < +0.0 < +finite < +Inf < NaNs`).
#[inline]
fn monotone_sort_key(raw: i32, bit_depth: JxlBitDepth) -> u64 {
    match bit_depth {
        JxlBitDepth::Float32 => {
            let bits = raw as u32;
            let is_nan = (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0;
            if is_nan {
                // Place all distinct NaNs at the very end, ordered deterministically by bit pattern.
                0x1_0000_0000u64 | u64::from(bits)
            } else if (bits & 0x8000_0000) != 0 {
                u64::from(!bits)
            } else {
                u64::from(bits ^ 0x8000_0000)
            }
        }
        JxlBitDepth::Float16 => {
            let bits = (raw as u32) & 0xFFFF;
            let is_nan = (bits & 0x7C00) == 0x7C00 && (bits & 0x03FF) != 0;
            if is_nan {
                0x1_0000_0000u64 | u64::from(bits)
            } else if (bits & 0x8000) != 0 {
                u64::from((!bits) & 0xFFFF)
            } else {
                u64::from(bits ^ 0x8000)
            }
        }
        JxlBitDepth::Uint8 | JxlBitDepth::Uint12 | JxlBitDepth::Uint16 => {
            (i64::from(raw) - i64::from(i32::MIN)) as u64
        }
    }
}

/// Attempt a 1-channel lossless `Palette` transform when the distinct value count `D` is small
/// enough and its estimated bit cost beats direct spatial prediction.
fn try_single_channel_palette(
    plane: &[i32],
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
) -> Option<(SubimageTransform, Vec<ChannelPlane>)> {
    let npix = plane.len();
    if npix < 64 {
        return None;
    }
    // ISO/IEC 18181-1 `Palette.nb_colours` supports up to `5376 + 65535 = 70_911`.
    let max_pal = if bit_depth == JxlBitDepth::Float32 {
        npix.clamp(2, 70_911)
    } else if bit_depth == JxlBitDepth::Uint8 {
        64.min(npix / 4)
    } else {
        (npix / 2).clamp(2, 16_384)
    };
    if max_pal < 2 {
        return None;
    }

    // Fast open-addressed hash table (power-of-two size >= 2 * max_pal).
    let cap = (max_pal * 2 + 1).next_power_of_two();
    let mask = cap - 1;
    const EMPTY: u32 = u32::MAX;
    let mut slot_idx = vec![EMPTY; cap];
    let mut keys = Vec::with_capacity(max_pal.min(1024));

    for &v in plane {
        let ku = v as u32;
        let mut h = (ku.wrapping_mul(0x9E37_79B1)) as usize & mask;
        loop {
            let entry = slot_idx[h];
            if entry == EMPTY {
                if keys.len() >= max_pal {
                    return None;
                }
                slot_idx[h] = keys.len() as u32;
                keys.push(v);
                break;
            }
            if keys[entry as usize] == v {
                break;
            }
            h = (h + 1) & mask;
        }
    }

    let d = keys.len();
    if d < 2 {
        // Constant plane: direct single-symbol leaf encodes in ~25 bytes without Palette header.
        return None;
    }

    keys.sort_unstable_by_key(|&v| monotone_sort_key(v, bit_depth));

    // Rebuild hash map -> sorted rank `0..d`.
    slot_idx.fill(EMPTY);
    for (rank, &v) in keys.iter().enumerate() {
        let mut h = ((v as u32).wrapping_mul(0x9E37_79B1)) as usize & mask;
        while slot_idx[h] != EMPTY {
            h = (h + 1) & mask;
        }
        slot_idx[h] = rank as u32;
    }

    let mut indices = Vec::with_capacity(npix);
    for &v in plane {
        let mut h = ((v as u32).wrapping_mul(0x9E37_79B1)) as usize & mask;
        loop {
            let rank = slot_idx[h];
            if keys[rank as usize] == v {
                indices.push(rank as i32);
                break;
            }
            h = (h + 1) & mask;
        }
    }

    // Estimate bit cost: Palette deltas (after power-of-two trailing-zero shift) + 2D index
    // gradient residuals vs direct 2D residuals.
    let pal_tz = channel_trailing_zeros(&keys);
    let mut pal_bits: u64 = 128; // transform header overhead
    let mut prev = 0i32;
    for &k in &keys {
        let diff = k.wrapping_sub(prev) >> pal_tz;
        pal_bits += residual_bit_cost(diff);
        prev = k;
    }
    let raw_idx_bits = estimate_plane_grad_bits(&indices, width, height);
    // Account for `SelfCorrecting` Weighted Predictor beating `ClampedGradient` on the integer
    // index grid (`planes[1]`), especially vs raw `Float32` where WP is unavailable.
    let idx_bits = if bit_depth == JxlBitDepth::Float32 {
        (raw_idx_bits * 86) / 100
    } else {
        raw_idx_bits
    };
    let direct_bits = estimate_plane_grad_bits(plane, width, height);

    if pal_bits + idx_bits >= (direct_bits * 97) / 100 {
        return None;
    }

    Some((
        SubimageTransform::Palette {
            num_c: 1,
            nb_colours: d as u32,
        },
        vec![
            ChannelPlane {
                width: d as u32,
                height: 1,
                samples: keys,
            },
            ChannelPlane {
                width,
                height,
                samples: indices,
            },
        ],
    ))
}

/// Attempt a 3- or 4-channel lossless `Palette` transform (`D <= 256` distinct pixel tuples,
/// e.g. categorical rasters, colormapped PNG-style tiles, contour/vector overlays).
fn try_multichannel_u8_palette(
    channels: &[Vec<i32>],
    width: u32,
    height: u32,
) -> Option<(SubimageTransform, Vec<ChannelPlane>)> {
    let num_c = channels.len();
    if !matches!(num_c, 3 | 4) {
        return None;
    }
    let npix = channels[0].len();
    if npix < 64 {
        return None;
    }
    const MAX_COLORS: usize = 256;
    const CAP: usize = 1024;
    const MASK: usize = CAP - 1;
    const EMPTY: u16 = u16::MAX;

    let mut slot_idx = [EMPTY; CAP];
    let mut slot_key = [0u32; CAP];
    let mut tuples: Vec<[u8; 4]> = Vec::with_capacity(64);

    let c0 = &channels[0];
    let c1 = &channels[1];
    let c2 = &channels[2];
    let c3 = channels.get(3);

    for i in 0..npix {
        let a = c3.map_or(255u8, |v| v[i] as u8);
        let packed = (u32::from(c0[i] as u8))
            | (u32::from(c1[i] as u8) << 8)
            | (u32::from(c2[i] as u8) << 16)
            | (u32::from(a) << 24);
        let mut h = (packed.wrapping_mul(0x9E37_79B1) >> 22) as usize & MASK;
        loop {
            let entry = slot_idx[h];
            if entry == EMPTY {
                if tuples.len() >= MAX_COLORS {
                    return None;
                }
                slot_idx[h] = tuples.len() as u16;
                slot_key[h] = packed;
                tuples.push([c0[i] as u8, c1[i] as u8, c2[i] as u8, a]);
                break;
            }
            if slot_key[h] == packed {
                break;
            }
            h = (h + 1) & MASK;
        }
    }

    let d = tuples.len();
    if d < 2 {
        return None;
    }

    // Sort palette entries by (A, Luma, Co, Cg) for smooth palette deltas and spatial indices.
    tuples.sort_unstable_by_key(|&[r, g, b, a]| {
        let luma = (u16::from(r) + 2 * u16::from(g) + u16::from(b)) >> 2;
        (a, luma, r, b)
    });

    slot_idx.fill(EMPTY);
    for (rank, &[r, g, b, a]) in tuples.iter().enumerate() {
        let packed =
            u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(a) << 24);
        let mut h = (packed.wrapping_mul(0x9E37_79B1) >> 22) as usize & MASK;
        while slot_idx[h] != EMPTY {
            h = (h + 1) & MASK;
        }
        slot_idx[h] = rank as u16;
        slot_key[h] = packed;
    }

    let mut indices = Vec::with_capacity(npix);
    for i in 0..npix {
        let a = c3.map_or(255u8, |v| v[i] as u8);
        let packed = (u32::from(c0[i] as u8))
            | (u32::from(c1[i] as u8) << 8)
            | (u32::from(c2[i] as u8) << 16)
            | (u32::from(a) << 24);
        let mut h = (packed.wrapping_mul(0x9E37_79B1) >> 22) as usize & MASK;
        while slot_key[h] != packed {
            h = (h + 1) & MASK;
        }
        indices.push(i32::from(slot_idx[h]));
    }

    let mut pal_samples = Vec::with_capacity(d * num_c);
    let mut pal_bits: u64 = 160;
    for comp in 0..num_c {
        let mut prev = 0i32;
        for tup in &tuples {
            let v = i32::from(tup[comp]);
            pal_samples.push(v);
            pal_bits += residual_bit_cost(v - prev);
            prev = v;
        }
    }

    let idx_bits = estimate_plane_grad_bits(&indices, width, height);
    let direct_bits: u64 = channels
        .iter()
        .map(|ch| estimate_plane_grad_bits(ch, width, height))
        .sum();
    if pal_bits + idx_bits >= (direct_bits * 92) / 100 {
        return None;
    }

    Some((
        SubimageTransform::Palette {
            num_c: num_c as u32,
            nb_colours: d as u32,
        },
        vec![
            ChannelPlane {
                width: d as u32,
                height: num_c as u32,
                samples: pal_samples,
            },
            ChannelPlane {
                width,
                height,
                samples: indices,
            },
        ],
    ))
}

/// Decide whether lossless `YCoCg-R` (`rct_type = 6`) beats identity RGB on the first 3 channels.
fn should_use_ycocgr(channels: &[Vec<i32>], width: u32, height: u32) -> bool {
    if channels.len() < 3 {
        return false;
    }
    let w = width as usize;
    let h = height as usize;
    let step_y = (h / 16).max(1);
    let mut rgb_cost = 0u64;
    let mut ycocg_cost = 0u64;

    let r_ch = &channels[0];
    let g_ch = &channels[1];
    let b_ch = &channels[2];

    for y in (1..h).step_by(step_y) {
        let row = y * w;
        let prow = (y - 1) * w;
        for x in 1..w {
            let idx = row + x;
            let w_idx = row + x - 1;
            let n_idx = prow + x;
            let nw_idx = prow + x - 1;

            for ch in [r_ch, g_ch, b_ch] {
                let pred = grad_i32(ch[n_idx], ch[w_idx], ch[nw_idx]);
                rgb_cost += residual_bit_cost(ch[idx].wrapping_sub(pred));
            }

            let (y0, co0, cg0) = forward_ycocgr_pixel(r_ch[idx], g_ch[idx], b_ch[idx]);
            let (yw, cow, cgw) = forward_ycocgr_pixel(r_ch[w_idx], g_ch[w_idx], b_ch[w_idx]);
            let (yn, con, cgn) = forward_ycocgr_pixel(r_ch[n_idx], g_ch[n_idx], b_ch[n_idx]);
            let (ynw, conw, cgnw) =
                forward_ycocgr_pixel(r_ch[nw_idx], g_ch[nw_idx], b_ch[nw_idx]);

            ycocg_cost += residual_bit_cost(y0 - grad_i32(yn, yw, ynw));
            ycocg_cost += residual_bit_cost(co0 - grad_i32(con, cow, conw));
            ycocg_cost += residual_bit_cost(cg0 - grad_i32(cgn, cgw, cgnw));
        }
    }
    if h <= 1 || w <= 1 {
        // Fallback 1D check on tiny 1xN / Nx1 strips
        for i in 1..r_ch.len() {
            rgb_cost += residual_bit_cost(r_ch[i] - r_ch[i - 1])
                + residual_bit_cost(g_ch[i] - g_ch[i - 1])
                + residual_bit_cost(b_ch[i] - b_ch[i - 1]);
            let (y0, co0, cg0) = forward_ycocgr_pixel(r_ch[i], g_ch[i], b_ch[i]);
            let (y1, co1, cg1) = forward_ycocgr_pixel(r_ch[i - 1], g_ch[i - 1], b_ch[i - 1]);
            ycocg_cost +=
                residual_bit_cost(y0 - y1) + residual_bit_cost(co0 - co1) + residual_bit_cost(cg0 - cg1);
        }
    }
    ycocg_cost < rgb_cost
}

/// Forward `YCoCg-R` matching `jxl-modular/src/transform/rct.rs:164-169`:
/// Inverse in `jxl-oxide`:
/// `tmp = a - (c >> 1); e = c + tmp; f = tmp - (b >> 1); d = f + b;`
/// where `(d, e, f) = (R, G, B)` and `(a, b, c) = (Y, Co, Cg)`.
#[inline(always)]
const fn forward_ycocgr_pixel(r: i32, g: i32, b: i32) -> (i32, i32, i32) {
    let co = r - b;
    let tmp = b + (co >> 1);
    let cg = g - tmp;
    let y = tmp + (cg >> 1);
    (y, co, cg)
}

#[inline(always)]
fn grad_i32(n: i32, w: i32, nw: i32) -> i32 {
    let n64 = i64::from(n);
    let w64 = i64::from(w);
    let nw64 = i64::from(nw);
    (n64 + w64 - nw64).clamp(w64.min(n64), w64.max(n64)) as i32
}

#[inline(always)]
fn residual_bit_cost(diff: i32) -> u64 {
    let z = pack_signed(diff);
    if z == 0 {
        1
    } else {
        u64::from(33 - z.leading_zeros())
    }
}

fn estimate_plane_grad_bits(plane: &[i32], width: u32, height: u32) -> u64 {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return 0;
    }
    let step_y = (h / 16).max(1);
    let mut sampled_rows = 0u64;
    let mut bits = 0u64;
    for y in (0..h).step_by(step_y) {
        sampled_rows += 1;
        let row = y * w;
        if y == 0 {
            let mut prev = 0i32;
            for x in 0..w {
                let v = plane[row + x];
                bits += residual_bit_cost(v.wrapping_sub(prev));
                prev = v;
            }
        } else {
            let prow = (y - 1) * w;
            bits += residual_bit_cost(plane[row].wrapping_sub(plane[prow]));
            for x in 1..w {
                let pred = grad_i32(plane[prow + x], plane[row + x - 1], plane[prow + x - 1]);
                bits += residual_bit_cost(plane[row + x].wrapping_sub(pred));
            }
        }
    }
    (bits * (h as u64)) / sampled_rows.max(1)
}

// ============================================================================
// Stage 3 & 4: Subimage MA Tree Construction & Residual Generation
// ============================================================================

fn channel_is_constant(samples: &[i32]) -> bool {
    let Some(&first) = samples.first() else {
        return true;
    };
    samples.iter().all(|&v| v == first)
}

fn channel_trailing_zeros(samples: &[i32]) -> u32 {
    let mut or_all = 0u32;
    for &v in samples {
        or_all |= v as u32;
        if (or_all & 1) != 0 {
            return 0;
        }
    }
    if or_all == 0 {
        0
    } else {
        or_all.trailing_zeros().min(30)
    }
}

/// Compare `SelfCorrecting` vs `Gradient` on 16 active contiguous rows of an integer plane.
fn prefers_self_correcting(plane: &[i32], width: u32, height: u32) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 {
        return false;
    }
    // Start at the first non-constant row so empty/transparent top margins do not skew sampling.
    let mut start_y = 0usize;
    while start_y + 8 < h {
        let r = &plane[start_y * w..(start_y + 1) * w];
        let c0 = r[0];
        if r.iter().any(|&v| v != c0) {
            break;
        }
        start_y += 1;
    }
    let end_y = (start_y + 16).min(h);
    let mut st_grad = ChannelPredictorState::new(width, false);
    let mut st_sc = ChannelPredictorState::new(width, true);
    let mut grad_bits = 0u64;
    let mut sc_bits = 0u64;

    for y in start_y..end_y {
        let row = y * w;
        for x in 0..w {
            let v = plane[row + x];
            let (pg, _) = st_grad.step_properties(0);
            let pred_g = st_grad.predict(PredictorId::Gradient, None);
            grad_bits += residual_bit_cost(v.wrapping_sub(pred_g));
            st_grad.record(pg[9], None, v);

            let (ps, sp) = st_sc.step_properties(0);
            let pred_s = st_sc.predict(PredictorId::SelfCorrecting, sp);
            sc_bits += residual_bit_cost(v.wrapping_sub(pred_s));
            st_sc.record(ps[9], sp, v);
        }
    }
    // Use SelfCorrecting when it saves at least 1.5% over Gradient.
    sc_bits * 200 < grad_bits * 197
}

/// Decide whether subtracting reference band `ref_ch` from `target_ch` (`Rct { rct_type: 1 }`)
/// lowers 2D `Gradient` residual cost by at least 3%.
fn should_subtract_ref_band(target_ch: &[i32], ref_ch: &[i32], width: u32, height: u32) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w < 2 || h < 2 {
        return false;
    }
    let step_y = (h / 16).max(1);
    let mut raw_cost = 0u64;
    let mut diff_cost = 0u64;
    for y in (1..h).step_by(step_y) {
        let row = y * w;
        let prow = (y - 1) * w;
        for x in 1..w {
            let idx = row + x;
            let w_idx = row + x - 1;
            let n_idx = prow + x;
            let nw_idx = prow + x - 1;

            let raw_pred = grad_i32(target_ch[n_idx], target_ch[w_idx], target_ch[nw_idx]);
            raw_cost += residual_bit_cost(target_ch[idx].wrapping_sub(raw_pred));

            let d0 = target_ch[idx].wrapping_sub(ref_ch[idx]);
            let dw = target_ch[w_idx].wrapping_sub(ref_ch[w_idx]);
            let dn = target_ch[n_idx].wrapping_sub(ref_ch[n_idx]);
            let dnw = target_ch[nw_idx].wrapping_sub(ref_ch[nw_idx]);
            diff_cost += residual_bit_cost(d0.wrapping_sub(grad_i32(dn, dw, dnw)));
        }
    }
    diff_cost * 100 < raw_cost * 97
}

#[inline(always)]
fn quant_deadzone_snap(val: i32, pred: i32, step: i32, dead: i32) -> i32 {
    let diff = val - pred;
    if diff.abs() <= dead {
        pred
    } else if diff > 0 {
        pred + ((diff + (step >> 1)) / step) * step
    } else {
        pred - (((-diff) + (step >> 1)) / step) * step
    }
}

/// Drift-free causal 2D near-lossless pre-filter for 8-bit visual color channels (`q_step > 1`).
///
/// Guarantees:
/// - Every pixel's reconstructed RGB/luma stays strictly within `±(q_step / 2)` of the input
///   and inside `0..=255`.
/// - Straight-alpha transparent pixels (`a == 0`) remain bit-exact `0` (`RGB == 0`), avoiding
///   any transparent-boundary residual bleed while preserving lossless alpha and full downstream
///   `Palette` / `YCoCg-R` / `SelfCorrecting` / `LZ77` / `rANS` compression.
fn prequantize_visual_u8_channels(
    raw_channels: &[Vec<i32>],
    width: u32,
    height: u32,
    color_channels: usize,
    has_alpha: bool,
    q_step: u32,
) -> Vec<Vec<i32>> {
    let npix = (width as usize) * (height as usize);
    let step = (q_step as i32).max(2);
    let max_err = (step / 2).max(1);
    let alpha = has_alpha.then(|| raw_channels[raw_channels.len() - 1].as_slice());

    let mut out = raw_channels.to_vec();
    if color_channels >= 3 && raw_channels.len() >= 3 && should_use_ycocgr(raw_channels, width, height) {
        let step_c = (step * 3) / 2;
        let dead_c = (step_c / 2).max(max_err);
        let mut st_y = ChannelPredictorState::new(width, false);
        let mut st_co = ChannelPredictorState::new(width, false);
        let mut st_cg = ChannelPredictorState::new(width, false);

        for idx in 0..npix {
            let (py, _) = st_y.step_properties(0);
            let (pco, _) = st_co.step_properties(1);
            let (pcg, _) = st_cg.step_properties(2);
            let pred_y = st_y.predict(PredictorId::Gradient, None);
            let pred_co = st_co.predict(PredictorId::Gradient, None);
            let pred_cg = st_cg.predict(PredictorId::Gradient, None);

            let (rq, gq, bq) = if alpha.is_some_and(|a| a[idx] == 0) {
                (0, 0, 0)
            } else {
                let r = raw_channels[0][idx];
                let g = raw_channels[1][idx];
                let b = raw_channels[2][idx];
                let (yt, cot, cgt) = forward_ycocgr_pixel(r, g, b);
                let yq = quant_deadzone_snap(yt, pred_y, step, max_err);
                let coq = quant_deadzone_snap(cot, pred_co, step_c, dead_c);
                let cgq = quant_deadzone_snap(cgt, pred_cg, step_c, dead_c);
                let tmp = yq - (cgq >> 1);
                let gi = cgq + tmp;
                let bi = tmp - (coq >> 1);
                let ri = bi + coq;
                (
                    ri.clamp((r - max_err).max(0), (r + max_err).min(255)),
                    gi.clamp((g - max_err).max(0), (g + max_err).min(255)),
                    bi.clamp((b - max_err).max(0), (b + max_err).min(255)),
                )
            };
            out[0][idx] = rq;
            out[1][idx] = gq;
            out[2][idx] = bq;
            let (yr, cor, cgr) = forward_ycocgr_pixel(rq, gq, bq);
            st_y.record(py[9], None, yr);
            st_co.record(pco[9], None, cor);
            st_cg.record(pcg[9], None, cgr);
        }
    } else {
        for (ch_idx, ch_out) in out.iter_mut().enumerate().take(color_channels) {
            let mut st = ChannelPredictorState::new(width, false);
            for (idx, slot) in ch_out.iter_mut().enumerate() {
                let (p, _) = st.step_properties(ch_idx as u32);
                let pred = st.predict(PredictorId::Gradient, None);
                let vq = if alpha.is_some_and(|a| a[idx] == 0) {
                    0
                } else {
                    let v = *slot;
                    quant_deadzone_snap(v, pred, step, max_err)
                        .clamp((v - max_err).max(0), (v + max_err).min(255))
                };
                *slot = vq;
                st.record(p[9], None, vq);
            }
        }
    }
    out
}

/// Compare `SelfCorrecting` vs `Gradient` on 16 active contiguous rows of a `Float32` bitcast plane,
/// accumulating bit costs only on finite same-sign interior pixels (matching `finite_interior` leaves).
fn prefers_self_correcting_f32(plane: &[i32], width: u32, height: u32) -> bool {
    const NEG_FIN_MAX: i32 = -8_388_609;
    const POS_FIN_MAX: i32 = 0x7F7F_FFFF;
    let is_pos_fin = |v: i32| (0..=POS_FIN_MAX).contains(&v);
    let is_neg_fin = |v: i32| v <= NEG_FIN_MAX;

    let w = width as usize;
    let h = height as usize;
    if w < 8 || h < 8 {
        return false;
    }
    let mut start_y = 0usize;
    while start_y + 8 < h {
        let r = &plane[start_y * w..(start_y + 1) * w];
        if r.iter().any(|&v| is_pos_fin(v) || is_neg_fin(v)) && r.iter().any(|&v| v != r[0]) {
            break;
        }
        start_y += 1;
    }
    let end_y = (start_y + 16).min(h);
    let mut st_grad = ChannelPredictorState::new(width, false);
    let mut st_sc = ChannelPredictorState::new(width, true);
    let mut grad_bits = 0u64;
    let mut sc_bits = 0u64;
    let mut counted = 0u32;

    for y in start_y..end_y {
        let row = y * w;
        for x in 0..w {
            let v = plane[row + x];
            let (pg, _) = st_grad.step_properties(0);
            let pred_g = st_grad.predict(PredictorId::Gradient, None);
            st_grad.record(pg[9], None, v);

            let (ps, sp) = st_sc.step_properties(0);
            let pred_s = st_sc.predict(PredictorId::SelfCorrecting, sp);
            st_sc.record(ps[9], sp, v);

            let n = ps[6];
            let w_nb = ps[7];
            let same_sign_finite = (is_pos_fin(n) && is_pos_fin(w_nb) && is_pos_fin(v))
                || (is_neg_fin(n) && is_neg_fin(w_nb) && is_neg_fin(v));
            if same_sign_finite {
                grad_bits += residual_bit_cost(v.wrapping_sub(pred_g));
                sc_bits += residual_bit_cost(v.wrapping_sub(pred_s));
                counted += 1;
            }
        }
    }
    counted >= 64 && sc_bits * 200 < grad_bits * 198
}

/// Build the `Float32` NaN / Sign / Multi-scale Smoothness subtree for a single channel
/// (`7` clusters `0..=6`, multiplier `mul`, finite interior predictor `interior_pred`).
///
/// Signed `i32` intervals of IEEE-754 `f32::to_bits() as i32`:
/// - `i32::MIN ..= -8_388_609`: negative finite (including `-0.0`)
/// - `-8_388_608 ..= -1`: `-Inf` and negative `NaN`
/// - `0 ..= 2_139_095_039` (`0x7F7F_FFFF`): positive finite (including `+0.0`)
/// - `2_139_095_040 ..= i32::MAX`: `+Inf` and positive `NaN`
fn build_float32_channel_subtree(mul: u32, interior_pred: PredictorId) -> MaTreeNode {
    const NEG_FIN_MAX: i32 = -8_388_609;
    const POS_FIN_MAX: i32 = 0x7F7F_FFFF;

    let finite_interior = if interior_pred == PredictorId::SelfCorrecting {
        // 5-bucket WP `max_error` (`prop 15`, scaled by `<< 3`) variance ladder:
        // <= 256 (32 ULPs), <= 4096 (512 ULPs), <= 65536 (8192 ULPs), <= 1048576 (131k ULPs), > 131k ULPs.
        let band_0_1 = MaTreeNode::decision(
            15,
            256,
            MaTreeNode::leaf(3, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -257,
                MaTreeNode::leaf(2, interior_pred, mul),
                MaTreeNode::leaf(3, interior_pred, mul),
            ),
        );
        let band_2 = MaTreeNode::decision(
            15,
            4096,
            MaTreeNode::leaf(4, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -4097,
                band_0_1,
                MaTreeNode::leaf(4, interior_pred, mul),
            ),
        );
        let band_3 = MaTreeNode::decision(
            15,
            65_536,
            MaTreeNode::leaf(5, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -65_537,
                band_2,
                MaTreeNode::leaf(5, interior_pred, mul),
            ),
        );
        MaTreeNode::decision(
            15,
            1_048_576,
            MaTreeNode::leaf(6, interior_pred, mul),
            MaTreeNode::decision(
                15,
                -1_048_577,
                band_3,
                MaTreeNode::leaf(6, interior_pred, mul),
            ),
        )
    } else {
        // 5-bucket variance ladder on `prop 10 = W - NW` (`|W - NW|` bands: <=16, <=512, <=16384, <=524288, >524288)
        let ultra_or_smooth = MaTreeNode::decision(
            10,
            16,
            MaTreeNode::leaf(3, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -17,
                MaTreeNode::decision(
                    11,
                    16,
                    MaTreeNode::leaf(3, PredictorId::Gradient, mul),
                    MaTreeNode::decision(
                        11,
                        -17,
                        MaTreeNode::leaf(2, PredictorId::Gradient, mul),
                        MaTreeNode::leaf(3, PredictorId::Gradient, mul),
                    ),
                ),
                MaTreeNode::leaf(3, PredictorId::Gradient, mul),
            ),
        );
        let smooth_band = MaTreeNode::decision(
            10,
            512,
            MaTreeNode::leaf(4, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -513,
                ultra_or_smooth,
                MaTreeNode::leaf(4, PredictorId::Gradient, mul),
            ),
        );
        let med_band = MaTreeNode::decision(
            10,
            16_384,
            MaTreeNode::leaf(5, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -16_385,
                smooth_band,
                MaTreeNode::leaf(5, PredictorId::Gradient, mul),
            ),
        );
        MaTreeNode::decision(
            10,
            524_288,
            MaTreeNode::leaf(6, PredictorId::Gradient, mul),
            MaTreeNode::decision(
                10,
                -524_289,
                med_band,
                MaTreeNode::leaf(6, PredictorId::Gradient, mul),
            ),
        )
    };

    // Given N is non-finite: if W is finite -> West (cluster 1); else -> West (cluster 0, NaN run!)
    let n_nonfinite_branch = MaTreeNode::decision(
        7, // W
        -1,
        // W >= 0: PosNonFinite (> POS_FIN_MAX) vs PosFinite (<= POS_FIN_MAX)
        MaTreeNode::decision(
            7,
            POS_FIN_MAX,
            MaTreeNode::leaf(0, PredictorId::West, mul),
            MaTreeNode::leaf(1, PredictorId::West, mul),
        ),
        // W < 0: NegNonFinite (> NEG_FIN_MAX) vs NegFinite (<= NEG_FIN_MAX)
        MaTreeNode::decision(
            7,
            NEG_FIN_MAX,
            MaTreeNode::leaf(0, PredictorId::West, mul),
            MaTreeNode::leaf(1, PredictorId::West, mul),
        ),
    );

    // Given N is positive finite (`0..=POS_FIN_MAX`):
    // - W > POS_FIN_MAX (PosNonFinite) -> North (cluster 1)
    // - 0 <= W <= POS_FIN_MAX (PosFinite, same sign!) -> finite_interior
    // - NEG_FIN_MAX < W <= -1 (NegNonFinite) -> North (cluster 1)
    // - W <= NEG_FIN_MAX (NegFinite, zero-crossing!) -> North (cluster 1)
    let n_pos_finite_branch = MaTreeNode::decision(
        7,
        -1,
        MaTreeNode::decision(
            7,
            POS_FIN_MAX,
            MaTreeNode::leaf(1, PredictorId::North, mul),
            finite_interior.clone(),
        ),
        MaTreeNode::leaf(1, PredictorId::North, mul),
    );

    // Given N is negative finite (`<= NEG_FIN_MAX`):
    // - W <= NEG_FIN_MAX (NegFinite, same sign!) -> finite_interior
    // - otherwise (W non-finite or positive zero-crossing) -> North (cluster 1)
    let n_neg_finite_branch = MaTreeNode::decision(
        7,
        NEG_FIN_MAX,
        MaTreeNode::leaf(1, PredictorId::North, mul),
        finite_interior,
    );

    // Root split on prop 6 (N):
    MaTreeNode::decision(
        6,
        -1,
        // N >= 0
        MaTreeNode::decision(6, POS_FIN_MAX, n_nonfinite_branch.clone(), n_pos_finite_branch),
        // N < 0
        MaTreeNode::decision(6, NEG_FIN_MAX, n_nonfinite_branch, n_neg_finite_branch),
    )
}

/// Build a 3-bucket variance-adaptive integer subtree (`base_cluster .. base_cluster + 3`)
/// using either `SelfCorrecting` (splitting on `prop 15` `max_error` + `prop 10`) or `Gradient`
/// (splitting on `prop 10 = W - NW` and `prop 11 = NW - N`).
fn build_integer_channel_subtree(
    base_cluster: u8,
    pred: PredictorId,
    mul: u32,
    t_flat: i32,
    t_edge: i32,
) -> MaTreeNode {
    if pred == PredictorId::SelfCorrecting {
        // Note: in SelfCorrectingPredictor, `max_error` is scaled by `<< 3` (signed!).
        let e1 = t_flat.saturating_mul(8).max(8);
        let e2 = t_edge.saturating_mul(8).max(32);
        let flat_or_med = MaTreeNode::decision(
            15,
            e1,
            MaTreeNode::leaf(base_cluster + 1, pred, mul),
            MaTreeNode::decision(
                15,
                -e1 - 1,
                MaTreeNode::leaf(base_cluster, pred, mul),
                MaTreeNode::leaf(base_cluster + 1, pred, mul),
            ),
        );
        MaTreeNode::decision(
            15,
            e2,
            MaTreeNode::leaf(base_cluster + 2, pred, mul),
            MaTreeNode::decision(
                15,
                -e2 - 1,
                flat_or_med,
                MaTreeNode::leaf(base_cluster + 2, pred, mul),
            ),
        )
    } else {
        let flat_node = MaTreeNode::decision(
            11,
            t_flat,
            MaTreeNode::leaf(base_cluster + 1, pred, mul),
            MaTreeNode::decision(
                11,
                -t_flat - 1,
                MaTreeNode::leaf(base_cluster, pred, mul),
                MaTreeNode::leaf(base_cluster + 1, pred, mul),
            ),
        );
        let med_or_flat = MaTreeNode::decision(
            10,
            t_flat,
            MaTreeNode::leaf(base_cluster + 1, pred, mul),
            MaTreeNode::decision(
                10,
                -t_flat - 1,
                flat_node,
                MaTreeNode::leaf(base_cluster + 1, pred, mul),
            ),
        );
        MaTreeNode::decision(
            10,
            t_edge,
            MaTreeNode::leaf(base_cluster + 2, pred, mul),
            MaTreeNode::decision(
                10,
                -t_edge - 1,
                med_or_flat,
                MaTreeNode::leaf(base_cluster + 2, pred, mul),
            ),
        )
    }
}

/// Stitch per-channel subtrees together by splitting on `property 0` (`channel`).
fn build_channel_dispatch_tree(per_channel: &[MaTreeNode]) -> MaTreeNode {
    fn rec(slice: &[MaTreeNode], offset: usize) -> MaTreeNode {
        if slice.len() == 1 {
            return slice[0].clone();
        }
        let mid = slice.len() / 2;
        let split_val = (offset + mid - 1) as i32;
        // Left is `channel > split_val` (`slice[mid..]`), Right is `channel <= split_val` (`slice[..mid]`)
        let left = rec(&slice[mid..], offset + mid);
        let right = rec(&slice[..mid], offset);
        MaTreeNode::decision(0, split_val, left, right)
    }
    rec(per_channel, 0)
}

#[allow(clippy::too_many_arguments)]
fn encode_subimage(
    bw: &mut LsbBitWriter,
    raw_channels: &[Vec<i32>],
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    color_channels: usize,
    has_alpha: bool,
    q_step: u32,
) {
    let prequant_storage = (q_step > 1 && bit_depth == JxlBitDepth::Uint8).then(|| {
        prequantize_visual_u8_channels(
            raw_channels,
            width,
            height,
            color_channels,
            has_alpha,
            q_step,
        )
    });
    let eff_channels: &[Vec<i32>] = prequant_storage.as_deref().unwrap_or(raw_channels);

    // Fast path 0: all channels are constant 0 (e.g. empty transparent tile) -> 1-leaf Zero tree
    // with single-symbol Prefix alphabet_size=1 (0 payload bits, 0 allocations)!
    if eff_channels.iter().all(|ch| ch.iter().all(|&v| v == 0)) {
        write_modular_header(bw, &[]);
        write_trivial_zero_ma_config(bw);
        return;
    }

    // Stage 1 & 2: Choose lossless Palette or Reversible Color / Inter-Band Transform.
    let mut transforms: Vec<SubimageTransform> = Vec::new();
    let planes: Vec<ChannelPlane> = if eff_channels.len() == 1 {
        if let Some((tr, pal_planes)) =
            try_single_channel_palette(&eff_channels[0], width, height, bit_depth)
        {
            transforms.push(tr);
            pal_planes
        } else {
            vec![ChannelPlane {
                width,
                height,
                samples: eff_channels[0].clone(),
            }]
        }
    } else if bit_depth == JxlBitDepth::Uint8
        && matches!(eff_channels.len(), 3 | 4)
        && let Some((tr, pal_planes)) = try_multichannel_u8_palette(eff_channels, width, height)
    {
        transforms.push(tr);
        pal_planes
    } else if !bit_depth.is_float() && eff_channels.len() >= 3 {
        let mut work = eff_channels.to_vec();
        // Decorrelate extra scientific bands `k >= 3` (excluding any trailing alpha mask) via
        // `Rct { begin_c: k - 2, rct_type: 1 }` (`band[k]' = band[k] - band[k - 2]`) in descending
        // order so reverse-order decoder inversion restores each band against its untouched reference.
        let spectral_end = if has_alpha {
            work.len() - 1
        } else {
            work.len()
        };
        for k in (3..spectral_end).rev() {
            if should_subtract_ref_band(&work[k], &work[k - 2], width, height) {
                transforms.push(SubimageTransform::Rct {
                    begin_c: (k - 2) as u32,
                    rct_type: 1,
                });
                let (head, tail) = work.split_at_mut(k);
                let ref_band = &head[k - 2];
                for (dst, &r) in tail[0].iter_mut().zip(ref_band.iter()) {
                    *dst = dst.wrapping_sub(r);
                }
            }
        }
        if should_use_ycocgr(&work, width, height) {
            transforms.push(SubimageTransform::Rct {
                begin_c: 0,
                rct_type: 6,
            });
            let npix = work[0].len();
            let (first3, _) = work.split_at_mut(3);
            let (c0, rest) = first3.split_at_mut(1);
            let (c1, c2) = rest.split_at_mut(1);
            for i in 0..npix {
                let (y, co, cg) = forward_ycocgr_pixel(c0[0][i], c1[0][i], c2[0][i]);
                c0[0][i] = y;
                c1[0][i] = co;
                c2[0][i] = cg;
            }
        }
        work.into_iter()
            .map(|samples| ChannelPlane {
                width,
                height,
                samples,
            })
            .collect()
    } else {
        eff_channels
            .iter()
            .map(|ch| ChannelPlane {
                width,
                height,
                samples: ch.clone(),
            })
            .collect()
    };

    let has_palette = transforms
        .iter()
        .any(|t| matches!(t, SubimageTransform::Palette { .. }));

    // Stage 3 & 4: Build MA tree tailored to the transformed planes.
    let (t_flat, t_edge) = match bit_depth {
        JxlBitDepth::Uint8 => (2i32, 20i32),
        JxlBitDepth::Uint12 => (16i32, 192i32),
        JxlBitDepth::Uint16 | JxlBitDepth::Float16 => (32i32, 512i32),
        JxlBitDepth::Float32 => (16i32, 1024i32),
    };

    let root = if has_palette {
        // Plane 0 is the sorted palette (1 x D or num_c x D): Predictor::West in cluster 0.
        // Plane 1 is the 2D index grid (W x H): WP or Gradient 3-bucket subtree in clusters 1..=3.
        let use_wp_idx = prefers_self_correcting(&planes[1].samples, planes[1].width, planes[1].height);
        let idx_pred = if use_wp_idx {
            PredictorId::SelfCorrecting
        } else {
            PredictorId::Gradient
        };
        let pal_max = (planes[0].width as i32).max(4);
        let idx_t1 = (pal_max / 64).clamp(1, 16);
        let idx_t2 = (pal_max / 8).clamp(4, 256);
        let pal_tz = channel_trailing_zeros(&planes[0].samples);
        let ch0_tree = MaTreeNode::leaf(0, PredictorId::West, 1u32 << pal_tz);
        let ch1_tree = build_integer_channel_subtree(1, idx_pred, 1, idx_t1, idx_t2);
        build_channel_dispatch_tree(&[ch0_tree, ch1_tree])
    } else if bit_depth == JxlBitDepth::Float32 {
        let mut ch_trees = Vec::with_capacity(planes.len());
        for pl in &planes {
            if channel_is_constant(&pl.samples) {
                let c0 = pl.samples.first().copied().unwrap_or(0);
                ch_trees.push(MaTreeNode::Leaf {
                    cluster: 0,
                    predictor: PredictorId::Zero,
                    offset: c0,
                    mul_log: 0,
                    mul_bits: 0,
                });
            } else {
                let tz = channel_trailing_zeros(&pl.samples);
                let interior_pred = if tz == 0
                    && prefers_self_correcting_f32(&pl.samples, pl.width, pl.height)
                {
                    PredictorId::SelfCorrecting
                } else {
                    PredictorId::Gradient
                };
                ch_trees.push(build_float32_channel_subtree(1u32 << tz, interior_pred));
            }
        }
        build_channel_dispatch_tree(&ch_trees)
    } else {
        // Integer / Float16 direct planes (1 to N channels)
        let mut ch_trees = Vec::with_capacity(planes.len());
        for (i, pl) in planes.iter().enumerate() {
            if channel_is_constant(&pl.samples) {
                let c0 = pl.samples.first().copied().unwrap_or(0);
                ch_trees.push(MaTreeNode::Leaf {
                    cluster: 0,
                    predictor: PredictorId::Zero,
                    offset: c0,
                    mul_log: 0,
                    mul_bits: 0,
                });
                continue;
            }

            // Group channels into at most 2 cluster triads (`0..3` for luma/band0, `3..6` for
            // chroma/extra) so total clusters stay <= 7 (+1 LZ77 = 8 <= 3-bit simple cluster map).
            let base_cluster = if planes.len() == 1 || i == 0 { 0u8 } else { 3u8 };

            let tz = if bit_depth == JxlBitDepth::Float16 {
                0
            } else {
                channel_trailing_zeros(&pl.samples)
            };
            if tz >= 2 {
                // Exact power-of-two trailing-zero multiplier beats WP whenever >= 2 LSBs are 0.
                ch_trees.push(build_integer_channel_subtree(
                    base_cluster,
                    PredictorId::Gradient,
                    1u32 << tz,
                    t_flat,
                    t_edge,
                ));
            } else if bit_depth != JxlBitDepth::Float16
                && prefers_self_correcting(&pl.samples, pl.width, pl.height)
            {
                ch_trees.push(build_integer_channel_subtree(
                    base_cluster,
                    PredictorId::SelfCorrecting,
                    1,
                    t_flat,
                    t_edge,
                ));
            } else {
                ch_trees.push(build_integer_channel_subtree(
                    base_cluster,
                    PredictorId::Gradient,
                    1u32 << tz,
                    t_flat,
                    t_edge,
                ));
            }
        }
        build_channel_dispatch_tree(&ch_trees)
    };

    // Enforce ISO/IEC 18181-1 / `jxl-modular` local MA-tree node budget `(1024 + local_samples)`
    // and depth limit `2048`. For tiny multi-band tiles (e.g. `2x1 x 64-band Float32`), per-channel
    // trees can exceed `1024 + local_samples`; fall back to a channel-agnostic shared subtree.
    let raw_samples: u64 = eff_channels.iter().map(|c| c.len() as u64).sum();
    let plane_samples: u64 = planes
        .iter()
        .map(|p| u64::from(p.width) * u64::from(p.height))
        .sum();
    let local_samples = raw_samples.min(plane_samples);
    let node_limit = (1024 + local_samples).min(1 << 20) as usize;
    let root = if root.node_count() >= node_limit || root.max_depth() >= 2048 {
        let shared = if !has_palette && bit_depth == JxlBitDepth::Float32 {
            build_float32_channel_subtree(1, PredictorId::Gradient)
        } else if !has_palette {
            build_integer_channel_subtree(0, PredictorId::Gradient, 1, t_flat, t_edge)
        } else {
            MaTreeNode::leaf(0, PredictorId::Gradient, 1)
        };
        if shared.node_count() < node_limit && shared.max_depth() < 2048 {
            shared
        } else {
            MaTreeNode::leaf(0, PredictorId::Gradient, 1)
        }
    } else {
        root
    };

    // Simulate predictor state & emit packed `(raw_cluster, packed_residual)` sequence.
    let total_samples: usize = planes.iter().map(|p| p.samples.len()).sum();
    let mut seq: Vec<(u8, u32)> = Vec::with_capacity(total_samples);

    for (ch_idx, pl) in planes.iter().enumerate() {
        let use_sc = root.uses_self_correcting_for_channel(ch_idx as u32);
        let mut pred_state = ChannelPredictorState::new(pl.width, use_sc);

        for &val in &pl.samples {
            let (props, sc_pred) = pred_state.step_properties(ch_idx as u32);
            let leaf = root.eval(&props);
            let pred = pred_state.predict(leaf.predictor, sc_pred);

            let diff = val.wrapping_sub(pred).wrapping_sub(leaf.offset);
            let q = if let Some(shift) = leaf.mul_shift {
                debug_assert_eq!((diff as u32) & ((1u32 << shift) - 1), 0);
                diff >> shift
            } else {
                diff / (leaf.multiplier as i32)
            };
            let recon = q
                .wrapping_mul(leaf.multiplier as i32)
                .wrapping_add(leaf.offset)
                .wrapping_add(pred);
            debug_assert_eq!(recon, val);
            seq.push((leaf.cluster, pack_signed(q)));
            pred_state.record(props[9], sc_pred, recon);
        }
    }

    let dist_multiplier = planes.iter().map(|p| p.width).max().unwrap_or(0);
    write_modular_header(bw, &transforms);
    let leaf_raw_clusters = write_ma_tree_header(bw, &root);

    // Renumber active leaf clusters densely `0..num_active_clusters` so `read_clusters` never
    // encounters a `ClusterHole` even if a branch of the MA tree had noleaves or unused IDs.
    let mut raw_to_dense = [u8::MAX; 256];
    let mut next_dense = 0u8;
    let mut leaf_cluster_map = Vec::with_capacity(leaf_raw_clusters.len());
    for &rc in &leaf_raw_clusters {
        if raw_to_dense[rc as usize] == u8::MAX {
            raw_to_dense[rc as usize] = next_dense;
            next_dense += 1;
        }
        leaf_cluster_map.push(raw_to_dense[rc as usize]);
    }
    for (c, _) in &mut seq {
        *c = raw_to_dense[*c as usize];
    }

    encode_data_entropy_stream(bw, &leaf_cluster_map, &seq, dist_multiplier);
}

// ============================================================================
// Stage 5: Hybrid IntegerConfig + O(1) 1D/2D LZ77 + 12-bit rANS / Simple Prefix
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct IntegerConfig {
    split_exponent: u32,
    split: u32,
    msb_in_token: u32,
    lsb_in_token: u32,
}

impl IntegerConfig {
    #[inline]
    const fn new(split_exponent: u32, msb_in_token: u32, lsb_in_token: u32) -> Self {
        Self {
            split_exponent,
            split: 1u32 << split_exponent,
            msb_in_token,
            lsb_in_token,
        }
    }
}

/// Candidate `IntegerConfig`s whose maximum token for `u32::MAX` (`e = 31`) is strictly `< 224`
/// (`LZ77_MIN_SYMBOL`), guaranteeing zero collision with LZ77 length tokens and `token < 256`
/// for 12-bit rANS (`log_alphabet_size <= 8`).
const SAFE_INT_CONFIGS: [IntegerConfig; 14] = [
    IntegerConfig::new(0, 0, 0), // max token 32
    IntegerConfig::new(2, 0, 0), // max token 33
    IntegerConfig::new(3, 1, 0), // max token 65
    IntegerConfig::new(4, 1, 0), // max token 71
    IntegerConfig::new(4, 2, 0), // max token 127
    IntegerConfig::new(4, 1, 1), // max token 127
    IntegerConfig::new(5, 1, 0), // max token 85
    IntegerConfig::new(5, 1, 1), // max token 139
    IntegerConfig::new(5, 2, 0), // max token 139
    IntegerConfig::new(6, 1, 0), // max token 115
    IntegerConfig::new(6, 1, 1), // max token 167
    IntegerConfig::new(6, 2, 0), // max token 167
    IntegerConfig::new(7, 0, 0), // max token 152
    IntegerConfig::new(7, 1, 0), // max token 177
];

#[inline(always)]
fn encode_hybrid_uint(cfg: IntegerConfig, val: u32) -> (u32, u32, u32) {
    if val < cfg.split {
        return (val, 0, 0);
    }
    let e = 31 - val.leading_zeros();
    let in_tok = cfg.msb_in_token + cfg.lsb_in_token;
    let nbits = e - in_tok;
    let low_bits = if cfg.lsb_in_token == 0 {
        0
    } else {
        val & ((1u32 << cfg.lsb_in_token) - 1)
    };
    let msb_val = if cfg.msb_in_token == 0 {
        0
    } else {
        (val >> (nbits + cfg.lsb_in_token)) & ((1u32 << cfg.msb_in_token) - 1)
    };
    let rest_bits = if nbits == 0 {
        0
    } else if nbits == 32 {
        val >> cfg.lsb_in_token
    } else {
        (val >> cfg.lsb_in_token) & ((1u32 << nbits) - 1)
    };
    let token = cfg.split
        + (((e - cfg.split_exponent) << in_tok) | (msb_val << cfg.lsb_in_token) | low_bits);
    (token, rest_bits, nbits)
}

fn write_integer_config(bw: &mut LsbBitWriter, cfg: IntegerConfig, log_alphabet_size: u32) {
    let split_bits = add_log2_ceil(log_alphabet_size);
    bw.write_bits(cfg.split_exponent, split_bits);
    if cfg.split_exponent != log_alphabet_size {
        let msb_bits = add_log2_ceil(cfg.split_exponent);
        bw.write_bits(cfg.msb_in_token, msb_bits);
        let lsb_bits = add_log2_ceil(cfg.split_exponent - cfg.msb_in_token);
        bw.write_bits(cfg.lsb_in_token, lsb_bits);
    }
}

fn write_cluster_map(bw: &mut LsbBitWriter, cluster_map: &[u8]) {
    let num_dist = cluster_map.len();
    if num_dist <= 1 {
        return;
    }
    let max_c = cluster_map.iter().copied().max().unwrap_or(0);
    let num_clusters = u32::from(max_c) + 1;
    if num_clusters <= 8 {
        // Simple cluster descriptor: `1` + `2`-bit `nbits` + `num_dist * nbits`
        let nbits = if num_clusters <= 1 {
            0
        } else {
            (num_clusters - 1).ilog2() + 1
        };
        bw.write_bool(true);
        bw.write_bits(nbits, 2);
        for &c in cluster_map {
            bw.write_bits(u32::from(c), nbits);
        }
    } else {
        // Complex cluster descriptor without MTF
        bw.write_bool(false);
        bw.write_bool(false); // use_mtf = false
        let seq: Vec<(u8, u32)> = cluster_map.iter().map(|&c| (0u8, u32::from(c))).collect();
        encode_entropy_stream_no_lz77(bw, &[0], &[IntegerConfig::new(0, 0, 0)], &seq);
    }
}

#[inline(always)]
fn log2_fixed_q8(x: u32) -> u64 {
    // 256 * log2(1 + k/16) for k in 0..16
    const FRAC_Q8: [u64; 16] = [
        0, 22, 44, 64, 82, 100, 117, 134, 150, 165, 179, 193, 207, 220, 232, 244,
    ];
    debug_assert!(x > 0);
    let e = 31 - x.leading_zeros();
    let frac = if e >= 4 {
        ((x >> (e - 4)) & 0xF) as usize
    } else {
        ((x << (4 - e)) & 0xF) as usize
    };
    (u64::from(e) << 8) + FRAC_Q8[frac]
}

/// Choose the lowest-entropy `IntegerConfig` for a single cluster's values.
fn pick_best_integer_config(values: &[u32]) -> IntegerConfig {
    if values.is_empty() {
        return IntegerConfig::new(0, 0, 0);
    }
    let step = (values.len() / 2048).max(1);
    let mut best_cfg = SAFE_INT_CONFIGS[0];
    let mut best_cost = u64::MAX;

    for &cfg in &SAFE_INT_CONFIGS {
        let mut counts = [0u32; 224];
        let mut extra_bits = 0u64;
        let mut total = 0u32;
        for &v in values.iter().step_by(step) {
            let (tok, _, nb) = encode_hybrid_uint(cfg, v);
            counts[tok as usize] += 1;
            extra_bits += u64::from(nb);
            total += 1;
        }
        if total == 0 {
            continue;
        }
        // Sub-bit Q8 fixed-point Shannon entropy + rANS histogram header penalty (~5.5 bits/sym).
        let total_log2_q8 = log2_fixed_q8(total);
        let mut sym_bits_q8 = 0u64;
        let mut active = 0u64;
        for &c in &counts {
            if c > 0 {
                active += 1;
                let len_q8 = total_log2_q8.saturating_sub(log2_fixed_q8(c)).max(2);
                sym_bits_q8 += u64::from(c) * len_q8;
            }
        }
        let cost_q8 = sym_bits_q8 + (extra_bits << 8) + active * (11 << 7);
        if cost_q8 < best_cost {
            best_cost = cost_q8;
            best_cfg = cfg;
        }
    }
    best_cfg
}

#[derive(Clone, Copy)]
struct EncodedToken {
    cluster: u8,
    sym: u16,
    extra_val: u32,
    extra_bits: u8,
}

/// Apply O(1) 1D (`dist = 1`, `SPECIAL_DISTANCES[1] = [1, 0]` -> `lz_dist = 1`) and 2D
/// (`dist = dist_multiplier`, `SPECIAL_DISTANCES[0] = [0, 1]` -> `lz_dist = 0`, 1 row above)
/// LZ77 matching over the decoded `u32` stream when it yields a net reduction.
fn encode_data_entropy_stream(
    bw: &mut LsbBitWriter,
    leaf_cluster_map: &[u8],
    seq: &[(u8, u32)],
    dist_multiplier: u32,
) {
    let num_data_clusters = leaf_cluster_map
        .iter()
        .copied()
        .max()
        .map_or(1usize, |m| usize::from(m) + 1);

    // Fast 4-window (`<= 2048` items) pre-screen: on textured scientific planes with negligible
    // 1D/2D run density (<0.5%), skip the full `Vec<LzOp>` scan & allocation completely.
    let row_stride = dist_multiplier as usize;
    let can_2d = row_stride >= 2;
    let max_match_len: usize = (1usize << 24) - 1;

    let worth_full_lz77_scan = if seq.len() < 32 {
        false
    } else if seq.len() < 4096 {
        true
    } else {
        let win = 512usize;
        let starts = [
            1usize,
            seq.len() / 8,
            seq.len() / 3,
            (seq.len() * 2) / 3,
            seq.len() - win,
        ];
        let mut probe_saved = 0usize;
        for st in starts {
            let end = (st + win).min(seq.len());
            let mut idx = st.max(1);
            while idx < end {
                let mut l1 = 0usize;
                let prev = seq[idx - 1].1;
                while idx + l1 < end && seq[idx + l1].1 == prev {
                    l1 += 1;
                }
                let mut l2 = 0usize;
                if can_2d && idx >= row_stride {
                    while idx + l2 < end && seq[idx + l2].1 == seq[idx - row_stride + l2].1 {
                        l2 += 1;
                    }
                }
                let best = l1.max(l2);
                if best >= 4 {
                    probe_saved += best - 2;
                    idx += best;
                } else {
                    idx += 1;
                }
            }
        }
        probe_saved >= 8
    };

    enum LzOp {
        Lit { cluster: u8, val: u32 },
        Copy { cluster: u8, len: u32, dist_sym: u32 },
    }

    let mut match_saved_items = 0usize;
    let mut match_count = 0usize;
    let mut ops = Vec::new();
    let mut per_cluster_vals: Vec<Vec<u32>> = Vec::new();

    if worth_full_lz77_scan {
        ops.reserve(seq.len());
        per_cluster_vals.resize_with(num_data_clusters, Vec::new);
        let mut i = 0usize;
        while i < seq.len() {
            let (cluster, val) = seq[i];
            if i == 0 {
                per_cluster_vals[cluster as usize].push(val);
                ops.push(LzOp::Lit { cluster, val });
                i += 1;
                continue;
            }
            let mut len1 = 0usize;
            let prev = seq[i - 1].1;
            while i + len1 < seq.len() && seq[i + len1].1 == prev && len1 < max_match_len {
                len1 += 1;
            }
            let mut len2 = 0usize;
            if can_2d && i >= row_stride {
                while i + len2 < seq.len()
                    && seq[i + len2].1 == seq[i - row_stride + len2].1
                    && len2 < max_match_len
                {
                    len2 += 1;
                }
            }
            if len1 >= 4 && len1 >= len2 {
                let dist_sym = u32::from(dist_multiplier > 0);
                ops.push(LzOp::Copy {
                    cluster,
                    len: len1 as u32,
                    dist_sym,
                });
                match_saved_items += len1 - 2;
                match_count += 1;
                i += len1;
            } else if len2 >= 4 {
                ops.push(LzOp::Copy {
                    cluster,
                    len: len2 as u32,
                    dist_sym: 0,
                });
                match_saved_items += len2 - 2;
                match_count += 1;
                i += len2;
            } else {
                per_cluster_vals[cluster as usize].push(val);
                ops.push(LzOp::Lit { cluster, val });
                i += 1;
            }
        }
    }

    let use_lz77 = match_saved_items >= 24 && match_saved_items > match_count * 2;

    if !use_lz77 {
        // Bounded strided sample (`<= 4096` items per cluster) to select per-cluster IntegerConfig
        // without allocating full-tile duplicate vectors.
        let stride = (seq.len() / 8192).max(1);
        let mut sampled_vals: Vec<Vec<u32>> =
            vec![Vec::with_capacity(2048); num_data_clusters];
        for &(c, v) in seq.iter().step_by(stride) {
            let bucket = &mut sampled_vals[c as usize];
            if bucket.len() < 4096 {
                bucket.push(v);
            }
        }
        // Ensure any small/rare cluster skipped by `stride` still has exact samples.
        if stride > 1 && sampled_vals.iter().any(Vec::is_empty) {
            for &(c, v) in seq {
                let bucket = &mut sampled_vals[c as usize];
                if bucket.len() < 256 {
                    bucket.push(v);
                }
            }
        }
        let configs: Vec<IntegerConfig> = sampled_vals
            .iter()
            .map(|vals| pick_best_integer_config(vals))
            .collect();
        encode_entropy_stream_no_lz77(bw, leaf_cluster_map, &configs, seq);
        return;
    }

    let lz_dist_cluster = num_data_clusters as u8;
    let lz_len_conf = IntegerConfig::new(2, 0, 0);
    let lz_dist_conf = IntegerConfig::new(0, 0, 0);

    let mut configs: Vec<IntegerConfig> = Vec::with_capacity(num_data_clusters + 1);
    for vals in &per_cluster_vals {
        configs.push(pick_best_integer_config(vals));
    }
    configs.push(lz_dist_conf);

    let mut full_cluster_map = Vec::with_capacity(leaf_cluster_map.len() + 1);
    full_cluster_map.extend_from_slice(leaf_cluster_map);
    full_cluster_map.push(lz_dist_cluster);

    let mut tokens = Vec::with_capacity(ops.len() + match_count);
    for op in ops {
        match op {
            LzOp::Lit { cluster, val } => {
                let (tok, eb, nb) = encode_hybrid_uint(configs[cluster as usize], val);
                debug_assert!(tok < LZ77_MIN_SYMBOL);
                tokens.push(EncodedToken {
                    cluster,
                    sym: tok as u16,
                    extra_val: eb,
                    extra_bits: nb as u8,
                });
            }
            LzOp::Copy {
                cluster,
                len,
                dist_sym,
            } => {
                let (ltok, leb, lnb) = encode_hybrid_uint(lz_len_conf, len - LZ77_MIN_LENGTH);
                let sym = LZ77_MIN_SYMBOL + ltok;
                debug_assert!(sym < 256);
                tokens.push(EncodedToken {
                    cluster,
                    sym: sym as u16,
                    extra_val: leb,
                    extra_bits: lnb as u8,
                });
                let (dtok, deb, dnb) = encode_hybrid_uint(lz_dist_conf, dist_sym);
                tokens.push(EncodedToken {
                    cluster: lz_dist_cluster,
                    sym: dtok as u16,
                    extra_val: deb,
                    extra_bits: dnb as u8,
                });
            }
        }
    }

    // Write Lz77::Enabled header
    bw.write_bool(true);
    bw.write_u32(
        LZ77_MIN_SYMBOL,
        [(224, 0), (512, 0), (4096, 0), (8, 15)],
    );
    bw.write_u32(LZ77_MIN_LENGTH, [(3, 0), (4, 0), (5, 2), (9, 8)]);
    write_integer_config(bw, lz_len_conf, 8);

    write_decoder_inner_and_tokens(bw, &full_cluster_map, &configs, &tokens);
}

fn encode_entropy_stream_no_lz77(
    bw: &mut LsbBitWriter,
    cluster_map: &[u8],
    configs: &[IntegerConfig],
    seq: &[(u8, u32)],
) {
    bw.write_bool(false); // lz77_enabled = false
    let mut tokens = Vec::with_capacity(seq.len());
    for &(cluster, val) in seq {
        let (tok, eb, nb) = encode_hybrid_uint(configs[cluster as usize], val);
        tokens.push(EncodedToken {
            cluster,
            sym: tok as u16,
            extra_val: eb,
            extra_bits: nb as u8,
        });
    }
    write_decoder_inner_and_tokens(bw, cluster_map, configs, &tokens);
}

fn write_decoder_inner_and_tokens(
    bw: &mut LsbBitWriter,
    cluster_map: &[u8],
    configs: &[IntegerConfig],
    tokens: &[EncodedToken],
) {
    write_cluster_map(bw, cluster_map);
    let num_clusters = configs.len();

    let mut counts: Vec<[u32; 256]> = vec![[0u32; 256]; num_clusters];
    let mut max_sym_per_cluster = vec![0usize; num_clusters];
    for t in tokens {
        let c = t.cluster as usize;
        let s = t.sym as usize;
        counts[c][s] += 1;
        if s > max_sym_per_cluster[c] {
            max_sym_per_cluster[c] = s;
        }
    }

    let mut max_active = 0usize;
    let mut global_max_sym = 0usize;
    for c in 0..num_clusters {
        let active = counts[c][..=max_sym_per_cluster[c]]
            .iter()
            .filter(|&&n| n > 0)
            .count();
        if active > max_active {
            max_active = active;
        }
        if max_sym_per_cluster[c] > global_max_sym {
            global_max_sym = max_sym_per_cluster[c];
        }
    }

    // Use Simple Prefix when every cluster has <= 4 active symbols and the stream is tiny
    // (saves the 32-bit ANS state on MaConfig tree headers and constant/small tiles).
    if max_active <= 4 && tokens.len() < 96 {
        bw.write_bool(true); // use_prefix_code = true
        for &cfg in configs {
            write_integer_config(bw, cfg, 15);
        }
        let mut code_tables: Vec<[(u8, u8); 256]> = vec![[(0, 0); 256]; num_clusters];
        let mut alphabet_sizes = vec![1u32; num_clusters];

        // Pass 1: alphabet counts per cluster
        for c in 0..num_clusters {
            let mut active_syms: Vec<(u32, u16)> = counts[c][..=max_sym_per_cluster[c]]
                .iter()
                .enumerate()
                .filter_map(|(s, &cnt)| (cnt > 0).then_some((cnt, s as u16)))
                .collect();
            let alpha_sz = if active_syms.is_empty()
                || (active_syms.len() == 1 && active_syms[0].1 == 0)
            {
                1u32
            } else {
                u32::from(max_sym_per_cluster[c] as u16) + 1
            };
            alphabet_sizes[c] = alpha_sz;
            if alpha_sz == 1 {
                bw.write_bool(false);
            } else {
                let v = alpha_sz - 1;
                let n = 31 - v.leading_zeros();
                bw.write_bool(true);
                bw.write_bits(n, 4);
                bw.write_bits(v - (1u32 << n), n);
            }
            let _ = &mut active_syms;
        }

        // Pass 2: Simple Prefix histograms per cluster
        for c in 0..num_clusters {
            let alpha_sz = alphabet_sizes[c];
            if alpha_sz == 1 {
                continue;
            }
            let alpha_bits = alpha_sz.next_power_of_two().trailing_zeros();
            let mut active_syms: Vec<(u32, u16)> = counts[c][..=max_sym_per_cluster[c]]
                .iter()
                .enumerate()
                .filter_map(|(s, &cnt)| (cnt > 0).then_some((cnt, s as u16)))
                .collect();
            if active_syms.is_empty() {
                active_syms.push((1, 0));
            }
            // Sort descending by frequency so shortest code goes to the most frequent symbol.
            active_syms.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            bw.write_bits(1, 2); // hskip = 1 (simple prefix code)
            match active_syms.len() {
                1 => {
                    bw.write_bits(0, 2); // nsym - 1 = 0
                    bw.write_bits(u32::from(active_syms[0].1), alpha_bits);
                }
                2 => {
                    let s0 = active_syms[0].1.min(active_syms[1].1);
                    let s1 = active_syms[0].1.max(active_syms[1].1);
                    bw.write_bits(1, 2); // nsym - 1 = 1
                    bw.write_bits(u32::from(s0), alpha_bits);
                    bw.write_bits(u32::from(s1), alpha_bits);
                    code_tables[c][s0 as usize] = (0b0, 1);
                    code_tables[c][s1 as usize] = (0b1, 1);
                }
                3 => {
                    let top = active_syms[0].1;
                    let s1 = active_syms[1].1.min(active_syms[2].1);
                    let s2 = active_syms[1].1.max(active_syms[2].1);
                    bw.write_bits(2, 2); // nsym - 1 = 2
                    bw.write_bits(u32::from(top), alpha_bits);
                    bw.write_bits(u32::from(s1), alpha_bits);
                    bw.write_bits(u32::from(s2), alpha_bits);
                    // Canonical lengths: top=1 (code 0), s1=2 (code 10 -> rev 01), s2=2 (code 11 -> rev 11)
                    code_tables[c][top as usize] = (0b0, 1);
                    code_tables[c][s1 as usize] = (0b01, 2);
                    code_tables[c][s2 as usize] = (0b11, 2);
                }
                4 => {
                    // Use [1, 2, 3, 3] tree when top symbol has > 40% share, else flat [2, 2, 2, 2].
                    let sum4: u32 = active_syms.iter().map(|x| x.0).sum();
                    if active_syms[0].0 * 5 > sum4 * 2 {
                        let a = active_syms[0].1;
                        let b = active_syms[1].1;
                        let c1 = active_syms[2].1.min(active_syms[3].1);
                        let d1 = active_syms[2].1.max(active_syms[3].1);
                        bw.write_bits(3, 2); // nsym - 1 = 3
                        bw.write_bits(u32::from(a), alpha_bits);
                        bw.write_bits(u32::from(b), alpha_bits);
                        bw.write_bits(u32::from(c1), alpha_bits);
                        bw.write_bits(u32::from(d1), alpha_bits);
                        bw.write_bool(true); // tree_selector = true -> [1, 2, 3, 3]
                        // Canonical: a(1)=0, b(2)=10->rev 01, c1(3)=110->rev 011, d1(3)=111->rev 111
                        code_tables[c][a as usize] = (0b0, 1);
                        code_tables[c][b as usize] = (0b01, 2);
                        code_tables[c][c1 as usize] = (0b011, 3);
                        code_tables[c][d1 as usize] = (0b111, 3);
                    } else {
                        let mut syms = [
                            active_syms[0].1,
                            active_syms[1].1,
                            active_syms[2].1,
                            active_syms[3].1,
                        ];
                        syms.sort_unstable();
                        bw.write_bits(3, 2);
                        for &s in &syms {
                            bw.write_bits(u32::from(s), alpha_bits);
                        }
                        bw.write_bool(false); // tree_selector = false -> [2, 2, 2, 2]
                        // Canonical: 00->00, 01->10, 10->01, 11->11
                        code_tables[c][syms[0] as usize] = (0b00, 2);
                        code_tables[c][syms[1] as usize] = (0b10, 2);
                        code_tables[c][syms[2] as usize] = (0b01, 2);
                        code_tables[c][syms[3] as usize] = (0b11, 2);
                    }
                }
                _ => {}
            }
        }

        // Emit prefix-coded tokens + hybrid extra bits
        for t in tokens {
            let (code, len) = code_tables[t.cluster as usize][t.sym as usize];
            bw.write_bits(u32::from(code), u32::from(len));
            bw.write_bits(t.extra_val, u32::from(t.extra_bits));
        }
        return;
    }

    // 12-bit rANS path (`use_prefix_code = false`)
    // Ensure `log_alphabet_size >= split_exponent` (and strictly `> split_exponent` whenever
    // `msb_in_token` or `lsb_in_token` is non-zero) for 100% ISO/IEC 18181-1 compliance.
    let min_alpha = (global_max_sym + 1).max(2);
    let min_log_alpha_cfg = configs
        .iter()
        .map(|c| {
            if c.msb_in_token == 0 && c.lsb_in_token == 0 {
                c.split_exponent
            } else {
                c.split_exponent + 1
            }
        })
        .max()
        .unwrap_or(5);
    let log_alphabet_size = min_alpha
        .next_power_of_two()
        .trailing_zeros()
        .max(min_log_alpha_cfg)
        .clamp(5, 8);
    let table_size = 1usize << log_alphabet_size;

    bw.write_bool(false); // use_prefix_code = false
    bw.write_bits(log_alphabet_size - 5, 2);
    for &cfg in configs {
        write_integer_config(bw, cfg, log_alphabet_size);
    }

    let mut cluster_tables = Vec::with_capacity(num_clusters);
    for c in 0..num_clusters {
        let dist = normalize_ans_counts(&counts[c], max_sym_per_cluster[c], table_size);
        write_ans_histogram(bw, &dist, max_sym_per_cluster[c] + 1);
        cluster_tables.push(AnsClusterEncoder::from_dist(&dist, log_alphabet_size));
    }

    if tokens.is_empty() {
        return;
    }

    // Reverse rANS pass starting from ANS_SIGNATURE = 0x0013_0000
    let mut state: u32 = ANS_SIGNATURE;
    // `u32::MAX` sentinel means no 16-bit refill word was emitted for token `i`.
    let mut refills = vec![u32::MAX; tokens.len()];
    for (i, t) in tokens.iter().enumerate().rev() {
        let enc = &cluster_tables[t.cluster as usize];
        let sym = t.sym as usize;
        let freq = u32::from(enc.dist[sym]);
        if u64::from(state) >= (u64::from(freq) << 20) {
            refills[i] = state & 0xFFFF;
            state >>= 16;
        }
        let q = state / freq;
        let slot = (state % freq) as usize;
        let idx = u32::from(enc.inv_alias[enc.sym_start[sym] + slot]);
        state = (q << 12) | idx;
    }

    // Forward emission: 32-bit initial ANS state, then each token's optional 16-bit ANS refill
    // immediately followed by its hybrid integer extra bits!
    bw.write_bits(state, 32);
    for (i, t) in tokens.iter().enumerate() {
        let word = refills[i];
        if word != u32::MAX {
            bw.write_bits(word, 16);
        }
        bw.write_bits(t.extra_val, u32::from(t.extra_bits));
    }
}

// ============================================================================
// 12-bit rANS Histogram Normalization, Serialization & Exact Alias Inversion
// ============================================================================

fn normalize_ans_counts(counts: &[u32; 256], max_sym: usize, table_size: usize) -> Vec<u16> {
    let mut dist = vec![0u16; table_size];
    let slice = &counts[..=max_sym];
    let total: u64 = slice.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        dist[0] = ANS_TAB_SIZE as u16;
        return dist;
    }

    let active: Vec<usize> = slice
        .iter()
        .enumerate()
        .filter_map(|(s, &c)| (c > 0).then_some(s))
        .collect();
    if active.len() == 1 {
        dist[active[0]] = ANS_TAB_SIZE as u16;
        return dist;
    }

    let mut sum = 0i32;
    let mut best_sym = active[0];
    let mut best_cnt = 0u32;
    for &s in &active {
        let c = counts[s];
        if c > best_cnt {
            best_cnt = c;
            best_sym = s;
        }
        let scaled = ((u64::from(c) * (ANS_TAB_SIZE as u64) + (total / 2)) / total) as u16;
        let d = scaled.clamp(1, (ANS_TAB_SIZE - active.len() + 1) as u16);
        dist[s] = d;
        sum += i32::from(d);
    }

    let mut diff = (ANS_TAB_SIZE as i32) - sum;
    if diff > 0 {
        dist[best_sym] = (i32::from(dist[best_sym]) + diff) as u16;
    } else if diff < 0 {
        // Shave excess from the largest buckets first while keeping every active bucket >= 1.
        let mut sorted_active = active;
        sorted_active.sort_unstable_by(|&a, &b| dist[b].cmp(&dist[a]));
        while diff < 0 {
            for &s in &sorted_active {
                if diff == 0 {
                    break;
                }
                if dist[s] > 1 {
                    let take = i32::from(dist[s] - 1).min((-diff).max(1));
                    // Shave 1 at a time across large symbols if needed, or take directly from top
                    let step = if dist[s] > 8 {
                        take.min(i32::from(dist[s]) / 2).max(1)
                    } else {
                        1
                    };
                    let step = step.min(-diff);
                    dist[s] -= step as u16;
                    diff += step;
                }
            }
        }
    }
    debug_assert_eq!(
        dist.iter().map(|&d| usize::from(d)).sum::<usize>(),
        ANS_TAB_SIZE
    );
    dist
}

#[inline]
fn write_ans_u8(bw: &mut LsbBitWriter, val: u8) {
    if val == 0 {
        bw.write_bool(false);
    } else {
        bw.write_bool(true);
        let n = 7 - val.leading_zeros();
        bw.write_bits(n, 3);
        bw.write_bits(u32::from(val) - (1u32 << n), n);
    }
}

/// Inverse of `read_prefix` in `jxl-coding-1.0.1/src/ans.rs:338-369`.
#[inline]
fn write_ans_prefix(bw: &mut LsbBitWriter, code: u16) {
    match code {
        0 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(true);
        }
        1 => {
            bw.write_bits(3, 3);
            bw.write_bool(true);
        }
        2 => {
            bw.write_bits(7, 3);
            bw.write_bool(true);
        }
        3 => {
            bw.write_bits(3, 3);
            bw.write_bool(false);
        }
        4 => {
            bw.write_bits(1, 3);
            bw.write_bool(true);
        }
        5 => {
            bw.write_bits(7, 3);
            bw.write_bool(false);
        }
        6 => bw.write_bits(4, 3),
        7 => bw.write_bits(2, 3),
        8 => bw.write_bits(5, 3),
        9 => bw.write_bits(6, 3),
        10 => bw.write_bits(0, 3),
        11 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(true);
        }
        12 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(false);
        }
        13 => {
            bw.write_bits(1, 3);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(false);
            bw.write_bool(true);
        }
        _ => unreachable!(),
    }
}

fn write_ans_histogram(bw: &mut LsbBitWriter, dist: &[u16], min_alphabet_size: usize) {
    let active: Vec<usize> = dist
        .iter()
        .enumerate()
        .filter_map(|(s, &d)| (d > 0).then_some(s))
        .collect();

    if active.len() == 1 {
        // Unary distribution (`1`, `0`, `u8`)
        bw.write_bool(true);
        bw.write_bool(false);
        write_ans_u8(bw, active[0] as u8);
        return;
    }
    if active.len() == 2 {
        // Binary distribution (`1`, `1`, `v0`, `v1`, `12`-bit `prob(v0)`)
        let v0 = active[0];
        let v1 = active[1];
        bw.write_bool(true);
        bw.write_bool(true);
        write_ans_u8(bw, v0 as u8);
        write_ans_u8(bw, v1 as u8);
        bw.write_bits(u32::from(dist[v0]), 12);
        return;
    }

    // Compressed distribution (`0`, `0`, `shift = 12`, `alphabet_size >= 3`)
    bw.write_bool(false);
    bw.write_bool(false);
    // Encode shift = 12: 3 true bits (`len = 3`), then 3-bit value `12 - 7 = 5`.
    bw.write_bits(0b111, 3);
    bw.write_bits(5, 3);

    let alphabet_size = min_alphabet_size.max(3);
    write_ans_u8(bw, (alphabet_size - 3) as u8);

    let mut codes = vec![0u16; alphabet_size];
    let mut omit_pos = 0usize;
    let mut max_code = 0u16;
    for idx in 0..alphabet_size {
        let d = dist[idx];
        let c = if d == 0 {
            0
        } else {
            (32 - u32::from(d).leading_zeros()) as u16
        };
        codes[idx] = c;
        if idx == 0 || c > max_code {
            max_code = c;
            omit_pos = idx;
        }
    }

    // Emit prefix-coded log-counts, compressing long runs of zeros (`>= 5` zeros) via `code = 13`
    // after emitting the first `0` literally (guarantees `prev_dist == 0`, `idx != omit_pos + 1`,
    // and never places two `code = 13` ranges back-to-back).
    let mut rle_skip = vec![false; alphabet_size];
    let mut idx = 0usize;
    while idx < alphabet_size {
        if codes[idx] == 0 && idx > 0 && codes[idx - 1] == 0 && !rle_skip[idx - 1] && idx != omit_pos + 1 {
            let mut run = 0usize;
            while idx + run < alphabet_size && codes[idx + run] == 0 && idx + run != omit_pos {
                run += 1;
            }
            if run >= 4 {
                write_ans_prefix(bw, 13);
                write_ans_u8(bw, (run - 4) as u8);
                for flag in &mut rle_skip[idx..idx + run] {
                    *flag = true;
                }
                idx += run;
                continue;
            }
        }
        write_ans_prefix(bw, codes[idx]);
        idx += 1;
    }

    // Emit mantissa bits (`shift = 12` gives exact 1-unit precision `bitcount == zeros` for all `d`).
    for idx in 0..alphabet_size {
        if rle_skip[idx] || idx == omit_pos {
            continue;
        }
        let c = codes[idx];
        if c > 1 {
            let zeros = u32::from(c - 1);
            let extra = u32::from(dist[idx]) - (1u32 << zeros);
            bw.write_bits(extra, zeros);
        }
    }
}

struct AnsClusterEncoder {
    dist: Vec<u16>,
    sym_start: [usize; 256],
    inv_alias: Box<[u16; ANS_TAB_SIZE]>,
}

impl AnsClusterEncoder {
    /// Replicate `jxl-coding/src/ans.rs:180-255` verbatim across `0..table_size` and invert
    /// `(idx -> (symbol, offset))` across all `4096` ANS states.
    fn from_dist(dist: &[u16], log_alphabet_size: u32) -> Self {
        let table_size = 1usize << log_alphabet_size;
        debug_assert_eq!(dist.len(), table_size);
        let log_bucket_size = 12 - log_alphabet_size;
        let bucket_size = 1u16 << log_bucket_size;
        let bucket_mask = bucket_size - 1;

        let mut sym_start = [0usize; 256];
        let mut acc = 0usize;
        for (i, &d) in dist.iter().enumerate() {
            sym_start[i] = acc;
            acc += usize::from(d);
        }
        debug_assert_eq!(acc, ANS_TAB_SIZE);

        let mut inv_alias = Box::new([0u16; ANS_TAB_SIZE]);

        if let Some(_single_sym) = dist.iter().position(|&d| usize::from(d) == ANS_TAB_SIZE) {
            for idx in 0..(ANS_TAB_SIZE as u16) {
                inv_alias[idx as usize] = idx;
            }
            return Self {
                dist: dist.to_vec(),
                sym_start,
                inv_alias,
            };
        }

        #[derive(Clone, Copy)]
        struct WorkingBucket {
            dist: u16,
            alias_symbol: u16,
            alias_offset: u16,
            alias_cutoff: u16,
        }

        let mut buckets: Vec<WorkingBucket> = dist
            .iter()
            .enumerate()
            .map(|(i, &d)| WorkingBucket {
                dist: d,
                alias_symbol: i as u16,
                alias_offset: 0,
                alias_cutoff: d,
            })
            .collect();

        let mut underfull = Vec::with_capacity(table_size);
        let mut overfull = Vec::with_capacity(table_size);
        for (idx, b) in buckets.iter().enumerate() {
            match b.dist.cmp(&bucket_size) {
                std::cmp::Ordering::Less => underfull.push(idx),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => overfull.push(idx),
            }
        }
        while let (Some(o), Some(u)) = (overfull.pop(), underfull.pop()) {
            let by = bucket_size - buckets[u].alias_cutoff;
            buckets[o].alias_cutoff -= by;
            buckets[u].alias_symbol = o as u16;
            buckets[u].alias_offset = buckets[o].alias_cutoff;
            match buckets[o].alias_cutoff.cmp(&bucket_size) {
                std::cmp::Ordering::Less => underfull.push(o),
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Greater => overfull.push(o),
            }
        }

        for idx in 0..(ANS_TAB_SIZE as u16) {
            let i = (idx >> log_bucket_size) as usize;
            let pos = idx & bucket_mask;
            let b = &buckets[i];
            let (sym, slot) = if b.alias_cutoff != bucket_size && pos >= b.alias_cutoff {
                let offset = (b.alias_offset - b.alias_cutoff) + pos;
                (b.alias_symbol as usize, offset as usize)
            } else {
                (i, pos as usize)
            };
            inv_alias[sym_start[sym] + slot] = idx;
        }

        Self {
            dist: dist.to_vec(),
            sym_start,
            inv_alias,
        }
    }
}

// ============================================================================
// Unit, Property & Compression Tests
// ============================================================================

#[cfg(all(test, feature = "jxl", feature = "deflate", feature = "zstd"))]
mod tests {
    use super::*;
    use crate::jxl::decode_jxl_tile;
    use crate::{BandData, BlockLayout, ByteOrder, Compression, DecodedBand, PlanarConfig, Predictor};
    use cogzilla_raster::SampleType;
    use proptest::prelude::*;

    fn band_u8(b: &DecodedBand) -> &[u8] {
        match &b.data {
            BandData::U8 { data, .. } => data.as_ref(),
            other => panic!("expected BandData::U8, got {other:?}"),
        }
    }

    fn test_layout(w: u32, h: u32, spp: u16, st: SampleType) -> BlockLayout {
        BlockLayout {
            tile_width: w,
            tile_height: h,
            sample_type: st,
            samples_per_pixel: spp,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::Jxl,
            predictor: Predictor::None,
            byte_order: ByteOrder::Little,
            photometric: if spp >= 3 { 2 } else { 1 },
            extra_samples: Vec::new(),
            jpeg_tables: None,
            is_stripped: false,
            ycbcr: None,
        }
    }

    #[test]
    fn empty_transparent_rgba_tile_is_tiny_and_roundtrips_exact() {
        let rgba = vec![0u8; 256 * 256 * 4];
        let jxl = encode_jxl_rgba8(&rgba, 256, 256, None, true).expect("encode empty rgba");
        assert_eq!(&jxl[..2], &[0xFF, 0x0A], "bare JXL codestream signature");
        assert!(
            jxl.len() <= 64,
            "256x256 transparent tile should be <= 64 bytes, got {}",
            jxl.len()
        );
        let bands = decode_jxl_tile(
            &jxl,
            &test_layout(256, 256, 4, SampleType::Uint8),
            256,
            4,
            None,
        )
        .expect("decode empty rgba");
        assert_eq!(bands.len(), 4);
        for b in &bands {
            assert_eq!(band_u8(b), &vec![0u8; 256 * 256][..]);
        }
    }

    #[test]
    fn rgba8_drops_opaque_alpha_and_clears_rgb_under_zero_alpha() {
        // 1. Opaque RGBA -> drops alpha extra channel (3 channels in JXL header)
        let mut opaque = vec![0u8; 32 * 32 * 4];
        for (i, px) in opaque.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = ((i * 3) % 253) as u8;
            px[2] = ((i * 7) % 241) as u8;
            px[3] = 255;
        }
        let jxl_opaque = encode_jxl_rgba8(&opaque, 32, 32, None, true).expect("encode opaque");
        // Asking for 4 bands fails because alpha was omitted (`total_ch == 3`), while 3 bands matches exact RGB.
        assert!(
            decode_jxl_tile(
                &jxl_opaque,
                &test_layout(32, 32, 4, SampleType::Uint8),
                32,
                4,
                None
            )
            .is_err()
        );
        let rgb_bands = decode_jxl_tile(
            &jxl_opaque,
            &test_layout(32, 32, 3, SampleType::Uint8),
            32,
            3,
            None,
        )
        .expect("decode 3ch");
        for c in 0..3 {
            let expected: Vec<u8> = opaque.chunks_exact(4).map(|p| p[c]).collect();
            assert_eq!(band_u8(&rgb_bands[c]), &expected[..]);
        }

        // 2. Translucent RGBA with dirty RGB under alpha == 0 -> RGB cleared to 0 where a == 0,
        // straight alpha preserved where a > 0.
        let mut trans = opaque.clone();
        for (i, px) in trans.chunks_exact_mut(4).enumerate() {
            if i % 5 == 0 {
                px[0] = 222;
                px[1] = 111;
                px[2] = 77;
                px[3] = 0;
            } else if i % 7 == 0 {
                px[3] = 128;
            }
        }
        let jxl_trans = encode_jxl_rgba8(&trans, 32, 32, None, true).expect("encode translucent");
        let rgba_bands = decode_jxl_tile(
            &jxl_trans,
            &test_layout(32, 32, 4, SampleType::Uint8),
            32,
            4,
            None,
        )
        .expect("decode 4ch");
        let r = band_u8(&rgba_bands[0]);
        let g = band_u8(&rgba_bands[1]);
        let b = band_u8(&rgba_bands[2]);
        let a = band_u8(&rgba_bands[3]);
        for (i, px) in trans.chunks_exact(4).enumerate() {
            assert_eq!(a[i], px[3]);
            if px[3] == 0 {
                assert_eq!((r[i], g[i], b[i]), (0, 0, 0), "RGB must be cleared on a == 0");
            } else {
                assert_eq!((r[i], g[i], b[i]), (px[0], px[1], px[2]));
            }
        }
    }

    #[test]
    fn near_lossless_rgba8_bounds_color_error_and_keeps_alpha_bit_exact() {
        let w = 128u32;
        let h = 128u32;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let a = if x < 16 {
                    0u8
                } else if x < 32 {
                    ((x - 16) * 15 + 7) as u8
                } else {
                    255u8
                };
                let r = ((x * 2 + y) & 255) as u8;
                let g = ((x + y * 3 + ((x * y) % 11)) & 255) as u8;
                let b = ((255 - (x & 255)) ^ (y % 7)) as u8;
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }

        let lossless_jxl = encode_jxl_rgba8(&rgba, w, h, None, true).unwrap();
        let near_jxl = encode_jxl_rgba8(&rgba, w, h, Some(75.0), false).unwrap();
        assert!(
            near_jxl.len() < lossless_jxl.len(),
            "near-lossless q=75 ({}) should be smaller than lossless ({})",
            near_jxl.len(),
            lossless_jxl.len()
        );

        let bands = decode_jxl_tile(
            &near_jxl,
            &test_layout(w, h, 4, SampleType::Uint8),
            h,
            4,
            None,
        )
        .unwrap();
        let r = band_u8(&bands[0]);
        let g = band_u8(&bands[1]);
        let b = band_u8(&bands[2]);
        let a = band_u8(&bands[3]);
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            assert_eq!(a[i], px[3], "alpha must stay 100% lossless in near-lossless mode");
            if px[3] == 0 {
                assert_eq!(
                    (r[i], g[i], b[i]),
                    (0, 0, 0),
                    "transparent pixel {i} must stay exact 0 in near-lossless mode"
                );
            } else {
                // q=75 -> q_step = 6 -> max quantization error <= 3
                assert!(r[i].abs_diff(px[0]) <= 3, "r diff at {i}: {} vs {}", r[i], px[0]);
                assert!(g[i].abs_diff(px[1]) <= 3, "g diff at {i}: {} vs {}", g[i], px[1]);
                assert!(b[i].abs_diff(px[2]) <= 3, "b diff at {i}: {} vs {}", b[i], px[2]);
            }
        }
    }

    #[test]
    fn uint16_single_and_multiband_roundtrip_bit_exact_and_beat_deflate_zstd_by_30pct() {
        let w = 256u32;
        let h = 256u32;
        let npix = (w * h) as usize;

        // Realistic 16-bit Copernicus/SRTM DEM tile with gentle ridges, valley, and 12-bit/16-bit detail
        let mut dem_u16 = Vec::with_capacity(npix);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / 256.0;
                let fy = y as f64 / 256.0;
                let ridge = 1800.0
                    + 650.0 * (fx * 3.1 + fy * 1.7).sin()
                    + 220.0 * (fx * 7.3 - fy * 5.2).cos()
                    + 35.0 * ((fx * 19.0).sin() * (fy * 23.0).cos());
                let micro = (((x.wrapping_mul(73) ^ y.wrapping_mul(131)) % 7) as f64) - 3.0;
                dem_u16.push((ridge + micro).round().clamp(0.0, 65535.0) as u16);
            }
        }

        let jxl = encode_jxl_u16_planes(&[&dem_u16], w, h, JxlEncodeOptions::lossless()).unwrap();
        let decoded = decode_jxl_tile(
            &jxl,
            &test_layout(w, h, 1, SampleType::Uint16),
            h,
            1,
            None,
        )
        .unwrap();
        assert_eq!(decoded[0].data.as_u16_slice(), Some(&dem_u16[..]));

        // Compare against BOTH raw DEFLATE/ZSTD AND TIFF Predictor-2 (horizontal delta) DEFLATE/ZSTD!
        let raw_bytes: Vec<u8> = dem_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut pred2_bytes = Vec::with_capacity(raw_bytes.len());
        for y in 0..(h as usize) {
            let row = &dem_u16[y * (w as usize)..(y + 1) * (w as usize)];
            pred2_bytes.extend_from_slice(&row[0].to_le_bytes());
            for x in 1..(w as usize) {
                pred2_bytes.extend_from_slice(&row[x].wrapping_sub(row[x - 1]).to_le_bytes());
            }
        }
        let deflate_raw = crate::CompressionCodec::Deflate.compress(&raw_bytes, 6).unwrap();
        let zstd_raw = crate::CompressionCodec::Zstd.compress(&raw_bytes, 3).unwrap();
        let deflate_p2 = crate::CompressionCodec::Deflate.compress(&pred2_bytes, 6).unwrap();
        let zstd_p2 = crate::CompressionCodec::Zstd.compress(&pred2_bytes, 3).unwrap();

        let best_tiff_baseline = deflate_raw
            .len()
            .min(zstd_raw.len())
            .min(deflate_p2.len())
            .min(zstd_p2.len());
        assert!(
            jxl.len() * 100 <= best_tiff_baseline * 70,
            "JXL u16 ({} B) must beat best DEFLATE/ZSTD baseline ({} B; raw def={}, raw zstd={}, p2 def={}, p2 zstd={}) by >= 30%",
            jxl.len(),
            best_tiff_baseline,
            deflate_raw.len(),
            zstd_raw.len(),
            deflate_p2.len(),
            zstd_p2.len(),
        );

        // Also verify 4-band RGBN 16-bit multispectral lossless round-trip (extra band != alpha!)
        let mut b2 = Vec::with_capacity(npix);
        let mut b3 = Vec::with_capacity(npix);
        let mut b4 = Vec::with_capacity(npix);
        for &v in &dem_u16 {
            b2.push(v.saturating_add(120));
            b3.push(v.saturating_sub(85));
            b4.push((v / 2).saturating_add(900));
        }
        let jxl_4b = encode_jxl_u16_planes(
            &[&dem_u16, &b2, &b3, &b4],
            w,
            h,
            JxlEncodeOptions::lossless(),
        )
        .unwrap();
        let dec_4b = decode_jxl_tile(
            &jxl_4b,
            &test_layout(w, h, 4, SampleType::Uint16),
            h,
            4,
            None,
        )
        .unwrap();
        assert_eq!(dec_4b[0].data.as_u16_slice(), Some(&dem_u16[..]));
        assert_eq!(dec_4b[1].data.as_u16_slice(), Some(&b2[..]));
        assert_eq!(dec_4b[2].data.as_u16_slice(), Some(&b3[..]));
        assert_eq!(dec_4b[3].data.as_u16_slice(), Some(&b4[..]));
    }

    #[test]
    fn float32_special_values_and_realistic_dem_beat_deflate_zstd_by_30pct() {
        // 1. Edge IEEE-754 bit patterns: +0.0, -0.0, subnormals, +-Inf, NaN, +-f32::MAX, binade edges
        let specials: [f32; 16] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007F_FFFF),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1.0,
            -1.0,
            511.99997,
            512.0,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let jxl_sp =
            encode_jxl_f32_planes(&[&specials], 4, 4, JxlEncodeOptions::lossless()).unwrap();
        let dec_sp = decode_jxl_tile(
            &jxl_sp,
            &test_layout(4, 4, 1, SampleType::Float32),
            4,
            1,
            None,
        )
        .unwrap();
        let got_sp = dec_sp[0].data.as_f32_slice().unwrap();
        for (i, (&exp, &got)) in specials.iter().zip(got_sp.iter()).enumerate() {
            if exp.is_nan() {
                assert!(got.is_nan(), "expected NaN at {i}, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "bit mismatch at {i}: expected {exp:?} ({:#010x}), got {got:?} ({:#010x})",
                    exp.to_bits(),
                    got.to_bits()
                );
            }
        }

        // 2. Realistic 256x256 float32 coastal DEM with negative bathymetry, zero-crossings,
        // binade jumps (64->128->256->512->1024), NaN nodata mask, and ALL 65k unique f32 values!
        let w = 256u32;
        let h = 256u32;
        let npix = (w * h) as usize;
        let mut dem_f32 = Vec::with_capacity(npix);
        for y in 0..h {
            for x in 0..w {
                if x + y < 40 {
                    dem_f32.push(f32::NAN);
                    continue;
                }
                let fx = x as f32 / 255.0;
                let fy = y as f32 / 255.0;
                let elev = 320.0
                    + 420.0 * (fx * 2.7 + fy * 1.9).sin()
                    + 95.0 * (fx * 8.1 - fy * 6.4).cos()
                    + 0.001_37 * ((x * 257 + y) as f32);
                dem_f32.push(elev);
            }
        }

        let jxl = encode_jxl_f32_planes(&[&dem_f32], w, h, JxlEncodeOptions::lossless()).unwrap();
        let dec = decode_jxl_tile(
            &jxl,
            &test_layout(w, h, 1, SampleType::Float32),
            h,
            1,
            None,
        )
        .unwrap();
        let got = dec[0].data.as_f32_slice().unwrap();
        for i in 0..npix {
            if dem_f32[i].is_nan() {
                assert!(got[i].is_nan());
            } else {
                assert_eq!(got[i].to_bits(), dem_f32[i].to_bits());
            }
        }

        // Compare against raw DEFLATE/ZSTD AND TIFF Predictor-3 (byte-shuffled delta) DEFLATE/ZSTD!
        let raw_bytes: Vec<u8> = dem_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut pred3_bytes = vec![0u8; raw_bytes.len()];
        let stride = w as usize;
        for y in 0..(h as usize) {
            let row_raw = &raw_bytes[y * stride * 4..(y + 1) * stride * 4];
            let row_out = &mut pred3_bytes[y * stride * 4..(y + 1) * stride * 4];
            // TIFF Predictor 3: big-endian/byte-plane shuffle per row + horizontal byte delta
            let mut shuffled = vec![0u8; stride * 4];
            for x in 0..stride {
                // MSB-first byte shuffle as per TIFF TN3
                shuffled[x] = row_raw[x * 4 + 3];
                shuffled[stride + x] = row_raw[x * 4 + 2];
                shuffled[2 * stride + x] = row_raw[x * 4 + 1];
                shuffled[3 * stride + x] = row_raw[x * 4];
            }
            row_out[0] = shuffled[0];
            for i in 1..shuffled.len() {
                row_out[i] = shuffled[i].wrapping_sub(shuffled[i - 1]);
            }
        }

        let def_raw = crate::CompressionCodec::Deflate.compress(&raw_bytes, 6).unwrap();
        let zstd_raw = crate::CompressionCodec::Zstd.compress(&raw_bytes, 3).unwrap();
        let def_p3 = crate::CompressionCodec::Deflate.compress(&pred3_bytes, 6).unwrap();
        let zstd_p3 = crate::CompressionCodec::Zstd.compress(&pred3_bytes, 3).unwrap();

        let best_raw = def_raw.len().min(zstd_raw.len());
        let best_p3 = def_p3.len().min(zstd_p3.len());
        assert!(
            jxl.len() * 100 <= best_raw * 70,
            "JXL f32 ({} B) must beat raw DEFLATE/ZSTD ({} B) by >= 30%",
            jxl.len(),
            best_raw,
        );
        assert!(
            jxl.len() < best_p3,
            "JXL f32 ({} B) should also beat Predictor-3 DEFLATE/ZSTD ({} B; p3_def={}, p3_zstd={})",
            jxl.len(),
            best_p3,
            def_p3.len(),
            zstd_p3.len(),
        );
    }

    #[test]
    fn float32_monotone_palette_crushes_quantized_lidar_dem() {
        // Centimeter-quantized LiDAR DEM (`0.01 m` steps across -25 m .. +95 m -> ~12,000 unique floats)
        let w = 256u32;
        let h = 256u32;
        let mut dem = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / 256.0;
                let fy = y as f64 / 256.0;
                let m = -25.0 + 70.0 * (fx * 2.5 + fy * 1.8).sin() + 45.0 * (fx * 5.0 - fy * 3.0).cos();
                let cm = (m * 100.0).round() / 100.0;
                dem.push(cm as f32);
            }
        }
        let jxl = encode_jxl_f32_planes(&[&dem], w, h, JxlEncodeOptions::lossless()).unwrap();
        let dec = decode_jxl_tile(
            &jxl,
            &test_layout(w, h, 1, SampleType::Float32),
            h,
            1,
            None,
        )
        .unwrap();
        let got = dec[0].data.as_f32_slice().unwrap();
        for (a, b) in dem.iter().zip(got.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let raw_bytes: Vec<u8> = dem.iter().flat_map(|v| v.to_le_bytes()).collect();
        let zstd_raw = crate::CompressionCodec::Zstd.compress(&raw_bytes, 3).unwrap();
        assert!(
            jxl.len() * 100 <= zstd_raw.len() * 50,
            "Monotone palette JXL ({} B) should be > 50% smaller than ZSTD ({} B)",
            jxl.len(),
            zstd_raw.len()
        );
    }

    #[test]
    fn multi_group_and_degenerate_dimensions_roundtrip_bit_exact() {
        // Test 1x1, 1x19, 17x1, 1024x1024, and multi-group 1080x1050 (> 1024 in both axes)
        for &(w, h) in &[(1u32, 1u32), (1, 19), (17, 1), (1025, 3), (1060, 1040)] {
            let npix = (w * h) as usize;
            let mut rgb = Vec::with_capacity(npix * 3);
            for i in 0..npix {
                rgb.push(((i * 7 + 13) & 255) as u8);
                rgb.push(((i * 11 + 29) & 255) as u8);
                rgb.push(((i * 17 + 53) & 255) as u8);
            }
            let jxl = encode_jxl_rgb8(&rgb, w, h, None, true).expect("encode rgb");
            let dec = decode_jxl_tile(
                &jxl,
                &test_layout(w, h, 3, SampleType::Uint8),
                h,
                3,
                None,
            )
            .expect("decode rgb");
            let r = band_u8(&dec[0]);
            let g = band_u8(&dec[1]);
            let b = band_u8(&dec[2]);
            for i in 0..npix {
                assert_eq!(
                    (r[i], g[i], b[i]),
                    (rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]),
                    "mismatch at pixel {i} for {w}x{h}"
                );
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        #[test]
        fn prop_arbitrary_u16_roundtrips_bit_exact(
            w in 1u32..=48,
            h in 1u32..=48,
            bands in 1usize..=4,
            seed in any::<u64>(),
        ) {
            let npix = (w * h) as usize;
            let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
            let mut data: Vec<Vec<u16>> = Vec::with_capacity(bands);
            for _ in 0..bands {
                let mut plane = Vec::with_capacity(npix);
                for _ in 0..npix {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    plane.push(s as u16);
                }
                data.push(plane);
            }
            let refs: Vec<&[u16]> = data.iter().map(Vec::as_slice).collect();
            let jxl = encode_jxl_u16_planes(&refs, w, h, JxlEncodeOptions::lossless()).unwrap();
            let dec = decode_jxl_tile(
                &jxl,
                &test_layout(w, h, bands as u16, SampleType::Uint16),
                h,
                bands,
                None,
            ).unwrap();
            for b in 0..bands {
                prop_assert_eq!(dec[b].data.as_u16_slice(), Some(data[b].as_slice()));
            }
        }

        #[test]
        fn prop_arbitrary_f32_bitpatterns_roundtrip_bit_exact(
            w in 1u32..=36,
            h in 1u32..=36,
            bands in 1usize..=3,
            seed in any::<u64>(),
        ) {
            let npix = (w * h) as usize;
            let mut s = seed ^ 0xD1B5_4A32_D192_ED03;
            let mut data: Vec<Vec<f32>> = Vec::with_capacity(bands);
            for _ in 0..bands {
                let mut plane = Vec::with_capacity(npix);
                for _ in 0..npix {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let bits = match s & 15 {
                        0 => 0x0000_0000, // +0.0
                        1 => 0x8000_0000, // -0.0
                        2 => 0x7F80_0000, // +Inf
                        3 => 0xFF80_0000, // -Inf
                        4 => 0x7FC0_0000, // NaN
                        _ => s as u32,
                    };
                    plane.push(f32::from_bits(bits));
                }
                data.push(plane);
            }
            let refs: Vec<&[f32]> = data.iter().map(Vec::as_slice).collect();
            let jxl = encode_jxl_f32_planes(&refs, w, h, JxlEncodeOptions::lossless()).unwrap();
            let dec = decode_jxl_tile(
                &jxl,
                &test_layout(w, h, bands as u16, SampleType::Float32),
                h,
                bands,
                None,
            ).unwrap();
            for b in 0..bands {
                let got = dec[b].data.as_f32_slice().unwrap();
                for (exp, g) in data[b].iter().zip(got.iter()) {
                    prop_assert_eq!(g.to_bits(), exp.to_bits());
                }
            }
        }
    }

    #[test]
    fn quant_step_is_monotonic_and_range_guards_reject_invalid_samples() {
        let mut prev = JxlEncodeOptions::visual(Some(1.0), false).quant_step(JxlBitDepth::Uint8);
        for q_int in 2..=100 {
            let cur =
                JxlEncodeOptions::visual(Some(q_int as f32), false).quant_step(JxlBitDepth::Uint8);
            assert!(
                cur <= prev,
                "quant_step must not increase with quality: q={} -> {cur} > q={} -> {prev}",
                q_int,
                q_int - 1
            );
            prev = cur;
        }
        assert_eq!(
            JxlEncodeOptions::visual(Some(75.0), false).quant_step(JxlBitDepth::Uint8),
            6
        );
        assert_eq!(
            JxlEncodeOptions::visual(Some(100.0), false).quant_step(JxlBitDepth::Uint8),
            1
        );
        // Uint12 rejects >= 4096 instead of silently masking to 0.
        assert!(
            encode_jxl_u16_planes_with_depth(
                &[&[4096u16]],
                1,
                1,
                JxlBitDepth::Uint12,
                JxlEncodeOptions::lossless()
            )
            .is_err()
        );
        // Planar i32 rejects out-of-range Uint8 samples.
        assert!(
            encode_jxl_planar_i32(
                &[vec![256i32]],
                1,
                1,
                JxlBitDepth::Uint8,
                JxlEncodeOptions::lossless()
            )
            .is_err()
        );
    }

    #[test]
    fn level10_isobmff_container_signaling_and_level5_bare_codestream() {
        const JXL_SIG_BOX: &[u8] = &[
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ];
        // 1. Level 5 tiles (`Uint8` RGBA, 4-band `Uint16`) stay bare `0xFF 0x0A` codestreams.
        let u16_4b = [100u16, 200, 300, 400];
        let jxl_u16_l5 = encode_jxl_u16_planes(
            &[&u16_4b, &u16_4b, &u16_4b, &u16_4b],
            2,
            2,
            JxlEncodeOptions::lossless(),
        )
        .unwrap();
        assert_eq!(&jxl_u16_l5[..2], &[0xFF, 0x0A]);

        // 2. Float32 exceeds Level 5 (32-bit samples) -> wrapped in ISOBMFF container with `jxll` = 10.
        let f32_vals = [
            f32::from_bits(0x4D55_4E93),
            f32::from_bits(0x3F00_5950),
            f32::from_bits(0x7FC0_1234),
            -0.0f32,
        ];
        let jxl_f32 =
            encode_jxl_f32_planes(&[&f32_vals], 2, 2, JxlEncodeOptions::lossless()).unwrap();
        assert!(jxl_f32.starts_with(JXL_SIG_BOX));
        assert_eq!(&jxl_f32[16..20], b"ftyp");
        assert_eq!(&jxl_f32[36..41], &[b'j', b'x', b'l', b'l', 10]);
        assert_eq!(&jxl_f32[45..49], b"jxlc");
        assert_eq!(&jxl_f32[49..51], &[0xFF, 0x0A]);
        let dec_f32 = decode_jxl_tile(
            &jxl_f32,
            &test_layout(2, 2, 1, SampleType::Float32),
            2,
            1,
            None,
        )
        .unwrap();
        let got = dec_f32[0].data.as_f32_slice().unwrap();
        for (g, e) in got.iter().zip(f32_vals.iter()) {
            assert_eq!(g.to_bits(), e.to_bits());
        }

        // 3. 8-band `Uint16` (`num_extra = 5 > 4`) exceeds Level 5 -> also wrapped in Level 10 container.
        let bands8: Vec<&[u16]> = vec![&u16_4b; 8];
        let jxl_u16_8b =
            encode_jxl_u16_planes(&bands8, 2, 2, JxlEncodeOptions::lossless()).unwrap();
        assert!(jxl_u16_8b.starts_with(JXL_SIG_BOX));
        let dec_8b = decode_jxl_tile(
            &jxl_u16_8b,
            &test_layout(2, 2, 8, SampleType::Uint16),
            2,
            8,
            None,
        )
        .unwrap();
        assert_eq!(dec_8b.len(), 8);
        for b in &dec_8b {
            assert_eq!(b.data.as_u16_slice(), Some(&u16_4b[..]));
        }
    }

    #[test]
    fn ma_tree_node_budget_handles_tiny_64_band_float32_roundtrip() {
        // 2x1 x 64-band Float32 has only `local_samples = 128` -> `node_limit = 1152`, whereas
        // 64 separate Float32 per-channel trees would exceed 1,800 nodes without budget fallback!
        let mut bands_data: Vec<[f32; 2]> = Vec::with_capacity(64);
        for b in 0..64u32 {
            let v0 = if b % 9 == 0 {
                f32::from_bits(0x7FC0_0000 | (b + 1))
            } else {
                (b as f32) * 1.375 - 20.0
            };
            let v1 = -((b as f32) * 0.25 + 0.125);
            bands_data.push([v0, v1]);
        }
        let band_refs: Vec<&[f32]> = bands_data.iter().map(|a| &a[..]).collect();
        let jxl = encode_jxl_f32_planes(&band_refs, 2, 1, JxlEncodeOptions::lossless())
            .expect("encode 2x1x64 f32 within MA-tree node budget");
        let dec = decode_jxl_tile(
            &jxl,
            &test_layout(2, 1, 64, SampleType::Float32),
            1,
            64,
            None,
        )
        .expect("jxl-oxide must accept MA-tree node count <= 1024 + local_samples");
        assert_eq!(dec.len(), 64);
        for (b, plane) in bands_data.iter().enumerate() {
            let got = dec[b].data.as_f32_slice().unwrap();
            assert_eq!(got[0].to_bits(), plane[0].to_bits(), "band {b} px 0");
            assert_eq!(got[1].to_bits(), plane[1].to_bits(), "band {b} px 1");
        }
    }

    #[test]
    fn empty_rgba8_encoder_uses_bounded_memory_across_single_and_multigroup_tiles() {
        let jxl_256 = encode_jxl_empty_rgba8(256, 256).unwrap();
        assert_eq!(&jxl_256[..2], &[0xFF, 0x0A]);
        assert!(jxl_256.len() <= 64);
        let dec_256 = decode_jxl_tile(
            &jxl_256,
            &test_layout(256, 256, 4, SampleType::Uint8),
            256,
            4,
            None,
        )
        .unwrap();
        for b in &dec_256 {
            assert!(band_u8(b).iter().all(|&v| v == 0));
        }

        // Multi-group 1040x1040 empty transparent tile decodes cleanly to all zeros.
        let jxl_mg = encode_jxl_empty_rgba8(1040, 1040).unwrap();
        let dec_mg = decode_jxl_tile(
            &jxl_mg,
            &test_layout(1040, 1040, 4, SampleType::Uint8),
            1040,
            4,
            None,
        )
        .unwrap();
        for b in &dec_mg {
            assert_eq!(band_u8(b).len(), 1040 * 1040);
            assert!(band_u8(b).iter().all(|&v| v == 0));
        }

        // 16384x16384 (1 GiB raw RGBA) encodes in microseconds without allocating pixel buffers.
        let jxl_16k = encode_jxl_empty_rgba8(16_384, 16_384).unwrap();
        assert_eq!(&jxl_16k[..2], &[0xFF, 0x0A]);
        assert!(jxl_16k.len() <= 4096, "16k empty tile was {} B", jxl_16k.len());
    }
}
