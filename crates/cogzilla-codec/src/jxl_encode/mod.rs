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

mod bitwriter;
mod entropy;
mod headers;
mod ma_tree;
mod predict;
mod subimage;
mod transforms;

use bitwriter::*;
use entropy::*;
use headers::*;
use ma_tree::*;
use predict::*;
use subimage::*;
use transforms::*;

/// Modular group dimension (`group_size_shift = 3` -> `128 << 3 = 1024`).
const GROUP_DIM: u32 = 1024;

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

/// Borrowed planar sample bands (`bands[i]` holds at least `width * height` samples; extra
/// trailing samples are ignored).
#[derive(Debug, Clone, Copy)]
pub enum JxlPlanes<'a> {
    /// `u8` bands, encoded as [`JxlBitDepth::Uint8`].
    U8(&'a [&'a [u8]]),
    /// `u16` bands, encoded as [`JxlBitDepth::Uint12`], [`JxlBitDepth::Uint16`] or
    /// [`JxlBitDepth::Float16`] (raw binary16 bits).
    U16(&'a [&'a [u16]]),
    /// `f32` bands, encoded bit-exact as [`JxlBitDepth::Float32`].
    F32(&'a [&'a [f32]]),
}

impl JxlPlanes<'_> {
    #[inline]
    const fn len(&self) -> usize {
        match self {
            Self::U8(b) => b.len(),
            Self::U16(b) => b.len(),
            Self::F32(b) => b.len(),
        }
    }
}

/// Encode planar bands as Modular JPEG-XL at `bit_depth`.
///
/// `bit_depth` must match the sample storage: `U8` takes `Uint8`, `U16` takes `Uint12`, `Uint16`
/// or `Float16`, and `F32` takes `Float32`. `Uint12` samples above `0x0FFF` are rejected.
pub fn encode_jxl_planes(
    planes: JxlPlanes<'_>,
    width: u32,
    height: u32,
    bit_depth: JxlBitDepth,
    options: JxlEncodeOptions,
) -> Result<Vec<u8>, CodecError> {
    fn widen<T: Copy>(
        bands: &[&[T]],
        npix: usize,
        mut conv: impl FnMut(T) -> Result<i32, CodecError>,
    ) -> Result<Vec<Vec<i32>>, CodecError> {
        bands
            .iter()
            .map(|b| {
                if b.len() < npix {
                    return Err(CodecError::SizeMismatch {
                        expected: npix,
                        got: b.len(),
                    });
                }
                b[..npix].iter().map(|&v| conv(v)).collect()
            })
            .collect()
    }

    let depth_ok = match planes {
        JxlPlanes::U8(_) => bit_depth == JxlBitDepth::Uint8,
        JxlPlanes::U16(_) => matches!(
            bit_depth,
            JxlBitDepth::Uint12 | JxlBitDepth::Uint16 | JxlBitDepth::Float16
        ),
        JxlPlanes::F32(_) => bit_depth == JxlBitDepth::Float32,
    };
    if !depth_ok {
        return Err(CodecError::Unsupported(format!(
            "JxlBitDepth {bit_depth:?} does not match the planar sample type"
        )));
    }
    let npix = validate_dims(width, height, planes.len())?;
    let channels = match planes {
        JxlPlanes::U8(bands) => widen(bands, npix, |v| Ok(i32::from(v)))?,
        JxlPlanes::U16(bands) => {
            let max_val: u16 = if bit_depth == JxlBitDepth::Uint12 {
                0x0FFF
            } else {
                0xFFFF
            };
            widen(bands, npix, |v| {
                if v > max_val {
                    return Err(CodecError::Jxl(format!(
                        "sample {v} exceeds {bit_depth:?} maximum {max_val}"
                    )));
                }
                Ok(i32::from(v))
            })?
        }
        JxlPlanes::F32(bands) => widen(bands, npix, |v| Ok(v.to_bits() as i32))?,
    };
    encode_jxl_planar_i32(&channels, width, height, bit_depth, options)
}

/// Encode planar raw Modular `i32` channel grids (`channels.len()` in `1..=259`).
fn encode_jxl_planar_i32(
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

#[cfg(all(test, feature = "jxl", feature = "deflate", feature = "zstd"))]
mod tests;
