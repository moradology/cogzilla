//! Canonical RGBA, 16-bit PNG, NumPy `.npy`, and GeoTIFF output encoders.

use crate::shims::GeoTiffWriteOptions;
use bytes::{BufMut, Bytes, BytesMut};
use cogzilla_kernel::OutputFormat;
use cogzilla_kernel::jpeg_fast::{encode_jpeg_rgba, encode_jpeg_rgba_colour};
use cogzilla_kernel::png_fast::{
    encode_filtered_png_depth, encode_filtered_png_from_scratch, filter_sub_ga_row,
    filter_sub_rgb_row, filter_sub_rgba_row, filter_sub_u8_row, prepare_png_scratch,
};
use cogzilla_kernel::webp_fast::{encode_webp_rgb, encode_webp_rgba};
use cogzilla_raster::SampleType;

use crate::plan::RenderStyle;

/// Canonical HTTP `Content-Type` for a GeoTIFF output.
pub const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

/// Sealed, already-encoded HTTP/raster payload (#3352).
///
/// Private constructors guarantee that downstream HTTP layers can move bytes and attach
/// response headers without ever re-opening source metadata, sniffing magic bytes, or
/// re-allocating a second output-sized buffer.
#[derive(Debug, Clone)]
pub struct FinishedBody {
    bytes: Bytes,
    content_type: &'static str,
}

impl FinishedBody {
    #[inline]
    pub(crate) const fn new(bytes: Bytes, content_type: &'static str) -> Self {
        Self {
            bytes,
            content_type,
        }
    }

    #[inline]
    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    #[inline]
    pub const fn content_type(&self) -> &'static str {
        self.content_type
    }

    #[inline]
    pub fn into_parts(self) -> (Bytes, &'static str) {
        (self.bytes, self.content_type)
    }
}

/// Owned pixel payload awaiting final encoding at the `encode.rs` boundary (#3352).
#[derive(Debug, Clone)]
pub enum ReadyToEncode {
    RawF32 {
        bytes: Bytes,
        bands: usize,
        width: u32,
        height: u32,
        return_mask: bool,
    },
    Rgba {
        bytes: Bytes,
        width: u32,
        height: u32,
    },
}

/// Typed boundary between raster producers and HTTP finalization (#3352).
///
/// Distinguishes sealed [`FinishedBody`] outputs (zero-decode JPEG/WebP passthrough,
/// completed [`NpyStripWriter`] exports, pre-encoded images) from raw pixel buffers
/// awaiting encoding.
#[derive(Debug, Clone)]
pub enum ProducedRaster {
    Final(FinishedBody),
    Pixels(ReadyToEncode),
}

/// Resolved alpha/validity mask value convention for [`NpyStripWriter`] (#3352).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpyMaskConvention {
    /// `0.0` for invalid, `255.0` for valid (TiTiler/GDAL convention).
    ZeroOr255,
    /// `f32::MIN` for invalid, `f32::MAX` for valid.
    F32MinMax,
}

/// Single-allocation strip writer that owns the destination `.npy` buffer, header, resolved
/// mask convention, and optional working-memory lease, finishing into a sealed [`FinishedBody`]
/// only when all promised rows have been written (#3352).
pub struct NpyStripWriter {
    buf: Vec<u8>,
    data_offset: usize,
    width: u32,
    height: u32,
    bands: usize,
    return_mask: bool,
    mask_convention: NpyMaskConvention,
    rows_written: u32,
    _lease: Option<cogzilla_rt::WorkingMemoryLease>,
}

impl std::fmt::Debug for NpyStripWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NpyStripWriter")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bands", &self.bands)
            .field("return_mask", &self.return_mask)
            .field("rows_written", &self.rows_written)
            .finish_non_exhaustive()
    }
}

impl NpyStripWriter {
    /// Allocate the destination `.npy` buffer (header + all band planes + optional mask plane)
    /// once up front.
    pub fn new(
        width: u32,
        height: u32,
        bands: usize,
        return_mask: bool,
        mask_convention: NpyMaskConvention,
        lease: Option<cogzilla_rt::WorkingMemoryLease>,
    ) -> Result<Self, crate::error::TilerError> {
        if width == 0 || height == 0 || bands == 0 {
            return Err(crate::error::TilerError::BadRequest(
                "NpyStripWriter requires non-zero width, height, and bands".into(),
            ));
        }
        let out_bands = bands.checked_add(usize::from(return_mask)).ok_or_else(|| {
            crate::error::TilerError::BadRequest("NPY band count overflow".into())
        })?;
        let plane_elems = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| {
                crate::error::TilerError::BadRequest("NPY dimensions overflow".into())
            })?;
        let data_bytes = plane_elems
            .checked_mul(out_bands)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| crate::error::TilerError::BadRequest("NPY byte size overflow".into()))?;
        let header = cogzilla_kernel::encode_npy_f32_header(out_bands, height, width);
        let data_offset = header.len();
        let total_bytes = data_offset.checked_add(data_bytes).ok_or_else(|| {
            crate::error::TilerError::BadRequest("NPY total size overflow".into())
        })?;
        if total_bytes > isize::MAX as usize {
            return Err(crate::error::TilerError::BadRequest(
                "NPY total size exceeds allocation limit".into(),
            ));
        }
        let mut buf = vec![0u8; total_bytes];
        buf[..data_offset].copy_from_slice(&header);
        Ok(Self {
            buf,
            data_offset,
            width,
            height,
            bands,
            return_mask,
            mask_convention,
            rows_written: 0,
            _lease: lease,
        })
    }

    /// Scatter one horizontal strip `[y0, y0 + strip_h)` of planar `f32` band slices (and optional
    /// validity mask bytes `0`/`!=0`) directly into the pre-allocated `.npy` buffer.
    pub fn write_strip(
        &mut self,
        y0: u32,
        strip_h: u32,
        band_planes: &[&[f32]],
        mask: Option<&[u8]>,
    ) -> Result<(), crate::error::TilerError> {
        if y0 != self.rows_written || strip_h > self.height - self.rows_written {
            return Err(crate::error::TilerError::BadRequest(format!(
                "NpyStripWriter strip [y0={y0}, strip_h={strip_h}] out of order or bounds (written={}, height={})",
                self.rows_written, self.height
            )));
        }
        if band_planes.len() != self.bands {
            return Err(crate::error::TilerError::BadRequest(format!(
                "NpyStripWriter expected {} bands, got {}",
                self.bands,
                band_planes.len()
            )));
        }
        let strip_elems = (self.width as usize) * (strip_h as usize);
        let plane_bytes = (self.width as usize) * (self.height as usize) * 4;
        let row_off_bytes = (y0 as usize) * (self.width as usize) * 4;
        for (b, plane) in band_planes.iter().enumerate() {
            if plane.len() != strip_elems {
                return Err(crate::error::TilerError::BadRequest(format!(
                    "NpyStripWriter band {b} strip length mismatch: expected {strip_elems}, got {}",
                    plane.len()
                )));
            }
            let dst_start = self.data_offset + b * plane_bytes + row_off_bytes;
            for (i, &v) in plane.iter().enumerate() {
                let off = dst_start + i * 4;
                self.buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        if self.return_mask {
            let (invalid_v, valid_v) = match self.mask_convention {
                NpyMaskConvention::ZeroOr255 => (0.0f32.to_le_bytes(), 255.0f32.to_le_bytes()),
                NpyMaskConvention::F32MinMax => (f32::MIN.to_le_bytes(), f32::MAX.to_le_bytes()),
            };
            let dst_start = self.data_offset + self.bands * plane_bytes + row_off_bytes;
            match mask {
                Some(m) if m.len() == strip_elems => {
                    for (i, &mv) in m.iter().enumerate() {
                        let off = dst_start + i * 4;
                        self.buf[off..off + 4].copy_from_slice(if mv != 0 {
                            &valid_v
                        } else {
                            &invalid_v
                        });
                    }
                }
                None => {
                    for i in 0..strip_elems {
                        let off = dst_start + i * 4;
                        let valid = band_planes.iter().any(|p| p[i].is_finite());
                        self.buf[off..off + 4].copy_from_slice(if valid {
                            &valid_v
                        } else {
                            &invalid_v
                        });
                    }
                }
                Some(m) => {
                    return Err(crate::error::TilerError::BadRequest(format!(
                        "NpyStripWriter mask length mismatch: expected {strip_elems}, got {}",
                        m.len()
                    )));
                }
            }
        }
        self.rows_written += strip_h;
        Ok(())
    }

    /// Seal the `.npy` buffer into a [`FinishedBody`] only if all promised rows were written.
    pub fn finish(self) -> Result<FinishedBody, crate::error::TilerError> {
        if self.rows_written != self.height {
            return Err(crate::error::TilerError::BadRequest(format!(
                "NpyStripWriter incomplete: wrote {} of {} rows",
                self.rows_written, self.height
            )));
        }
        Ok(FinishedBody::new(
            Bytes::from(self.buf),
            "application/x-npy",
        ))
    }
}

#[doc(hidden)]
pub use compat::{EncodePictureOptions, as_geotiff, encode_auto_image, encode_picture};

/// Pack a slice of `f64` values as little-endian bytes.
#[inline]
pub(crate) fn f64_slice_to_le_bytes(values: &[f64]) -> Bytes {
    let mut out = BytesMut::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.freeze()
}

/// Pack a slice of `f32` values as little-endian bytes.
#[inline]
pub(crate) fn f32_slice_to_le_bytes(values: &[f32]) -> Bytes {
    let mut out = BytesMut::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.freeze()
}

/// Encode raw `f32` band values into little-endian bytes, optionally wrapped as `.npy`.
pub fn encode_raw_f32_or_npy(
    values: &[f32],
    bands: usize,
    w: u32,
    h: u32,
    is_npy: bool,
    return_mask: bool,
) -> Bytes {
    let raw = f32_slice_to_le_bytes(values);
    if is_npy {
        cogzilla_kernel::wrap_raw_f32_as_npy_with_mask(raw, bands, h, w, return_mask)
    } else {
        raw
    }
}

/// Canonical planar `f32` GeoTIFF encoder with optional trailing alpha band for post-composite
/// multi-band planes (#3317).
#[cfg(all(feature = "mosaic", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_f32_planes_to_geotiff(
    planes: &[&[f32]],
    width: usize,
    height: usize,
    affine: [f64; 6],
    bbox: [f64; 4],
    epsg: u16,
    nodata: Option<&str>,
    return_mask: bool,
    alpha_at: impl Fn(usize) -> u8,
    gt_opts: cogzilla_tiff::geotiff::GeoTiffWriteOptions,
) -> Result<Bytes, crate::error::TilerError> {
    let n = width.saturating_mul(height);
    let data_bands = u16::try_from(planes.len()).map_err(|_| {
        crate::error::TilerError::BadRequest(format!(
            "too many bands for GeoTIFF: {}",
            planes.len()
        ))
    })?;
    let total_bands = data_bands
        .checked_add(u16::from(return_mask))
        .ok_or_else(|| {
            crate::error::TilerError::BadRequest(format!(
                "too many bands for GeoTIFF: {}",
                planes.len()
            ))
        })?;
    let extra: Vec<u16> = (1..total_bands)
        .map(|b| {
            if return_mask && b + 1 == total_bands {
                2
            } else {
                0
            }
        })
        .collect();
    let spec = cogzilla_tiff::geotiff::GeoTiffSpec {
        width: width as u32,
        height: height as u32,
        bands: total_bands,
        sample: cogzilla_tiff::geotiff::GeoTiffSample::F32,
        sample_format_tag: true,
        layout: cogzilla_tiff::geotiff::GeoTiffLayout::Planar,
        photometric: cogzilla_tiff::geotiff::GeoTiffPhotometric::MinIsBlack,
        extra_samples: &extra,
        nodata,
        bbox,
        epsg,
    };
    cogzilla_tiff::geotiff::try_write_geotiff_affine_with_options(&spec, affine, gt_opts, |out| {
        for p in planes {
            for &v in p.iter().take(n) {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if return_mask {
            for i in 0..n {
                let m: f32 = if alpha_at(i) != 0 { 255.0 } else { 0.0 };
                out.extend_from_slice(&m.to_le_bytes());
            }
        }
    })
    .map_err(|e| crate::error::TilerError::BadRequest(e.to_string()))
}

/// Canonical numeric array encoder for CHW `f32` band planes (`RawF32`, `RawF64`, `Npy`, `NpyF64`)
/// shared across post-composite encoding stacks (#3317).
#[cfg(feature = "mosaic")]
pub(crate) fn encode_numeric_f32_planes(
    planes: &[&[f32]],
    width: usize,
    height: usize,
    fmt: OutputFormat,
    return_mask: bool,
) -> Bytes {
    let n = width.saturating_mul(height);
    match fmt {
        OutputFormat::Npy => {
            let mut vals = Vec::with_capacity(planes.len().saturating_mul(n));
            for p in planes {
                vals.extend_from_slice(p);
            }
            encode_raw_f32_or_npy(
                &vals,
                planes.len(),
                width as u32,
                height as u32,
                true,
                return_mask,
            )
        }
        OutputFormat::NpyF64 => {
            let mut vals = Vec::with_capacity(planes.len().saturating_mul(n));
            for p in planes {
                vals.extend(p.iter().map(|&v| f64::from(v)));
            }
            cogzilla_kernel::encode_npy_typed_f64(
                &vals,
                planes.len(),
                height,
                width,
                SampleType::Float64,
                None,
                return_mask,
            )
        }
        OutputFormat::RawF32 => {
            let mut out = BytesMut::with_capacity(planes.len().saturating_mul(n).saturating_mul(4));
            for p in planes {
                for &v in *p {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out.freeze()
        }
        OutputFormat::RawF64 => {
            let mut out = BytesMut::with_capacity(planes.len().saturating_mul(n).saturating_mul(8));
            for p in planes {
                for &v in *p {
                    out.extend_from_slice(&f64::from(v).to_le_bytes());
                }
            }
            out.freeze()
        }
        _ => unreachable!("encode_numeric_f32_planes only supports RawF32/RawF64/Npy/NpyF64"),
    }
}

/// Canonical typed GeoTIFF writer from a CHW little-endian `f32` byte slice (#3317).
///
/// Uses the fast `Float32` writer when `kind == SampleType::Float32 && !return_mask`; otherwise
/// derives a binary validity mask from finite samples and writes the typed GeoTIFF via
/// `write_geotiff_typed_f32_chw_with_options`.
#[cfg(all(feature = "zarr", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_typed_f32_chw_to_geotiff(
    raw_f32_le: &[u8],
    out_w: u32,
    out_h: u32,
    dst_bounds: [f64; 4],
    dst_epsg: u16,
    kind: SampleType,
    return_mask: bool,
    nodata: Option<f64>,
    tiff_options: cogzilla_tiff::geotiff::GeoTiffWriteOptions,
) -> Bytes {
    if kind == SampleType::Float32 && !return_mask {
        return cogzilla_tiff::geotiff::encode_geotiff_f32_with_options(
            out_w,
            out_h,
            raw_f32_le,
            dst_bounds,
            dst_epsg,
            false,
            tiff_options,
        );
    }
    let alpha = return_mask.then(|| {
        let npix = (out_w as usize).saturating_mul(out_h as usize);
        let mut mask = vec![0.0f32; npix];
        for (i, chunk) in raw_f32_le.chunks_exact(4).enumerate().take(npix) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if v.is_finite() {
                mask[i] = 255.0;
            }
        }
        mask
    });
    cogzilla_tiff::geotiff::write_geotiff_typed_f32_chw_with_options(
        raw_f32_le,
        kind,
        alpha.as_deref(),
        nodata,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: out_w,
            height: out_h,
            bbox: dst_bounds,
            epsg: dst_epsg,
            return_mask,
            options: tiff_options,
        },
    )
}

/// Validity policy for 3-band RGB plane painting (#3317).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RgbValidity {
    /// Pixel is valid only when all three channels are finite (and `alpha != 0`).
    AllFinite,
    /// Pixel is valid when at least one channel is non-NaN (and `alpha != 0`); NaN channels
    /// evaluate as `0.0`.
    AnyNonNan,
    /// Pixel validity is governed solely by `alpha != 0`; non-finite channels leave their
    /// destination byte untouched (0 for a zero-initialized RGBA buffer).
    #[cfg(feature = "mosaic")]
    MaskDriven,
}

#[inline]
fn validate_rgba_planes(rgba: &[u8], planes: &[&[f32]], alpha: Option<&[u8]>) -> usize {
    let npix = rgba.len() / 4;
    assert_eq!(rgba.len(), npix * 4);
    for p in planes {
        assert!(p.len() >= npix);
    }
    if let Some(m) = alpha {
        assert!(m.len() >= npix);
    }
    npix
}

/// Paint a single scalar `f32` plane into a zero-initialized `RGBA8` buffer via
/// [`cogzilla_kernel::ScalarColorizer`], optionally modulating output alpha by a per-pixel
/// validity mask (#3317).
#[cfg(feature = "mosaic")]
pub(crate) fn paint_scalar_plane_rgba(
    rgba: &mut [u8],
    plane: &[f32],
    alpha: Option<&[u8]>,
    colorizer: &cogzilla_kernel::ScalarColorizer<'_>,
) {
    let npix = plane.len();
    assert!(rgba.len() >= npix * 4);
    let Some(mask) = alpha else {
        colorizer.colorize_into(&mut rgba[..npix * 4], plane);
        return;
    };
    assert!(mask.len() >= npix);
    for ((dst, &v), &a) in rgba[..npix * 4]
        .chunks_exact_mut(4)
        .zip(plane.iter())
        .zip(mask[..npix].iter())
    {
        if a != 0 && v.is_finite() {
            let mut px = colorizer.rgba(v);
            px[3] = ((u16::from(px[3]) * u16::from(a)) / 255) as u8;
            dst.copy_from_slice(&px);
        }
    }
}

/// Paint three `f32` planes into a zero-initialized `RGBA8` buffer using per-channel linear
/// rescale ramps and an explicit [`RgbValidity`] / optional alpha mask policy (#3317).
pub(crate) fn paint_rgb_planes_rgba(
    rgba: &mut [u8],
    planes: [&[f32]; 3],
    rmin: [f32; 3],
    rmax: [f32; 3],
    alpha: Option<&[u8]>,
    validity: RgbValidity,
) {
    let npix = validate_rgba_planes(rgba, &planes, alpha);
    let ramps = cogzilla_raster::RescaleSpec::rgb(rmin, rmax);
    let (p0, p1, p2) = (&planes[0][..npix], &planes[1][..npix], &planes[2][..npix]);
    for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
        let a = match alpha {
            Some(m) => m[i],
            None => 255,
        };
        if a == 0 {
            continue;
        }
        let ch = [p0[i], p1[i], p2[i]];
        match validity {
            RgbValidity::AllFinite => {
                if ch.iter().all(|v| v.is_finite()) {
                    for c in 0..3 {
                        dst[c] = ramps[c].apply_u8(ch[c]);
                    }
                    dst[3] = a;
                }
            }
            RgbValidity::AnyNonNan => {
                if !(ch[0].is_nan() && ch[1].is_nan() && ch[2].is_nan()) {
                    for c in 0..3 {
                        let v = if ch[c].is_nan() { 0.0 } else { ch[c] };
                        dst[c] = ramps[c].apply_u8(v);
                    }
                    dst[3] = a;
                }
            }
            #[cfg(feature = "mosaic")]
            RgbValidity::MaskDriven => {
                for c in 0..3 {
                    if ch[c].is_finite() {
                        dst[c] = ramps[c].apply_u8(ch[c]);
                    }
                }
                dst[3] = a;
            }
        }
    }
}

/// Paint pre-computed `[vv_db, vh_db, vv_db - vh_db]` SAR planes into a zero-initialized `RGBA8`
/// buffer (#3317).
#[cfg(feature = "mosaic")]
pub(crate) fn paint_sar_rgb_planes_rgba(
    rgba: &mut [u8],
    planes: [&[f32]; 3],
    rmin: [f32; 3],
    rmax: [f32; 3],
    alpha: Option<&[u8]>,
) {
    let npix = validate_rgba_planes(rgba, &planes, alpha);
    let ramps = cogzilla_raster::RescaleSpec::rgb(rmin, rmax);
    let (p0, p1, p2) = (&planes[0][..npix], &planes[1][..npix], &planes[2][..npix]);
    for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
        let a = match alpha {
            Some(m) => m[i],
            None => 255,
        };
        if a == 0 {
            continue;
        }
        let (vv, vh, diff) = (p0[i], p1[i], p2[i]);
        if vv.is_finite() && vh.is_finite() {
            dst[0] = ramps[0].apply_u8(vv);
            dst[1] = ramps[1].apply_u8(vh);
            dst[2] = ramps[2].apply_u8(diff);
            dst[3] = a;
        }
    }
}

/// Convert two SAR linear-power planes `(vv, vh)` to dB and paint `[vv, vh, vv - vh]` into a
/// zero-initialized `RGBA8` buffer (#3317).
pub(crate) fn paint_sar_power_planes_rgba(
    rgba: &mut [u8],
    p0: &[f32],
    p1: &[f32],
    rmin: [f32; 3],
    rmax: [f32; 3],
    alpha: Option<&[u8]>,
) {
    let npix = validate_rgba_planes(rgba, &[p0, p1], alpha);
    let ramps = cogzilla_raster::RescaleSpec::rgb(rmin, rmax);
    let (p0, p1) = (&p0[..npix], &p1[..npix]);
    for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
        let a = match alpha {
            Some(m) => m[i],
            None => 255,
        };
        if a == 0 {
            continue;
        }
        let vv = cogzilla_kernel::fast_db_from_power(p0[i]);
        let vh = cogzilla_kernel::fast_db_from_power(p1[i]);
        if vv.is_finite() && vh.is_finite() {
            dst[0] = ramps[0].apply_u8(vv);
            dst[1] = ramps[1].apply_u8(vh);
            dst[2] = ramps[2].apply_u8(vv - vh);
            dst[3] = a;
        }
    }
}

/// Paint three `f32` planes into a zero-initialized `RGBA8` buffer using the Lupton asinh RGB
/// stretch (#3317).
pub(crate) fn paint_lupton_planes_rgba(
    rgba: &mut [u8],
    planes: [&[f32]; 3],
    params: &cogzilla_kernel::LuptonParams,
    alpha: Option<&[u8]>,
) {
    let npix = validate_rgba_planes(rgba, &planes, alpha);
    let (p0, p1, p2) = (&planes[0][..npix], &planes[1][..npix], &planes[2][..npix]);
    for (i, dst) in rgba.chunks_exact_mut(4).enumerate() {
        let a = match alpha {
            Some(m) => m[i],
            None => 255,
        };
        if a == 0 {
            continue;
        }
        let (r, g, b) = (p0[i], p1[i], p2[i]);
        if r.is_finite() || g.is_finite() || b.is_finite() {
            let [ru, gu, bu] = cogzilla_kernel::lupton_rgb_u8(
                if r.is_finite() { r } else { 0.0 },
                if g.is_finite() { g } else { 0.0 },
                if b.is_finite() { b } else { 0.0 },
                params,
            );
            dst.copy_from_slice(&[ru, gu, bu, a]);
        }
    }
}

/// Evaluate three `f32` planes with the Lupton asinh RGB stretch into three equal-length output
/// `f32` planes, writing `f32::NAN` where masked or where all three inputs are non-finite (#3317).
pub(crate) fn eval_lupton_planes_f32(
    planes: [&[f32]; 3],
    params: &cogzilla_kernel::LuptonParams,
    alpha: Option<&[u8]>,
    dst_r: &mut [f32],
    dst_g: &mut [f32],
    dst_b: &mut [f32],
) {
    let npix = dst_r.len();
    assert_eq!(dst_g.len(), npix);
    assert_eq!(dst_b.len(), npix);
    for p in planes {
        assert!(p.len() >= npix);
    }
    if let Some(m) = alpha {
        assert!(m.len() >= npix);
    }
    let (p0, p1, p2) = (&planes[0][..npix], &planes[1][..npix], &planes[2][..npix]);
    for i in 0..npix {
        let a = match alpha {
            Some(m) => m[i],
            None => 255,
        };
        let (r, g, b) = (p0[i], p1[i], p2[i]);
        let [ro, go, bo] = if a == 0 || (!r.is_finite() && !g.is_finite() && !b.is_finite()) {
            [f32::NAN; 3]
        } else {
            cogzilla_kernel::lupton_rgb_f32(
                if r.is_finite() { r } else { 0.0 },
                if g.is_finite() { g } else { 0.0 },
                if b.is_finite() { b } else { 0.0 },
                params,
            )
        };
        dst_r[i] = ro;
        dst_g[i] = go;
        dst_b[i] = bo;
    }
}

/// Evaluate an elevation `f32` plane into three equal-length terrain-encoded `f32` RGB planes
/// (#3317).
pub(crate) fn eval_terrain_planes_f32(
    plane: &[f32],
    algorithm: cogzilla_kernel::DemAlgorithm,
    alpha: Option<&[u8]>,
    dst_r: &mut [f32],
    dst_g: &mut [f32],
    dst_b: &mut [f32],
) {
    let npix = dst_r.len();
    assert_eq!(dst_g.len(), npix);
    assert_eq!(dst_b.len(), npix);
    assert!(plane.len() >= npix);
    if let Some(m) = alpha {
        assert!(m.len() >= npix);
    }
    let missing = cogzilla_kernel::terrain_missing_planes(algorithm);
    for i in 0..npix {
        let a = match alpha {
            Some(m) => m[i],
            None => 255,
        };
        let [ro, go, bo] = cogzilla_kernel::terrain_sample_f32(algorithm, plane[i], a, missing);
        dst_r[i] = ro;
        dst_g[i] = go;
        dst_b[i] = bo;
    }
}

/// Paint a terrain elevation plane (`terrarium` / `terrainrgb`) into `RGBA8`, applying any
/// `color_formula` before filling missing pixels with `algorithm`'s configured `nodata_height`
/// so formulas never corrupt packed nodata elevations (#3317).
pub(crate) fn paint_terrain_plane_rgba(
    rgba: &mut [u8],
    plane: &[impl Copy + Into<f64>],
    alpha: Option<&[u8]>,
    algorithm: cogzilla_kernel::DemAlgorithm,
    color_formula: Option<&cogzilla_kernel::ColorFormula>,
) {
    let nodata_fill = cogzilla_kernel::terrain_missing_rgba(algorithm);
    let has_nodata_fill = nodata_fill[3] != 0;
    let missing = if color_formula.is_some() {
        [0; 4]
    } else {
        nodata_fill
    };
    cogzilla_kernel::write_terrain_plane_rgba(rgba, plane, alpha, algorithm, missing);
    apply_post_rgba_color_formula(rgba, color_formula, has_nodata_fill.then_some(nodata_fill));
}

/// Apply a post-RGBA [`cogzilla_kernel::ColorFormula`] (skipping transparent pixels) and
/// optionally fill clear pixels with `terrain_nodata_fill` afterwards so formulas cannot corrupt
/// packed nodata elevations (#3317).
pub(crate) fn apply_post_rgba_color_formula(
    rgba: &mut [u8],
    color_formula: Option<&cogzilla_kernel::ColorFormula>,
    terrain_nodata_fill: Option<[u8; 4]>,
) {
    if let Some(cf) = color_formula {
        cf.apply_rgba(
            rgba.as_chunks_mut::<4>().0,
            cogzilla_kernel::color_formula::Transparent::Skip,
        );
        if let Some(fill) = terrain_nodata_fill {
            fill_clear_pixels(rgba, fill);
        }
    }
}

/// Canonical MIME media type for a raster [`OutputFormat`].
pub const fn raster_content_type(format: OutputFormat) -> &'static str {
    match format {
        OutputFormat::Png => "image/png",
        OutputFormat::Webp { .. } => "image/webp",
        OutputFormat::Jpeg { .. } => "image/jpeg",
        OutputFormat::Avif { .. } => "image/avif",
        OutputFormat::Jxl { .. } => "image/jxl",
        OutputFormat::RawF32 | OutputFormat::RawF64 | OutputFormat::RawRgba => {
            "application/octet-stream"
        }
        OutputFormat::Npy | OutputFormat::NpyF64 => "application/x-binary",
    }
}

/// Colorize a single-band `f32` plane into uncompressed `RGBA8` (`data.len() * 4` bytes) via
/// [`cogzilla_kernel::render_f32_array`], guaranteeing exact parity with PNG/WebP rendering.
pub fn encode_f32_plane_rgba(
    data: &[f32],
    rescale_min: f32,
    rescale_max: f32,
    colormap: cogzilla_kernel::ColormapName,
) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let width = u32::try_from(data.len())
        .map_err(|_| format!("f32 plane length {} exceeds u32::MAX", data.len()))?;
    let style = cogzilla_kernel::SingleBandStyle {
        rescale_min,
        rescale_max,
        colormap,
        resample: cogzilla_kernel::ResampleMode::Nearest,
        format: OutputFormat::RawRgba,
    };
    cogzilla_kernel::render_f32_array(data, width, 1, &style)
        .map(|b| b.to_vec())
        .map_err(|e| e.to_string())
}

/// Colorize a single-band `f32` plane into a compact 8-bit indexed/grayscale PNG via
/// [`cogzilla_kernel::render_f32_array`] (4× smaller & faster than 32-bit RGBA PNG).
pub fn encode_f32_plane_png(
    data: &[f32],
    width: u32,
    height: u32,
    rescale_min: f32,
    rescale_max: f32,
    colormap: cogzilla_kernel::ColormapName,
) -> Result<Bytes, String> {
    let style = cogzilla_kernel::SingleBandStyle {
        rescale_min,
        rescale_max,
        colormap,
        resample: cogzilla_kernel::ResampleMode::Nearest,
        format: OutputFormat::Png,
    };
    cogzilla_kernel::render_f32_array(data, width, height, &style).map_err(|e| e.to_string())
}

/// Encode an interleaved `RGBA8` buffer (`w * h * 4` bytes) into PNG, WebP, JPEG, or RawRgba.
///
/// JPEG and WebP encoding require the `full-codecs` feature (or `cogzilla-kernel`'s
/// `jpeg-encode` / `webp-encode` features); under `--no-default-features`, JPEG and WebP
/// requests return empty [`Bytes`].
pub fn encode_rgba_output(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, true)
}

/// [`encode_rgba_output`] for a picture known to be of three bands: written in colour whatever
/// its pixels hold.
///
/// Like [`encode_rgba_output`], JPEG and WebP encoding require the `full-codecs` feature (or
/// `cogzilla-kernel`'s `jpeg-encode` / `webp-encode` features); under `--no-default-features`,
/// JPEG and WebP requests return empty [`Bytes`].
pub fn encode_rgba_output_colour(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    encode_rgba_output_as(w, h, rgba, format, return_mask, false)
}

/// Empty `tile_size × tile_size` tile for `style`: honours a terrain encoding's `nodata_height`
/// when set, otherwise returns the shared transparent/NaN empty tile.
pub(crate) fn empty_tile_for_style(
    tile_size: u32,
    format: OutputFormat,
    style: &RenderStyle,
) -> Bytes {
    if let Some(fill) = style.terrain_nodata_fill() {
        cogzilla_kernel::empty_terrain_tile_bytes(tile_size, fill, format)
    } else {
        cogzilla_kernel::empty_tile_bytes(tile_size, format, style.output_bands())
    }
}

/// Give every clear pixel (alpha 0) of an RGBA picture the colour `fill`.
///
/// A mosaic draws each scene of a terrain encoding masked and then gives what no scene covered
/// the `nodata_height` ([`RenderStyle::terrain_nodata_fill`]) with this, so that one scene's
/// fill cannot hide the next scene's data.
pub(crate) fn fill_clear_pixels(rgba: &mut [u8], fill: [u8; 4]) {
    let fill = u32::from_ne_bytes(fill);
    for p in rgba.chunks_exact_mut(4) {
        // No branch on the store, so that it vectorises.
        let word = u32::from_ne_bytes([p[0], p[1], p[2], p[3]]);
        p.copy_from_slice(&(if p[3] == 0 { fill } else { word }).to_ne_bytes());
    }
}

#[cfg(any(
    test,
    all(feature = "mosaic", feature = "native-io", not(target_arch = "wasm32"))
))]
pub(crate) fn encode_mosaic_rgba_output(
    style: &RenderStyle,
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
) -> Bytes {
    encode_mosaic_rgba_format(
        style,
        w,
        h,
        rgba,
        &crate::plan::TilerOutputFormat::Raster(format),
        return_mask,
    )
    .0
}

/// Encode a mosaic's RGBA buffer for `format` (including `Auto`), applying terrain `nodata_height`
/// fill before resolving effective output alpha via [`encode_auto_image`].
#[cfg(any(test, feature = "mosaic"))]
pub(crate) fn encode_mosaic_rgba_format(
    style: &RenderStyle,
    w: usize,
    h: usize,
    rgba: &[u8],
    format: &crate::plan::TilerOutputFormat,
    return_mask: bool,
) -> (Bytes, &'static str) {
    let n = w.saturating_mul(h).saturating_mul(4).min(rgba.len());
    let mut owned = Vec::new();
    let eff = match style.terrain_nodata_fill() {
        Some(fill) => {
            owned.extend_from_slice(&rgba[..n]);
            fill_clear_pixels(&mut owned, fill);
            &owned[..]
        }
        None => &rgba[..n],
    };
    match format {
        // Terrain encodings pack elevation into the colour bytes, so `Auto` keeps them lossless.
        crate::plan::TilerOutputFormat::Auto if !matches!(style, RenderStyle::Terrain { .. }) => {
            encode_auto_image(w, h, eff, 85, return_mask)
        }
        crate::plan::TilerOutputFormat::Raster(f) => (
            encode_rgba_output(w, h, eff, *f, return_mask),
            raster_content_type(*f),
        ),
        _ => (
            encode_rgba_output(w, h, eff, OutputFormat::Png, return_mask),
            raster_content_type(OutputFormat::Png),
        ),
    }
}

/// Encode a grayscale PNG (1 channel, or 2 with `alpha`) from an RGBA buffer using the red channel.
pub fn grey_png(rgba: &[u8], width: usize, height: usize, alpha: bool) -> Bytes {
    encode_png_rgba_impl(width, height, rgba, true, alpha)
}

fn encode_png_rgba_impl(w: usize, h: usize, rgba: &[u8], is_gray: bool, alpha: bool) -> Bytes {
    thread_local! {
        static PNG_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    const MAX_TLS_SCRATCH: usize = 4 * 1024 * 1024;
    PNG_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref mut filtered, ref mut row_buf) = *guard;
        let out = if is_gray && !alpha {
            let stride = 1 + w;
            let total = h * stride;
            prepare_png_scratch(filtered, total);
            row_buf.resize(w, 0);
            for py in 0..h {
                let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                for (src, dst) in src_row.chunks_exact(4).zip(row_buf.iter_mut()) {
                    *dst = if src[3] != 0 { src[0] } else { 0 };
                }
                filter_sub_u8_row(row_buf, &mut filtered[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png_from_scratch(w as u32, h as u32, 0, filtered, total)
        } else if is_gray {
            let stride = 1 + w * 2;
            let total = h * stride;
            prepare_png_scratch(filtered, total);
            row_buf.resize(w * 2, 0);
            for py in 0..h {
                let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                for (src, dst) in src_row.chunks_exact(4).zip(row_buf.chunks_exact_mut(2)) {
                    dst[0] = if src[3] != 0 { src[0] } else { 0 };
                    dst[1] = src[3];
                }
                filter_sub_ga_row(row_buf, &mut filtered[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png_from_scratch(w as u32, h as u32, 4, filtered, total)
        } else if !alpha {
            let stride = 1 + w * 3;
            let total = h * stride;
            prepare_png_scratch(filtered, total);
            row_buf.resize(w * 3, 0);
            for py in 0..h {
                let src_row = &rgba[py * w * 4..(py + 1) * w * 4];
                for (src, dst) in src_row.chunks_exact(4).zip(row_buf.chunks_exact_mut(3)) {
                    if src[3] != 0 {
                        dst.copy_from_slice(&src[..3]);
                    } else {
                        dst.fill(0);
                    }
                }
                filter_sub_rgb_row(row_buf, &mut filtered[py * stride..(py + 1) * stride]);
            }
            encode_filtered_png_from_scratch(w as u32, h as u32, 2, filtered, total)
        } else {
            let stride = 1 + w * 4;
            let total = h * stride;
            prepare_png_scratch(filtered, total);
            for py in 0..h {
                filter_sub_rgba_row(
                    &rgba[py * w * 4..(py + 1) * w * 4],
                    &mut filtered[py * stride..(py + 1) * stride],
                );
            }
            encode_filtered_png_from_scratch(w as u32, h as u32, 6, filtered, total)
        };
        if filtered.capacity() > MAX_TLS_SCRATCH {
            *filtered = Vec::new();
        }
        if row_buf.capacity() > MAX_TLS_SCRATCH {
            *row_buf = Vec::new();
        }
        out
    })
}

fn encode_rgba_output_as(
    w: usize,
    h: usize,
    rgba: &[u8],
    format: OutputFormat,
    return_mask: bool,
    grey_if_grey: bool,
) -> Bytes {
    match format {
        OutputFormat::Png => {
            let pixels = w.saturating_mul(h);
            let mut is_gray = grey_if_grey;
            let mut all_opaque = return_mask;
            if is_gray || all_opaque {
                for p in rgba.chunks_exact(4).take(pixels) {
                    if is_gray && p[3] != 0 && (p[0] != p[1] || p[1] != p[2]) {
                        is_gray = false;
                        if !all_opaque {
                            break;
                        }
                    }
                    if all_opaque && p[3] != 255 {
                        all_opaque = false;
                        if !is_gray {
                            break;
                        }
                    }
                }
            }
            let alpha = return_mask && !(is_gray && all_opaque);
            encode_png_rgba_impl(w, h, rgba, is_gray, alpha)
        }
        OutputFormat::Webp { quality } => {
            if !return_mask {
                let mut rgb = vec![0u8; w * h * 3];
                for (src, dst) in rgba
                    .chunks_exact(4)
                    .take(w * h)
                    .zip(rgb.chunks_exact_mut(3))
                {
                    if src[3] != 0 {
                        dst.copy_from_slice(&src[..3]);
                    }
                }
                encode_webp_rgb(w as u32, h as u32, &rgb, quality)
            } else {
                encode_webp_rgba(w as u32, h as u32, rgba, quality)
            }
        }
        OutputFormat::Avif { quality, speed } => {
            let rgba = &rgba[..w * h * 4];
            if return_mask {
                cogzilla_kernel::avif::encode_avif_rgba(w as u32, h as u32, rgba, quality, speed)
            } else {
                let rgb: Vec<u8> = rgba
                    .chunks_exact(4)
                    .flat_map(|p| {
                        if p[3] == 0 {
                            [0; 3]
                        } else {
                            [p[0], p[1], p[2]]
                        }
                    })
                    .collect();
                cogzilla_kernel::avif::encode_avif_rgb(w as u32, h as u32, &rgb, quality, speed)
            }
        }
        OutputFormat::Jxl {
            quality, lossless, ..
        } => {
            let pixels = w.saturating_mul(h);
            let rgba = &rgba[..pixels.saturating_mul(4).min(rgba.len())];
            let is_gray = grey_if_grey
                && rgba
                    .chunks_exact(4)
                    .take(pixels)
                    .all(|p| p[3] == 0 || (p[0] == p[1] && p[1] == p[2]));
            if is_gray {
                cogzilla_kernel::jxl::encode_jxl_grey_rgba(
                    w as u32,
                    h as u32,
                    rgba,
                    !return_mask,
                    quality,
                    lossless,
                )
            } else if return_mask {
                cogzilla_kernel::jxl::encode_jxl_rgba(w as u32, h as u32, rgba, quality, lossless)
            } else {
                let rgb: Vec<u8> = rgba
                    .chunks_exact(4)
                    .take(pixels)
                    .flat_map(|p| {
                        if p[3] == 0 {
                            [0; 3]
                        } else {
                            [p[0], p[1], p[2]]
                        }
                    })
                    .collect();
                cogzilla_kernel::jxl::encode_jxl_rgb(w as u32, h as u32, &rgb, quality, lossless)
            }
        }
        OutputFormat::Jpeg { quality } if grey_if_grey => {
            encode_jpeg_rgba(w as u32, h as u32, rgba, quality)
        }
        OutputFormat::Jpeg { quality } => {
            encode_jpeg_rgba_colour(w as u32, h as u32, rgba, quality)
        }
        OutputFormat::RawF32
        | OutputFormat::RawF64
        | OutputFormat::Npy
        | OutputFormat::NpyF64
        | OutputFormat::RawRgba => Bytes::copy_from_slice(rgba),
    }
}

/// 16-bit PNG encoder for planar `uint12`/`uint16` data (encoded from `f32` values).
///
/// Total output channels (`bands + usize::from(alpha)`) must be in `1..=4` (mapping to PNG
/// color types 0, 4, 2, and 6 respectively). Returns empty [`Bytes`] if `bands == 0`,
/// `bands + usize::from(alpha) > 4` (for example `bands == 4 && alpha`), or either dimension
/// is `0`.
pub fn png_of_16_bits(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    alpha: bool,
) -> Bytes {
    png_of_16_bits_with_alpha(values, bands, width, height, None, alpha)
}

/// 16-bit PNG encoder for 1..=4 band uint12/uint16 planes, optionally preserving a continuous
/// `0.0..=255.0` alpha plane instead of binarizing alpha to `0` / `65535`.
pub fn png_of_16_bits_with_alpha(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    alpha_plane: Option<&[f32]>,
    alpha: bool,
) -> Bytes {
    let samples = bands.saturating_add(usize::from(alpha));
    let colour_type = match samples {
        1 => 0,
        2 => 4,
        3 => 2,
        4 => 6,
        _ => return Bytes::new(),
    };
    if bands == 0 || width == 0 || height == 0 {
        return Bytes::new();
    }
    let pixels = width * height;
    let mut rows = Vec::with_capacity(height * (1 + width * samples * 2));
    for row in 0..height {
        rows.push(0);
        for i in row * width..(row + 1) * width {
            let mut there = false;
            for band in 0..bands {
                let v = values.get(band * pixels + i).copied().unwrap_or(f32::NAN);
                there |= !v.is_nan();
                let sample = if v.is_nan() {
                    0u16
                } else {
                    v.round().clamp(0.0, 65535.0) as u16
                };
                rows.extend_from_slice(&sample.to_be_bytes());
            }
            if alpha {
                let a = if !there {
                    0u16
                } else if let Some(ap) = alpha_plane {
                    let av = ap.get(i).copied().unwrap_or(0.0);
                    if !av.is_finite() || av <= 0.0 {
                        0u16
                    } else if av >= 255.0 {
                        u16::MAX
                    } else {
                        (f64::from(av) * (f64::from(u16::MAX) / 255.0)).round() as u16
                    }
                } else {
                    u16::MAX
                };
                rows.extend_from_slice(&a.to_be_bytes());
            }
        }
    }
    encode_filtered_png_depth(width as u32, height as u32, colour_type, 16, &rows)
}

/// Encode `bands` planar `f32` planes of `width` × `height` into a typed NumPy `.npy` array.
pub fn npy_array(
    values: &[f32],
    bands: usize,
    width: usize,
    height: usize,
    kind: SampleType,
    mask: bool,
    absent: Option<f32>,
) -> Bytes {
    cogzilla_kernel::encode_npy_typed(values, bands, height, width, kind, absent, mask)
}

/// Encode an RGBA buffer as a NumPy `|u1` array of shape `(C, H, W)` (or `(C + 1, H, W)` with mask).
pub fn rgba_to_npy_u8(
    rgba: &[u8],
    width: usize,
    height: usize,
    grey: bool,
    return_mask: bool,
) -> Bytes {
    rgba_to_npy_u8_with_policy(rgba, width, height, grey, return_mask, false)
}

/// Like [`rgba_to_npy_u8`], with an explicit policy for whether transparent (`alpha == 0`) pixels
/// have their RGB channels zeroed (used by Zarr visual `.npy` outputs).
pub(crate) fn rgba_to_npy_u8_with_policy(
    rgba: &[u8],
    width: usize,
    height: usize,
    grey: bool,
    return_mask: bool,
    zero_transparent: bool,
) -> Bytes {
    let pixels = width.saturating_mul(height);
    let shown = if grey { 1 } else { 3 };
    let planes = shown + usize::from(return_mask);
    let hdr = cogzilla_kernel::encode_npy_header("|u1", &[planes, height, width]);
    let mut out = Vec::with_capacity(hdr.len().saturating_add(planes.saturating_mul(pixels)));
    out.extend_from_slice(&hdr);
    for band in 0..shown {
        out.extend(
            rgba.chunks_exact(4)
                .map(|px| {
                    if zero_transparent && px[3] == 0 {
                        0
                    } else {
                        px[band]
                    }
                })
                .chain(std::iter::repeat(0u8))
                .take(pixels),
        );
    }
    if return_mask {
        out.extend(
            rgba.chunks_exact(4)
                .map(|px| if px[3] == 0 { 0 } else { 255 })
                .chain(std::iter::repeat(0u8))
                .take(pixels),
        );
    }
    Bytes::from(out)
}

/// Encode planar `f32` band slices into NumPy `.npy` (`(C, H, W)` float32, C-order).
pub fn encode_npy_f32_planes(planes: &[&[f32]], width: usize, height: usize) -> Bytes {
    let hdr = cogzilla_kernel::encode_npy_header("<f4", &[planes.len(), height, width]);
    let mut out = BytesMut::with_capacity(hdr.len() + planes.len() * width * height * 4);
    out.put_slice(&hdr);
    for plane in planes {
        for &v in *plane {
            out.put_f32_le(v);
        }
    }
    out.freeze()
}

/// Turn a planar NumPy array into a GeoTIFF with `bounds`, `epsg`, and `options`.
pub fn npy_as_geotiff(
    npy: &[u8],
    bounds: [f64; 4],
    epsg: u16,
    mask: bool,
    options: GeoTiffWriteOptions,
) -> Option<Bytes> {
    #[cfg(feature = "writer")]
    {
        cogzilla_tiff::geotiff::encode_geotiff_from_npy_with_options(
            npy, bounds, epsg, mask, options,
        )
    }
    #[cfg(not(feature = "writer"))]
    {
        let _ = (npy, bounds, epsg, mask, options);
        None
    }
}

mod compat {
    use crate::shims::GeoTiffWriteOptions;
    use bytes::Bytes;
    use cogzilla_kernel::jpeg_fast::encode_jpeg_gray;
    use cogzilla_kernel::{ColorFormula, OutputFormat};

    use super::{
        GEOTIFF_CONTENT_TYPE, encode_rgba_output, encode_rgba_output_colour, grey_png,
        npy_as_geotiff,
    };
    use crate::error::TilerError;

    /// Auto-format encoder for extension-less HTTP routes: emits `image/jpeg` when all pixels
    /// are opaque (alpha == 255) and `image/png` when any pixel is transparent/masked.
    pub fn encode_auto_image(
        w: usize,
        h: usize,
        rgba: &[u8],
        jpeg_quality: u8,
        return_mask: bool,
    ) -> (Bytes, &'static str) {
        let pixels = w.saturating_mul(h);
        let all_opaque =
            !return_mask || (pixels > 0 && rgba.chunks_exact(4).take(pixels).all(|p| p[3] == 255));
        if all_opaque {
            let jpeg = encode_rgba_output(
                w,
                h,
                rgba,
                OutputFormat::Jpeg {
                    quality: jpeg_quality,
                },
                false,
            );
            if !jpeg.is_empty() {
                return (jpeg, "image/jpeg");
            }
        }
        (
            encode_rgba_output(w, h, rgba, OutputFormat::Png, return_mask),
            "image/png",
        )
    }

    /// Options for [`encode_picture`].
    #[derive(Debug, Clone, Copy)]
    pub struct EncodePictureOptions<'a> {
        /// Optional color formula applied to the RGBA buffer before encoding.
        pub formula: Option<&'a ColorFormula>,
        /// Explicitly requested output format and media type, or `None` for auto JPEG/PNG.
        pub asked: Option<(OutputFormat, &'static str)>,
        /// Whether the source has two bands, which JPEG cannot represent.
        pub two_band: bool,
        /// JPEG quality when auto-selecting JPEG for opaque frames.
        pub jpeg_quality: u8,
        /// Whether to preserve an alpha channel when requested.
        pub return_mask: bool,
        /// Whether the image is greyscale (enabling single-channel PNG/JPEG shortcuts).
        pub grey: bool,
    }

    /// An RGBA picture as the response's bytes and media type (optional colour formula, auto JPEG/PNG, grey shortcut).
    pub fn encode_picture(
        mut rgba: Vec<u8>,
        width: usize,
        height: usize,
        opts: EncodePictureOptions<'_>,
    ) -> Result<(Bytes, &'static str), TilerError> {
        let EncodePictureOptions {
            formula,
            asked,
            two_band,
            jpeg_quality,
            return_mask,
            grey,
        } = opts;
        if let Some(formula) = formula {
            formula.apply_rgba(
                rgba.as_chunks_mut::<4>().0,
                cogzilla_kernel::color_formula::Transparent::Skip,
            );
            if grey {
                rgba.chunks_exact_mut(4)
                    .for_each(|p| (p[1], p[2]) = (p[0], p[0]));
            }
        }
        let all_opaque =
            rgba.len() == width * height * 4 && rgba.chunks_exact(4).all(|p| p[3] == 255);
        let auto_opaque = if two_band {
            rgba.len() == width * height * 4 && rgba.chunks_exact(4).all(|p| p[2] == 255)
        } else {
            all_opaque
        };
        let (format, content_type) = asked.unwrap_or(if auto_opaque {
            (
                OutputFormat::Jpeg {
                    quality: jpeg_quality,
                },
                "image/jpeg",
            )
        } else {
            (OutputFormat::Png, "image/png")
        });
        if two_band && matches!(format, OutputFormat::Jpeg { .. }) {
            return Err(TilerError::BadRequest(format!(
                "Could not encode array of shape (2,{height},{width}) and of datatype `uint8` using JPEG driver"
            )));
        }
        let alpha = return_mask && !(matches!(format, OutputFormat::Png) && all_opaque);
        if grey && rgba.len() == width * height * 4 {
            match format {
                OutputFormat::Png => {
                    return Ok((grey_png(&rgba, width, height, alpha), content_type));
                }
                OutputFormat::Jpeg { quality } => {
                    let luma: Vec<u8> = rgba
                        .chunks_exact(4)
                        .map(|p| if p[3] == 0 { 0 } else { p[0] })
                        .collect();
                    return Ok((
                        encode_jpeg_gray(width as u32, height as u32, &luma, quality),
                        content_type,
                    ));
                }
                _ => {}
            }
        }
        Ok((
            encode_rgba_output_colour(width, height, &rgba, format, alpha),
            content_type,
        ))
    }

    /// [`npy_as_geotiff`] of a route's answer when a GeoTIFF was asked for.
    pub fn as_geotiff(
        made: (Bytes, &'static str),
        tiff: bool,
        bounds: [f64; 4],
        epsg: u16,
        mask: bool,
        options: GeoTiffWriteOptions,
    ) -> (Bytes, &'static str) {
        if tiff
            && made.1 != GEOTIFF_CONTENT_TYPE
            && let Some(body) = npy_as_geotiff(&made.0, bounds, epsg, mask, options)
        {
            return (body, GEOTIFF_CONTENT_TYPE);
        }
        made
    }
}

/// Unpack interleaved RGBA8 bytes into 3 CHW `f32` planes (0.0..=255.0 where alpha > 0, else NaN).
// Callers: zarr/render_encode.rs and pmtiles::general (gated behind native-io + !wasm32).
#[cfg(any(
    feature = "zarr",
    all(
        feature = "pmtiles",
        feature = "native-io",
        not(target_arch = "wasm32")
    )
))]
pub(crate) fn rgba_to_f32_chw(rgba: &[u8], npix: usize) -> Vec<f32> {
    let mut planes = vec![f32::NAN; npix * 3];
    for i in 0..npix {
        if rgba[i * 4 + 3] > 0 {
            planes[i] = f32::from(rgba[i * 4]);
            planes[npix + i] = f32::from(rgba[i * 4 + 1]);
            planes[2 * npix + i] = f32::from(rgba[i * 4 + 2]);
        }
    }
    planes
}

#[cfg(test)]
mod tests;
