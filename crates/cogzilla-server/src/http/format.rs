use super::*;

pub(super) const GEOTIFF_CONTENT_TYPE: &str = "image/tiff; application=geotiff";

/// Format-agnostic interface shared by `Arc<OpenedCog>` and `StacRasterAsset` so STAC
/// band stacking, scale/offset adjustment, and array typing work once across COGs & Zarr (#715).
pub(super) trait StacAssetLike: Clone {
    fn asset_band_count(&self) -> u16;
    fn asset_sample_type(&self) -> cogzilla_raster::SampleType;
    fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32);
    fn asset_nodata_f64(&self) -> Option<f64>;
    fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog>;
}

impl StacAssetLike for Arc<cogzilla_io::OpenedCog> {
    fn asset_band_count(&self) -> u16 {
        data_band_count(self.index.full_res())
    }
    fn asset_sample_type(&self) -> cogzilla_raster::SampleType {
        self.index.full_res().sample_type
    }
    fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
        (
            self.index.scales.get(band_0based).copied().unwrap_or(1.0),
            self.index.offsets.get(band_0based).copied().unwrap_or(0.0),
        )
    }
    fn asset_nodata_f64(&self) -> Option<f64> {
        self.index.nodata.map(f64::from)
    }
    fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
        Some(self)
    }
}

impl StacAssetLike for crate::stac::StacRasterAsset {
    fn asset_band_count(&self) -> u16 {
        self.band_count()
    }
    fn asset_sample_type(&self) -> cogzilla_raster::SampleType {
        self.sample_type()
    }
    fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
        match self {
            crate::stac::StacRasterAsset::Cog(cog) => cog.asset_scale_offset(band_0based),
            crate::stac::StacRasterAsset::Zarr(z) => z.meta.scale_offset().unwrap_or((1.0, 0.0)),
        }
    }
    fn asset_nodata_f64(&self) -> Option<f64> {
        match self {
            crate::stac::StacRasterAsset::Cog(cog) => cog.asset_nodata_f64(),
            crate::stac::StacRasterAsset::Zarr(z) => z.meta.effective_nodata(),
        }
    }
    fn asset_as_cog(&self) -> Option<&cogzilla_io::OpenedCog> {
        self.as_cog().map(|c| c.as_ref())
    }
}

/// Return the widest `SampleType` across one or more stacked COGs / Zarr assets (matching numpy band stacking).
pub(super) fn widest_sample_type<A: StacAssetLike>(assets: &[A]) -> cogzilla_raster::SampleType {
    assets
        .iter()
        .map(StacAssetLike::asset_sample_type)
        .reduce(array_type::wider_type)
        .unwrap_or(cogzilla_raster::SampleType::Uint8)
}

/// Return the COG whose resolution, CRS, and bounds anchor the output target grid.
///
/// For `BandRequest::Pansharpen`, returns the PAN asset (`bands_1based[band_count - 1]`) so unsized
/// previews, native GeoTIFFs, and mixed-resolution STAC composites render onto the high-resolution
/// panchromatic grid rather than upsampling PAN onto the coarse first RGB band.
pub(crate) fn target_grid_cog<'a>(
    cogs: &'a [Arc<cogzilla_io::OpenedCog>],
    bands: &BandRequest,
) -> &'a Arc<cogzilla_io::OpenedCog> {
    if let BandRequest::Pansharpen {
        bands_1based,
        band_count,
        ..
    } = bands
        && cogs.len() > 1
    {
        let last_idx = usize::from(*band_count).saturating_sub(1).min(4);
        let pan_slot = usize::from(bands_1based[last_idx].saturating_sub(1)).min(cogs.len() - 1);
        return &cogs[pan_slot];
    }
    &cogs[0]
}

/// Return true when a `.tif`/`.tiff` request should emit a native IEEE Float32 GeoTIFF
/// (`SampleFormat=3`, `GDAL_NODATA="nan"`) instead of an 8-bit visual RGB/RGBA GeoTIFF.
pub(super) fn wants_f32_geotiff(
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    bands: &BandRequest,
    sample_type: cogzilla_raster::SampleType,
) -> bool {
    if ct != GEOTIFF_CONTENT_TYPE {
        return false;
    }
    if !pq.rescale.is_empty()
        || pq.colormap_explicit
        || pq.custom_colormap_json.is_some()
        || pq.color_formula.is_some()
    {
        return false;
    }
    match bands {
        BandRequest::Terrain { .. } => false,
        BandRequest::Dem { algorithm, .. } => {
            if let Some(name) = pq.algorithm.as_deref()
                && let Some(def) = cogzilla_tiler::algorithms::lookup_algorithm(name)
            {
                return !def.out_dtype.is_uint8();
            }
            !matches!(
                algorithm,
                cogzilla_kernel::DemAlgorithm::Hillshade { .. }
                    | cogzilla_kernel::DemAlgorithm::MultidirectionalHillshade { .. }
                    | cogzilla_kernel::DemAlgorithm::Contours { .. }
            )
        }
        BandRequest::Single { .. } => {
            pq.unscale
                || (source_cog.is_none_or(|c| c.index.color_map.is_none())
                    && !matches!(sample_type, cogzilla_raster::SampleType::Uint8))
        }
        BandRequest::Rgb { .. } | BandRequest::Pansharpen { .. } => {
            pq.unscale || !matches!(sample_type, cogzilla_raster::SampleType::Uint8)
        }
        BandRequest::CustomExpr { .. }
        | BandRequest::CustomExprRgb { .. }
        | BandRequest::CustomExprMulti { .. }
        | BandRequest::MultiBand { .. }
        | BandRequest::Speckle { .. }
        | BandRequest::Complex { .. }
        | BandRequest::ComplexCoherence { .. }
        | BandRequest::Spectral { .. }
        | BandRequest::SarRgb { .. } => true,
        BandRequest::LuptonRgb { .. } => false,
    }
}

pub(super) fn geotiff_render_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    bands: &BandRequest,
    sample_type: cogzilla_raster::SampleType,
    allow_f64: bool,
) -> OutputFormat {
    let can_exact_f64 = allow_f64
        && sample_type.needs_f64()
        && !pq.unscale
        && !array_type::shown(pq)
        && pq.algorithm.is_none()
        && pq.expr_raw.is_none()
        && pq.buffer == 0.0
        && matches!(pq.resample, ResampleMode::Nearest | ResampleMode::Bilinear)
        && matches!(pq.reproject, ResampleMode::Nearest | ResampleMode::Bilinear)
        && matches!(
            bands,
            BandRequest::Single { .. } | BandRequest::Rgb { .. } | BandRequest::MultiBand { .. }
        );
    if wants_f32_geotiff(ct, pq, source_cog, bands, sample_type) {
        if can_exact_f64 {
            OutputFormat::RawF64
        } else if pq.return_mask
            && source_cog.is_some_and(|c| {
                let full = c.index.full_res();
                cogzilla_codec::alpha_channel_index(
                    full.samples_per_pixel as usize,
                    &full.extra_samples,
                )
                .is_some()
            })
        {
            OutputFormat::Npy
        } else {
            OutputFormat::RawF32
        }
    } else if fmt == OutputFormat::Npy && can_exact_f64 {
        OutputFormat::NpyF64
    } else {
        fmt
    }
}

/// Return true when an unrescaled `Uint16` `.png` request should emit a 16-bit PNG
/// matching TiTiler / GDAL's PNG driver instead of downscaling to 8-bit.
pub(super) fn wants_u16_png(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    bands: &BandRequest,
    sample_type: cogzilla_raster::SampleType,
) -> bool {
    fmt == OutputFormat::Png
        && ct == "image/png"
        && matches!(
            sample_type,
            cogzilla_raster::SampleType::Uint12 | cogzilla_raster::SampleType::Uint16
        )
        && !pq.unscale
        && pq.rescale.is_empty()
        && !pq.colormap_explicit
        && pq.custom_colormap_json.is_none()
        && pq.color_formula.is_none()
        && pq.algorithm.is_none()
        && pq.expr_raw.is_none()
        && !source_cog.is_some_and(|c| has_embedded_palette(pq, c, bands))
        && matches!(bands, BandRequest::Single { .. } | BandRequest::Rgb { .. })
        && (cogzilla_tiler::mosaic::value_bands(bands) + usize::from(pq.return_mask)) <= 4
}

pub(super) fn render_output_format(
    fmt: OutputFormat,
    ct: &str,
    pq: &ParsedQuery,
    source_cog: Option<&cogzilla_io::OpenedCog>,
    bands: &BandRequest,
    sample_type: cogzilla_raster::SampleType,
    allow_f64: bool,
) -> OutputFormat {
    if wants_u16_png(fmt, ct, pq, source_cog, bands, sample_type) {
        OutputFormat::RawF32
    } else {
        geotiff_render_format(fmt, ct, pq, source_cog, bands, sample_type, allow_f64)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn wrap_geotiff_fmt(
    data: Bytes,
    ct: &'static str,
    fmt: OutputFormat,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    return_mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> Bytes {
    if ct == GEOTIFF_CONTENT_TYPE {
        if matches!(fmt, OutputFormat::RawF64) {
            let n_px = (w as usize).saturating_mul(h as usize).max(1);
            let n_bands = (data.len() / (n_px * 8)).max(1);
            let vals: Vec<f64> = data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            cogzilla_kernel::geotiff::write_geotiff_typed_f64_with_options(
                &vals,
                n_bands,
                w,
                h,
                cogzilla_raster::SampleType::Float64,
                bbox,
                epsg,
                return_mask,
                tiff_options,
            )
        } else if matches!(fmt, OutputFormat::Npy) {
            if let Some(tif) = cogzilla_kernel::geotiff::encode_geotiff_from_f32_npy_with_options(
                &data,
                bbox,
                epsg,
                return_mask,
                tiff_options,
            ) {
                return tif;
            }
            encode_geotiff_f32_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
        } else if matches!(fmt, OutputFormat::RawF32) {
            encode_geotiff_f32_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
        } else {
            encode_geotiff_rgba_with_options(w, h, &data, bbox, epsg, return_mask, tiff_options)
        }
    } else if ct == "image/png" && matches!(fmt, OutputFormat::RawF32) {
        if let Some(n_px) = (w as usize).checked_mul(h as usize).filter(|&n| n > 0)
            && let Some(row_bytes) = n_px.checked_mul(4)
        {
            let n_bands = data.len() / row_bytes;
            if n_bands >= 1
                && data.len() == n_bands * row_bytes
                && (n_bands + usize::from(return_mask)) <= 4
            {
                let vals: Vec<f32> = data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                return png_of_16_bits(&vals, n_bands, w as usize, h as usize, return_mask);
            }
        }
        debug_assert!(
            false,
            "wrap_geotiff_fmt: unexpected RawF32 buffer length {} for {}x{} 16-bit PNG",
            data.len(),
            w,
            h
        );
        png_of_16_bits(&[], 1, w.max(1) as usize, h.max(1) as usize, return_mask)
    } else {
        data
    }
}

pub(super) fn png_of_16_bits(values: &[f32], bands: usize, width: usize, height: usize, alpha: bool) -> Bytes {
    let pixels = width * height;
    let samples = bands + usize::from(alpha);
    let mut rows = Vec::with_capacity(height * (1 + width * samples * 2));
    for row in 0..height {
        rows.push(0);
        for i in row * width..(row + 1) * width {
            let mut there = false;
            for band in 0..bands {
                let v = values.get(band * pixels + i).copied().unwrap_or(f32::NAN);
                there |= !v.is_nan();
                let sample = if v.is_nan() { 0u16 } else { v.round().clamp(0.0, 65535.0) as u16 };
                rows.extend_from_slice(&sample.to_be_bytes());
            }
            if alpha {
                rows.extend_from_slice(&(if there { u16::MAX } else { 0 }).to_be_bytes());
            }
        }
    }
    let colour_type = match samples {
        1 => 0,
        2 => 4,
        3 => 2,
        _ => 6,
    };
    cogzilla_kernel::png_fast::encode_filtered_png_depth(width as u32, height as u32, colour_type, 16, &rows)
}

pub(super) fn item_stack_names(
    names: &[String],
    bands: &[u16],
    options: &[(Option<String>, Option<Vec<u16>>)],
    as_band: bool,
) -> Vec<String> {
    let mut out = Vec::new();
    for ((name, &count), (own, chosen)) in names.iter().zip(bands).zip(options) {
        if as_band {
            out.push(name.clone());
            continue;
        }
        match own {
            Some(own) => out.extend(expression_parts(own).map(|part| format!("{name}_{part}"))),
            None => {
                let read: Vec<u16> = chosen.clone().unwrap_or_else(|| (1..=count).collect());
                out.extend(read.iter().map(|k| format!("{name}_b{k}")));
            }
        }
    }
    out
}

/// Whether `data` may be an array the renderers wrote in float32: a float32 `.npy`, or a
/// GeoTIFF (Classic or BigTIFF, whose samples [`array_in_its_type`] reads before retyping).
pub(super) fn may_be_f32_array(data: &[u8]) -> bool {
    let npy = data.starts_with(b"\x93NUMPY") && data.get(10..80).is_some_and(|dict| dict.windows(4).any(|w| w == b"<f4'"));
    npy || data.starts_with(b"II*\0") || data.starts_with(b"II+\0")
}

/// An array the renderers wrote in float32, as `.npy` or as a GeoTIFF, rewritten in `kind`,
/// the type TiTiler writes it in ([`array_type`]); with `mask`, its last band is the mask.
/// Left as it is without a type, or when it is not a float32 array of the bands it says.
pub(super) fn array_in_its_type(
    data: Bytes,
    kind: Option<cogzilla_raster::SampleType>,
    mask: bool,
    tiff_options: GeoTiffWriteOptions,
) -> Bytes {
    array_in_its_type_rounded(data, kind, mask, None, None, tiff_options)
}

/// [`array_in_its_type`], each value first rounded by `rounding` and put in `kind` as
/// numpy's `astype` puts it ([`array_type::astype`]): what `cast`, `ceil` and `floor` do.
/// `nodata_fill` is substituted for per-band `NaN`s on partially-valid multi-band pixels (#636).
pub(super) fn array_in_its_type_rounded(
    data: Bytes,
    kind: Option<cogzilla_raster::SampleType>,
    mask: bool,
    nodata_fill: Option<f64>,
    rounding: Option<fn(f64) -> f64>,
    tiff_options: GeoTiffWriteOptions,
) -> Bytes {
    let Some(kind) = kind else { return data };
    let tif = data.starts_with(b"II*\0") || data.starts_with(b"II+\0");
    let typed = match rounding {
        None if tif => cogzilla_kernel::geotiff::retype_f32_geotiff_with_options(
            &data,
            kind,
            mask,
            nodata_fill,
            |v| v,
            tiff_options,
        ),
        None => cogzilla_kernel::retype_f32_npy_with(&data, kind, mask, nodata_fill, |v| v),
        Some(round) => {
            let prepare = |v: f64| array_type::astype(kind, round(v));
            if tif {
                cogzilla_kernel::geotiff::retype_f32_geotiff_with_options(
                    &data,
                    kind,
                    mask,
                    nodata_fill,
                    prepare,
                    tiff_options,
                )
            } else {
                cogzilla_kernel::retype_f32_npy_with(&data, kind, mask, nodata_fill, prepare)
            }
        }
    };
    typed.unwrap_or(data)
}

