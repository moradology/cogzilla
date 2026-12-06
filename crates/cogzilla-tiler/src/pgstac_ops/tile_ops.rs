//! Core WebMercator mosaic tile rendering pipeline for pgSTAC routes.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;

use crate::cog::{BandRequest, TileRequest, TilerContext};
use crate::error::TilerError;
use crate::array_type::SceneRounding;
use crate::mosaic::fold::{add_f32_le_bytes_to_fold, add_f64_le_bytes_to_fold, rgba_is_grey};
use crate::mosaic::{FoldGpuExt as _, MOSAIC_SCENES_AHEAD, on_one_grid, value_bands};

use super::encoding::{
    MapAfterFormula, MosaicColormap, as_geotiff, encode_picture, npy_array, one_grey_band,
    rescale_byte,
};
use super::planes::{Look, PlanesTile, Window};
use super::warp_math::{
    AssetSpec, engine_gathers_too_little, f32s, fold_within_limits,
};

/// Parameters for [`render_web_mercator_mosaic_tile`].
#[derive(Debug)]
pub struct WebMercatorTileParams<'a> {
    pub scenes: &'a [Vec<String>],
    pub specs: &'a [AssetSpec],
    pub tile: TileCoord,
    pub dim: u32,
    pub explicit: &'a str,
    pub output_dtype: Option<SampleType>,
    pub tiff: bool,
    pub auto_format: bool,
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub asset_as_band: bool,
    pub selection: Option<Selection>,
    pub quality_expr: Option<&'a str>,
    pub expression: Option<&'a str>,
    pub has_algorithm: bool,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub return_mask: bool,
    pub jpeg_quality: u8,
    pub colormap: ColormapName,
    pub colormap_explicit: bool,
    pub custom: Option<&'a MosaicColormap>,
    pub color_formula: Option<&'a str>,
    pub has_rescale: bool,
    pub planes_wanted: bool,
    pub planes_can: bool,
    pub planes_preferred: bool,
    pub index: bool,
    pub geotiff_opts: GeoTiffWriteOptions,
}

/// Callbacks bridging server-side `ParsedQuery` / `BandRequest` / `Paint` / `ArrayRule`.
pub struct WebMercatorTileCallbacks<FParseFmt, FNumRescale, FFirstRescale, FBuildReq, FPalette, FWhole, FPaint, FWrapTiff, FArrKind, FPlanesKind> {
    pub parse_format: FParseFmt,
    pub numeric_rescales: FNumRescale,
    pub first_numeric_rescale: FFirstRescale,
    pub build_tile_request: FBuildReq,
    pub has_embedded_palette: FPalette,
    pub reads_whole_numbers: FWhole,
    pub paint_selected: FPaint,
    pub wrap_geotiff: FWrapTiff,
    pub resolve_array_kind: FArrKind,
    pub resolve_planes_kind: FPlanesKind,
}

impl<
    FParseFmt,
    FNumRescale,
    FFirstRescale,
    FBuildReq,
    FPalette,
    FWhole,
    FPaint,
    FWrapTiff,
    FArrKind,
    FPlanesKind,
> std::fmt::Debug
    for WebMercatorTileCallbacks<
        FParseFmt,
        FNumRescale,
        FFirstRescale,
        FBuildReq,
        FPalette,
        FWhole,
        FPaint,
        FWrapTiff,
        FArrKind,
        FPlanesKind,
    >
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebMercatorTileCallbacks")
            .finish_non_exhaustive()
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_npy(
    mut values: Vec<f32>,
    bands: usize,
    dim: usize,
    kind: SampleType,
    return_mask: bool,
    has_rescale: bool,
    req_bands: &BandRequest,
    first_numeric_rescale: impl FnOnce() -> Result<Option<(f32, f32)>, TilerError>,
) -> Result<Bytes, TilerError> {
    if has_rescale {
        let fallback = first_numeric_rescale()?.unwrap_or((0.0, 255.0));
        let range = |band: usize| match req_bands {
            BandRequest::Rgb { rescale_min, rescale_max, .. } => {
                (rescale_min[band.min(2)], rescale_max[band.min(2)])
            }
            BandRequest::Single { rescale, .. } => *rescale,
            _ => fallback,
        };
        let n_px = dim * dim;
        for (i, v) in values.iter_mut().enumerate() {
            if !v.is_nan() {
                let (min, max) = range(i / n_px);
                *v = f32::from(rescale_byte(*v, min, max));
            }
        }
        return Ok(npy_array(&values, bands, dim, dim, SampleType::Uint8, return_mask, None));
    }
    Ok(npy_array(&values, bands, dim, dim, kind, return_mask, None))
}

/// Render a WebMercator mosaic tile (either via [`PlanesTile`] or the multi-COG mosaic renderer).
pub async fn render_web_mercator_mosaic_tile<
    S: crate::block_store::CogBlockStore,
    FParseFmt,
    FNumRescale,
    FFirstRescale,
    FBuildReq,
    FPalette,
    FWhole,
    FPaint,
    FWrapTiff,
    FArrKind,
    FPlanesKind,
>(
    tiler: &TilerContext<S>,
    p: &WebMercatorTileParams<'_>,
    cb: WebMercatorTileCallbacks<
        FParseFmt,
        FNumRescale,
        FFirstRescale,
        FBuildReq,
        FPalette,
        FWhole,
        FPaint,
        FWrapTiff,
        FArrKind,
        FPlanesKind,
    >,
) -> Result<(Bytes, &'static str), TilerError>
where
    FParseFmt: FnOnce(&str) -> Result<(OutputFormat, &'static str), TilerError>,
    FNumRescale: FnOnce() -> Result<Vec<(f32, f32)>, TilerError>,
    FFirstRescale: FnOnce() -> Result<Option<(f32, f32)>, TilerError>,
    FBuildReq: FnOnce(u16, SampleType, &Arc<OpenedCog>) -> Result<(TileRequest, &'static str), TilerError>,
    FPalette: Fn(&OpenedCog, &BandRequest) -> bool,
    FWhole: Fn(&BandRequest, SampleType) -> bool,
    FPaint: Fn(&BandRequest, &Selected, usize) -> Option<Vec<u8>>,
    FWrapTiff: FnOnce(Bytes, &'static str, OutputFormat, u32, [f64; 4]) -> Bytes,
    FArrKind: FnOnce(&[SampleType], bool) -> Option<SampleType>,
    FPlanesKind: Fn(&PlanesTile, SampleType, bool) -> SampleType,
{
    let (west, south, east, north) = tile_bounds_3857(p.tile);
    let lies = [west, south, east, north];
    let made: Result<(Bytes, &'static str), TilerError> = async {
        let first_selection = p.selection.is_none_or(|method| method == Selection::First);
        if !first_selection {
            for uri in p.scenes.iter().skip(1).take(MOSAIC_SCENES_AHEAD - 1).flatten() {
                let (store, uri) = (tiler.store.clone(), uri.clone());
                tokio::spawn(async move {
                    let _ = store.open_cog(&uri, crate::block_store::next_block_store_cog_id()).await;
                });
            }
        }
        let first = tiler.open_cog(&p.scenes[0][0]).await?;
        let full = first.index.full_res();
        let formula = p
            .color_formula
            .map(ColorFormula::parse)
            .transpose()
            .map_err(TilerError::BadRequest)?;
        let mut one_grid = true;
        if !p.planes_wanted && p.scenes[0].len() > 1 {
            let mut cogs = vec![first.clone()];
            for uri in &p.scenes[0][1..] {
                cogs.push(tiler.open_cog(uri).await?);
            }
            one_grid = on_one_grid(&cogs);
        }
        let raw = matches!(p.explicit, "bin" | "raw" | "f32");
        let array = p.explicit == "npy";
        let preferred = p.planes_preferred
            && !raw
            && full.extra_samples.is_empty()
            && (array || p.scenes[0].len() > 1 || matches!(full.samples_per_pixel, 1 | 3));
        let mut specs = p.specs.to_vec();
        if !p.planes_wanted && one_grid && preferred && specs.len() == 1 && p.scenes[0].len() == 1 {
            let spec = &mut specs[0];
            if spec.indexes.is_none() && spec.expression.is_none() {
                spec.indexes = Some((1..=full.samples_per_pixel).collect());
            }
        }
        let first_crs = tiler.get_or_build_crs(&first)?;
        let first_resample = if matches!(first_crs, CrsModel::Epsg3857) { p.resampling } else { p.reproject };
        let too_little = engine_gathers_too_little(&first_crs, &first, first_resample, p.tile.z);
        let odd_size = (!matches!(p.dim, 256 | 512) || too_little) && p.planes_can && !raw && full.extra_samples.is_empty();
        if p.planes_wanted || !one_grid || preferred || odd_size
            || (p.output_dtype.is_some() && p.planes_can && !full.extra_samples.is_empty())
        {
            if p.has_algorithm {
                return Err(TilerError::BadRequest("`algorithm` is not supported with these assets and options yet".into()));
            }
            let asked = if p.auto_format {
                None
            } else {
                let (format, content_type) = (cb.parse_format)(p.explicit)?;
                if matches!(format, OutputFormat::RawF32) {
                    return Err(TilerError::BadRequest("raw array formats are not supported with these assets and options yet".into()));
                }
                Some((format, if p.explicit == "jpg" { "image/jpg" } else { content_type }))
            };
            let job = PlanesTile {
                assets: specs,
                as_band: p.asset_as_band,
                expression: p.expression.map(str::to_string),
                selection: p.selection.unwrap_or(Selection::First),
                quality_expr: p.quality_expr.map(str::to_string),
                resampling: p.resampling,
                reproject: p.reproject,
                nodata: p.nodata,
                array,
                window: Window::Tile(TileRequest {
                    tile: p.tile,
                    tile_size: p.dim,
                    bands: BandRequest::Single { band_1based: 1, rescale: (0.0, 255.0), colormap: ColormapName::Grayscale },
                    resample: p.reproject,
                    format: OutputFormat::RawF32,
                    unscale: p.unscale,
                }),
                pool: p.scenes.len() * p.specs.len() > 1,
                index: p.index,
            };
            let numeric_rescale = (cb.numeric_rescales)()?;
            let look = Look {
                rescale: &numeric_rescale,
                colormap: p.colormap,
                mapped: p.colormap_explicit,
                custom: p.custom,
                formula: formula.as_ref(),
                asked,
                jpeg_quality: p.jpeg_quality,
                return_mask: p.return_mask,
            };
            return job
                .picture(tiler, p.scenes, p.dim as usize, p.dim as usize, &look, |widest, math| {
                    p.output_dtype.unwrap_or_else(|| (cb.resolve_planes_kind)(&job, widest, math))
                })
                .await;
        }
        if p.asset_as_band && full.samples_per_pixel > 1 {
            return Err(TilerError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
        }
        let default_bands = if p.scenes[0].len() > 1 {
            p.scenes[0].len() as u16
        } else {
            crate::output::select::data_band_count(full)
        };
        let (mut treq, content_type) = (cb.build_tile_request)(default_bands, full.sample_type, &first)?;
        treq.resample = if matches!(first_crs, CrsModel::Epsg3857) { p.resampling } else { p.reproject };
        if engine_gathers_too_little(&first_crs, &first, treq.resample, treq.tile.z) {
            return Err(TilerError::BadRequest(
                "this resampling method is drawn at a zoom this far below the raster's coarsest overview without `algorithm`, and with band math planes can read; use nearest, bilinear or cubic, or a `bbox`".into(),
            ));
        }
        if treq.tile_size != 256 && treq.tile_size != 512 {
            return Err(TilerError::BadRequest(format!(
                "tilesize={} is drawn without `algorithm`, as a picture or `.npy`, and with band math planes can read; use 256 or 512 otherwise",
                treq.tile_size
            )));
        }
        let dim = treq.tile_size as usize;
        let raw_array = matches!(treq.format, OutputFormat::RawF32 | OutputFormat::Npy);
        let content_type = if p.explicit == "jpg" { "image/jpg" } else { content_type };
        let asked = treq.format;
        let map_after = match &formula {
            Some(formula) if p.colormap_explicit && !raw_array => MapAfterFormula::take(formula, &mut treq.bands),
            _ => None,
        };
        let own_bands = matches!(treq.bands, BandRequest::Single { .. } | BandRequest::Rgb { .. } | BandRequest::MultiBand { .. });
        let is_band_math = p.expression.is_some()
            && matches!(treq.bands, BandRequest::Spectral { .. } | BandRequest::CustomExpr { .. });
        if matches!(treq.format, OutputFormat::Npy)
            && (own_bands && p.expression.is_none() || is_band_math)
            && first_selection
            && !p.colormap_explicit
            && formula.is_none()
            && !p.has_algorithm
            && full.extra_samples.is_empty()
            && !(cb.has_embedded_palette)(&first, &treq.bands)
        {
            let bands = value_bands(&treq.bands);
            let exact = !p.has_rescale && !p.unscale && !is_band_math;
            treq.format = if exact { OutputFormat::RawF64 } else { OutputFormat::RawF32 };
            let (values, used_kind) = tiler.render_mosaic_first_values(p.scenes, &treq).await?;
            let kind = p.output_dtype.unwrap_or_else(|| {
                (cb.resolve_array_kind)(&[used_kind.unwrap_or(full.sample_type)], is_band_math)
                    .unwrap_or(full.sample_type)
            });
            let out = if exact {
                cogzilla_kernel::encode_npy_typed_f64(&values, bands, dim, dim, kind, None, p.return_mask)
            } else {
                encode_tile_npy(
                    values.into_iter().map(|value| value as f32).collect(),
                    bands, dim, kind, p.return_mask, p.has_rescale, &treq.bands, cb.first_numeric_rescale,
                )?
            };
            return Ok((out, content_type));
        }
        if first_selection && p.output_dtype.is_some() {
            return Err(TilerError::BadRequest("output_dtype requires a numeric mosaic render".into()));
        }
        let exact = formula.is_some()
            && !raw_array
            && one_grey_band(&treq.bands)
            && !(cb.has_embedded_palette)(&first, &treq.bands);
        let mut rgba = if first_selection && exact {
            if (cb.paint_selected)(&treq.bands, &Selected { bands: 0, values: Vec::new() }, 0).is_none() {
                return Err(TilerError::BadRequest("not a band of values".into()));
            }
            treq.format = OutputFormat::RawF32;
            let raw = tiler.render_mosaic_scenes_serial(p.scenes, &treq).await?;
            let values = f32s(&raw);
            if values.len() == dim * dim {
                (cb.paint_selected)(&treq.bands, &Selected { bands: 1, values }, dim * dim).unwrap_or_else(|| vec![0u8; dim * dim * 4])
            } else {
                vec![0u8; dim * dim * 4]
            }
        } else if let Some(method) = p.selection.filter(|&method| method != Selection::First) {
            if (cb.paint_selected)(&treq.bands, &Selected { bands: 0, values: Vec::new() }, 0).is_none() {
                return Err(TilerError::BadRequest("pixel_selection other than 'first' cannot be used with a terrain encoding".into()));
            }
            let array = matches!(treq.format, OutputFormat::Npy)
                && own_bands
                && !p.colormap_explicit
                && formula.is_none()
                && p.expression.is_none()
                && !p.has_algorithm
                && full.extra_samples.is_empty()
                && !(cb.has_embedded_palette)(&first, &treq.bands);
            if raw_array && !array {
                return Err(TilerError::BadRequest("raw array formats are not supported with pixel_selection other than 'first' yet".into()));
            }
            let bands = value_bands(&treq.bands);
            let mut opened_rule = crate::array_type::DtypeRule::default();
            opened_rule.insert(full.sample_type);
            if array && !p.has_rescale && !p.unscale {
                let mut fold = fold_within_limits::<f64>(method, p.quality_expr, p.scenes.len(), bands, dim * dim, true)?;
                let pixels = bands * dim * dim * 8;
                let mut rounded: Vec<f64> = Vec::new();
                tiler
                    .mosaic_scene_values_f64(p.scenes, &treq, &mut opened_rule, |scene, kind| {
                        let kind = kind.unwrap_or(full.sample_type);
                        let integer = (cb.reads_whole_numbers)(&treq.bands, kind);
                        let round = SceneRounding::of(integer, kind, treq.resample);
                        if round.is_none() || scene.len() == pixels {
                            add_f64_le_bytes_to_fold(&mut fold, scene, round, integer, &mut rounded);
                        }
                    })
                    .await?;
                let selected = fold.finish();
                let inferred_kind = opened_rule.resolve().unwrap_or(full.sample_type);
                let kind = p.output_dtype.unwrap_or(match method {
                    Selection::Count => SampleType::Uint8,
                    s if s.is_dispersion() => SampleType::Float64,
                    _ => inferred_kind,
                });
                let whole = !matches!(kind, SampleType::Float16 | SampleType::Float32 | SampleType::Float64);
                let values: Vec<f64> = match selected {
                    Some(selected) => selected.values,
                    None => vec![f64::NAN; if method == Selection::Count { 1 } else { bands } * dim * dim],
                };
                let shown = values.len() / (dim * dim);
                let npy = cogzilla_kernel::encode_npy_typed_f64_with(
                    &values,
                    shown,
                    dim,
                    dim,
                    kind,
                    None,
                    p.return_mask,
                    |v| if whole { v.round() } else { v },
                );
                return Ok((npy, content_type));
            }
            let mut fold = fold_within_limits::<f32>(method, p.quality_expr, p.scenes.len(), bands, dim * dim, true)?;
            let pixels = bands * dim * dim * 4;
            // Rounded in a pass of its own, which vectorises: inside the fold's loop it cost
            // about 4% of a 512-pixel two-scene tile, this way under 1%.
            let mut rounded: Vec<f32> = Vec::new();
            tiler
                .mosaic_scene_values_with_rule(p.scenes, &treq, &mut opened_rule, |scene, kind| {
                    // Each scene rounds into its own type, as GDAL reads it for TiTiler.
                    let kind = kind.unwrap_or(full.sample_type);
                    let integer = (cb.reads_whole_numbers)(&treq.bands, kind);
                    let round = SceneRounding::of(integer, kind, treq.resample);
                    if round.is_none() || scene.len() == pixels {
                        add_f32_le_bytes_to_fold(&mut fold, scene, round, None, integer, &mut rounded);
                    }
                })
                .await?;
            let selected = fold.try_gpu_composite(tiler, dim as u32, dim as u32).or_else(|| fold.finish());
            if array {
                let inferred_kind = opened_rule.resolve().unwrap_or(full.sample_type);
                let kind = p.output_dtype.unwrap_or(match method {
                    Selection::Count => SampleType::Uint8,
                    s if s.is_dispersion() => SampleType::Float64,
                    _ if p.unscale => SampleType::Float32,
                    _ => inferred_kind,
                });
                let whole = !matches!(kind, SampleType::Float16 | SampleType::Float32 | SampleType::Float64);
                let values: Vec<f32> = match selected {
                    Some(selected) => selected.values.iter().map(|v| if whole { v.round() } else { *v }).collect(),
                    None => vec![f32::NAN; if method == Selection::Count { 1 } else { bands } * dim * dim],
                };
                let shown = values.len() / (dim * dim);
                let npy = encode_tile_npy(
                    values,
                    shown,
                    dim,
                    kind,
                    p.return_mask,
                    p.has_rescale,
                    &treq.bands,
                    cb.first_numeric_rescale,
                )?;
                return Ok((npy, content_type));
            }
            if p.output_dtype.is_some() {
                return Err(TilerError::BadRequest("output_dtype requires a numeric mosaic render".into()));
            }
            match selected {
                Some(selected) => (cb.paint_selected)(&treq.bands, &selected, dim * dim).unwrap_or_else(|| vec![0u8; dim * dim * 4]),
                None => vec![0u8; dim * dim * 4],
            }
        } else {
            if !p.auto_format && (raw_array || (formula.is_none() && p.return_mask)) {
                let made = tiler.render_mosaic_scenes_serial(p.scenes, &treq).await?;
                let made = (cb.wrap_geotiff)(made, content_type, treq.format, dim as u32, lies);
                return Ok((made, content_type));
            }
            treq.format = OutputFormat::RawRgba;
            tiler.render_mosaic_scenes_serial(p.scenes, &treq).await?.to_vec()
        };
        let asked = (!p.auto_format).then_some((asked, content_type));
        let one_grey = one_grey_band(&treq.bands)
            && !(cb.has_embedded_palette)(&first, &treq.bands)
            && rgba_is_grey(&rgba);
        let grey = (one_grey || p.selection.is_some_and(|method| method == Selection::Count || value_bands(&treq.bands) == 1))
            && !p.colormap_explicit;
        let formula = match &map_after {
            Some(map_after) => {
                map_after.colour(&mut rgba);
                None
            }
            None => formula.as_ref(),
        };
        encode_picture(
            rgba,
            dim,
            dim,
            crate::encode::EncodePictureOptions {
                formula,
                asked,
                jpeg_quality: p.jpeg_quality,
                return_mask: p.return_mask,
                grey,
            },
        )
    }
    .await;
    made.map(|made| as_geotiff(made, p.tiff, lies, 3857, p.return_mask, p.geotiff_opts))
}

#[cfg(test)]
mod tests {
    use super::*;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_tiff::fixture::GeoTiffBuilder;

    use crate::pgstac_ops::encoding::GEOTIFF_CONTENT_TYPE;

    #[allow(clippy::too_many_arguments)]
    fn make_cog(
        bands: usize,
        w: u32,
        h: u32,
        bbox: [f64; 4],
        epsg: u16,
        kind: SampleType,
        nodata: Option<f64>,
        pixel_fn: impl Fn(usize, u32, u32) -> f64,
    ) -> Vec<u8> {
        GeoTiffBuilder::new(w, h)
            .bounds(bbox)
            .epsg(epsg)
            .nodata(nodata)
            .build_typed_f64_fn(kind, bands, pixel_fn)
    }

    fn base_params<'a>(
        scenes: &'a [Vec<String>],
        specs: &'a [AssetSpec],
        tile: TileCoord,
    ) -> WebMercatorTileParams<'a> {
        WebMercatorTileParams {
            output_dtype: None,
            scenes,
            specs,
            tile,
            dim: 256,
            explicit: "png",
            tiff: false,
            auto_format: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            asset_as_band: false,
            selection: None,
            quality_expr: None,
            expression: None,
            has_algorithm: false,
            nodata: None,
            unscale: false,
            return_mask: true,
            jpeg_quality: 85,
            colormap: ColormapName::Grayscale,
            colormap_explicit: false,
            custom: None,
            color_formula: None,
            has_rescale: false,
            planes_wanted: false,
            planes_can: false,
            planes_preferred: false,
            index: false,
            geotiff_opts: GeoTiffWriteOptions::default(),
        }
    }

    fn parse_fmt(ext: &str) -> Result<(OutputFormat, &'static str), TilerError> {
        match ext {
            "png" => Ok((OutputFormat::Png, "image/png")),
            "jpg" | "jpeg" => Ok((OutputFormat::Jpeg { quality: 85 }, "image/jpeg")),
            "npy" => Ok((OutputFormat::Npy, "application/x-binary")),
            "f32" | "raw" | "bin" => Ok((OutputFormat::RawF32, "application/octet-stream")),
            other => Err(TilerError::BadRequest(format!("unknown format {other}"))),
        }
    }

    fn paint_grey(_req: &BandRequest, sel: &Selected, pixels: usize) -> Option<Vec<u8>> {
        let mut rgba = vec![0u8; pixels * 4];
        if sel.bands >= 1 && sel.values.len() >= pixels {
            for i in 0..pixels {
                let v = sel.values[i];
                if v.is_finite() {
                    let b = v.clamp(0.0, 255.0).round() as u8;
                    rgba[i * 4] = b;
                    rgba[i * 4 + 1] = b;
                    rgba[i * 4 + 2] = b;
                    rgba[i * 4 + 3] = 255;
                }
            }
        }
        Some(rgba)
    }

    #[allow(clippy::type_complexity)]
    fn make_callbacks(
        tile: TileCoord,
        dim: u32,
        fmt: OutputFormat,
        ct: &'static str,
        allow_paint: bool,
    ) -> WebMercatorTileCallbacks<
        impl FnOnce(&str) -> Result<(OutputFormat, &'static str), TilerError>,
        impl FnOnce() -> Result<Vec<(f32, f32)>, TilerError>,
        impl FnOnce() -> Result<Option<(f32, f32)>, TilerError>,
        impl FnOnce(u16, SampleType, &Arc<OpenedCog>) -> Result<(TileRequest, &'static str), TilerError>,
        impl Fn(&OpenedCog, &BandRequest) -> bool,
        impl Fn(&BandRequest, SampleType) -> bool,
        impl Fn(&BandRequest, &Selected, usize) -> Option<Vec<u8>>,
        impl FnOnce(Bytes, &'static str, OutputFormat, u32, [f64; 4]) -> Bytes,
        impl FnOnce(&[SampleType], bool) -> Option<SampleType>,
        impl Fn(&PlanesTile, SampleType, bool) -> SampleType,
    > {
        WebMercatorTileCallbacks {
            parse_format: parse_fmt,
            numeric_rescales: || Ok(vec![]),
            first_numeric_rescale: || Ok(Some((0.0, 255.0))),
            build_tile_request: move |default_bands: u16, _st: SampleType, _cog: &Arc<OpenedCog>| {
                let bands = if default_bands >= 3 {
                    BandRequest::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0; 3],
                        rescale_max: [255.0; 3],
                    }
                } else {
                    BandRequest::Single {
                        band_1based: 1,
                        rescale: (0.0, 255.0),
                        colormap: ColormapName::Grayscale,
                    }
                };
                Ok((
                    TileRequest {
                        tile,
                        tile_size: dim,
                        bands,
                        resample: ResampleMode::Nearest,
                        format: fmt,
                        unscale: false,
                    },
                    ct,
                ))
            },
            has_embedded_palette: |_cog: &OpenedCog, _bands: &BandRequest| false,
            reads_whole_numbers: |_bands: &BandRequest, st: SampleType| {
                !matches!(st, SampleType::Float16 | SampleType::Float32 | SampleType::Float64)
            },
            paint_selected: move |req: &BandRequest, sel: &Selected, px: usize| {
                if allow_paint {
                    paint_grey(req, sel, px)
                } else {
                    None
                }
            },
            wrap_geotiff: |bytes: Bytes, _ct: &'static str, _fmt: OutputFormat, _dim: u32, _bounds: [f64; 4]| bytes,
            resolve_array_kind: |reads: &[SampleType], is_math: bool| {
                if is_math {
                    Some(SampleType::Float32)
                } else {
                    reads.first().copied()
                }
            },
            resolve_planes_kind: |_job: &PlanesTile, widest: SampleType, _math: bool| widest,
        }
    }

    #[test]
    fn callbacks_debug_impl_formats() {
        let cb = make_callbacks(TileCoord { z: 2, x: 1, y: 1 }, 256, OutputFormat::Png, "image/png", true);
        let dbg = format!("{cb:?}");
        assert!(dbg.contains("WebMercatorTileCallbacks"));
    }

    #[tokio::test]
    async fn planes_branch_renders_png_npy_jpg_odd_size_and_rejects_unsupported() {
        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let store = MemoryByteStore::new();
        let uri = "mem://tile_ops_planes_3857.tif";
        store.insert(
            uri,
            make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 120.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri.to_string()]];
        let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

        // has_algorithm rejected in planes branch
        let mut p = base_params(&scenes, &specs, tile);
        p.planes_wanted = true;
        p.has_algorithm = true;
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect_err("algorithm in planes branch must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // RawF32 rejected in planes branch
        let mut p = base_params(&scenes, &specs, tile);
        p.planes_wanted = true;
        p.explicit = "f32";
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::RawF32, "application/octet-stream", true),
        )
        .await
        .expect_err("raw format in planes branch must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // PNG render via planes branch
        let mut p = base_params(&scenes, &specs, tile);
        p.planes_wanted = true;
        p.dim = 16;
        p.explicit = "png";
        let (png, ct) = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 16, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect("planes PNG");
        assert_eq!(ct, "image/png");
        assert_eq!(&png[..4], b"\x89PNG");

        // NPY render via planes branch
        let mut p = base_params(&scenes, &specs, tile);
        p.planes_wanted = true;
        p.dim = 16;
        p.explicit = "npy";
        let (npy, ct_npy) = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 16, OutputFormat::Npy, "application/x-binary", true),
        )
        .await
        .expect("planes NPY");
        assert_eq!(ct_npy, "application/x-binary");
        assert_eq!(&npy[..6], b"\x93NUMPY");

        // Explicit "jpg" rewrites content-type to image/jpg
        let mut p = base_params(&scenes, &specs, tile);
        p.planes_wanted = true;
        p.dim = 16;
        p.explicit = "jpg";
        let (jpg, ct_jpg) = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 16, OutputFormat::Jpeg { quality: 85 }, "image/jpeg", true),
        )
        .await
        .expect("planes JPG");
        assert_eq!(ct_jpg, "image/jpg");
        assert_eq!(&jpg[..2], b"\xff\xd8");

        // odd_size (dim=64, planes_can=true) automatically routes into planes branch
        let mut p = base_params(&scenes, &specs, tile);
        p.planes_wanted = false;
        p.planes_can = true;
        p.dim = 64;
        p.explicit = "png";
        let (odd_png, odd_ct) = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 64, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect("odd_size planes PNG");
        assert_eq!(odd_ct, "image/png");
        assert_eq!(&odd_png[..4], b"\x89PNG");
    }

    #[tokio::test]
    async fn mosaic_branch_validation_errors() {
        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let store = MemoryByteStore::new();
        let uri_3b = "mem://tile_ops_val_3b.tif";
        let uri_1b = "mem://tile_ops_val_1b.tif";
        store.insert(
            uri_3b,
            make_cog(3, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 100.0),
        );
        store.insert(
            uri_1b,
            make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 100.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes_3b = vec![vec![uri_3b.to_string()]];
        let scenes_1b = vec![vec![uri_1b.to_string()]];
        let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

        // Invalid color_formula
        let mut p = base_params(&scenes_1b, &specs, tile);
        p.color_formula = Some("BogusFormula ???");
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect_err("invalid color_formula must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // asset_as_band on multiband COG
        let mut p = base_params(&scenes_3b, &specs, tile);
        p.asset_as_band = true;
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect_err("asset_as_band on 3-band COG must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Non-256/512 tile size when planes_can is false
        let mut p = base_params(&scenes_1b, &specs, tile);
        p.dim = 128;
        p.planes_can = false;
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 128, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect_err("dim=128 without planes_can must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Terrain guard when selection is Some and paint_selected returns None
        let mut p = base_params(&scenes_1b, &specs, tile);
        p.selection = Some(Selection::Mean);
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", false),
        )
        .await
        .expect_err("selection with non-paintable terrain must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // RawF32 with selection != None is rejected
        let mut p = base_params(&scenes_1b, &specs, tile);
        p.selection = Some(Selection::Mean);
        p.explicit = "f32";
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::RawF32, "application/octet-stream", true),
        )
        .await
        .expect_err("raw f32 with selection must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Exact formula path with non-paintable bands returns BadRequest
        let mut p = base_params(&scenes_1b, &specs, tile);
        p.color_formula = Some("Gamma RGB 1.2");
        let err = render_web_mercator_mosaic_tile(
            &tiler,
            &p,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", false),
        )
        .await
        .expect_err("exact formula with non-paintable bands must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn mosaic_branch_renders_png_geotiff_and_npy_paths() {
        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let store = MemoryByteStore::new();
        let uri_u16 = "mem://tile_ops_mosaic_u16.tif";
        store.insert(
            uri_u16,
            make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint16, None, |_, _, _| 100.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri_u16.to_string()]];
        let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

        // Standard PNG
        let p_png = base_params(&scenes, &specs, tile);
        let (png, ct_png) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_png,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect("mosaic PNG");
        assert_eq!(ct_png, "image/png");
        assert_eq!(&png[..4], b"\x89PNG");

        // GeoTIFF wrapper (tiff: true)
        let mut p_tif = base_params(&scenes, &specs, tile);
        p_tif.tiff = true;
        p_tif.explicit = "npy";
        let (tif, ct_tif) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_tif,
            make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
        )
        .await
        .expect("mosaic GeoTIFF from NPY");
        assert_eq!(ct_tif, GEOTIFF_CONTENT_TYPE);
        assert!(tif.starts_with(b"II\x2a\x00") || tif.starts_with(b"MM\x00\x2a"));

        // NPY fast path without rescale preserves Uint16 (<u2)
        let mut p_npy = base_params(&scenes, &specs, tile);
        p_npy.explicit = "npy";
        let (npy, ct_npy) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_npy,
            make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
        )
        .await
        .expect("mosaic NPY uint16");
        assert_eq!(ct_npy, "application/x-binary");
        assert_eq!(&npy[..6], b"\x93NUMPY");
        let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let hdr = std::str::from_utf8(&npy[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("<u2"), "expected <u2 dtype in header: {hdr}");

        // NPY fast path with has_rescale outputs Uint8 (|u1)
        let mut p_npy_rs = base_params(&scenes, &specs, tile);
        p_npy_rs.explicit = "npy";
        p_npy_rs.has_rescale = true;
        let (npy_rs, ct_rs) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_npy_rs,
            make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
        )
        .await
        .expect("mosaic NPY rescaled uint8");
        assert_eq!(ct_rs, "application/x-binary");
        let hdr_len = u16::from_le_bytes([npy_rs[8], npy_rs[9]]) as usize;
        let hdr = std::str::from_utf8(&npy_rs[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("|u1"), "expected |u1 dtype in header: {hdr}");
    }

    #[tokio::test]
    async fn first_npy_tile_reads_only_until_it_is_covered() {
        use crate::mosaic::loader::gated_store::{GateMode, GatedStore};

        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let dim = 256;
        let (w, s, e, n) = tile_bounds_3857(tile);
        let bbox = [w, s, e, n];
        let mem = MemoryByteStore::new();
        let full = "mem://first/full.tif";
        let hole = "mem://first/hole.tif";
        let wide = "mem://first/wide.tif";
        let rear = "mem://first/rear.tif";
        mem.insert(full, make_cog(1, 8, 8, bbox, 3857, SampleType::Uint8, None, |_, _, _| 7.0));
        mem.insert(hole, make_cog(1, 8, 8, bbox, 3857, SampleType::Uint8, Some(0.0), |_, x, _| {
            if x < 4 { 7.0 } else { 0.0 }
        }));
        mem.insert(wide, make_cog(1, 8, 8, bbox, 3857, SampleType::Int32, None, |_, _, _| 16_777_217.0));
        mem.insert(rear, make_cog(1, 8, 8, bbox, 3857, SampleType::Float64, None, |_, _, _| 1.25));
        let specs = [AssetSpec { name: "data".into(), indexes: Some(vec![1]), expression: None }];

        for planes_wanted in [false, true] {
            for (front, descr, filled_right, expected_opens) in [
                (full, "|u1", 7, vec![full]),
                (hole, "<i4", 16_777_217, vec![hole, wide]),
            ] {
                let scenes: Vec<_> = [front, wide, rear].map(|href| vec![href.to_owned()]).into();
                let store = GatedStore::new(mem.clone(), GateMode::Exact(front.into()), None);
                let tiler = TilerContext::new(store.clone(), 0);
                let mut p = base_params(&scenes, &specs, tile);
                p.explicit = "npy";
                p.planes_wanted = planes_wanted;
                p.return_mask = false;
                let render = render_web_mercator_mosaic_tile(
                    &tiler, &p, make_callbacks(tile, dim, OutputFormat::Npy, "application/x-binary", true),
                );
                tokio::pin!(render);
                tokio::select! {
                    biased;
                    _ = &mut render => panic!("front scene must wait for release"),
                    _ = std::future::ready(()) => {}
                }
                tokio::task::yield_now().await;
                assert_eq!(*store.opened.lock().unwrap(), [front]);
                store.release();

                let (npy, _) = render.await.unwrap();
                let start = 10 + usize::from(u16::from_le_bytes(npy[8..10].try_into().unwrap()));
                let header = std::str::from_utf8(&npy[10..start]).unwrap();
                assert!(header.contains(descr), "{header}");
                let sample = |i| {
                    if descr == "|u1" {
                        i32::from(npy[start + i])
                    } else {
                        let offset = start + i * 4;
                        i32::from_le_bytes(npy[offset..offset + 4].try_into().unwrap())
                    }
                };
                assert_eq!((sample(0), sample(dim as usize / 2)), (7, filled_right));
                let mut opened = store.opened.lock().unwrap().clone();
                opened.dedup();
                assert_eq!(opened, expected_opens);
            }
        }
    }

    /// #2059: each resampled integer scene rounds as read before the pixel selection.
    #[tokio::test]
    async fn mosaic_branch_rounds_resampled_uint8_scenes_2059() {
        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, _) = tile_bounds_3857(tile);
        let res = (e - w) / 256.0;
        // 0.3 of a pixel off the tile's grid: columns of 18 and 20 read as 18.6 and 19.4.
        let bbox = [w - 4.3 * res, s - 4.0 * res, w + 259.7 * res, s + 260.0 * res];
        let store = MemoryByteStore::new();
        let uris = ["mem://tile_ops_2059_a.tif", "mem://tile_ops_2059_b.tif"];
        for (uri, low) in uris.into_iter().zip([18.0, 20.0]) {
            let column = |_, x: u32, _| low + 2.0 * f64::from(x % 2);
            store.insert(uri, make_cog(1, 264, 264, bbox, 3857, SampleType::Uint8, None, column));
        }
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes: Vec<Vec<String>> = uris.iter().map(|u| vec![u.to_string()]).collect();
        let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];
        let mut p = base_params(&scenes, &specs, tile);
        p.selection = Some(Selection::Mean);
        p.resampling = ResampleMode::Bilinear;
        p.return_mask = false;
        for (explicit, fmt, ct) in [("png", OutputFormat::Png, "image/png"), ("npy", OutputFormat::Npy, "application/x-binary")] {
            p.explicit = explicit;
            let (out, _) = render_web_mercator_mosaic_tile(&tiler, &p, make_callbacks(tile, 256, fmt, ct, true))
                .await
                .unwrap();
            let got: Vec<u8> = if fmt == OutputFormat::Png {
                let (_, _, rgba) = cogzilla_codec::png::decode_png_rgba(&out).unwrap();
                rgba.iter().step_by(4).copied().collect()
            } else {
                let body = 10 + usize::from(u16::from_le_bytes([out[8], out[9]]));
                assert!(std::str::from_utf8(&out[10..body]).unwrap().contains("'|u1'"));
                out[body..].to_vec()
            };
            // Each scene rounds to 19 and 21: a mean of 20, not 19 from 19.6.
            let off = got.iter().filter(|&&v| v != 20).count();
            assert_eq!(off, 0, "{explicit}: {:?}", &got[..4]);
        }
    }

    #[tokio::test]
    async fn mosaic_branch_selection_and_exact_formula() {
        let tile = TileCoord { z: 2, x: 1, y: 1 };
        let (w, s, e, n) = tile_bounds_3857(tile);
        let store = MemoryByteStore::new();
        let uri_a = "mem://tile_ops_sel_a.tif";
        let uri_b = "mem://tile_ops_sel_b.tif";
        store.insert(
            uri_a,
            make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 40.0),
        );
        store.insert(
            uri_b,
            make_cog(1, 16, 16, [w, s, e, n], 3857, SampleType::Uint8, None, |_, _, _| 80.0),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri_a.to_string()], vec![uri_b.to_string()]];
        let specs = vec![AssetSpec { name: "data".into(), indexes: None, expression: None }];

        // Selection::Mean -> PNG
        let mut p_mean = base_params(&scenes, &specs, tile);
        p_mean.selection = Some(Selection::Mean);
        let (png, ct) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_mean,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect("selection Mean PNG");
        assert_eq!(ct, "image/png");
        assert_eq!(&png[..4], b"\x89PNG");

        // Selection::Count -> NPY Uint8
        let mut p_cnt = base_params(&scenes, &specs, tile);
        p_cnt.selection = Some(Selection::Count);
        p_cnt.explicit = "npy";
        let (npy_cnt, ct_cnt) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_cnt,
            make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
        )
        .await
        .expect("selection Count NPY");
        assert_eq!(ct_cnt, "application/x-binary");
        assert_eq!(&npy_cnt[..6], b"\x93NUMPY");
        let hdr_len = u16::from_le_bytes([npy_cnt[8], npy_cnt[9]]) as usize;
        let hdr = std::str::from_utf8(&npy_cnt[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("|u1"), "expected |u1 dtype for Count: {hdr}");

        // Selection::Mean + has_rescale -> NPY Uint8
        let mut p_rs = base_params(&scenes, &specs, tile);
        p_rs.selection = Some(Selection::Mean);
        p_rs.explicit = "npy";
        p_rs.has_rescale = true;
        let (npy_rs, _) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_rs,
            make_callbacks(tile, 256, OutputFormat::Npy, "application/x-binary", true),
        )
        .await
        .expect("selection Mean rescaled NPY");
        assert_eq!(&npy_rs[..6], b"\x93NUMPY");

        // Exact formula path (selection: None, color_formula: Some(...), single greyscale band)
        let mut p_exact = base_params(&scenes, &specs, tile);
        p_exact.color_formula = Some("Gamma RGB 1.2");
        let (png_exact, ct_exact) = render_web_mercator_mosaic_tile(
            &tiler,
            &p_exact,
            make_callbacks(tile, 256, OutputFormat::Png, "image/png", true),
        )
        .await
        .expect("exact formula PNG");
        assert_eq!(ct_exact, "image/png");
        assert_eq!(&png_exact[..4], b"\x89PNG");
    }
}
