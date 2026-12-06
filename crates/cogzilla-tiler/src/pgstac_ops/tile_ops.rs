//! Core WebMercator mosaic tile rendering pipeline for pgSTAC routes.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;

use crate::cog::{TileRequest, TilerContext};
use crate::plan::RenderStyle;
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
    AssetSpec, engine_gathers_too_little, f32s, create_fold, FoldMemory,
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

/// Callbacks bridging server-side `ParsedQuery` / `RenderStyle` / `Paint` / `ArrayRule`.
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
    req_bands: &RenderStyle,
    first_numeric_rescale: impl FnOnce() -> Result<Option<(f32, f32)>, TilerError>,
) -> Result<Bytes, TilerError> {
    if has_rescale {
        let fallback = first_numeric_rescale()?.unwrap_or((0.0, 255.0));
        let range = |band: usize| match req_bands {
            RenderStyle::Rgb { rescale_min, rescale_max, .. } => {
                (rescale_min[band.min(2)], rescale_max[band.min(2)])
            }
            RenderStyle::SingleBand { rescale, .. } => *rescale,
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
    FPalette: Fn(&OpenedCog, &RenderStyle) -> bool,
    FWhole: Fn(&RenderStyle, SampleType) -> bool,
    FPaint: Fn(&RenderStyle, &Selected, usize) -> Option<Vec<u8>>,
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
                    bands: RenderStyle::SingleBand { band_1based: 1, rescale: (0.0, 255.0), colormap: ColormapName::Grayscale },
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
        let own_bands = matches!(treq.bands, RenderStyle::SingleBand { .. } | RenderStyle::Rgb { .. } | RenderStyle::MultiBand { .. });
        let is_band_math = p.expression.is_some()
            && matches!(treq.bands, RenderStyle::Spectral { .. } | RenderStyle::ExprVm { .. });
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
            let mut fold_lease = tiler.working_mem.try_acquire(0)?;
            let mut opened_rule = crate::array_type::DtypeRule::default();
            opened_rule.insert(full.sample_type);
            if array && !p.has_rescale && !p.unscale {
                let mut fold = create_fold::<f64>(method, p.quality_expr, p.scenes.len(), bands, bands, dim * dim, true, &mut FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease))?;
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
            let mut fold = create_fold::<f32>(method, p.quality_expr, p.scenes.len(), bands, bands, dim * dim, true, &mut FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease))?;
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
mod tests;
