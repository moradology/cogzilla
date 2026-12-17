//! Core WebMercator mosaic tile rendering pipeline for pgSTAC routes.

use crate::mosaic::fold::selection_sample_type;
use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Selected, Selection};
use cogzilla_kernel::{ColorFormula, ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::{CrsModel, TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::array_type::ArrayRule;
use crate::array_type::SceneRounding;
use crate::cog::{TileRequest, TilerContext};
use crate::error::TilerError;
use crate::mosaic::fold::{add_f32_le_bytes_to_fold, add_f64_le_bytes_to_fold, rgba_is_grey};
use crate::mosaic::{FoldGpuExt as _, MOSAIC_SCENES_AHEAD, on_one_grid, value_bands};
use crate::output::select::{
    JxlStyling, ScientificJxlKind, has_source_palette, is_unstyled, parse_ext_format_with_quality,
};
use crate::plan::RenderStyle;
use crate::plan::dims::{has_embedded_palette, reads_whole_numbers};
use crate::plan::tile::{TileInputs, build_tile_request_for_tms};
use crate::style::Paint;
use crate::style::resolve::{RescaleSpec, numeric_rescale_at, numeric_rescales};

use super::encoding::{
    MapAfterFormula, MosaicColormap, encode_picture, npy_array, one_grey_band,
    rescale_byte,
};
use super::planes::{Look, PlanesTile, Window, encode_planes_scientific_jxl};
use super::warp_math::{AssetSpec, FoldMemory, create_fold, engine_gathers_too_little, f32s};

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
    /// The request's `rescale` pairs; a percentile pair is refused where a number is needed.
    pub rescale: &'a [RescaleSpec],
    pub planes_wanted: bool,
    pub planes_can: bool,
    pub planes_preferred: bool,
    pub index: bool,
    pub geotiff_opts: GeoTiffWriteOptions,
    /// `@scale` of the tile path, if any.
    pub scale: Option<u32>,
    /// Largest tile side the server allows.
    pub max_tile_size: u32,
    /// The request's styling and format inputs, from which the tile's render style is built.
    pub tile_inputs: TileInputs<'a>,
}

#[allow(clippy::too_many_arguments)]
fn encode_tile_npy(
    mut values: Vec<f32>,
    bands: usize,
    dim: usize,
    kind: SampleType,
    return_mask: bool,
    rescale: &[RescaleSpec],
    req_bands: &RenderStyle,
) -> Result<Bytes, TilerError> {
    if !rescale.is_empty() {
        let fallback = numeric_rescale_at(rescale, 0)?.unwrap_or((0.0, 255.0));
        let range = |band: usize| match req_bands {
            RenderStyle::Rgb {
                rescale_min,
                rescale_max,
                ..
            } => (rescale_min[band.min(2)], rescale_max[band.min(2)]),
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
        return Ok(npy_array(
            &values,
            bands,
            dim,
            dim,
            SampleType::Uint8,
            return_mask,
            None,
        ));
    }
    Ok(npy_array(&values, bands, dim, dim, kind, return_mask, None))
}

/// Render a WebMercator mosaic tile (either via [`PlanesTile`] or the multi-COG mosaic renderer).
pub async fn render_web_mercator_mosaic_tile<S: crate::block_store::CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &WebMercatorTileParams<'_>,
) -> Result<(Bytes, &'static str), TilerError> {
    enum TileStaged {
        Final {
            bytes: Bytes,
            content_type: &'static str,
        },
        Npy {
            bytes: Bytes,
            dim: u32,
            content_type: &'static str,
        },
        Serial {
            input: crate::output::finalize::StagedInput,
            dst: crate::output::finalize::FinalDestination<'static>,
        },
        Rgba {
            rgba: Vec<u8>,
            dim: usize,
            asked: Option<(OutputFormat, &'static str)>,
            grey: bool,
            map_after: Option<Box<MapAfterFormula>>,
            formula: Option<ColorFormula>,
        },
    }

    let [west, south, east, north] = tile_bounds_3857(p.tile).to_array();
    let lies = [west, south, east, north];
    let staged: TileStaged = async {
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
            .map_err(|e| TilerError::BadRequest(e.to_string()))?;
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
        let parse_asked = || -> Result<(OutputFormat, &'static str), TilerError> {
            let (format, content_type) = parse_ext_format_with_quality(
                p.explicit,
                p.tile_inputs.webp_quality,
                p.jpeg_quality,
                p.tile_inputs.jxl_quality,
                p.tile_inputs.quality_lossless,
            )?;
            let format = if p.tile_inputs.accept_negotiated { format.visual_jxl() } else { format };
            Ok((format, content_type))
        };
        let jxl_styling = JxlStyling {
            has_rescale: !p.rescale.is_empty(),
            has_colormap: p.colormap_explicit || p.custom.is_some(),
            has_color_formula: formula.is_some(),
            is_shown: false,
            has_palette: has_source_palette(Some(&first)),
        };
        let sci_jxl = !p.auto_format
            && p.explicit == "jxl"
            && parse_asked().is_ok_and(|(format, ct)| is_unstyled(format, ct, jxl_styling));
        let preferred = p.planes_preferred
            && !raw
            && full.extra_samples.is_empty()
            && (array || sci_jxl || p.scenes[0].len() > 1 || matches!(full.samples_per_pixel, 1 | 3));
        let mut specs = p.specs.to_vec();
        if !p.planes_wanted && one_grid && preferred && specs.len() == 1 && p.scenes[0].len() == 1 {
            let spec = &mut specs[0];
            if spec.indexes.is_none() && spec.expression.is_none() {
                spec.indexes = Some((1..=full.samples_per_pixel).collect());
            }
        }
        let first_crs = tiler.get_or_build_crs(&first)?;
        let first_resample = if matches!(first_crs, CrsModel::WEB_MERCATOR) { p.resampling } else { p.reproject };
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
                let (format, content_type) = parse_asked()?;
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
            let numeric_rescale = numeric_rescales(p.rescale)?;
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
            let made = job
                .picture(tiler, p.scenes, p.dim as usize, p.dim as usize, &look, |widest, math| {
                    p.output_dtype.unwrap_or_else(|| job.array_kind(widest, math))
                })
                .await?;
            if array {
                return Ok(TileStaged::Npy {
                    bytes: made.0,
                    dim: p.dim,
                    content_type: made.1,
                });
            }
            return Ok(TileStaged::Final {
                bytes: made.0,
                content_type: made.1,
            });
        }
        super::warp_math::validate_asset_as_band(
            p.asset_as_band,
            usize::from(full.samples_per_pixel),
        )?;
        let palette = |bands: &RenderStyle| {
            has_embedded_palette(
                p.tile_inputs.style.has_custom_colormap, p.colormap_explicit, !p.rescale.is_empty(), &first, bands,
            )
        };
        let default_bands = if p.scenes[0].len() > 1 {
            p.scenes[0].len() as u16
        } else {
            crate::output::select::data_band_count(full)
        };
        let (resolved, content_type) = build_tile_request_for_tms(
            Some(tiler), p.tile, p.scale, (!p.auto_format).then_some(p.explicit), &p.tile_inputs,
            default_bands, full.sample_type, "WebMercatorQuad", Some(&first), false,
        )?;
        if resolved.tile_size > p.max_tile_size {
            return Err(TilerError::BadRequest(format!(
                "tile size {} exceeds maximum {}", resolved.tile_size, p.max_tile_size
            )));
        }
        resolved.style.ensure_raster()?;
        let mut treq = TileRequest {
            tile: resolved.tile,
            tile_size: resolved.tile_size,
            bands: resolved.style,
            resample: p.resampling,
            format: resolved.format,
            unscale: resolved.unscale,
        };
        if too_little {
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
            && content_type == "application/x-binary"
            && (own_bands && p.expression.is_none() || is_band_math)
            && first_selection
            && !p.colormap_explicit
            && formula.is_none()
            && !p.has_algorithm
            && full.extra_samples.is_empty()
            && !palette(&treq.bands)
        {
            let bands = value_bands(&treq.bands);
            let exact = p.rescale.is_empty() && !p.unscale && !is_band_math;
            treq.format = if exact { OutputFormat::RawF64 } else { OutputFormat::RawF32 };
            let (values, used_kind) = tiler.render_mosaic_first_values(p.scenes, &treq, p.reproject).await?;
            let kind = p.output_dtype.unwrap_or_else(|| {
                let unscale = p.unscale;
                let rule = if is_band_math { ArrayRule::Math { unscale } } else { ArrayRule::Data { unscale, resampled: false } };
                rule.kind(&[used_kind.unwrap_or(full.sample_type)], is_band_math.then_some(p.expression).flatten())
                    .unwrap_or(full.sample_type)
            });
            let out = if exact {
                cogzilla_kernel::encode_npy_typed_f64(&values, bands, dim, dim, kind, None, p.return_mask)
            } else {
                encode_tile_npy(
                    values.into_iter().map(|value| value as f32).collect(),
                    bands, dim, kind, p.return_mask, p.rescale, &treq.bands,
                )?
            };
            return Ok(TileStaged::Npy {
                bytes: out,
                dim: dim as u32,
                content_type,
            });
        }
        if first_selection && p.output_dtype.is_some() {
            return Err(TilerError::BadRequest("output_dtype requires a numeric mosaic render".into()));
        }
        let exact = formula.is_some()
            && !raw_array
            && one_grey_band(&treq.bands)
            && !palette(&treq.bands);
        let rgba = if first_selection && exact {
            treq.format = OutputFormat::RawF32;
            let raw = tiler.render_mosaic_scenes_serial(p.scenes, &treq, p.reproject).await?;
            let pixels = dim * dim;
            if raw.len() != pixels * size_of::<f32>() {
                return Err(TilerError::Upstream("unexpected grayscale mosaic byte length".into()));
            }
            Paint::rgba_for(&treq.bands, &Selected { bands: 1, values: f32s(&raw) }, pixels)
                .ok_or_else(|| TilerError::BadRequest("not a band of values".into()))?
        } else if let Some(method) = p.selection.filter(|&method| method != Selection::First) {
            if Paint::rgba_for(&treq.bands, &Selected { bands: 0, values: Vec::new() }, 0).is_none() {
                return Err(TilerError::BadRequest("pixel_selection other than 'first' cannot be used with a terrain encoding".into()));
            }
            let array = matches!(treq.format, OutputFormat::Npy)
                && content_type == "application/x-binary"
                && own_bands
                && !p.colormap_explicit
                && formula.is_none()
                && p.expression.is_none()
                && !p.has_algorithm
                && full.extra_samples.is_empty()
                && !palette(&treq.bands);
            let sci_jxl_fold = raw_array
                && is_unstyled(treq.format, content_type, jxl_styling)
                && own_bands
                && p.expression.is_none()
                && !p.has_algorithm
                && !palette(&treq.bands);
            if raw_array && !array && !sci_jxl_fold {
                return Err(TilerError::BadRequest("raw array formats are not supported with pixel_selection other than 'first' yet".into()));
            }
            let bands = value_bands(&treq.bands);
            let mut fold_lease = tiler.working_mem.try_acquire(0)?;
            let mut opened_rule = crate::array_type::DtypeRule::default();
            opened_rule.insert(full.sample_type);
            if array && p.rescale.is_empty() && !p.unscale {
                let mut fold = create_fold::<f64>(method, p.quality_expr, p.scenes.len(), bands, bands, dim * dim, true, &mut FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease))?;
                let pixels = bands * dim * dim * 8;
                let mut rounded: Vec<f64> = Vec::new();
                tiler
                    .stream_mosaic_values(p.scenes, &treq, OutputFormat::RawF64, Some(p.reproject), &mut opened_rule, |scene, kind, resample| {
                        let kind = kind.unwrap_or(full.sample_type);
                        let integer = reads_whole_numbers(p.unscale, &treq.bands, kind);
                        let round = SceneRounding::of(integer, kind, resample);
                        if round.is_none() || scene.len() == pixels {
                            add_f64_le_bytes_to_fold(&mut fold, scene, round, integer, &mut rounded);
                        }
                    })
                    .await?;
                let selected = fold.finish();
                let inferred_kind = opened_rule.resolve().unwrap_or(full.sample_type);
                let kind = p.output_dtype.or_else(|| selection_sample_type(method)).unwrap_or(inferred_kind);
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
                return Ok(TileStaged::Npy {
                    bytes: npy,
                    dim: dim as u32,
                    content_type,
                });
            }
            let mut fold = create_fold::<f32>(method, p.quality_expr, p.scenes.len(), bands, bands, dim * dim, true, &mut FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease))?;
            let pixels = bands * dim * dim * 4;
            // Rounded in a pass of its own, which vectorises: inside the fold's loop it cost
            // about 4% of a 512-pixel two-scene tile, this way under 1%.
            let mut rounded: Vec<f32> = Vec::new();
            tiler
                .stream_mosaic_values(p.scenes, &treq, OutputFormat::RawF32, Some(p.reproject), &mut opened_rule, |scene, kind, resample| {
                    // Each scene rounds into its own type, as GDAL reads it for TiTiler.
                    let kind = kind.unwrap_or(full.sample_type);
                    let integer = reads_whole_numbers(p.unscale, &treq.bands, kind);
                    let round = SceneRounding::of(integer, kind, resample);
                    if round.is_none() || scene.len() == pixels {
                        add_f32_le_bytes_to_fold(&mut fold, scene, round, None, integer, &mut rounded);
                    }
                })
                .await?;
            let selected = fold.try_gpu_composite(tiler, dim as u32, dim as u32).or_else(|| fold.finish());
            if sci_jxl_fold {
                let inferred_kind = opened_rule.resolve().unwrap_or(full.sample_type);
                let kind = p
                    .output_dtype
                    .or_else(|| selection_sample_type(method))
                    .unwrap_or(if p.unscale {
                        SampleType::Float32
                    } else {
                        inferred_kind
                    });
                let whole = !matches!(
                    kind,
                    SampleType::Float16 | SampleType::Float32 | SampleType::Float64
                );
                let values: Vec<f32> = match selected.as_ref() {
                    Some(selected) => selected
                        .values
                        .iter()
                        .map(|v| if whole { v.round() } else { *v })
                        .collect(),
                    None => {
                        vec![f32::NAN; if method == Selection::Count { 1 } else { bands } * dim * dim]
                    }
                };
                let shown = values.len() / (dim * dim);
                if let Some(jxl) = encode_planes_scientific_jxl(
                    &values,
                    shown,
                    dim,
                    dim,
                    kind,
                    p.return_mask,
                    p.nodata,
                )? {
                    return Ok(TileStaged::Final {
                        bytes: jxl,
                        content_type,
                    });
                }
            }
            if array {
                let inferred_kind = opened_rule.resolve().unwrap_or(full.sample_type);
                let kind = p.output_dtype.or_else(|| selection_sample_type(method)).unwrap_or(if p.unscale { SampleType::Float32 } else { inferred_kind });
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
                    p.rescale,
                    &treq.bands,
                )?;
                return Ok(TileStaged::Npy {
                    bytes: npy,
                    dim: dim as u32,
                    content_type,
                });
            }
            if p.output_dtype.is_some() {
                return Err(TilerError::BadRequest("output_dtype requires a numeric mosaic render".into()));
            }
            match selected {
                Some(selected) => Paint::rgba_for(&treq.bands, &selected, dim * dim).unwrap_or_else(|| vec![0u8; dim * dim * 4]),
                None => vec![0u8; dim * dim * 4],
            }
        } else {
            if !p.auto_format && (raw_array || (formula.is_none() && p.return_mask)) {
                let made = tiler.render_mosaic_scenes_serial(p.scenes, &treq, p.reproject).await?;
                let jxl_kind = (content_type == "image/jxl" && raw_array).then_some(
                    if !p.unscale
                        && matches!(
                            full.sample_type,
                            SampleType::Bool
                                | SampleType::Uint1
                                | SampleType::Uint4
                                | SampleType::Uint12
                                | SampleType::Uint16
                        )
                        && matches!(
                            treq.bands,
                            RenderStyle::SingleBand { .. }
                                | RenderStyle::Rgb { .. }
                                | RenderStyle::Pansharpen { .. }
                                | RenderStyle::MultiBand { .. }
                        )
                    {
                        ScientificJxlKind::Uint16
                    } else {
                        ScientificJxlKind::Float32
                    },
                );
                let dim_u32 = dim as u32;
                let input = match treq.format {
                    OutputFormat::RawRgba => crate::output::finalize::StagedInput::Rgba8 {
                        bytes: made,
                        width: dim_u32,
                        height: dim_u32,
                    },
                    OutputFormat::RawF32 => crate::output::finalize::StagedInput::RawF32 {
                        bytes: made,
                        width: dim_u32,
                        height: dim_u32,
                    },
                    OutputFormat::RawF64 => crate::output::finalize::StagedInput::RawF64 {
                        bytes: made,
                        width: dim_u32,
                        height: dim_u32,
                    },
                    OutputFormat::Npy | OutputFormat::NpyF64 => {
                        crate::output::finalize::StagedInput::Npy {
                            bytes: made,
                            width: dim_u32,
                            height: dim_u32,
                        }
                    }
                    _ => crate::output::finalize::StagedInput::Final {
                        bytes: made,
                        content_type,
                    },
                };
                let dst = if content_type == crate::encode::GEOTIFF_CONTENT_TYPE {
                    crate::output::finalize::FinalDestination::GeoTiff {
                        grid: crate::output::finalize::FinalGrid {
                            width: dim_u32,
                            height: dim_u32,
                            bbox: lies,
                            epsg: 3857,
                            return_mask: p.return_mask,
                            tiff_options: p.geotiff_opts,
                        },
                        nodata: None,
                    }
                } else if content_type == "image/png"
                    && matches!(treq.format, OutputFormat::Npy | OutputFormat::RawF32)
                {
                    crate::output::finalize::FinalDestination::Png16 {
                        return_mask: p.return_mask,
                    }
                } else if content_type == "image/jxl"
                    && matches!(treq.format, OutputFormat::Npy | OutputFormat::RawF32)
                {
                    let kind = jxl_kind.ok_or_else(|| {
                        TilerError::BadRequest(
                            "missing explicit ScientificJxlKind for staged scientific JXL output"
                                .into(),
                        )
                    })?;
                    crate::output::finalize::FinalDestination::ScientificJxl {
                        kind,
                        return_mask: p.return_mask,
                        nodata: None,
                    }
                } else {
                    crate::output::finalize::FinalDestination::Passthrough(content_type)
                };
                return Ok(TileStaged::Serial { input, dst });
            }
            treq.format = OutputFormat::RawRgba;
            tiler.render_mosaic_scenes_serial(p.scenes, &treq, p.reproject).await?.to_vec()
        };
        let asked = (!p.auto_format).then_some((asked, content_type));
        let one_grey = one_grey_band(&treq.bands)
            && !palette(&treq.bands)
            && rgba_is_grey(&rgba);
        let grey = (one_grey || p.selection.is_some_and(|method| method == Selection::Count || value_bands(&treq.bands) == 1))
            && !p.colormap_explicit;
        Ok(TileStaged::Rgba {
            rgba,
            dim,
            asked,
            grey,
            map_after: map_after.map(Box::new),
            formula,
        })
    }
    .await?;

    // Single finalization exit point (#3435).
    match staged {
        TileStaged::Final {
            bytes,
            content_type,
        } => Ok((bytes, content_type)),
        TileStaged::Npy {
            bytes,
            dim,
            content_type,
        } => {
            if p.tiff {
                crate::output::finalize::finalize_staged(
                    crate::output::finalize::StagedInput::Npy {
                        bytes,
                        width: dim,
                        height: dim,
                    },
                    crate::output::finalize::FinalDestination::GeoTiff {
                        grid: crate::output::finalize::FinalGrid {
                            width: dim,
                            height: dim,
                            bbox: lies,
                            epsg: 3857,
                            return_mask: p.return_mask,
                            tiff_options: p.geotiff_opts,
                        },
                        nodata: None,
                    },
                )
            } else {
                Ok((bytes, content_type))
            }
        }
        TileStaged::Serial { input, dst } => crate::output::finalize::finalize_staged(input, dst),
        TileStaged::Rgba {
            mut rgba,
            dim,
            asked,
            grey,
            map_after,
            formula,
        } => {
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
                    two_band: false,
                    formula,
                    asked,
                    jpeg_quality: p.jpeg_quality,
                    return_mask: p.return_mask,
                    grey,
                },
            )
        }
    }
}

#[cfg(test)]
mod tests;
