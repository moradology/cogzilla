//! Unified CRS-bbox mosaic compositing for non-WebMercator TMS tiles and part/feature images.

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_io::OpenedCog;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_zonal::PolygonMask;

use crate::array_type::{DtypeRule, SceneRounding};
use crate::bbox::render_crs_bbox_with_ortho;
use crate::ortho::OrthoOptions;
use crate::cog::{BandRequest, TilerContext};
use crate::encode::encode_rgba_output_colour;
use crate::error::TilerError;
use crate::mosaic::render_ops::scene_data_bands_and_dtype;
use crate::mosaic::value_bands;

use super::encoding::{
    GEOTIFF_CONTENT_TYPE, MapAfterFormula, as_geotiff, encode_picture, npy_array, one_grey_band,
    rgba_to_npy_u8,
};
use super::warp_math::{
    MAX_PART_SIDE, PartSize, fold_within_limits_with_score_bands, part_dims, warped_resolution_crs,
};

/// Parameters for [`render_crs_bbox_mosaic`].
#[derive(Debug)]
pub struct CrsMosaicParams<'a> {
    pub scenes: &'a [Vec<String>],
    pub bbox: [f64; 4],
    pub dst_crs: &'a CrsModel,
    pub dst_epsg: u16,
    /// `Some((w, h))` for a fixed tile size; `None` to derive from the first scene via `size`.
    pub fixed_dims: Option<(usize, usize)>,
    pub size: PartSize,
    pub mask: Option<&'a PolygonMask>,
    pub asset_as_band: bool,
    pub resampling: ResampleMode,
    pub reproject: ResampleMode,
    pub selection: Option<Selection>,
    pub quality_expr: Option<&'a str>,
    pub nodata: Option<f64>,
    pub unscale: bool,
    pub colormap_explicit: bool,
    pub custom_lut: Option<&'a CustomColormap>,
    pub color_formula: Option<&'a str>,
    pub has_rescale: bool,
    pub want_array: bool,
    pub tiff: bool,
    pub has_expr: bool,
    pub has_algorithm: bool,
    pub format: Option<(OutputFormat, &'static str)>,
    pub explicit_jpg: bool,
    pub jpeg_quality: u8,
    pub return_mask: bool,
    pub geotiff_opts: GeoTiffWriteOptions,
    /// When `true` (non-WebMercator TMS tiles), GeoTIFF without algorithm reads raw values.
    pub tiff_raw_values: bool,
}

/// Callbacks bridging server-side `BandRequest` / `Paint` / `ArrayRule` construction.
pub struct CrsMosaicCallbacks<FBands, FUnscale, FPaint, FRawSt> {
    /// Given `(first_cog, num_cogs)`, return `(bands, has_embedded_palette, reads_whole_numbers)`.
    pub build_bands: FBands,
    /// Apply `unscale` adjustments to `bands` for `cogs`.
    pub apply_unscale: FUnscale,
    /// Paint a `Selected` into RGBA for `bands` (`None` if unsupported, e.g. terrain encoding).
    pub paint_selected: FPaint,
    /// Resolve the raw `.npy` / `.tif` output [`SampleType`] from the first scene's sample types.
    pub resolve_raw_st: FRawSt,
}

impl<FBands, FUnscale, FPaint, FRawSt> std::fmt::Debug
    for CrsMosaicCallbacks<FBands, FUnscale, FPaint, FRawSt>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrsMosaicCallbacks").finish_non_exhaustive()
    }
}

fn band_request_is_full_identity(bands: &BandRequest, data_bands: u16) -> bool {
    match bands {
        BandRequest::Single { band_1based: 1, .. } => data_bands == 1,
        BandRequest::Rgb {
            bands_1based: [1, 2, 3],
            ..
        } => data_bands == 3,
        BandRequest::MultiBand { bands_1based } => {
            bands_1based.len() == usize::from(data_bands)
                && bands_1based
                    .iter()
                    .enumerate()
                    .all(|(i, &b)| usize::from(b) == i + 1)
        }
        _ => false,
    }
}

/// Composite scenes over `bbox` in `dst_crs` into PNG/JPEG/WebP/NPY/GeoTIFF bytes.
pub async fn render_crs_bbox_mosaic<S: crate::block_store::CogBlockStore, FBands, FUnscale, FPaint, FRawSt>(
    tiler: &TilerContext<S>,
    p: &CrsMosaicParams<'_>,
    mut cb: CrsMosaicCallbacks<FBands, FUnscale, FPaint, FRawSt>,
) -> Result<(Bytes, &'static str), TilerError>
where
    FBands: FnMut(&OpenedCog, usize) -> Result<(BandRequest, bool, bool), TilerError>,
    FUnscale: FnMut(&mut BandRequest, &[Arc<OpenedCog>]),
    FPaint: Fn(&BandRequest, &Selected, usize) -> Option<Vec<u8>>,
    FRawSt: FnOnce(&[SampleType]) -> SampleType,
{
    let formula = p
        .color_formula
        .map(ColorFormula::parse)
        .transpose()
        .map_err(TilerError::BadRequest)?;
    let (mut width, mut height) = p.fixed_dims.unwrap_or((0, 0));
    let mut canvas = if width > 0 && height > 0 {
        vec![0u8; width * height * 4]
    } else {
        Vec::new()
    };
    let mut selecting: Option<(Fold, Option<BandRequest>, usize)> = None;
    let mut selecting_f64: Option<(Fold<f64>, usize)> = None;
    let visual_array = p.colormap_explicit || formula.is_some() || p.has_rescale;
    let mut map_after: Option<MapAfterFormula> = None;
    let mut one_grey = false;
    let mut raw_read_rules: Vec<DtypeRule> = Vec::new();

    for (n, scene) in p.scenes.iter().enumerate() {
        let mut cogs = Vec::with_capacity(scene.len());
        for href in scene {
            cogs.push(tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, p.nodata))?);
        }
        if raw_read_rules.is_empty() {
            raw_read_rules = cogs
                .iter()
                .map(|c| DtypeRule::of(c.index.full_res().sample_type))
                .collect();
        } else {
            for (slot, c) in raw_read_rules.iter_mut().zip(cogs.iter()) {
                slot.insert(c.index.full_res().sample_type);
            }
        }
        let full = cogs[0].index.full_res();
        if p.asset_as_band && full.samples_per_pixel > 1 {
            return Err(TilerError::BadRequest("Can't use `asset_as_band` for multibands asset".into()));
        }
        let crs = if p.fixed_dims.is_none() || p.dst_epsg == 4326 || p.dst_epsg == 3857 {
            Some(tiler.get_or_build_crs(&cogs[0])?)
        } else {
            None
        };
        if n == 0 && p.fixed_dims.is_none() {
            let Some(crs_ref) = crs.as_ref() else {
                return Err(TilerError::BadRequest(
                    "cannot place the first item in the requested CRS".into(),
                ));
            };
            let res = warped_resolution_crs(crs_ref, &cogs[0], p.dst_crs).ok_or_else(|| {
                TilerError::BadRequest("cannot place the first item in the requested CRS".into())
            })?;
            let (w, h) = part_dims(p.size, p.bbox, res);
            if w > u64::from(MAX_PART_SIDE) || h > u64::from(MAX_PART_SIDE) {
                return Err(TilerError::BadRequest(format!(
                    "the image would be {w}x{h} pixels; the limit is {MAX_PART_SIDE} per side (pass max_size, or width and height)"
                )));
            }
            (width, height) = (w as usize, h as usize);
            canvas = vec![0u8; width * height * 4];
        }
        let (mut bands, has_palette, reads_whole) = (cb.build_bands)(&cogs[0], cogs.len())?;
        let scene_dtype_rule: DtypeRule = cogs
            .iter()
            .map(|c| c.index.full_res().sample_type)
            .collect();
        let reads_whole = reads_whole && scene_dtype_rule.is_all_integer();
        let taken = match &formula {
            Some(formula) if p.colormap_explicit => MapAfterFormula::take(formula, &mut bands),
            _ => None,
        };
        if n == 0 {
            map_after = taken;
            one_grey = !p.colormap_explicit
                && (one_grey_band(&bands) || p.selection == Some(Selection::Count))
                && !has_palette;
        }
        let exact = formula.is_some() && one_grey_band(&bands) && (map_after.is_some() || one_grey);
        let gk = &cogs[0].index.geo_keys;
        let same_crs = match p.dst_epsg {
            4326 => matches!(crs, Some(CrsModel::Geographic)),
            3857 => matches!(crs, Some(CrsModel::Epsg3857)),
            epsg => gk.projected_cs_type == Some(epsg) || gk.geographic_type == Some(epsg),
        };
        let resample = if same_crs { p.resampling } else { p.reproject };
        let raw_values = if p.tiff_raw_values {
            ((p.want_array && !visual_array) || (p.tiff && !p.has_algorithm))
                && !matches!(bands, BandRequest::Terrain { .. })
        } else {
            p.want_array
                && !visual_array
                && !matches!(bands, BandRequest::Terrain { .. })
                && !matches!(bands, BandRequest::Dem { algorithm, .. } if algorithm.is_colorized_rgba())
        };
        if let Some(method) = p.selection.or((exact || raw_values).then_some(Selection::First)) {
            let count = value_bands(&bands);
            let (data_bands, _) = scene_data_bands_and_dtype(&cogs);
            let needs_raw_score = p.has_expr
                && method.accepts_quality_expr()
                && data_bands >= 1
                && !band_request_is_full_identity(&bands, data_bands);
            let score_count = if needs_raw_score {
                usize::from(data_bands)
            } else {
                count
            };
            let absent_cog = cogs.last().unwrap_or(&cogs[0]);
            let absent = p
                .nodata
                .or(absent_cog.index.nodata_f64)
                .or_else(|| absent_cog.index.nodata.map(f64::from))
                .unwrap_or(0.0);
            let mut any_wide = raw_read_rules
                .iter()
                .filter_map(|r| r.resolve())
                .any(|st| st.needs_f64());
            if n == 0 && raw_values && !p.unscale && !any_wide && p.scenes.len() > 1 {
                for later_scene in p.scenes.iter().skip(1).take(63) {
                    for href in later_scene {
                        if let Ok(cog) = tiler.open_cog(href).await
                            && cog.index.full_res().sample_type.needs_f64()
                        {
                            any_wide = true;
                            break;
                        }
                    }
                    if any_wide {
                        break;
                    }
                }
            }
            let use_f64 = raw_values
                && !p.unscale
                && any_wide
                && crate::output::select::supports_exact_f64_resample(resample)
                && matches!(
                    bands,
                    BandRequest::Single { .. } | BandRequest::Rgb { .. } | BandRequest::MultiBand { .. }
                );
            if n == 0 {
                if use_f64 {
                    selecting_f64 = Some((
                        fold_within_limits_with_score_bands::<f64>(
                            method,
                            p.quality_expr,
                            p.scenes.len(),
                            count,
                            score_count,
                            width * height,
                            false,
                        )?
                        .absent_as(absent),
                        count,
                    ));
                } else {
                    let paint_bands = if raw_values {
                        None
                    } else {
                        if (cb.paint_selected)(&bands, &Selected { bands: 0, values: Vec::new() }, 0).is_none() {
                            return Err(TilerError::BadRequest(
                                "pixel_selection other than 'first' cannot be used with a terrain encoding".into(),
                            ));
                        }
                        Some(bands.clone())
                    };
                    selecting = Some((
                        fold_within_limits_with_score_bands(
                            method,
                            p.quality_expr,
                            p.scenes.len(),
                            count,
                            score_count,
                            width * height,
                            false,
                        )?
                        .absent_as(absent as f32),
                        paint_bands,
                        count,
                    ));
                }
            }
            let default_ortho = OrthoOptions::default();
            let kind = scene_dtype_rule.resolve();
            let round = kind.and_then(|k| SceneRounding::of(reads_whole, k, resample));
            // The score bands are the bands as read, which round whatever `bands` is.
            let score_whole = !p.unscale && scene_dtype_rule.is_all_integer();
            let score_round = kind.and_then(|k| SceneRounding::of(score_whole, k, resample));
            let f64_of = |c: &[u8; 8], round: Option<SceneRounding>| {
                let v = f64::from_le_bytes(*c);
                round.map_or(v, |r| r.apply(v))
            };
            let f32_of = |c: &[u8; 4], round: Option<SceneRounding>| {
                let v = f32::from_le_bytes(*c);
                round.map_or(v, |r| r.apply_to(v))
            };
            if let Some((fold, expected_count)) = &mut selecting_f64 {
                let values = render_crs_bbox_with_ortho(
                    tiler,
                    &cogs,
                    &crate::bbox::BboxBandRenderRequest {
                        bbox: p.bbox,
                        dst_crs: p.dst_crs,
                        native_preview: false,
                        width: width as u32,
                        height: height as u32,
                        poly_mask: p.mask,
                        bands: &bands,
                        resample,
                        format: OutputFormat::RawF64,
                        nodata_override: None,
                        custom_lut: p.custom_lut,
                        color_formula: None,
                        return_mask: true,
                        unscale: p.unscale,
                        ortho: &default_ortho,
                    },
                )
                .await?;
                if needs_raw_score {
                    if score_count != fold.score_bands() {
                        continue;
                    }
                    let raw_bands = BandRequest::MultiBand {
                        bands_1based: (1..=data_bands).collect(),
                    };
                    let score_bytes = render_crs_bbox_with_ortho(
                        tiler,
                        &cogs,
                        &crate::bbox::BboxBandRenderRequest {
                            bbox: p.bbox,
                            dst_crs: p.dst_crs,
                            native_preview: false,
                            width: width as u32,
                            height: height as u32,
                            poly_mask: p.mask,
                            bands: &raw_bands,
                            resample,
                            format: OutputFormat::RawF64,
                            nodata_override: None,
                            custom_lut: p.custom_lut,
                            color_formula: None,
                            return_mask: true,
                            unscale: p.unscale,
                            ortho: &default_ortho,
                        },
                    )
                    .await?;
                    let score_vals: Option<Vec<f64>> =
                        if score_bytes.len() == fold.score_bands() * width * height * 8 {
                            Some(
                                score_bytes
                                    .as_chunks::<8>()
                                    .0
                                    .iter()
                                    .map(|c| f64_of(c, score_round))
                                    .collect(),
                            )
                        } else if score_bytes.len() == fold.score_bands() * width * height * 4 {
                            Some(
                                score_bytes
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|c| f64::from(f32_of(c, score_round)))
                                    .collect(),
                            )
                        } else {
                            None
                        };
                    if let Some(score_vals) = score_vals {
                        if values.len() == *expected_count * width * height * 8 {
                            fold.add_with_score_planes(
                                values.as_chunks::<8>().0.iter().map(|c| f64_of(c, round)),
                                &score_vals,
                                reads_whole,
                            );
                            if fold.is_done() {
                                break;
                            }
                        } else if values.len() == *expected_count * width * height * 4 {
                            fold.add_with_score_planes(
                                values
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|c| f64::from(f32_of(c, round))),
                                &score_vals,
                                reads_whole,
                            );
                            if fold.is_done() {
                                break;
                            }
                        }
                    }
                    continue;
                }
                if values.len() == *expected_count * width * height * 8 {
                    fold.add(
                        values.as_chunks::<8>().0.iter().map(|c| f64_of(c, round)),
                        reads_whole,
                    );
                    if fold.is_done() {
                        break;
                    }
                } else if values.len() == *expected_count * width * height * 4 {
                    fold.add(
                        values
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f64::from(f32_of(c, round))),
                        reads_whole,
                    );
                    if fold.is_done() {
                        break;
                    }
                }
                continue;
            }
            let values = render_crs_bbox_with_ortho(
                tiler,
                &cogs,
                &crate::bbox::BboxBandRenderRequest {
                    bbox: p.bbox,
                    dst_crs: p.dst_crs,
                    native_preview: false,
                    width: width as u32,
                    height: height as u32,
                    poly_mask: p.mask,
                    bands: &bands,
                    resample,
                    format: OutputFormat::RawF32,
                    nodata_override: None,
                    custom_lut: p.custom_lut,
                    color_formula: None,
                    return_mask: true,
                    unscale: p.unscale,
                    ortho: &default_ortho,
                },
            )
            .await?;
            if let Some((fold, _, _)) = &mut selecting
                && values.len() == count * width * height * 4
            {
                if needs_raw_score {
                    if score_count != fold.score_bands() {
                        continue;
                    }
                    let raw_bands = BandRequest::MultiBand {
                        bands_1based: (1..=data_bands).collect(),
                    };
                    let score_bytes = render_crs_bbox_with_ortho(
                        tiler,
                        &cogs,
                        &crate::bbox::BboxBandRenderRequest {
                            bbox: p.bbox,
                            dst_crs: p.dst_crs,
                            native_preview: false,
                            width: width as u32,
                            height: height as u32,
                            poly_mask: p.mask,
                            bands: &raw_bands,
                            resample,
                            format: OutputFormat::RawF32,
                            nodata_override: None,
                            custom_lut: p.custom_lut,
                            color_formula: None,
                            return_mask: true,
                            unscale: p.unscale,
                            ortho: &default_ortho,
                        },
                    )
                    .await?;
                    if score_bytes.len() == fold.score_bands() * width * height * 4 {
                        let score_vals: Vec<f32> = score_bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32_of(c, score_round))
                            .collect();
                        fold.add_with_score_planes(
                            values.as_chunks::<4>().0.iter().map(|c| f32_of(c, round)),
                            &score_vals,
                            reads_whole,
                        );
                        if fold.is_done() {
                            break;
                        }
                    }
                } else {
                    match round {
                        // A pass of its own vectorises; inside the fold's loop it cost about 4%.
                        Some(r) => {
                            let rounded: Vec<f32> =
                                values.as_chunks::<4>().0.iter().map(|&c| r.apply_to(f32::from_le_bytes(c))).collect();
                            fold.add(rounded.into_iter(), reads_whole);
                        }
                        None => fold.add_le_bytes(&values, reads_whole),
                    }
                    if fold.is_done() {
                        break;
                    }
                }
            }
            continue;
        }
        if p.unscale {
            (cb.apply_unscale)(&mut bands, &cogs);
        }
        let default_ortho = OrthoOptions::default();
        let rgba = render_crs_bbox_with_ortho(
            tiler,
            &cogs,
            &crate::bbox::BboxBandRenderRequest {
                bbox: p.bbox,
                dst_crs: p.dst_crs,
                native_preview: false,
                width: width as u32,
                height: height as u32,
                poly_mask: p.mask,
                bands: &bands,
                resample,
                format: OutputFormat::RawRgba,
                nodata_override: None,
                custom_lut: p.custom_lut,
                color_formula: None,
                return_mask: true,
                unscale: p.unscale,
                ortho: &default_ortho,
            },
        )
        .await?;
        if rgba.len() != canvas.len() {
            return Err(TilerError::BadRequest("unexpected image size from the renderer".into()));
        }
        let mut empty = 0usize;
        for (dst, src) in canvas.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
            if dst[3] == 0 {
                if src[3] != 0 {
                    dst.copy_from_slice(src);
                } else {
                    empty += 1;
                }
            }
        }
        if empty == 0 {
            break;
        }
    }

    let raw_output = if p.tiff_raw_values {
        (p.want_array && !visual_array) || (p.tiff && !p.has_algorithm)
    } else {
        p.want_array && !visual_array
    };
    let raw_reads: Vec<SampleType> = raw_read_rules
        .iter()
        .filter_map(|r| r.resolve())
        .collect();
    if let Some((fold, count)) = selecting_f64 {
        let raw_st = (cb.resolve_raw_st)(&raw_reads);
        if let Some(selected) = fold.finish() {
            let npy = cogzilla_kernel::encode_npy_typed_f64(
                &selected.values,
                selected.bands,
                height,
                width,
                raw_st,
                None,
                p.return_mask,
            );
            let made = (npy, "application/x-binary");
            return Ok(if p.tiff_raw_values {
                as_geotiff(made, p.tiff, p.bbox, p.dst_epsg, p.return_mask, p.geotiff_opts)
            } else {
                made
            });
        } else {
            let empty = vec![f64::NAN; count.saturating_mul(width).saturating_mul(height)];
            let st = if p.tiff_raw_values { raw_st } else { SampleType::Float32 };
            let npy = cogzilla_kernel::encode_npy_typed_f64(
                &empty,
                count,
                height,
                width,
                st,
                None,
                p.return_mask,
            );
            let made = (npy, "application/x-binary");
            return Ok(if p.tiff_raw_values {
                as_geotiff(made, p.tiff, p.bbox, p.dst_epsg, p.return_mask, p.geotiff_opts)
            } else {
                made
            });
        }
    }
    if let Some((fold, paint_bands, count)) = selecting {
        let raw_st = (cb.resolve_raw_st)(&raw_reads);
        if let Some(selected) = fold.finish() {
            if raw_output {
                let npy = npy_array(&selected.values, selected.bands, width, height, raw_st, p.return_mask, None);
                let made = (npy, "application/x-binary");
                return Ok(if p.tiff_raw_values {
                    as_geotiff(made, p.tiff, p.bbox, p.dst_epsg, p.return_mask, p.geotiff_opts)
                } else {
                    made
                });
            }
            if let Some(pb) = paint_bands
                && let Some(painted) = (cb.paint_selected)(&pb, &selected, width * height)
            {
                canvas = painted;
            }
        } else if raw_output {
            let empty = vec![f32::NAN; count.saturating_mul(width).saturating_mul(height)];
            let st = if p.tiff_raw_values { raw_st } else { SampleType::Float32 };
            let made = (npy_array(&empty, count, width, height, st, p.return_mask, None), "application/x-binary");
            return Ok(if p.tiff_raw_values {
                as_geotiff(made, p.tiff, p.bbox, p.dst_epsg, p.return_mask, p.geotiff_opts)
            } else {
                made
            });
        }
    }
    match (&map_after, formula) {
        (Some(map_after), _) => map_after.colour(&mut canvas),
        (None, Some(formula)) => {
            let grey = one_grey && canvas.chunks_exact(4).all(|px| px[3] == 0 || (px[0] == px[1] && px[1] == px[2]));
            formula.apply_buffer_in_place(&mut canvas, 4);
            if grey {
                canvas.chunks_exact_mut(4).for_each(|px| (px[1], px[2]) = (px[0], px[0]));
            }
        }
        (None, None) => {}
    }
    let grey = one_grey && canvas.chunks_exact(4).all(|px| px[3] == 0 || (px[0] == px[1] && px[1] == px[2]));
    if p.want_array {
        return Ok((rgba_to_npy_u8(&canvas, width, height, grey, p.return_mask), "application/x-binary"));
    }
    let asked = p.format.map(|(f, ct)| (f, if p.explicit_jpg { "image/jpg" } else { ct }));
    let made = if p.tiff_raw_values || grey {
        encode_picture(
            canvas,
            width,
            height,
            crate::encode::EncodePictureOptions {
                formula: None,
                asked,
                jpeg_quality: p.jpeg_quality,
                return_mask: p.return_mask,
                grey,
            },
        )?
    } else {
        let (fmt, ct) = match asked {
            Some(pair) => pair,
            None => {
                let opaque = canvas.chunks_exact(4).all(|px| px[3] == 255);
                if opaque {
                    (OutputFormat::Jpeg { quality: p.jpeg_quality }, "image/jpeg")
                } else {
                    (OutputFormat::Png, "image/png")
                }
            }
        };
        (encode_rgba_output_colour(width, height, &canvas, fmt, p.return_mask), ct)
    };
    if made.1 == GEOTIFF_CONTENT_TYPE && made.0.len() == width * height * 4 {
        let body = cogzilla_tiff::geotiff::encode_geotiff_rgba_with_options(
            width as u32, height as u32, &made.0, p.bbox, p.dst_epsg, p.return_mask, p.geotiff_opts,
        );
        return Ok((body, made.1));
    }
    Ok(if p.tiff_raw_values {
        as_geotiff(made, p.tiff, p.bbox, p.dst_epsg, p.return_mask, p.geotiff_opts)
    } else {
        made
    })
}

/// Open the COGs of the first scene with `nodata` applied, and report whether any has an alpha
/// band or a single-asset non-1/3 band count that the renderer should handle.
pub async fn open_first_scene_cogs<S: crate::block_store::CogBlockStore>(
    tiler: &TilerContext<S>,
    hrefs: &[String],
    nodata: Option<f64>,
) -> Result<(Vec<Arc<OpenedCog>>, bool), TilerError> {
    let mut first = Vec::with_capacity(hrefs.len());
    for href in hrefs {
        first.push(tiler.open_cog(href).await.map(|c| tiler.store.with_nodata(&c, nodata))?);
    }
    let alpha = first.iter().any(|cog| !cog.index.full_res().extra_samples.is_empty())
        || (first.len() == 1 && !matches!(first[0].index.full_res().samples_per_pixel, 1 | 3));
    Ok((first, alpha))
}

/// Compute output dimensions for a planes-rendered part image from the finest resolution of `first`.
pub fn compute_part_planes_dims<S: crate::block_store::CogBlockStore>(
    tiler: &TilerContext<S>,
    first: &[Arc<OpenedCog>],
    mercator: bool,
    size: PartSize,
    bbox: [f64; 4],
) -> Result<(u64, u64), TilerError> {
    let mut res = f64::INFINITY;
    for cog in first {
        let crs = tiler.get_or_build_crs(cog)?;
        let own = super::warp_math::warped_resolution(&crs, cog, mercator);
        res = res.min(own.ok_or_else(|| TilerError::BadRequest("cannot place the first item in WGS84".into()))?);
    }
    let (w, h) = super::warp_math::part_dims(size, bbox, res);
    if w > u64::from(super::warp_math::MAX_PART_SIDE) || h > u64::from(super::warp_math::MAX_PART_SIDE) {
        return Err(TilerError::BadRequest(format!(
            "the image would be {w}x{h} pixels; the limit is {} per side (pass max_size, or width and height)",
            super::warp_math::MAX_PART_SIDE
        )));
    }
    Ok((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::ColormapName;
    use cogzilla_tiff::geotiff::{
        GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f64_with_nodata_and_options,
    };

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
        let mut values = Vec::with_capacity(bands * (w as usize) * (h as usize));
        for b in 0..bands {
            for y in 0..h {
                for x in 0..w {
                    values.push(pixel_fn(b, x, y));
                }
            }
        }
        write_geotiff_typed_f64_with_nodata_and_options(
            &values,
            bands,
            kind,
            nodata,
            GeoTiffGridSpec {
                width: w,
                height: h,
                bbox,
                epsg,
                return_mask: false,
                options: GeoTiffWriteOptions::default(),
            },
        )
        .to_vec()
    }

    fn base_params<'a>(scenes: &'a [Vec<String>], bbox: [f64; 4], dst_crs: &'a CrsModel) -> CrsMosaicParams<'a> {
        CrsMosaicParams {
            scenes,
            bbox,
            dst_crs,
            dst_epsg: 4326,
            fixed_dims: Some((8, 8)),
            size: PartSize::Query { max_size: None, width: Some(8), height: Some(8) },
            mask: None,
            asset_as_band: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            selection: None,
            quality_expr: None,
            nodata: None,
            unscale: false,
            colormap_explicit: false,
            custom_lut: None,
            color_formula: None,
            has_rescale: false,
            want_array: false,
            tiff: false,
            has_expr: false,
            has_algorithm: false,
            format: None,
            explicit_jpg: false,
            jpeg_quality: 85,
            return_mask: true,
            geotiff_opts: GeoTiffWriteOptions::default(),
            tiff_raw_values: false,
        }
    }

    #[allow(clippy::type_complexity)]
    fn default_single_band_callbacks() -> CrsMosaicCallbacks<
        impl FnMut(&OpenedCog, usize) -> Result<(BandRequest, bool, bool), TilerError>,
        impl FnMut(&mut BandRequest, &[Arc<OpenedCog>]),
        impl Fn(&BandRequest, &Selected, usize) -> Option<Vec<u8>>,
        impl FnOnce(&[SampleType]) -> SampleType,
    > {
        CrsMosaicCallbacks {
            build_bands: |cog: &OpenedCog, _n: usize| {
                let st = cog.index.full_res().sample_type;
                let whole = !matches!(st, SampleType::Float16 | SampleType::Float32 | SampleType::Float64);
                let req = if cog.index.full_res().samples_per_pixel >= 3 {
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
                Ok((req, false, whole))
            },
            apply_unscale: |_req: &mut BandRequest, _cogs: &[Arc<OpenedCog>]| {},
            paint_selected: |_req: &BandRequest, sel: &Selected, pixels: usize| {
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
            },
            resolve_raw_st: |reads: &[SampleType]| reads.first().copied().unwrap_or(SampleType::Float32),
        }
    }

    #[test]
    fn callbacks_debug_impl_formats() {
        let cb = default_single_band_callbacks();
        let dbg = format!("{cb:?}");
        assert!(dbg.contains("CrsMosaicCallbacks"));
    }

    #[tokio::test]
    async fn open_first_scene_cogs_detects_alpha_and_applies_nodata() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_1b = "mem://crs_mosaic_open_1b.tif";
        let uri_2b = "mem://crs_mosaic_open_2b.tif";
        let uri_3b = "mem://crs_mosaic_open_3b.tif";
        let uri_4b = "mem://crs_mosaic_open_4b.tif";
        store.insert(uri_1b, make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 10.0));
        store.insert(uri_2b, make_cog(2, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 20.0));
        store.insert(uri_3b, make_cog(3, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 30.0));
        store.insert(uri_4b, make_cog(4, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 40.0));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let (cogs1, alpha1) = open_first_scene_cogs(&tiler, &[uri_1b.into()], Some(0.0)).await.unwrap();
        assert_eq!(cogs1.len(), 1);
        assert!(!alpha1);
        assert_eq!(cogs1[0].index.nodata, Some(0.0));

        let (_, alpha2) = open_first_scene_cogs(&tiler, &[uri_2b.into()], None).await.unwrap();
        assert!(alpha2);

        let (_, alpha3) = open_first_scene_cogs(&tiler, &[uri_3b.into()], None).await.unwrap();
        assert!(!alpha3);

        let (_, alpha4) = open_first_scene_cogs(&tiler, &[uri_4b.into()], None).await.unwrap();
        assert!(alpha4);

        // Multi-asset scene with 1-band COGs -> alpha == false
        let (multi, alpha_multi) =
            open_first_scene_cogs(&tiler, &[uri_1b.into(), uri_1b.into()], None).await.unwrap();
        assert_eq!(multi.len(), 2);
        assert!(!alpha_multi);

        // Missing URI fails
        assert!(open_first_scene_cogs(&tiler, &["mem://crs_mosaic_missing.tif".into()], None).await.is_err());
    }

    #[tokio::test]
    async fn compute_part_planes_dims_picks_finest_resolution_and_enforces_limit() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_coarse = "mem://crs_mosaic_dims_coarse.tif";
        let uri_fine = "mem://crs_mosaic_dims_fine.tif";
        store.insert(uri_coarse, make_cog(1, 8, 8, bbox, 4326, SampleType::Uint8, None, |_, _, _| 1.0));
        store.insert(uri_fine, make_cog(1, 32, 32, bbox, 4326, SampleType::Uint8, None, |_, _, _| 2.0));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let c_coarse = tiler.open_cog(uri_coarse).await.unwrap();
        let c_fine = tiler.open_cog(uri_fine).await.unwrap();

        let (wc, hc) = compute_part_planes_dims(
            &tiler,
            std::slice::from_ref(&c_coarse),
            false,
            PartSize::Query { max_size: None, width: None, height: None },
            bbox,
        )
        .unwrap();
        let (wf, hf) = compute_part_planes_dims(
            &tiler,
            &[c_coarse.clone(), c_fine.clone()],
            false,
            PartSize::Query { max_size: None, width: None, height: None },
            bbox,
        )
        .unwrap();
        assert_eq!((wc, hc), (8, 8));
        assert_eq!((wf, hf), (32, 32));

        // Exceeding MAX_PART_SIDE returns BadRequest
        let err = compute_part_planes_dims(
            &tiler,
            &[c_fine],
            false,
            PartSize::Query { max_size: None, width: Some(MAX_PART_SIDE + 1), height: Some(16) },
            bbox,
        )
        .expect_err("oversized part dims must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn render_crs_bbox_mosaic_validation_errors() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_3b = "mem://crs_mosaic_val_3b.tif";
        store.insert(uri_3b, make_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, None, |_, _, _| 100.0));
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec![uri_3b.to_string()]];

        // Invalid color_formula
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.color_formula = Some("NotARealFormula ???");
        let err = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks())
            .await
            .expect_err("invalid color_formula must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // asset_as_band with multiband COG
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.asset_as_band = true;
        let err = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks())
            .await
            .expect_err("asset_as_band on multiband must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Dynamic sizing exceeding MAX_PART_SIDE
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.fixed_dims = None;
        p.size = PartSize::Query { max_size: None, width: Some(MAX_PART_SIDE + 1), height: Some(16) };
        let err = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks())
            .await
            .expect_err("dynamic dims exceeding MAX_PART_SIDE must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));

        // Terrain guard: selection != None when paint_selected returns None
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.selection = Some(Selection::Mean);
        let cb = default_single_band_callbacks();
        let cb_none_paint = CrsMosaicCallbacks {
            build_bands: cb.build_bands,
            apply_unscale: cb.apply_unscale,
            paint_selected: |_req: &BandRequest, _sel: &Selected, _px: usize| None,
            resolve_raw_st: cb.resolve_raw_st,
        };
        let err = render_crs_bbox_mosaic(&tiler, &p, cb_none_paint)
            .await
            .expect_err("selection with non-paintable terrain must fail");
        assert!(matches!(err, TilerError::BadRequest(_)));
    }

    #[tokio::test]
    async fn render_crs_bbox_mosaic_rgba_compositing_formats_and_dynamic_dims() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_left = "mem://crs_mosaic_rgba_left.tif";
        let uri_right = "mem://crs_mosaic_rgba_right.tif";
        // Left scene covers left half (x < 4), right half is nodata (0)
        store.insert(
            uri_left,
            make_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |b, x, _| {
                if x < 4 { [200.0, 50.0, 50.0][b] } else { 0.0 }
            }),
        );
        // Right scene covers right half (x >= 4), left half is nodata (0)
        store.insert(
            uri_right,
            make_cog(3, 8, 8, bbox, 4326, SampleType::Uint8, Some(0.0), |b, x, _| {
                if x >= 4 { [50.0, 200.0, 50.0][b] } else { 0.0 }
            }),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        // Single partial scene with auto format -> transparent pixels -> PNG
        let scenes_partial = vec![vec![uri_left.to_string()]];
        let p_partial = base_params(&scenes_partial, bbox, &CrsModel::Geographic);
        let (png_bytes, png_ct) = render_crs_bbox_mosaic(&tiler, &p_partial, default_single_band_callbacks())
            .await
            .expect("partial RGBA auto PNG");
        assert_eq!(png_ct, "image/png");
        assert_eq!(&png_bytes[..4], b"\x89PNG");

        // Two complementary scenes fill canvas completely -> auto format picks JPEG
        let scenes_both = vec![vec![uri_left.to_string()], vec![uri_right.to_string()]];
        let p_both = base_params(&scenes_both, bbox, &CrsModel::Geographic);
        let (jpg_bytes, jpg_ct) = render_crs_bbox_mosaic(&tiler, &p_both, default_single_band_callbacks())
            .await
            .expect("opaque RGBA auto JPEG");
        assert_eq!(jpg_ct, "image/jpeg");
        assert_eq!(&jpg_bytes[..2], b"\xff\xd8");

        // explicit_jpg rewrites content-type to image/jpg
        let mut p_jpg = base_params(&scenes_both, bbox, &CrsModel::Geographic);
        p_jpg.format = Some((OutputFormat::Jpeg { quality: 80 }, "image/jpeg"));
        p_jpg.explicit_jpg = true;
        let (_, ct_jpg) = render_crs_bbox_mosaic(&tiler, &p_jpg, default_single_band_callbacks())
            .await
            .expect("explicit jpg");
        assert_eq!(ct_jpg, "image/jpg");

        // Visual array (want_array + has_rescale) outputs .npy uint8
        let mut p_vis_npy = base_params(&scenes_both, bbox, &CrsModel::Geographic);
        p_vis_npy.want_array = true;
        p_vis_npy.has_rescale = true;
        let (npy_bytes, npy_ct) = render_crs_bbox_mosaic(&tiler, &p_vis_npy, default_single_band_callbacks())
            .await
            .expect("visual npy");
        assert_eq!(npy_ct, "application/x-binary");
        assert_eq!(&npy_bytes[..6], b"\x93NUMPY");

        // Dynamic sizing (fixed_dims: None) + GeoTIFF RGBA output
        let mut p_tif = base_params(&scenes_both, bbox, &CrsModel::Geographic);
        p_tif.fixed_dims = None;
        p_tif.size = PartSize::Query { max_size: None, width: Some(8), height: Some(8) };
        p_tif.format = Some((OutputFormat::RawRgba, GEOTIFF_CONTENT_TYPE));
        p_tif.tiff = true;
        let (tif_bytes, tif_ct) = render_crs_bbox_mosaic(&tiler, &p_tif, default_single_band_callbacks())
            .await
            .expect("geotiff rgba");
        assert_eq!(tif_ct, GEOTIFF_CONTENT_TYPE);
        assert!(tif_bytes.starts_with(b"II\x2a\x00") || tif_bytes.starts_with(b"MM\x00\x2a"));
    }

    #[tokio::test]
    async fn render_crs_bbox_mosaic_selection_raw_npy_f64_and_geotiff() {
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        let uri_a = "mem://crs_mosaic_sel_a.tif";
        let uri_b = "mem://crs_mosaic_sel_b.tif";
        let uri_f64 = "mem://crs_mosaic_sel_f64.tif";
        store.insert(uri_a, make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 20.0));
        store.insert(uri_b, make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| 60.0));
        // Value that requires f64 precision (> 2^24)
        let exact_f64 = 1_000_000_000.25_f64;
        store.insert(
            uri_f64,
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float64, None, |_, _, _| exact_f64),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        // Selection::Mean painted to PNG
        let scenes = vec![vec![uri_a.to_string()], vec![uri_b.to_string()]];
        let mut p_png = base_params(&scenes, bbox, &CrsModel::Geographic);
        p_png.selection = Some(Selection::Mean);
        p_png.format = Some((OutputFormat::Png, "image/png"));
        let (png, ct) = render_crs_bbox_mosaic(&tiler, &p_png, default_single_band_callbacks())
            .await
            .expect("mean selection PNG");
        assert_eq!(ct, "image/png");
        assert_eq!(&png[..4], b"\x89PNG");

        // Selection::Mean raw .npy output
        let mut p_npy = base_params(&scenes, bbox, &CrsModel::Geographic);
        p_npy.selection = Some(Selection::Mean);
        p_npy.want_array = true;
        let (npy, ct_npy) = render_crs_bbox_mosaic(&tiler, &p_npy, default_single_band_callbacks())
            .await
            .expect("mean selection NPY");
        assert_eq!(ct_npy, "application/x-binary");
        assert_eq!(&npy[..6], b"\x93NUMPY");

        // Raw GeoTIFF output via tiff_raw_values
        let mut p_raw_tif = base_params(&scenes, bbox, &CrsModel::Geographic);
        p_raw_tif.selection = Some(Selection::Highest);
        p_raw_tif.tiff = true;
        p_raw_tif.tiff_raw_values = true;
        let (tif, ct_tif) = render_crs_bbox_mosaic(&tiler, &p_raw_tif, default_single_band_callbacks())
            .await
            .expect("highest selection raw GeoTIFF");
        assert_eq!(ct_tif, GEOTIFF_CONTENT_TYPE);
        assert!(tif.starts_with(b"II\x2a\x00") || tif.starts_with(b"MM\x00\x2a"));

        // Float64 preservation path (use_f64 = true)
        let scenes_f64 = vec![vec![uri_f64.to_string()]];
        let mut p_f64 = base_params(&scenes_f64, bbox, &CrsModel::Geographic);
        p_f64.fixed_dims = Some((4, 4));
        p_f64.want_array = true;
        p_f64.return_mask = false;
        let (npy_f64, ct_f64) = render_crs_bbox_mosaic(&tiler, &p_f64, default_single_band_callbacks())
            .await
            .expect("f64 raw NPY");
        assert_eq!(ct_f64, "application/x-binary");
        assert_eq!(&npy_f64[..6], b"\x93NUMPY");
        let hdr_len = u16::from_le_bytes([npy_f64[8], npy_f64[9]]) as usize;
        let hdr = std::str::from_utf8(&npy_f64[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("<f8"), "expected <f8 dtype in header: {hdr}");
        let payload = &npy_f64[10 + hdr_len..];
        let first_val = f64::from_le_bytes(payload[..8].try_into().unwrap());
        assert_eq!(first_val, exact_f64);
    }

    /// #2059: each resampled integer scene rounds as read before the pixel selection.
    #[tokio::test]
    async fn crs_mosaic_rounds_resampled_uint8_scenes_2059() {
        // 0.3 of a pixel off the 8x8 grid on [0, 1]: columns of 18 and 20 read as 18.6 and 19.4.
        let bbox = [-4.3 / 8.0, -0.5, 11.7 / 8.0, 1.5];
        let store = MemoryByteStore::new();
        for (uri, low) in [("mem://crs_2059_a.tif", 18.0), ("mem://crs_2059_b.tif", 20.0)] {
            let cog = make_cog(1, 16, 16, bbox, 4326, SampleType::Uint8, None, |_, x, _| low + 2.0 * f64::from(x % 2));
            store.insert(uri, cog);
        }
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![vec!["mem://crs_2059_a.tif".to_string()], vec!["mem://crs_2059_b.tif".to_string()]];
        let mut p = base_params(&scenes, [0.0, 0.0, 1.0, 1.0], &CrsModel::Geographic);
        p.selection = Some(Selection::Mean);
        p.resampling = ResampleMode::Bilinear;
        p.want_array = true;
        p.return_mask = false;
        let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, default_single_band_callbacks()).await.unwrap();
        let body = 10 + usize::from(u16::from_le_bytes([npy[8], npy[9]]));
        let header = std::str::from_utf8(&npy[10..body]).unwrap();
        assert!(header.contains("'|u1'"), "{header}");
        // Each scene rounds to 19 and 21: a mean of 20, not 19 from 19.6.
        assert_eq!(&npy[body..], &[20u8; 64][..]);
    }

    #[tokio::test]
    async fn crs_mosaic_quality_expr_raw_bands_mixed_mean_and_last_band_negative_nodata() {
        use cogzilla_kernel::ExprProgram;

        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        // 1. quality_expr + expression parity (20/80)
        store.insert(
            "mem://crs_qe_a.tif",
            make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
                if b == 0 { 20.0 } else { 90.0 }
            }),
        );
        store.insert(
            "mem://crs_qe_b.tif",
            make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
                if b == 0 { 80.0 } else { 10.0 }
            }),
        );
        // 2. Mixed Uint16/Float32 Mean -> 1.75 in both orders
        store.insert(
            "mem://crs_mean_u16.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 2.0),
        );
        store.insert(
            "mem://crs_mean_f32.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 1.5),
        );
        // 3. Negative-sentinel LastBandHigh absent_as (both f32 and f64 branches)
        store.insert(
            "mem://crs_lb_f32_s1.tif",
            make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
                if b == 0 { 10.0 } else { -9999.0 }
            }),
        );
        store.insert(
            "mem://crs_lb_f32_s2.tif",
            make_cog(2, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |b, _, _| {
                if b == 0 { 20.0 } else { -5.0 }
            }),
        );
        store.insert(
            "mem://crs_lb_f64_s1.tif",
            make_cog(2, 4, 4, bbox, 4326, SampleType::Float64, Some(-9999.0), |b, _, _| {
                if b == 0 { 10.0 } else { -9999.0 }
            }),
        );
        store.insert(
            "mem://crs_lb_f64_s2.tif",
            make_cog(2, 4, 4, bbox, 4326, SampleType::Float64, Some(-9999.0), |b, _, _| {
                if b == 0 { 20.0 } else { -5.0 }
            }),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);

        let parse_npy_f32 = |npy: &[u8]| -> Vec<f32> {
            let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
            let payload = &npy[10 + hdr_len..];
            payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let parse_npy_f64 = |npy: &[u8]| -> Vec<f64> {
            let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
            let payload = &npy[10 + hdr_len..];
            payload
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect()
        };

        // Test 1: quality_expr="b2" with CustomExpr("b1")
        let qe_scenes = vec![
            vec!["mem://crs_qe_a.tif".to_string()],
            vec!["mem://crs_qe_b.tif".to_string()],
        ];
        let prog = ExprProgram::compile("b1").unwrap();
        for (sel, expected) in [
            (Selection::QualityHigh, 20.0f32),
            (Selection::QualityLow, 80.0f32),
        ] {
            let mut p = base_params(&qe_scenes, bbox, &CrsModel::Geographic);
            p.fixed_dims = Some((4, 4));
            p.selection = Some(sel);
            p.quality_expr = Some("b2");
            p.has_expr = true;
            p.want_array = true;
            p.return_mask = false;
            let prog_c = prog.clone();
            let cb = CrsMosaicCallbacks {
                build_bands: move |_: &OpenedCog, _: usize| {
                    Ok((
                        BandRequest::CustomExpr {
                            prog: prog_c.clone(),
                            rescale: (0.0, 100.0),
                            colormap: ColormapName::Grayscale,
                        },
                        false,
                        false,
                    ))
                },
                apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
                paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
                resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
            };
            let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
            let vals = parse_npy_f32(&npy);
            assert!(
                vals.iter().all(|&v| (v - expected).abs() < 1e-4),
                "selection={sel:?}: expected {expected}, got {:?}",
                &vals[..4]
            );
        }

        // Test 2: Order-independent mixed-type Mean -> 1.75
        for scenes in [
            vec![vec!["mem://crs_mean_u16.tif".to_string()], vec!["mem://crs_mean_f32.tif".to_string()]],
            vec![vec!["mem://crs_mean_f32.tif".to_string()], vec!["mem://crs_mean_u16.tif".to_string()]],
        ] {
            let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
            p.fixed_dims = Some((4, 4));
            p.selection = Some(Selection::Mean);
            p.want_array = true;
            p.return_mask = false;
            let cb = CrsMosaicCallbacks {
                build_bands: default_single_band_callbacks().build_bands,
                apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
                paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
                resolve_raw_st: |reads: &[SampleType]| {
                    reads
                        .iter()
                        .copied()
                        .collect::<DtypeRule>()
                        .resolve()
                        .unwrap_or(SampleType::Float32)
                },
            };
            let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
            let vals = parse_npy_f32(&npy);
            assert!(
                vals.iter().all(|&v| (v - 1.75).abs() < 1e-4),
                "scenes={scenes:?}: expected 1.75, got {:?}",
                &vals[..4]
            );
        }

        // Test 3a: LastBandHigh negative-sentinel absent_as on f32 branch
        let lb_f32 = vec![
            vec!["mem://crs_lb_f32_s1.tif".to_string()],
            vec!["mem://crs_lb_f32_s2.tif".to_string()],
        ];
        let mut p_lb32 = base_params(&lb_f32, bbox, &CrsModel::Geographic);
        p_lb32.fixed_dims = Some((4, 4));
        p_lb32.selection = Some(Selection::LastBandHigh);
        p_lb32.want_array = true;
        p_lb32.return_mask = false;
        let cb_lb = CrsMosaicCallbacks {
            build_bands: |_: &OpenedCog, _: usize| {
                Ok((BandRequest::MultiBand { bands_1based: vec![1, 2] }, false, false))
            },
            apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
        };
        let (npy32, _) = render_crs_bbox_mosaic(&tiler, &p_lb32, cb_lb).await.unwrap();
        let vals32 = parse_npy_f32(&npy32);
        assert!(
            vals32.iter().all(|&v| (v - 20.0).abs() < 1e-4),
            "f32 LastBandHigh negative sentinel: expected 20.0, got {:?}",
            &vals32[..4]
        );

        // Test 3b: LastBandHigh negative-sentinel absent_as on f64 branch
        let lb_f64 = vec![
            vec!["mem://crs_lb_f64_s1.tif".to_string()],
            vec!["mem://crs_lb_f64_s2.tif".to_string()],
        ];
        let mut p_lb64 = base_params(&lb_f64, bbox, &CrsModel::Geographic);
        p_lb64.fixed_dims = Some((4, 4));
        p_lb64.selection = Some(Selection::LastBandHigh);
        p_lb64.want_array = true;
        p_lb64.return_mask = false;
        let cb_lb64 = CrsMosaicCallbacks {
            build_bands: |_: &OpenedCog, _: usize| {
                Ok((BandRequest::MultiBand { bands_1based: vec![1, 2] }, false, false))
            },
            apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float64,
        };
        let (npy64, _) = render_crs_bbox_mosaic(&tiler, &p_lb64, cb_lb64).await.unwrap();
        let vals64 = parse_npy_f64(&npy64);
        assert!(
            vals64.iter().all(|&v| (v - 20.0).abs() < 1e-4),
            "f64 LastBandHigh negative sentinel: expected 20.0, got {:?}",
            &vals64[..4]
        );

        // Test 4: Lowered SingleBand (`band_1based: 1`, `quality_expr: "b2"`) on 2-band scenes
        let mut p_sb = base_params(&qe_scenes, bbox, &CrsModel::Geographic);
        p_sb.fixed_dims = Some((4, 4));
        p_sb.selection = Some(Selection::QualityHigh);
        p_sb.quality_expr = Some("b2");
        p_sb.has_expr = true;
        p_sb.want_array = true;
        p_sb.return_mask = false;
        let cb_sb = CrsMosaicCallbacks {
            build_bands: |_: &OpenedCog, _: usize| {
                Ok((
                    BandRequest::Single {
                        band_1based: 1,
                        rescale: (0.0, 100.0),
                        colormap: ColormapName::Grayscale,
                    },
                    false,
                    false,
                ))
            },
            apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
        };
        let (npy_sb, _) = render_crs_bbox_mosaic(&tiler, &p_sb, cb_sb).await.unwrap();
        let vals_sb = parse_npy_f32(&npy_sb);
        assert!(
            vals_sb.iter().all(|&v| (v - 20.0).abs() < 1e-4),
            "SingleBand(1) + quality_expr=b2: expected 20.0, got {:?}",
            &vals_sb[..4]
        );

        // Test 5: Multi-asset [Uint16, Float32] scene gates `reads_whole` via full DtypeRule (no int truncation)
        let store2 = MemoryByteStore::new();
        store2.insert(
            "mem://crs_ma_u16_a.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 2.0),
        );
        store2.insert(
            "mem://crs_ma_f32_a.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 1.5),
        );
        store2.insert(
            "mem://crs_ma_u16_b.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Uint16, None, |_, _, _| 1.0),
        );
        store2.insert(
            "mem://crs_ma_f32_b.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 2.0),
        );
        // Multi-asset LastBandHigh where asset 0 has no nodata and last asset has nodata=-9999.0
        store2.insert(
            "mem://crs_ma_lb_v1.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 10.0),
        );
        store2.insert(
            "mem://crs_ma_lb_s1.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |_, _, _| -9999.0),
        );
        store2.insert(
            "mem://crs_ma_lb_v2.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| 20.0),
        );
        store2.insert(
            "mem://crs_ma_lb_s2.tif",
            make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, Some(-9999.0), |_, _, _| -5.0),
        );
        let tiler2 = TilerContext::new(store2, 4 * 1024 * 1024);

        let ma_mean_scenes = vec![
            vec!["mem://crs_ma_u16_a.tif".to_string(), "mem://crs_ma_f32_a.tif".to_string()],
            vec!["mem://crs_ma_u16_b.tif".to_string(), "mem://crs_ma_f32_b.tif".to_string()],
        ];
        let mut p_ma = base_params(&ma_mean_scenes, bbox, &CrsModel::Geographic);
        p_ma.fixed_dims = Some((4, 4));
        p_ma.selection = Some(Selection::Mean);
        p_ma.want_array = true;
        p_ma.return_mask = false;
        let cb_ma = CrsMosaicCallbacks {
            build_bands: |cog: &OpenedCog, _: usize| {
                // Intentionally compute `whole` from `cogs[0]` (Uint16 -> true) to prove
                // `render_crs_bbox_mosaic` gates it with the full scene `DtypeRule`!
                let whole = cog.index.full_res().sample_type.storable_range().is_some();
                Ok((BandRequest::MultiBand { bands_1based: vec![1, 2] }, false, whole))
            },
            apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
        };
        let (npy_ma, _) = render_crs_bbox_mosaic(&tiler2, &p_ma, cb_ma).await.unwrap();
        let vals_ma = parse_npy_f32(&npy_ma);
        assert_eq!(vals_ma.len(), 2 * 16);
        assert!(
            vals_ma[..16].iter().all(|&v| (v - 1.5).abs() < 1e-4),
            "multi-asset band 1 mean: expected 1.5, got {:?}",
            &vals_ma[..4]
        );
        assert!(
            vals_ma[16..].iter().all(|&v| (v - 1.75).abs() < 1e-4),
            "multi-asset band 2 mean: expected 1.75, got {:?}",
            &vals_ma[16..20]
        );

        let ma_lb_scenes = vec![
            vec!["mem://crs_ma_lb_v1.tif".to_string(), "mem://crs_ma_lb_s1.tif".to_string()],
            vec!["mem://crs_ma_lb_v2.tif".to_string(), "mem://crs_ma_lb_s2.tif".to_string()],
        ];
        let mut p_malb = base_params(&ma_lb_scenes, bbox, &CrsModel::Geographic);
        p_malb.fixed_dims = Some((4, 4));
        p_malb.selection = Some(Selection::LastBandHigh);
        p_malb.want_array = true;
        p_malb.return_mask = false;
        let cb_malb = CrsMosaicCallbacks {
            build_bands: |_: &OpenedCog, _: usize| {
                Ok((BandRequest::MultiBand { bands_1based: vec![1, 2] }, false, false))
            },
            apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
        };
        let (npy_malb, _) = render_crs_bbox_mosaic(&tiler2, &p_malb, cb_malb).await.unwrap();
        let vals_malb = parse_npy_f32(&npy_malb);
        assert!(
            vals_malb.iter().all(|&v| (v - 20.0).abs() < 1e-4),
            "multi-asset LastBandHigh last-asset nodata: expected 20.0, got {:?}",
            &vals_malb[..4]
        );
    }

    #[tokio::test]
    async fn crs_mosaic_bidx_without_expression_scores_selected_band() {
        // bidx=2&quality_expr=b1&pixel_selection=quality_high (no expression -> has_expr=false)
        // Scene 1: (10, 200, 50, 90), Scene 2: (20, 100, 150, 10)
        // Selected band is band 2 (200 vs 100), so `quality_expr=b1` must score 200 vs 100 -> scene 1 (200) wins.
        let store = MemoryByteStore::new();
        let bbox = [0.0, 0.0, 1.0, 1.0];
        store.insert(
            "mem://crs_bidx_s1.tif",
            make_cog(4, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
                [10.0, 200.0, 50.0, 90.0][b]
            }),
        );
        store.insert(
            "mem://crs_bidx_s2.tif",
            make_cog(4, 4, 4, bbox, 4326, SampleType::Float32, None, |b, _, _| {
                [20.0, 100.0, 150.0, 10.0][b]
            }),
        );
        let tiler = TilerContext::new(store, 4 * 1024 * 1024);
        let scenes = vec![
            vec!["mem://crs_bidx_s1.tif".to_string()],
            vec!["mem://crs_bidx_s2.tif".to_string()],
        ];
        let mut p = base_params(&scenes, bbox, &CrsModel::Geographic);
        p.fixed_dims = Some((4, 4));
        p.selection = Some(Selection::QualityHigh);
        p.quality_expr = Some("b1");
        p.has_expr = false;
        p.want_array = true;
        p.return_mask = false;
        let cb = CrsMosaicCallbacks {
            build_bands: |_: &OpenedCog, _: usize| {
                Ok((
                    BandRequest::Single {
                        band_1based: 2,
                        rescale: (0.0, 255.0),
                        colormap: ColormapName::Grayscale,
                    },
                    false,
                    false,
                ))
            },
            apply_unscale: |_: &mut BandRequest, _: &[Arc<OpenedCog>]| {},
            paint_selected: |_: &BandRequest, _: &Selected, _: usize| None,
            resolve_raw_st: |_: &[SampleType]| SampleType::Float32,
        };
        let (npy, _) = render_crs_bbox_mosaic(&tiler, &p, cb).await.unwrap();
        let hdr_len = u16::from_le_bytes([npy[8], npy[9]]) as usize;
        let vals: Vec<f32> = npy[10 + hdr_len..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert!(
            vals.iter().all(|&v| (v - 200.0).abs() < 1e-4),
            "bidx=2&quality_expr=b1 without expression: expected scene 1 (200.0), got {:?}",
            &vals[..4]
        );
    }
}
