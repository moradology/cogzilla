//! Unified CRS-bbox mosaic compositing for non-WebMercator TMS tiles and part/feature images.

use super::planes::apply_exclusion_mask;
use crate::mosaic::fold::{scene_samples, selection_sample_type};
use std::sync::Arc;

use bytes::Bytes;
use cogzilla_io::OpenedCog;
use cogzilla_kernel::pixel_selection::{Fold, Selected, Selection};
use cogzilla_kernel::{ColorFormula, CustomColormapLookup, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
use cogzilla_zonal::{PolygonMask, PolygonMaskCrsExt};

use crate::array_type::ArrayRule;
use crate::array_type::{DtypeRule, SceneRounding};
use crate::bbox::render_bbox_with_request;
use crate::cog::TilerContext;
use crate::encode::encode_rgba_output_colour;
use crate::error::TilerError;
use crate::mosaic::fold::{
    FirstCanvas, add_f32_le_bytes_to_fold, decode_f64_or_f32_samples,
    feed_f64_or_widened_f32_to_fold, rgba_is_all_opaque, rgba_is_grey, scene_absent_f64,
    style_is_full_identity_bands,
};
use crate::mosaic::loader::headers::MosaicHeaders;
use crate::mosaic::render_ops::scene_data_bands_and_dtype;
use crate::mosaic::value_bands;
use crate::ortho::OrthoOptions;
use crate::output::select::data_band_count;
use crate::plan::RenderStyle;
use crate::plan::dims::{apply_unscale_cogs, has_embedded_palette, reads_whole_numbers};
use crate::style::Paint;
use crate::style::resolve::{StyleInputs, build_render_style};

use super::encoding::{
    GEOTIFF_CONTENT_TYPE, MapAfterFormula, encode_picture, npy_array, one_grey_band,
    rgba_to_npy_u8,
};
use super::warp_math::{
    FoldMemory, MAX_PART_SIDE, PartSize, create_fold, part_dims, warped_resolution_crs,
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
    pub custom_lut: Option<&'a CustomColormapLookup>,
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
    /// The request's styling, from which each scene's [`RenderStyle`] is built.
    pub style: StyleInputs<'a>,
    /// A dtype the request fixed for the raw `.npy` / `.tif` output.
    pub output_dtype: Option<SampleType>,
    /// What types the raw output from the types read, when the request did not fix one.
    pub array_rule: Option<ArrayRule>,
    /// The band math the array rule types, when it differs from `style.expr_raw`.
    pub array_expr: Option<&'a str>,
}

impl CrsMosaicParams<'_> {
    /// The raw `.npy` / `.tif` output [`SampleType`] from the first scene's sample types.
    fn raw_sample_type(&self, raw_reads: &[SampleType]) -> SampleType {
        self.output_dtype
            .or_else(|| self.selection.and_then(selection_sample_type))
            .or_else(|| {
                self.array_rule
                    .as_ref()
                    .and_then(|rule| rule.kind(raw_reads, self.array_expr))
            })
            .unwrap_or(SampleType::Float32)
    }
}

enum MosaicAcc {
    Unstarted,
    Rgba(FirstCanvas),
    FoldF32 {
        fold: Fold,
        paint_bands: Option<Box<RenderStyle>>,
        count: usize,
        widen_on_wide: bool,
    },
    FoldF64 {
        fold: Fold<f64>,
        count: usize,
    },
}

impl MosaicAcc {
    fn widen_if_needed<S: crate::block_store::CogBlockStore>(
        &mut self,
        wide_in: bool,
        scenes: usize,
        px: usize,
        tiler: &TilerContext<S>,
        fold_lease: &mut cogzilla_rt::WorkingMemoryLease,
    ) -> Result<(), TilerError> {
        if !wide_in
            || !matches!(
                self,
                Self::FoldF32 {
                    widen_on_wide: true,
                    ..
                }
            )
        {
            return Ok(());
        }
        let Self::FoldF32 {
            fold: narrow,
            count,
            ..
        } = std::mem::replace(self, Self::Unstarted)
        else {
            unreachable!()
        };
        let mut wide_lease = tiler.working_mem.try_acquire(0)?;
        let mut wide = create_fold::<f64>(
            Selection::First,
            None,
            scenes,
            count,
            count,
            px,
            false,
            &mut FoldMemory::for_context(tiler.working_mem_configured, &mut wide_lease),
        )?;
        if let Some(selected) = narrow.finish() {
            // A first-valid fold only needs the values already set.
            wide.add(selected.values.into_iter().map(f64::from), false);
        }
        *fold_lease = wide_lease;
        *self = Self::FoldF64 { fold: wide, count };
        Ok(())
    }
}

/// Composite scenes over `bbox` in `dst_crs` into PNG/JPEG/WebP/NPY/GeoTIFF bytes.
pub async fn render_crs_bbox_mosaic<S: crate::block_store::CogBlockStore>(
    tiler: &TilerContext<S>,
    p: &CrsMosaicParams<'_>,
) -> Result<(Bytes, &'static str), TilerError> {
    let formula = p
        .color_formula
        .map(ColorFormula::parse)
        .transpose()
        .map_err(|e| TilerError::BadRequest(e.to_string()))?;
    let (mut width, mut height) = p.fixed_dims.unwrap_or((0, 0));
    let mut acc = MosaicAcc::Unstarted;
    let mut fold_lease = tiler.working_mem.try_acquire(0)?;
    let visual_array = p.colormap_explicit || formula.is_some() || p.has_rescale;
    let mut map_after: Option<MapAfterFormula> = None;
    let mut terrain_fill = None;
    let mut one_grey = false;
    let mut headers = MosaicHeaders::default();
    let mut raw_read_rules: Vec<DtypeRule> = Vec::new();

    let probe = crate::work::current_cancel_probe();
    for (n, scene) in p.scenes.iter().enumerate() {
        probe.check()?;
        let mut cogs = Vec::with_capacity(scene.len());
        for href in scene {
            cogs.push(headers.open(tiler, href, p.nodata).await?);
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
        super::warp_math::validate_asset_as_band(
            p.asset_as_band,
            usize::from(full.samples_per_pixel),
        )?;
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
        }
        let default_bands = if cogs.len() > 1 {
            cogs.len() as u16
        } else {
            data_band_count(full)
        };
        let mut bands = build_render_style(&p.style, default_bands, full.sample_type)?;
        bands.ensure_raster()?;
        let has_palette = has_embedded_palette(
            p.style.has_custom_colormap,
            p.style.colormap_explicit,
            p.style.has_any_rescale,
            &cogs[0],
            &bands,
        );
        let reads_whole = reads_whole_numbers(p.style.unscale, &bands, full.sample_type);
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
            terrain_fill = bands.terrain_nodata_fill();
            map_after = taken;
            one_grey = !p.colormap_explicit
                && (one_grey_band(&bands) || p.selection == Some(Selection::Count))
                && !has_palette;
        }
        bands.drop_terrain_nodata_height();
        let gk = &cogs[0].index.geo_keys;
        let same_crs = match p.dst_epsg {
            4326 => matches!(crs, Some(CrsModel::WGS84)),
            3857 => matches!(crs, Some(CrsModel::WEB_MERCATOR)),
            epsg => gk.projected_cs_type == Some(epsg) || gk.geographic_type == Some(epsg),
        };
        let resample = if same_crs { p.resampling } else { p.reproject };
        let default_ortho = OrthoOptions::default();
        let make_req = |req_bands, format| crate::bbox::BboxRenderRequest {
            bbox: p.bbox,
            dst_crs: p.dst_crs,
            native_preview: false,
            width: width as u32,
            height: height as u32,
            poly_mask: p.mask,
            style: req_bands,
            resample,
            format,
            nodata_override: None,
            custom_lut: p.custom_lut,
            color_formula: None,
            return_mask: true,
            unscale: p.unscale,
            ortho: &default_ortho,
        };
        let (data_bands, _) = scene_data_bands_and_dtype(&cogs);
        let needs_raw_score = |m: Selection| {
            p.has_expr
                && m.accepts_quality_expr()
                && data_bands >= 1
                && !style_is_full_identity_bands(&bands, data_bands)
        };
        if matches!(acc, MosaicAcc::Unstarted) {
            let exact =
                formula.is_some() && one_grey_band(&bands) && (map_after.is_some() || one_grey);
            let raw_values = if p.tiff_raw_values {
                ((p.want_array && !visual_array) || (p.tiff && !p.has_algorithm))
                    && !matches!(bands, RenderStyle::Terrain { .. })
            } else {
                p.want_array
                    && !visual_array
                    && !matches!(bands, RenderStyle::Terrain { .. })
                    && !matches!(bands, RenderStyle::Dem { algorithm, .. } if algorithm.is_colorized_rgba())
            };
            acc = if let Some(method) = p
                .selection
                .or((exact || raw_values).then_some(Selection::First))
            {
                let count = value_bands(&bands);
                let score_count = if needs_raw_score(method) {
                    usize::from(data_bands)
                } else {
                    count
                };
                let can_use_f64 = raw_values
                    && crate::exact_f64::select_exact_f64_bands(
                        &bands,
                        None,
                        OutputFormat::NpyF64,
                        resample,
                        p.unscale,
                        false,
                    )
                    .is_some();
                // First can switch precision on demand, using only scenes that
                // can still contribute a value.
                let widen_on_wide = can_use_f64 && method == Selection::First;
                if can_use_f64 && !widen_on_wide {
                    let hrefs = p.scenes[1..].iter().flatten().cloned().collect();
                    headers = MosaicHeaders::scan(tiler, hrefs, &cogs, true).await;
                }
                if headers.needs_f64() || (widen_on_wide && scene_dtype_rule.has_wide_input()) {
                    let fold = create_fold::<f64>(
                        method,
                        p.quality_expr,
                        p.scenes.len(),
                        count,
                        score_count,
                        width * height,
                        false,
                        &mut FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease),
                    )?;
                    MosaicAcc::FoldF64 { fold, count }
                } else {
                    let paint_bands = if raw_values {
                        None
                    } else {
                        if Paint::rgba_for(
                            &bands,
                            &Selected {
                                bands: 0,
                                values: Vec::new(),
                            },
                            0,
                        )
                        .is_none()
                        {
                            return Err(TilerError::BadRequest(
                                "pixel_selection other than 'first' cannot be used with a terrain encoding".into(),
                            ));
                        }
                        Some(Box::new(bands.clone()))
                    };
                    let fold = create_fold(
                        method,
                        p.quality_expr,
                        p.scenes.len(),
                        count,
                        score_count,
                        width * height,
                        false,
                        &mut FoldMemory::for_context(tiler.working_mem_configured, &mut fold_lease),
                    )?;
                    MosaicAcc::FoldF32 {
                        fold,
                        paint_bands,
                        count,
                        widen_on_wide,
                    }
                }
            } else {
                MosaicAcc::Rgba(FirstCanvas::rgba(width * height))
            };
        }
        acc.widen_if_needed(
            scene_dtype_rule.has_wide_input(),
            p.scenes.len(),
            width * height,
            tiler,
            &mut fold_lease,
        )?;
        if let MosaicAcc::Rgba(first_acc) = &mut acc {
            if p.unscale {
                apply_unscale_cogs(&mut bands, &cogs, None);
            }
            let rgba =
                render_bbox_with_request(tiler, &cogs, &make_req(&bands, OutputFormat::RawRgba))
                    .await?;
            probe.check()?;
            if !first_acc.push_rgba(&rgba) {
                return Err(TilerError::BadRequest(
                    "unexpected image size from the renderer".into(),
                ));
            }
            if first_acc.is_complete() {
                break;
            }
            continue;
        }
        let (method, expected_count, expected_score_bands) = match &acc {
            MosaicAcc::FoldF64 { fold, count } => (fold.method(), *count, fold.score_bands()),
            MosaicAcc::FoldF32 { fold, count, .. } => (fold.method(), *count, fold.score_bands()),
            MosaicAcc::Rgba(_) | MosaicAcc::Unstarted => unreachable!(),
        };
        let raw_score = needs_raw_score(method);
        if value_bands(&bands) != expected_count
            || (raw_score && usize::from(data_bands) != expected_score_bands)
        {
            continue;
        }
        let absent = scene_absent_f64(p.nodata, cogs.last().unwrap_or(&cogs[0]));
        let kind = scene_dtype_rule.resolve();
        let round = kind.and_then(|k| SceneRounding::of(reads_whole, k, resample));
        // The score bands are the bands as read, which round whatever `bands` is.
        let score_round = kind.and_then(|k| {
            SceneRounding::of(!p.unscale && scene_dtype_rule.is_all_integer(), k, resample)
        });
        match &mut acc {
            MosaicAcc::FoldF64 { fold, .. } => {
                let format = if method == Selection::First && !scene_dtype_rule.has_wide_input() {
                    OutputFormat::RawF32
                } else {
                    OutputFormat::RawF64
                };
                let values =
                    render_bbox_with_request(tiler, &cogs, &make_req(&bands, format)).await?;
                let score_vals = if raw_score {
                    let raw_bands = RenderStyle::MultiBand {
                        bands_1based: (1..=data_bands).collect(),
                    };
                    let score_bytes = render_bbox_with_request(
                        tiler,
                        &cogs,
                        &make_req(&raw_bands, OutputFormat::RawF64),
                    )
                    .await?;
                    let Some(sv) = decode_f64_or_f32_samples(
                        &score_bytes,
                        expected_score_bands * width * height,
                        score_round,
                    ) else {
                        continue;
                    };
                    Some(sv)
                } else {
                    None
                };
                probe.check()?;
                if feed_f64_or_widened_f32_to_fold(
                    fold,
                    &values,
                    expected_count * width * height,
                    round,
                    score_vals.as_deref(),
                    reads_whole,
                    absent,
                ) {
                    break;
                }
            }
            MosaicAcc::FoldF32 { fold, .. } => {
                let values =
                    render_bbox_with_request(tiler, &cogs, &make_req(&bands, OutputFormat::RawF32))
                        .await?;
                if values.len() != expected_count * width * height * 4 {
                    continue;
                }
                let score_vals = if raw_score {
                    let raw_bands = RenderStyle::MultiBand {
                        bands_1based: (1..=data_bands).collect(),
                    };
                    let score_bytes = render_bbox_with_request(
                        tiler,
                        &cogs,
                        &make_req(&raw_bands, OutputFormat::RawF32),
                    )
                    .await?;
                    if score_bytes.len() != expected_score_bands * width * height * 4 {
                        continue;
                    }
                    Some(
                        score_bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| {
                                let v = f32::from_le_bytes(c);
                                score_round.map_or(v, |r| r.apply_to(v))
                            })
                            .collect::<Vec<f32>>(),
                    )
                } else {
                    None
                };
                probe.check()?;
                if method.by_last_band() {
                    fold.add_last_band(
                        scene_samples(&values, round),
                        reads_whole,
                        absent as f32,
                        None,
                    );
                    continue;
                }
                add_f32_le_bytes_to_fold(
                    fold,
                    &values,
                    round,
                    score_vals.as_deref(),
                    reads_whole,
                    &mut Vec::new(),
                );
                if fold.is_done() {
                    break;
                }
            }
            MosaicAcc::Rgba(_) | MosaicAcc::Unstarted => unreachable!(),
        }
    }

    enum CrsMosaicStaged {
        Npy(Bytes),
        Rgba { canvas: Vec<u8>, grey: bool },
    }

    let raw_reads: Vec<SampleType> = raw_read_rules
        .into_iter()
        .filter_map(DtypeRule::resolve)
        .collect();
    let count_mask = p
        .mask
        .filter(|_| p.selection == Some(Selection::Count))
        .map(|mask| mask.rasterize_all_touched_in_crs(width, height, p.bbox, p.dst_crs));
    let staged: CrsMosaicStaged = (|| {
        let mut canvas = match acc {
            MosaicAcc::FoldF64 { fold, count } => {
                let raw_st = p.raw_sample_type(&raw_reads);
                let (mut vals, bands, st) = match fold.finish() {
                    Some(selected) => (selected.values, selected.bands, raw_st),
                    None => (
                        vec![f64::NAN; count.saturating_mul(width).saturating_mul(height)],
                        count,
                        if p.tiff_raw_values {
                            raw_st
                        } else {
                            SampleType::Float32
                        },
                    ),
                };
                if let Some(inside) = &count_mask {
                    apply_exclusion_mask(&mut vals, inside, f64::NAN);
                }
                let npy = cogzilla_kernel::encode_npy_typed_f64(
                    &vals,
                    bands,
                    height,
                    width,
                    st,
                    None,
                    p.return_mask,
                );
                return CrsMosaicStaged::Npy(npy);
            }
            MosaicAcc::FoldF32 {
                fold,
                paint_bands,
                count,
                ..
            } => {
                let mut selected = fold.finish();
                if let (Some(s), Some(inside)) = (&mut selected, &count_mask) {
                    apply_exclusion_mask(&mut s.values, inside, f32::NAN);
                }
                if (p.want_array && !visual_array)
                    || (p.tiff_raw_values && p.tiff && !p.has_algorithm)
                {
                    let raw_st = p.raw_sample_type(&raw_reads);
                    let (vals, bands, st) = match selected {
                        Some(s) => (s.values, s.bands, raw_st),
                        None => (
                            vec![f32::NAN; count.saturating_mul(width).saturating_mul(height)],
                            count,
                            if p.tiff_raw_values {
                                raw_st
                            } else {
                                SampleType::Float32
                            },
                        ),
                    };
                    let npy = npy_array(&vals, bands, width, height, st, p.return_mask, None);
                    return CrsMosaicStaged::Npy(npy);
                }
                selected
                    .and_then(|s| {
                        paint_bands
                            .as_deref()
                            .and_then(|pb| Paint::rgba_for(pb, &s, width * height))
                    })
                    .unwrap_or_else(|| vec![0u8; width * height * 4])
            }
            MosaicAcc::Rgba(first_acc) => first_acc.into_rgba().0,
            MosaicAcc::Unstarted => vec![0u8; width * height * 4],
        };
        let is_grey = |buf: &[u8]| one_grey && rgba_is_grey(buf);
        match (&map_after, formula) {
            (Some(map_after), _) => map_after.colour(&mut canvas),
            (None, Some(formula)) => {
                let grey = is_grey(&canvas);
                formula.apply_rgba(
                    canvas.as_chunks_mut::<4>().0,
                    cogzilla_kernel::color_formula::Transparent::Skip,
                );
                if grey {
                    canvas
                        .chunks_exact_mut(4)
                        .for_each(|px| (px[1], px[2]) = (px[0], px[0]));
                }
            }
            (None, None) => {}
        }
        if let Some(fill) = terrain_fill {
            crate::encode::fill_clear_pixels(&mut canvas, fill);
        }
        let grey = is_grey(&canvas);
        if p.want_array {
            return CrsMosaicStaged::Npy(rgba_to_npy_u8(
                &canvas,
                width,
                height,
                grey,
                p.return_mask,
            ));
        }
        CrsMosaicStaged::Rgba { canvas, grey }
    })();

    // Single finalization exit point (#3435).
    let grid = crate::output::finalize::FinalGrid {
        width: width as u32,
        height: height as u32,
        bbox: p.bbox,
        epsg: p.dst_epsg,
        return_mask: p.return_mask,
        tiff_options: p.geotiff_opts,
    };
    match staged {
        CrsMosaicStaged::Npy(npy) => {
            if p.tiff {
                crate::output::finalize::finalize_staged(
                    crate::output::finalize::StagedInput::Npy {
                        bytes: npy,
                        width: width as u32,
                        height: height as u32,
                    },
                    crate::output::finalize::FinalDestination::GeoTiff { grid, nodata: None },
                )
            } else {
                Ok((npy, "application/x-binary"))
            }
        }
        CrsMosaicStaged::Rgba { canvas, grey } => {
            let asked = p
                .format
                .map(|(f, ct)| (f, if p.explicit_jpg { "image/jpg" } else { ct }));
            if matches!(asked, Some((_, GEOTIFF_CONTENT_TYPE))) {
                return crate::output::finalize::finalize_staged(
                    crate::output::finalize::StagedInput::Rgba8 {
                        bytes: Bytes::from(canvas),
                        width: width as u32,
                        height: height as u32,
                    },
                    crate::output::finalize::FinalDestination::GeoTiff { grid, nodata: None },
                );
            }
            if p.tiff_raw_values || grey {
                encode_picture(
                    canvas,
                    width,
                    height,
                    crate::encode::EncodePictureOptions {
                        two_band: false,
                        formula: None,
                        asked,
                        jpeg_quality: p.jpeg_quality,
                        return_mask: p.return_mask,
                        grey,
                    },
                )
            } else {
                let (fmt, ct) = match asked {
                    Some(pair) => pair,
                    None => {
                        let opaque = rgba_is_all_opaque(&canvas);
                        if opaque {
                            (
                                OutputFormat::Jpeg {
                                    quality: p.jpeg_quality,
                                },
                                "image/jpeg",
                            )
                        } else {
                            (OutputFormat::Png, "image/png")
                        }
                    }
                };
                Ok((
                    encode_rgba_output_colour(width, height, &canvas, fmt, p.return_mask),
                    ct,
                ))
            }
        }
    }
}

/// Open the COGs of the first scene with `nodata` applied, and report whether any has an alpha
/// band or a single-asset non-1/3 band count that the renderer should handle.
pub async fn open_first_scene_cogs<S: crate::block_store::CogBlockStore>(
    tiler: &TilerContext<S>,
    hrefs: &[String],
    nodata: Option<f64>,
) -> Result<(Vec<Arc<OpenedCog>>, bool), TilerError> {
    let mut first = Vec::with_capacity(hrefs.len());
    let probe = crate::work::current_cancel_probe();
    for href in hrefs {
        probe.check()?;
        first.push(
            tiler
                .open_cog(href)
                .await
                .map(|c| tiler.with_nodata(&c, nodata))?,
        );
    }
    let alpha = first
        .iter()
        .any(|cog| !cog.index.full_res().extra_samples.is_empty())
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
        res = res.min(own.ok_or_else(|| {
            TilerError::BadRequest("cannot place the first item in WGS84".into())
        })?);
    }
    let (w, h) = super::warp_math::part_dims(size, bbox, res);
    if w > u64::from(super::warp_math::MAX_PART_SIDE)
        || h > u64::from(super::warp_math::MAX_PART_SIDE)
    {
        return Err(TilerError::BadRequest(format!(
            "the image would be {w}x{h} pixels; the limit is {} per side (pass max_size, or width and height)",
            super::warp_math::MAX_PART_SIDE
        )));
    }
    Ok((w, h))
}

#[cfg(test)]
mod tests;
