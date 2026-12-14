//! Thin HTTP vector handlers across `/cog`, `/stac`, and `/zarr` (#734, #788),
//! delegating planning and extraction to [`cogzilla_tiler::contours`].

use std::sync::Arc;

use bytes::Bytes;
use cogzilla_tiler::OpenedCog;
#[cfg(test)]
use cogzilla_tiler::contours::{PixelCenterContourRequest, encode_pixel_center_contours};
use cogzilla_tiler::contours::{
    decode_scalar_f32_vec, encode_pixel_center_contours_values, extract_cog_contours,
    extract_cog_vector_tile, resolve_contour_wgs_and_dst_bbox, resolve_contours_route_format,
};
use cogzilla_tiler::vector::{
    ContourExtractSpec, DEFAULT_CONTOUR_MAX_SIZE, ScalarGridValues, VectorExtractMode,
    VectorTileFormat,
};
use cogzilla_tiler::{CrsModel, TileCoord};
use cogzilla_tiler::{OutputFormat, ResampleMode};

use crate::engine::{RenderStyle, TileEngine};
use cogzilla_tiler::TilerError;

use crate::http::band_request::{
    BboxDimsQuery, apply_unscale_cogs, resolve_bbox_query_dims_with_ortho,
};
use crate::http::format::{data_band_count, widest_sample_type};
use crate::http::ogc::build_style_for_output;
use crate::http::parsing::resolve_input_bbox;
use crate::http::query::ParsedQuery;
use crate::http::request_helpers::open_query_urls;

pub(super) use cogzilla_tiler::contours::{
    VectorTilePlan, build_vector_tile_plan, encode_vector_tile_bytes,
};

fn contour_spec_from_query(pq: &ParsedQuery) -> Result<ContourExtractSpec, TilerError> {
    if let Some(msg) = pq.algorithm_error.as_deref() {
        return Err(TilerError::BadRequest(msg.to_string()));
    }
    ContourExtractSpec::from_opts(
        pq.contour_increment_f64,
        pq.contour_minz_f64,
        pq.contour_maxz_f64,
    )
}

fn vector_resample(pq: &ParsedQuery, mode: VectorExtractMode) -> ResampleMode {
    if pq
        .keys
        .iter()
        .any(|k| matches!(k.as_str(), "resample" | "resampling"))
    {
        pq.resample
    } else if mode == VectorExtractMode::Polygonize {
        ResampleMode::Nearest
    } else {
        ResampleMode::Bilinear
    }
}

fn parse_contours_request(
    pq: &ParsedQuery,
) -> Result<(VectorExtractMode, VectorTileFormat, ContourExtractSpec), TilerError> {
    Ok((
        VectorExtractMode::from_contours_route_algorithm(pq.algorithm.as_deref())?,
        resolve_contours_route_format(pq.format_param.as_deref())?,
        contour_spec_from_query(pq)?,
    ))
}

fn resolve_contour_bbox_dims(
    engine: &TileEngine,
    primary_cog: &OpenedCog,
    pq: &ParsedQuery,
) -> Result<([f64; 4], CrsModel, u32, u32), TilerError> {
    let ortho = pq.ortho_options();
    let ds_wgs =
        cogzilla_tiler::ortho::cog_wgs84_bounds_with_ortho(&engine.tiler, primary_cog, &ortho)?;
    let (dst_crs, dst_epsg) = pq
        .dst_crs
        .clone()
        .or_else(|| pq.bounds_crs.clone())
        .unwrap_or((CrsModel::WGS84, 4326));
    let max_dim = if pq.max_size_zero {
        4096
    } else if pq.keys.iter().any(|k| k == "max_size") {
        pq.max_size.clamp(2, 4096)
    } else {
        DEFAULT_CONTOUR_MAX_SIZE
    };
    let in_crs_pair = pq
        .bbox_crs
        .as_ref()
        .map(|(c, e)| (c, *e))
        .or_else(|| pq.coord_crs.as_ref().zip(pq.coord_crs_epsg));
    let resolved_raw = pq
        .bbox_param
        .map(|raw| resolve_input_bbox(raw, in_crs_pair.map(|(c, _)| c)))
        .transpose()?;
    let (wgs_bbox, dst_bbox) =
        resolve_contour_wgs_and_dst_bbox(ds_wgs, resolved_raw, in_crs_pair, &dst_crs, dst_epsg)?;
    let (raw_w, raw_h) = resolve_bbox_query_dims_with_ortho(
        engine,
        primary_cog,
        &BboxDimsQuery {
            dst_crs: &dst_crs,
            wgs_bbox,
            dst_bbox,
            max_dim,
            q_w: pq.width,
            q_h: pq.height,
            ortho: &ortho,
        },
    );
    if pq.width.is_some_and(|x| x < 2) || pq.height.is_some_and(|y| y < 2) {
        return Err(TilerError::BadRequest(
            "contour grid width and height must be >= 2".into(),
        ));
    }
    Ok((
        dst_bbox,
        dst_crs,
        raw_w.clamp(2, 4096),
        raw_h.clamp(2, 4096),
    ))
}

pub(in crate::http) fn scalar_band_request_for_contours(
    pq: &ParsedQuery,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
) -> Result<RenderStyle, TilerError> {
    let db = if cogs.len() > 1 {
        cogs.len() as u16
    } else {
        data_band_count(cogs[0].index.full_res())
    };
    let mut pq_scalar = pq.clone();
    pq_scalar.algorithm = None;
    let mut style = build_style_for_output(
        &pq_scalar,
        db,
        widest_sample_type(cogs),
        OutputFormat::RawF32,
        "application/octet-stream",
    )?;
    if pq.unscale {
        apply_unscale_cogs(&mut style, cogs, slot_bands);
    }
    style.ensure_raster()?;
    match &style {
        RenderStyle::SingleBand { .. }
        | RenderStyle::Spectral { .. }
        | RenderStyle::ExprVm { .. } => Ok(style),
        other => Err(TilerError::BadRequest(format!(
            "vector extraction requires a single elevation/class band or scalar expression (got {other:?}; pass ?bidx=1 or ?expression=)"
        ))),
    }
}

fn resolve_vector_tile_size(
    pq: &ParsedQuery,
    tms: &str,
    tms_def: &cogzilla_tiler::TmsDef,
    z: u8,
    scale_opt: Option<u32>,
) -> Result<u32, TilerError> {
    let max_ts = crate::config::Config::global().max_tilesize;
    let base_tile_size = if tms == "WebMercatorQuad" {
        256
    } else {
        tms_def
            .matrix(z)
            .map(|m| m.tile_width.clamp(64, max_ts))
            .unwrap_or(256)
    };
    match scale_opt {
        Some(sc) if (1..=4).contains(&sc) => {
            let sz = sc.saturating_mul(base_tile_size);
            if sz > max_ts {
                return Err(TilerError::BadRequest(format!(
                    "scaled tile size {sz} exceeds maximum ({max_ts}) for {tms}"
                )));
            }
            Ok(sz)
        }
        Some(other) => Err(TilerError::BadRequest(format!(
            "invalid tile scale @{other}x (expected 1..=4)"
        ))),
        None => Ok(if pq.has_explicit_tile_size() {
            pq.tile_size
        } else {
            base_tile_size
        }),
    }
}

fn plan_vector_tile_from_query(
    pq: &ParsedQuery,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(VectorTilePlan, CrsModel, CrsModel), TilerError> {
    let mode = VectorExtractMode::from_tile_algorithm(pq.algorithm.as_deref())?;
    let spec = contour_spec_from_query(pq)?;
    let tms_def = cogzilla_tiler::lookup_tms(tms)
        .ok_or_else(|| TilerError::NotFound(format!("unknown TileMatrixSet '{tms}'")))?;
    let base_ts = resolve_vector_tile_size(pq, tms, tms_def, coord.z, scale_opt)?;
    let plan = build_vector_tile_plan(
        tms_def,
        tms,
        coord,
        base_ts,
        pq.algorithm.as_deref(),
        spec,
        vector_resample(pq, mode),
        pq.keys.iter().any(|k| k == "buffer"),
        pq.buffer,
        fmt,
    )?;
    let tms_crs = tms_def.crs_model()?;
    let dst_crs = pq
        .dst_crs
        .as_ref()
        .map(|(c, _)| c.clone())
        .unwrap_or(CrsModel::WGS84);
    Ok((plan, tms_crs, dst_crs))
}

struct StacContourCogs {
    cogs: Vec<Arc<OpenedCog>>,
    slot_bands: Option<Vec<u16>>,
    pq: ParsedQuery,
    slot_epochs: Vec<usize>,
    referenced_epochs: Vec<usize>,
    footprint_mode: crate::stac::EpochFootprintMode,
}

async fn resolve_stac_contour_cogs(
    engine: &TileEngine,
    items: &[Arc<crate::stac::StacItem>],
    pq: &ParsedQuery,
) -> Result<StacContourCogs, TilerError> {
    let mut pq_stac = pq.clone();
    let expanded = super::stac::helpers::resolve_stac_epochs_for_render_items(
        engine,
        items.to_vec(),
        &mut pq_stac,
        super::stac::StacRouteMode::Stac,
        true,
    )
    .await?;
    let cogs: Vec<Arc<OpenedCog>> = expanded
        .assets
        .into_iter()
        .map(|a| match a {
            crate::stac::StacRasterAsset::Cog(c) => Ok(c),
            crate::stac::StacRasterAsset::Zarr(_) => Err(TilerError::BadRequest(
                "this operation requires COG/GeoTIFF assets; found a Zarr asset".into(),
            )),
        })
        .collect::<Result<_, _>>()?;
    Ok(StacContourCogs {
        cogs,
        slot_bands: expanded.slot_bands,
        pq: pq_stac,
        slot_epochs: expanded.slot_epochs,
        referenced_epochs: expanded.referenced_epochs,
        footprint_mode: expanded.footprint_mode,
    })
}

#[derive(Debug, Clone, Copy)]
struct ScalarGridSpec<'a> {
    bbox: [f64; 4],
    crs: &'a CrsModel,
    w: u32,
    h: u32,
    resample: ResampleMode,
    ortho: &'a cogzilla_tiler::ortho::OrthoOptions,
    label: &'a str,
}

async fn render_stac_scalar_grid(
    engine: &TileEngine,
    stac: &StacContourCogs,
    spec: &ScalarGridSpec<'_>,
) -> Result<ScalarGridValues, TilerError> {
    let ScalarGridSpec {
        bbox,
        crs,
        w,
        h,
        resample,
        ortho,
        label,
    } = *spec;
    let bands = scalar_band_request_for_contours(&stac.pq, &stac.cogs, stac.slot_bands.as_deref())?;
    if stac.cogs.len() == 1
        && let RenderStyle::SingleBand { band_1based, .. } = &bands
        && stac.cogs[0].index.full_res().sample_type.needs_f64()
    {
        let phys_band = stac
            .slot_bands
            .as_deref()
            .and_then(|sb| sb.get(usize::from(*band_1based).saturating_sub(1)).copied())
            .unwrap_or(*band_1based);
        let raw = cogzilla_tiler::bbox::render_exact_f64_array_with_ortho(
            &engine.tiler,
            &stac.cogs[0],
            &cogzilla_tiler::bbox::ExactF64RenderRequest {
                bbox,
                dst_crs: crs,
                native_preview: false,
                width: w,
                height: h,
                poly_mask: None,
                bands_1based: &[phys_band],
                resample,
                nodata_override: None,
                unscale: stac.pq.unscale,
                out_kind: cogzilla_tiler::SampleType::Float64,
                return_mask: false,
                as_raw_f64: true,
                allow_empty: true,
                ortho,
            },
        )
        .await?;
        let expected_len = (w as usize).saturating_mul(h as usize);
        if raw.len() != expected_len * 8 {
            return Err(TilerError::BadRequest(format!(
                "unexpected {label} f64 byte length {} (expected {})",
                raw.len(),
                expected_len * 8
            )));
        }
        let mut out = Vec::with_capacity(expected_len);
        for &chunk in raw.as_chunks::<8>().0 {
            out.push(f64::from_le_bytes(chunk));
        }
        return Ok(ScalarGridValues::F64(out));
    }
    let raw = cogzilla_tiler::stac::tile_helpers::render_stac_bbox_opt_with_ortho(
        &engine.tiler,
        &stac.cogs,
        stac.slot_bands.as_deref(),
        &cogzilla_tiler::bbox::BboxRenderRequest {
            bbox,
            dst_crs: crs,
            native_preview: false,
            width: w,
            height: h,
            poly_mask: None,
            style: &bands,
            resample,
            format: OutputFormat::RawF32,
            nodata_override: stac.pq.nodata,
            custom_lut: None,
            color_formula: None,
            return_mask: true,
            unscale: stac.pq.unscale,
            ortho,
        },
    )
    .await?;
    decode_scalar_f32_vec(&raw, w, h, label).map(ScalarGridValues::F32)
}

/// `GET /cog/contours`
pub(super) async fn handle_cog_contours(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    let (mode, fmt, spec) = parse_contours_request(pq)?;
    let cogs = open_query_urls(engine, &pq.urls, pq.nodata).await?;
    let (dst_bbox, dst_crs, out_w, out_h) = resolve_contour_bbox_dims(engine, &cogs[0], pq)?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    extract_cog_contours(
        &engine.tiler,
        &cogs,
        dst_bbox,
        &dst_crs,
        out_w,
        out_h,
        &bands,
        vector_resample(pq, mode),
        pq.nodata,
        pq.unscale,
        &pq.ortho_options(),
        mode,
        &spec,
        fmt,
    )
    .await
}

/// `GET /stac/contours`
pub(super) async fn handle_stac_contours(
    engine: &Arc<TileEngine>,
    stac_source: crate::stac::StacSource,
    pq: &ParsedQuery,
) -> Result<(Bytes, &'static str), TilerError> {
    let (mode, fmt, spec) = parse_contours_request(pq)?;
    let items = stac_source.load_epochs(engine).await?;
    let stac = resolve_stac_contour_cogs(engine, &items, pq).await?;
    let (dst_bbox, dst_crs, out_w, out_h) =
        resolve_contour_bbox_dims(engine, &stac.cogs[0], &stac.pq)?;
    let ortho = stac.pq.ortho_options();
    let values = render_stac_scalar_grid(
        engine,
        &stac,
        &ScalarGridSpec {
            bbox: dst_bbox,
            crs: &dst_crs,
            w: out_w,
            h: out_h,
            resample: vector_resample(&stac.pq, mode),
            ortho: &ortho,
            label: "STAC scalar contour",
        },
    )
    .await?;
    encode_pixel_center_contours_values(dst_bbox, &dst_crs, out_w, out_h, values, mode, &spec, fmt)
}

/// `GET /cog/tiles/{tms}/{z}/{x}/{y}.{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
pub(super) async fn handle_cog_vector_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
    source: super::request_helpers::CogSource<'_>,
) -> Result<(Bytes, &'static str), TilerError> {
    let (plan, tms_crs, dst_crs) = plan_vector_tile_from_query(pq, tms, coord, scale_opt, fmt)?;
    let cogs = source
        .open(engine, pq.nodata, pq.nodata_i64, pq.nodata_u64)
        .await?;
    let bands = scalar_band_request_for_contours(pq, &cogs, None)?;
    extract_cog_vector_tile(
        &engine.tiler,
        &cogs,
        tms,
        coord,
        &plan,
        &tms_crs,
        &dst_crs,
        &bands,
        pq.nodata,
        pq.unscale,
        &pq.ortho_options(),
        fmt,
    )
    .await
}

/// `GET /stac/tiles/{tms}/{z}/{x}/{y}.{geojson,mvt,pbf}?algorithm=contours|isobands|polygonize`
pub(super) async fn handle_stac_vector_tile(
    engine: &Arc<TileEngine>,
    pq: &ParsedQuery,
    items: &[Arc<crate::stac::StacItem>],
    tms: &str,
    coord: TileCoord,
    scale_opt: Option<u32>,
    fmt: VectorTileFormat,
) -> Result<(Bytes, &'static str), TilerError> {
    let (plan, tms_crs, dst_crs) = plan_vector_tile_from_query(pq, tms, coord, scale_opt, fmt)?;
    let stac = resolve_stac_contour_cogs(engine, items, pq).await?;
    let ortho = pq.ortho_options();
    let assets: Vec<crate::stac::StacRasterAsset> = stac
        .cogs
        .iter()
        .cloned()
        .map(crate::stac::StacRasterAsset::Cog)
        .collect();
    cogzilla_tiler::stac::route_ops::check_stac_tile_bounds_native(
        &engine.tiler,
        &assets,
        true,
        &stac.slot_epochs,
        &stac.referenced_epochs,
        stac.footprint_mode,
        tms,
        coord,
        plan.intersection_buffer,
        plan.base_ts,
        &ortho,
    )?;
    let values = render_stac_scalar_grid(
        engine,
        &stac,
        &ScalarGridSpec {
            bbox: plan.render_bbox,
            crs: &tms_crs,
            w: plan.sample_w,
            h: plan.sample_h,
            resample: plan.resample,
            ortho: &ortho,
            label: "STAC scalar vector tile",
        },
    )
    .await?;
    encode_vector_tile_bytes(&plan, values, &tms_crs, &dst_crs, fmt)
}

#[cfg(test)]
mod tests;
