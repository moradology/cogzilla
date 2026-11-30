//! Pure STAC expression stacking, band-token substitution, and bbox rendering helpers.

use crate::array_type::ArrayRule;
use crate::error::TilerError;
use crate::stac::item::{rewrite_stac_expr_to, rewrite_stac_expr_with};
use cogzilla_raster::SampleType;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use std::sync::Arc;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use bytes::Bytes;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_io::{CogStore, OpenedCog};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_kernel::{ColorFormula, CustomColormap, OutputFormat, ResampleMode};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_proj::CrsModel;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use cogzilla_zonal::PolygonMask;

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::bbox::{render_crs_bbox_with_ortho, render_native_preview};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::cog::{BandRequest, TilerContext};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::ortho::OrthoOptions;
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::stac::multi_asset::{
    render_mixed_raster_bbox_with_ortho, render_multi_asset_bbox_with_ortho,
};
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
use crate::stac::native_assets::NativeStacAsset;

/// How many times each of `names` came before it in `names`.
pub fn occurrences(names: &[String]) -> Vec<usize> {
    names
        .iter()
        .enumerate()
        .map(|(i, n)| names[..i].iter().filter(|m| *m == n).count())
        .collect()
}

/// `expr` with each band token (`b3`, or `B3` as rio-tiler takes it) replaced by what `to`
/// makes of its number, counted from one; a token `to` has nothing for is left as it is.
pub fn substitute_band_tokens(expr: &str, mut to: impl FnMut(usize) -> Option<String>) -> String {
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 8);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &expr[start..i];
            let replaced = ident
                .strip_prefix(['b', 'B'])
                .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse().ok())
                .and_then(&mut to);
            out.push_str(replaced.as_deref().unwrap_or(ident));
        } else {
            let ch = expr[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// The parts of an expression, `;` apart.
pub fn expression_parts(expr: &str) -> impl Iterator<Item = &str> {
    expr.split(';').map(str::trim).filter(|p| !p.is_empty())
}

/// A request expression over the results of the assets' own band math: each `bK` of it is
/// the Kth result, worked out in brackets.
pub fn compose_over_results(request: &str, results: &[String]) -> Result<String, TilerError> {
    let mut missing = None;
    let composed = substitute_band_tokens(request, |k| match results.get(k.wrapping_sub(1)) {
        Some(part) => Some(format!("({part})")),
        None => {
            missing.get_or_insert(k);
            None
        }
    });
    match missing {
        Some(k) => Err(TilerError::BadRequest(format!(
            "band {k} out of range ({} bands)",
            results.len()
        ))),
        None => Ok(composed),
    }
}

/// Whether `expr` names any of `names` (as `{asset}` or `{asset}_b{k}`), even where the name
/// is spelled as its band would be (an asset named `b2`).
pub fn names_in_expression(expr: &str, names: &[String]) -> bool {
    let found = std::cell::Cell::new(false);
    let _ = rewrite_stac_expr_to(expr, names, |asset, _, _| {
        found.set(true);
        Ok(asset)
    });
    found.get()
}

/// Output of [`expand_stac_asset_bidx_plan`] describing how to update query state and expand slots.
pub struct StacAssetExpansionPlan {
    pub expr_raw: Option<String>,
    pub clear_asset_exprs: bool,
    pub clear_asset_bidx: bool,
    pub clear_bidx: bool,
    pub override_bidx: Option<Vec<u16>>,
    pub band_math_type: Option<SampleType>,
    /// If `Some`, each `(asset_idx, band_1based)` produces one expanded slot.
    pub expanded_slots: Option<Vec<(usize, u16)>>,
}

/// Pure planning core for STAC asset stacking, per-asset `|bidx=`/`|expression=` folding,
/// and request expression rewriting.
#[allow(clippy::too_many_arguments)]
pub fn expand_stac_asset_bidx_plan(
    names: &[String],
    band_counts: &[u16],
    sample_types: &[SampleType],
    options: &[(Option<String>, Option<Vec<u16>>)],
    original_expr: Option<String>,
    rewritten: Option<String>,
    asset_as_band: bool,
    unscale: bool,
    bidx_empty: bool,
    read_names: bool,
) -> Result<StacAssetExpansionPlan, TilerError> {
    let mut expr_raw = rewritten;
    let named = read_names
        && original_expr
            .as_deref()
            .is_some_and(|expr| names_in_expression(expr, names));
    let mut picked: Vec<Vec<u16>> = Vec::with_capacity(names.len());
    for ((name, &nb), (own, sel)) in names.iter().zip(band_counts).zip(options) {
        let bands: Vec<u16> = match (own, sel) {
            (Some(_), _) | (None, None) => (1..=nb).collect(),
            (None, Some(sel)) => {
                if let Some(&b) = sel.iter().find(|&&b| b == 0 || b > nb) {
                    return Err(TilerError::BadRequest(format!(
                        "band {b} out of range for asset '{name}' (dataset has {nb} bands)"
                    )));
                }
                sel.clone()
            }
        };
        let gives = own
            .as_deref()
            .map_or(bands.len(), |own| expression_parts(own).count());
        if asset_as_band && gives != 1 {
            return Err(TilerError::BadRequest(format!(
                "Can't use `asset_as_band` for multibands asset ('{name}' gives {gives} bands)"
            )));
        }
        picked.push(bands);
    }

    let band_math_type = if options.iter().any(|(own, _)| own.is_some()) {
        let own: Vec<Option<String>> = options.iter().map(|(own, _)| own.clone()).collect();
        let request = expr_raw.clone().unwrap_or_default();
        ArrayRule::Math { unscale }.staged_kind(sample_types, &own, &request)
    } else {
        None
    };

    let mut clear_asset_exprs = false;
    let mut clear_asset_bidx = false;
    let mut clear_bidx = false;
    let mut override_bidx = None;

    if names.len() == 1 {
        match &options[0] {
            (Some(own), _) => {
                let results: Vec<String> = expression_parts(own).map(str::to_string).collect();
                expr_raw = Some(match expr_raw.take() {
                    None => own.clone(),
                    Some(request) => compose_over_results(&request, &results)?,
                });
                clear_asset_exprs = true;
                clear_asset_bidx = true;
                clear_bidx = true;
            }
            (None, Some(sel)) => match original_expr.as_deref() {
                Some(expr) if expr_raw.is_some() => {
                    let read = if read_names { names } else { &[] };
                    let remapped = rewrite_stac_expr_with(
                        expr,
                        read,
                        |_, name, band| match band {
                            Some(k) => {
                                if sel.iter().any(|&b| usize::from(b) == k) {
                                    Ok(k)
                                } else {
                                    Err(TilerError::BadRequest(format!(
                                        "band {k} of asset '{name}' is not read"
                                    )))
                                }
                            }
                            None => Ok(sel.first().map_or(1, |&b| usize::from(b))),
                        },
                        |k| match sel.get(k.wrapping_sub(1)) {
                            Some(&b) => Ok(Some(usize::from(b))),
                            None => Err(TilerError::BadRequest(format!(
                                "band {k} out of range for asset '{}' ({} bands chosen)",
                                names[0],
                                sel.len()
                            ))),
                        },
                    )?;
                    expr_raw = Some(remapped);
                }
                _ if bidx_empty => override_bidx = Some(sel.clone()),
                _ => {}
            },
            _ => {}
        }
        return Ok(StacAssetExpansionPlan {
            expr_raw,
            clear_asset_exprs,
            clear_asset_bidx,
            clear_bidx,
            override_bidx,
            band_math_type,
            expanded_slots: None,
        });
    }

    let offsets: Vec<usize> = picked
        .iter()
        .scan(0usize, |at, bands| {
            let first = *at;
            *at += bands.len();
            Some(first)
        })
        .collect();
    if options.iter().any(|(own, _)| own.is_some()) {
        if named {
            return Err(TilerError::BadRequest(
                "an expression over the results of the assets' own band math takes b1..bn, not asset names"
                    .into(),
            ));
        }
        let mut results: Vec<String> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let count = picked[i].len();
            match &options[i].0 {
                Some(own) => {
                    for part in expression_parts(own) {
                        let mut beyond = None;
                        let shifted = substitute_band_tokens(part, |j| {
                            if (1..=count).contains(&j) {
                                Some(format!("b{}", offsets[i] + j))
                            } else {
                                beyond.get_or_insert(j);
                                None
                            }
                        });
                        if let Some(j) = beyond {
                            return Err(TilerError::BadRequest(format!(
                                "band {j} out of range for asset '{name}' (dataset has {count} bands)"
                            )));
                        }
                        results.push(shifted);
                    }
                }
                None => results.extend((1..=count).map(|k| format!("b{}", offsets[i] + k))),
            }
        }
        expr_raw = Some(match expr_raw.take() {
            None => results.join(";"),
            Some(request) => compose_over_results(&request, &results)?,
        });
        clear_asset_exprs = true;
        clear_bidx = true;
    } else if named
        && let Some(expr) = original_expr
    {
        expr_raw = Some(rewrite_stac_expr_to(&expr, names, |asset, name, band| {
            let at = asset - 1;
            let place = match band {
                None => Some(0),
                Some(k) => picked[at].iter().position(|&b| usize::from(b) == k),
            };
            place.map(|p| offsets[at] + p + 1).ok_or_else(|| {
                TilerError::BadRequest(format!(
                    "band {} of asset '{name}' is not read",
                    band.unwrap_or(0)
                ))
            })
        })?);
    }

    if picked.iter().all(|bands| bands.as_slice() == [1]) {
        return Ok(StacAssetExpansionPlan {
            expr_raw,
            clear_asset_exprs,
            clear_asset_bidx,
            clear_bidx,
            override_bidx,
            band_math_type,
            expanded_slots: None,
        });
    }
    let slots: usize = picked.iter().map(Vec::len).sum();
    if slots > 16 {
        return Err(TilerError::BadRequest(format!(
            "{slots} bands over the assets are more than the 16 read at once; choose bands with `|bidx=`"
        )));
    }
    if expr_raw.is_none() && (bidx_empty || clear_bidx) && slots > 15 {
        return Err(TilerError::BadRequest(format!(
            "{slots} bands over the assets are more than the 15 an answer holds; choose bands with `|bidx=` or `expression`"
        )));
    }
    let mut expanded_slots = Vec::with_capacity(slots);
    for (idx, bands) in picked.into_iter().enumerate() {
        for b in bands {
            expanded_slots.push((idx, b));
        }
    }
    Ok(StacAssetExpansionPlan {
        expr_raw,
        clear_asset_exprs,
        clear_asset_bidx,
        clear_bidx,
        override_bidx,
        band_math_type,
        expanded_slots: Some(expanded_slots),
    })
}

/// Build `(description, expr_part)` pairs for STAC statistics band math, preserving verbatim
/// asset names before substituting positional `bN` tokens.
pub fn describe_stac_stats_expr_parts(
    names: &[String],
    stack_names: Vec<String>,
    orig_expr_raw: Option<&str>,
    expanded_expr: &str,
    on_stac: bool,
) -> Result<Vec<(String, String)>, TilerError> {
    let parts: Vec<&str> = expression_parts(expanded_expr).collect();
    if parts.len() > 16 {
        return Err(TilerError::BadRequest(
            "expression exceeds max 16 semicolon-separated outputs".into(),
        ));
    }
    let descriptions: Vec<String> = match orig_expr_raw {
        Some(request) => {
            let mut sorted_names: Vec<&str> = names.iter().map(String::as_str).collect();
            sorted_names.sort_by_key(|b| std::cmp::Reverse(b.len()));
            expression_parts(request)
                .map(|part| {
                    if on_stac && !sorted_names.is_empty() {
                        let bytes = part.as_bytes();
                        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
                        let mut out = String::with_capacity(part.len());
                        let mut seg_start = 0usize;
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let at_start = i == 0 || !is_ident(bytes[i - 1]);
                            let matched = if at_start {
                                sorted_names.iter().copied().find(|name| {
                                    part[i..].starts_with(name)
                                        && !bytes
                                            .get(i + name.len())
                                            .is_some_and(|&c| is_ident(c))
                                })
                            } else {
                                None
                            };
                            if let Some(name) = matched {
                                out.push_str(&substitute_band_tokens(&part[seg_start..i], |k| {
                                    stack_names.get(k.wrapping_sub(1)).cloned()
                                }));
                                out.push_str(name);
                                i += name.len();
                                seg_start = i;
                            } else {
                                i += part[i..].chars().next().map_or(1, char::len_utf8);
                            }
                        }
                        out.push_str(&substitute_band_tokens(&part[seg_start..], |k| {
                            stack_names.get(k.wrapping_sub(1)).cloned()
                        }));
                        out
                    } else {
                        substitute_band_tokens(part, |k| {
                            stack_names.get(k.wrapping_sub(1)).cloned()
                        })
                    }
                })
                .collect()
        }
        None => stack_names,
    };
    Ok(parts
        .iter()
        .enumerate()
        .map(|(idx, part)| {
            (
                descriptions
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| (*part).to_string()),
                (*part).to_string(),
            )
        })
        .collect())
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub async fn render_stac_raster_bbox_opt_with_ortho(
    tiler: &TilerContext<CogStore>,
    assets: &[NativeStacAsset],
    slot_bands: Option<&[u16]>,
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &OrthoOptions,
) -> Result<Bytes, TilerError> {
    if assets.iter().all(|a| matches!(a, NativeStacAsset::Cog(_))) {
        let cogs: Vec<Arc<OpenedCog>> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        return render_stac_bbox_opt_with_ortho(
            tiler,
            &cogs,
            slot_bands,
            bbox,
            dst_crs,
            native_preview,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
            ortho,
        )
        .await;
    }
    let tiler_assets: Vec<crate::stac::StacRasterAsset> = assets
        .iter()
        .map(NativeStacAsset::to_tiler_asset)
        .collect();
    render_mixed_raster_bbox_with_ortho(
        tiler,
        &tiler_assets,
        bbox,
        dst_crs,
        native_preview,
        out_w as usize,
        out_h as usize,
        poly_mask,
        bands,
        resample,
        fmt,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
        slot_bands,
        ortho,
    )
    .await
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub async fn render_stac_bbox_opt_with_ortho(
    tiler: &TilerContext<CogStore>,
    cogs: &[Arc<OpenedCog>],
    slot_bands: Option<&[u16]>,
    bbox: [f64; 4],
    dst_crs: &CrsModel,
    native_preview: bool,
    out_w: u32,
    out_h: u32,
    poly_mask: Option<&PolygonMask>,
    bands: &BandRequest,
    resample: ResampleMode,
    fmt: OutputFormat,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    ortho: &OrthoOptions,
) -> Result<Bytes, TilerError> {
    if let Some(ab) = slot_bands {
        render_multi_asset_bbox_with_ortho(
            tiler,
            cogs,
            ab,
            bbox,
            dst_crs,
            native_preview,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
            ortho,
        )
        .await
    } else if native_preview {
        render_native_preview(
            tiler,
            cogs,
            bbox,
            out_w,
            out_h,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
        )
        .await
    } else {
        render_crs_bbox_with_ortho(
            tiler,
            cogs,
            bbox,
            dst_crs,
            out_w,
            out_h,
            poly_mask,
            bands,
            resample,
            fmt,
            nodata,
            custom_lut,
            cf,
            return_mask,
            unscale,
            ortho,
        )
        .await
    }
}

/// Resolve tile `(bbox, dst_crs, epsg)` for a TMS tile request with buffer.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn resolve_tms_tile_target(
    tms: &str,
    coord: cogzilla_proj::TileCoord,
    buffer: f32,
    tile_size: u32,
) -> Result<([f64; 4], CrsModel, u16), TilerError> {
    if tms != "WebMercatorQuad" {
        let tms_def = cogzilla_tms::lookup_tms(tms)
            .ok_or_else(|| TilerError::BadRequest(format!("unsupported TMS '{tms}'")))?;
        let bbox = tms_def
            .tile_bounds(coord.z, coord.x, coord.y, buffer, tile_size)
            .ok_or_else(|| {
                TilerError::NotFound(format!(
                    "Tile {}/{}/{} is outside {tms} matrix",
                    coord.z, coord.x, coord.y
                ))
            })?;
        Ok((bbox, tms_def.crs_model()?, tms_def.epsg))
    } else {
        Ok((
            crate::geo::web_mercator_buffered_3857_bbox(coord.z, coord.x, coord.y, buffer, tile_size),
            CrsModel::Epsg3857,
            3857u16,
        ))
    }
}

/// Render a general (non-fast-path) STAC tile, returning `(raw_or_png_bytes, out_dim, bbox, epsg, forced_png)`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub async fn render_general_stac_tile_native(
    tiler: &TilerContext<CogStore>,
    assets: &[NativeStacAsset],
    slot_bands: Option<&[u16]>,
    tms: &str,
    coord: cogzilla_proj::TileCoord,
    buffer: f32,
    treq: &crate::cog::TileRequest,
    nodata: Option<f32>,
    custom_lut: Option<&CustomColormap>,
    cf: Option<&ColorFormula>,
    return_mask: bool,
    unscale: bool,
    item_auto_format: bool,
    ortho: &OrthoOptions,
) -> Result<(Bytes, u32, [f64; 4], u16, bool), TilerError> {
    let out_dim = (treq.tile_size as f32 + 2.0 * buffer).round() as u32;
    let (bbox, dst_crs, epsg) = resolve_tms_tile_target(tms, coord, buffer, treq.tile_size)?;
    let data = render_stac_raster_bbox_opt_with_ortho(
        tiler,
        assets,
        slot_bands,
        bbox,
        &dst_crs,
        false,
        out_dim,
        out_dim,
        None,
        &treq.bands,
        treq.resample,
        treq.format,
        nodata,
        custom_lut,
        cf,
        return_mask,
        unscale,
        ortho,
    )
    .await?;
    if item_auto_format
        && !return_mask
        && data.len() == (out_dim as usize).pow(2) * 4
        && data.chunks_exact(4).any(|p| p[3] != 255)
    {
        let d = out_dim as usize;
        return Ok((
            crate::encode::encode_rgba_output(d, d, &data, OutputFormat::Png, false),
            out_dim,
            bbox,
            epsg,
            true,
        ));
    }
    Ok((data, out_dim, bbox, epsg, false))
}

/// Render a single-epoch STAC spatial/DEM algorithm preview for `GET /stac/statistics`.
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub async fn eval_single_epoch_spatial_alg_stats_native(
    tiler: &TilerContext<CogStore>,
    assets: &[NativeStacAsset],
    all_cog: bool,
    dem_slots: Option<&[u16]>,
    bands: &BandRequest,
    bbox: [f64; 4],
    out_w: u32,
    out_h: u32,
    resample: ResampleMode,
    nodata: Option<f32>,
    unscale: bool,
    alg_name: &str,
    stats_opts: &cogzilla_zonal::StatsOptions,
) -> Result<serde_json::Value, TilerError> {
    if all_cog
        && dem_slots.is_none()
        && bands.output_bands() == 1
        && matches!(
            bands,
            BandRequest::Single { .. }
                | BandRequest::Dem { .. }
                | BandRequest::CustomExpr { .. }
                | BandRequest::Spectral { .. }
                | BandRequest::Speckle { .. }
        )
    {
        let cogs: Vec<_> = assets.iter().filter_map(|a| a.as_cog().cloned()).collect();
        let stat = crate::bbox::render_native_preview_stats(
            tiler, &cogs, bbox, out_w, out_h, bands, resample, nodata, unscale, alg_name,
            stats_opts,
        )
        .await?;
        return Ok(serde_json::json!({ "b1": stat }));
    }
    let raw = render_stac_raster_bbox_opt_with_ortho(
        tiler,
        assets,
        dem_slots,
        bbox,
        &CrsModel::Geographic,
        true,
        out_w,
        out_h,
        None,
        bands,
        resample,
        OutputFormat::RawF32,
        nodata,
        None,
        None,
        true,
        unscale,
        &OrthoOptions::default(),
    )
    .await?;
    Ok(crate::stac::server_helpers::raw_f32_planes_to_stats_map(
        tiler,
        &raw,
        (out_w as usize) * (out_h as usize),
        alg_name,
        stats_opts,
    ))
}

/// Union WGS84 bounds across `assets` (fallback when single STAC item has no `bbox`).
#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
pub fn union_assets_wgs84_bounds(
    tiler: &TilerContext<CogStore>,
    assets: &[NativeStacAsset],
) -> Option<[f64; 4]> {
    let default_ortho = OrthoOptions::default();
    let mut acc = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for asset in assets {
        if let Ok(b) = asset.wgs84_bounds_with_ortho(tiler, &default_ortho) {
            acc = [acc[0].min(b[0]), acc[1].min(b[1]), acc[2].max(b[2]), acc[3].max(b[3])];
        }
    }
    acc.iter().all(|v| v.is_finite()).then_some(acc)
}
