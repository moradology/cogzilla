//! Thin `/stac/point/{lon},{lat}` HTTP handler delegating to [`cogzilla_tiler::stac`].

use super::helpers::stac_entry_options;
use crate::engine::TileEngine;
use crate::http::geo::coord_to_lonlat;
use crate::http::parsing::parse_point_coord;
use crate::http::query::ParsedQuery;
use crate::http::stac::helpers::{resolve_stac_epochs_raw, stac_reader_from_assets};
use crate::stac::StacSource;
use bytes::Bytes;
use cogzilla_tiler::TilerError;
use cogzilla_tiler::point_batch::{
    PointBands, cog_band_description, cog_band_descriptions_for_names,
};
use cogzilla_tiler::stac::native_assets::NativeStacAsset;
use cogzilla_tiler::stac::route_ops::ResolvedStacRaw;
use cogzilla_tiler::stac::server_helpers::{
    assemble_multi_epoch_stac_point, assemble_single_epoch_stac_point, describe_multi_epoch_slots,
    stac_point_bands,
};
use cogzilla_tiler::stac::server_ops::fanout_stac_point_queries;
use std::sync::Arc;

pub(super) async fn handle_point(
    engine: &Arc<TileEngine>,
    stac_source: &StacSource,
    stac_prefix: &str,
    pq: &ParsedQuery,
    coord: &str,
    point_inputs: &[Option<Vec<u16>>],
    gdal_names: bool,
) -> Result<(Bytes, &'static str), TilerError> {
    let ortho = pq.ortho_options();
    let Some((x, y)) = parse_point_coord(coord) else {
        return Err(TilerError::BadRequest(
            "expected /stac/point/{lon},{lat}".into(),
        ));
    };
    let (lon, lat) = coord_to_lonlat(x, y, pq.coord_crs.as_ref())?;
    match resolve_stac_epochs_raw(
        engine,
        stac_source,
        pq,
        pq.expr_raw.as_deref(),
        pq.nodata,
        true,
    )
    .await?
    {
        ResolvedStacRaw::Multi(multi) => {
            let assets = multi.resolved.as_polymorphic();
            let default_bands: Vec<_> = assets.iter().map(|a| a.default_bands()).collect();
            let ordered = fanout_stac_point_queries(
                &engine.tiler,
                assets.clone(),
                (x, y),
                (lon, lat),
                pq.unscale,
                pq.nodata,
                &cogzilla_tiler::ortho::OrthoOptions::default(),
                Some(multi.plan.footprint_mode),
            )
            .await?;
            let (assets, slot_bands, rewritten_expr, mut slot_descriptions) =
                crate::stac::finalize_multi_epoch_expr(
                    &multi.items,
                    &multi.plan,
                    assets,
                    pq.expr_raw.as_deref(),
                    pq.asset_as_band,
                )?;
            if rewritten_expr.is_none() && !pq.asset_as_band {
                slot_descriptions =
                    describe_multi_epoch_slots(&assets, slot_bands.as_deref(), slot_descriptions);
            }
            let explicit_bidxs: Vec<_> = multi
                .plan
                .selections
                .iter()
                .map(|s| s.explicit_bidx.clone())
                .collect();
            let point_bidx: &[u16] = if rewritten_expr.is_none() && pq.asset_entries.len() > 1 {
                &pq.bidx
            } else {
                &[]
            };
            let pt_json = assemble_multi_epoch_stac_point(
                &explicit_bidxs,
                &default_bands,
                ordered,
                &slot_descriptions,
                rewritten_expr.as_deref(),
                pq.asset_as_band,
                point_bidx,
                (x, y),
            )?;
            Ok((Bytes::from(pt_json.to_string()), "application/json"))
        }
        ResolvedStacRaw::Single {
            item,
            names,
            resolved,
            rewritten_expr,
        } => {
            let assets = resolved.as_polymorphic();
            let default_bands: Vec<_> = assets.iter().map(|a| a.default_bands()).collect();
            let reader = stac_reader_from_assets(
                engine,
                &item,
                names.clone(),
                &assets,
                None,
                rewritten_expr.clone(),
            );
            let opts = cogzilla_tiler::PointOpts {
                unscale: pq.unscale,
                nodata_override: pq.nodata,
                ortho,
            };
            let entry_opts = stac_entry_options(pq, &names);
            let bands = stac_point_bands(
                &names,
                &entry_opts,
                stac_prefix,
                pq.expr_raw.as_deref(),
                rewritten_expr.is_some(),
                pq.asset_as_band,
                &pq.bidx,
            )?;
            let bands = |slot: usize| match point_inputs.get(slot) {
                Some(Some(_)) => PointBands::Source,
                _ => bands[slot],
            };
            let ordered: Vec<Option<serde_json::Value>> = reader
                .point_per_asset_bands(lon, lat, bands, &opts)
                .await?
                .into_iter()
                .enumerate()
                .map(|(slot, pt)| {
                    let mut values = pt.json_values();
                    let sliced_indexes = point_inputs.get(slot).and_then(Option::as_deref);
                    if let Some(indexes) = sliced_indexes {
                        values = indexes
                            .iter()
                            .map(|&b| {
                                values.get(usize::from(b) - 1).cloned().ok_or_else(|| {
                                    TilerError::BadRequest(format!(
                                        "band {b} out of range for asset '{}'",
                                        names[slot]
                                    ))
                                })
                            })
                            .collect::<Result<_, _>>()?;
                    }
                    // Without GDAL names the assembler numbers the bands `{asset}_b{n}`
                    // positionally (which pgSTAC per-asset math requires).
                    let descriptions = match &assets[slot] {
                        NativeStacAsset::Cog(cog) if gdal_names => match sliced_indexes {
                            Some(indexes) => indexes
                                .iter()
                                .map(|&b| cog_band_description(cog, b))
                                .collect(),
                            None => cog_band_descriptions_for_names(cog, &pt.band_names),
                        },
                        _ => Vec::new(),
                    };
                    Ok(Some(crate::http::request_helpers::point_result_json(
                        [x, y],
                        values,
                        &pt.band_names,
                        descriptions,
                    )))
                })
                .collect::<Result<_, TilerError>>()?;
            let pt_json = assemble_single_epoch_stac_point(
                names,
                ordered,
                entry_opts,
                stac_prefix,
                pq.expr_raw.as_deref(),
                rewritten_expr,
                pq.asset_as_band,
                &pq.bidx,
                &default_bands,
                (x, y),
            )?;
            Ok((Bytes::from(pt_json.to_string()), "application/json"))
        }
    }
}
