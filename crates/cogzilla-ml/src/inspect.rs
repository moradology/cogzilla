//! `cogzilla-ml inspect <URI> [--json]` — instant 1-RTT terminal & JSON inspector for
//! COG / GeoTIFF, Zarr (v2/v3/sharded/Kerchunk), STAC Items, and STAC-GeoParquet datasets.

use std::sync::Arc;

use cogzilla_tiler::is_geoparquet_path;
use cogzilla_tiler::{
    ByteStore, CogBlockStore, CogReader, DatasetReader, PinnedTailReader, TilerContext,
    ZarrAssetOpenOpts, ZarrCaches, build_zarr_asset_info_value, open_zarr_asset,
};
use parqour::geoparquet::{
    SpatialBoundEvidence, aggregate_spatial_bounds, extract_rg_bbox_evidence, find_bbox_cols,
    parse_geo_metadata,
};
use parqour::{ParquetFile, ReadError};
use serde_json::{Value, json};

use crate::MlError;

/// Options for [`inspect_uri_with_store`].
#[derive(Debug, Clone, Default)]
pub struct InspectOptions {
    pub variable: Option<String>,
    pub group: Option<String>,
}

/// Inspect a remote or local dataset (`COG`, `Zarr`, `STAC Item`, or `STAC-GeoParquet`)
/// and return a structured JSON description.
pub async fn inspect_uri_with_store<S>(
    store: S,
    uri: &str,
    opts: &InspectOptions,
) -> Result<Value, MlError>
where
    S: CogBlockStore + ByteStore + Clone + 'static,
{
    let base = uri.split(['?', '#']).next().unwrap_or(uri).trim();
    let lower = base.to_ascii_lowercase();

    if is_geoparquet_path(base) {
        return inspect_parquet(&store, uri).await;
    }
    if is_zarr_uri(&lower) {
        return inspect_zarr(&store, uri, opts).await;
    }
    if lower.ends_with(".json") && !lower.ends_with("zarr.json") {
        return inspect_stac_item(&store, uri).await;
    }
    inspect_cog(store, uri).await
}

fn is_zarr_uri(lower: &str) -> bool {
    lower.ends_with(".zarr")
        || lower.ends_with(".zarr/")
        || lower.ends_with("zarr.json")
        || lower.ends_with(".zmetadata")
        || lower.ends_with(".zgroup")
        || lower.ends_with(".zarray")
        || lower.contains(".zarr/")
}

async fn inspect_cog<S>(store: S, uri: &str) -> Result<Value, MlError>
where
    S: CogBlockStore + Clone + 'static,
{
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, uri).await?;
    let info = reader.info();
    let idx = &reader.cog.index;
    let full = idx.full_res();
    let gt = full.pixel_to_crs;

    let w = f64::from(full.width);
    let h = f64::from(full.height);
    let corners = [
        (gt.c, gt.f),
        (gt.c + gt.a * w, gt.f + gt.d * w),
        (gt.c + gt.b * h, gt.f + gt.e * h),
        (gt.c + gt.a * w + gt.b * h, gt.f + gt.d * w + gt.e * h),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (x, y) in corners {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let native_bounds = [min_x, min_y, max_x, max_y];

    let epsg = idx
        .geo_keys
        .projected_cs_type
        .or(idx.geo_keys.geographic_type);

    let mut overviews = Vec::with_capacity(idx.ifds.len());
    let mut all_tiled = true;
    for (i, ifd) in idx.ifds.iter().enumerate() {
        if ifd.is_stripped {
            all_tiled = false;
        }
        overviews.push(json!({
            "ifd": i,
            "width": ifd.width,
            "height": ifd.height,
            "tile_width": ifd.tile_width,
            "tile_height": ifd.tile_height,
            "tiled": !ifd.is_stripped,
            "compression": format!("{:?}", ifd.compression),
            "predictor": format!("{:?}", ifd.predictor),
        }));
    }

    let scales: Vec<f64> = idx.scales_f64.clone();
    let offsets: Vec<f64> = idx.offsets_f64.clone();

    Ok(json!({
        "kind": "cog",
        "uri": uri,
        "crs": {
            "epsg": epsg,
            "code": epsg.map(|e| format!("EPSG:{e}")),
        },
        "width": full.width,
        "height": full.height,
        "bands": full.samples_per_pixel,
        "dtype": full.sample_type.numpy_name(),
        "nodata": idx.nodata,
        "resolution": [gt.a.abs(), gt.e.abs()],
        "affine": [gt.a, gt.b, gt.c, gt.d, gt.e, gt.f],
        "bounds_native": native_bounds,
        "bounds_wgs84": info.bounds_wgs84,
        "compression": format!("{:?}", full.compression),
        "predictor": format!("{:?}", full.predictor),
        "is_cog_tiled": all_tiled,
        "overview_count": idx.ifds.len().saturating_sub(1),
        "overviews": overviews,
        "band_names": idx.band_descriptions,
        "scales": scales,
        "offsets": offsets,
    }))
}

async fn inspect_zarr<S>(store: &S, uri: &str, opts: &InspectOptions) -> Result<Value, MlError>
where
    S: ByteStore + Clone + 'static,
{
    let caches = Arc::new(ZarrCaches::default());
    let opened = open_zarr_asset(
        store,
        &caches,
        uri,
        &ZarrAssetOpenOpts {
            variable_hint: opts.variable.as_deref(),
            group_hint: opts.group.as_deref(),
            decode_times: true,
            ..Default::default()
        },
    )
    .await?;
    let info = build_zarr_asset_info_value(&opened);
    let width = info.get("width").and_then(Value::as_u64).unwrap_or(0);
    let height = info.get("height").and_then(Value::as_u64).unwrap_or(0);
    let time_steps = extract_zarr_time_steps(&info);
    Ok(json!({
        "kind": "zarr",
        "uri": uri,
        "width": width,
        "height": height,
        "time_steps": time_steps,
        "info": info,
    }))
}

fn extract_zarr_time_steps(info: &Value) -> u64 {
    info.get("time_steps")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| {
            info.get("non_spatial_dimensions")
                .and_then(Value::as_array)
                .and_then(|dims| {
                    dims.iter().find(|d| {
                        d.get("name").and_then(Value::as_str).is_some_and(|n| {
                            let lc = n.to_ascii_lowercase();
                            lc == "time" || lc == "t"
                        })
                    })
                })
                .and_then(|d| d.get("size"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        })
}

async fn inspect_stac_item<S: ByteStore>(store: &S, uri: &str) -> Result<Value, MlError> {
    let rr = store.get_range(uri, 0, 16 * 1024 * 1024).await?;
    let val: Value = serde_json::from_slice(&rr.bytes)?;
    let ty = val.get("type").and_then(Value::as_str).unwrap_or("");
    if ty != "Feature" && val.get("stac_version").is_none() {
        return Err(MlError::InvalidArgument("not a STAC Item JSON".into()));
    }
    let asset_keys: Vec<String> = val
        .get("assets")
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    let datetime = val
        .get("properties")
        .and_then(|p| p.get("datetime"))
        .and_then(Value::as_str);
    Ok(json!({
        "kind": "stac_item",
        "uri": uri,
        "id": val.get("id"),
        "stac_version": val.get("stac_version"),
        "collection": val.get("collection"),
        "bbox": val.get("bbox"),
        "datetime": datetime,
        "asset_keys": asset_keys,
    }))
}

async fn inspect_parquet<S: ByteStore>(store: &S, uri: &str) -> Result<Value, MlError> {
    let mut tail_reader = PinnedTailReader::open(store, uri, ParquetFile::TAIL_HINT, 0, None, None)
        .await?
        .ok_or_else(|| MlError::InvalidArgument(format!("unable to determine size of {uri:?}")))?;
    let total_size = tail_reader.file_size;
    let tail_clone = tail_reader.tail.clone();
    let file = ParquetFile::open_with(&tail_clone, total_size, |ranges| {
        let reader = &mut tail_reader;
        async move {
            let mut out = Vec::with_capacity(ranges.len());
            for r in ranges {
                let len = r.end.saturating_sub(r.start);
                out.push(
                    reader
                        .fetch_range(store, r.start, len, None)
                        .await
                        .map_err(MlError::from)?,
                );
            }
            Ok::<_, MlError>(out)
        }
    })
    .await
    .map_err(|e| match e {
        ReadError::Fetch(e) => e,
        ReadError::Parquet(e) => MlError::from(e),
    })?;
    let meta = file.metadata();

    let geo = parse_geo_metadata(meta)?;
    let covering = geo
        .as_ref()
        .and_then(|g| g.primary())
        .and_then(|c| c.covering_bbox());
    let bbox_cols = find_bbox_cols(meta, covering);
    let rg_bounds: Vec<SpatialBoundEvidence> = meta
        .row_groups()
        .iter()
        .map(|rg| extract_rg_bbox_evidence(rg, bbox_cols, meta))
        .collect();
    let spatial_bounds = aggregate_spatial_bounds(&rg_bounds).known_outer_bound();

    let columns: Vec<Value> = meta
        .leaves()
        .iter()
        .map(|l| {
            json!({
                "path": l.path().join("."),
                "physical_type": format!("{:?}", l.physical_type()),
                "logical_type": l.logical_type().map(|lt| format!("{lt:?}")),
            })
        })
        .collect();

    let mut asset_keys: Vec<String> = meta
        .leaves()
        .iter()
        .filter_map(|l| {
            let path = l.path();
            if path.len() >= 2 && path[0] == "assets" {
                Some(path[1].clone())
            } else {
                None
            }
        })
        .collect();
    asset_keys.sort();
    asset_keys.dedup();

    // Extract temporal span from `datetime` leaf statistics if present.
    let temporal_span = meta.leaf_by_path(&["datetime"]).and_then(|dt_leaf| {
        let mut min_s: Option<String> = None;
        let mut max_s: Option<String> = None;
        let mut min_i: Option<i64> = None;
        let mut max_i: Option<i64> = None;
        let order = meta.column_order(dt_leaf.leaf_index());
        for rg in meta.row_groups() {
            let st = rg
                .columns()
                .get(dt_leaf.leaf_index())
                .and_then(|c| c.meta_data())
                .and_then(|m| m.statistics());
            if let Some(st) = st {
                if let Some((lo, hi)) = st.min_max_str(dt_leaf, order) {
                    min_s = Some(match min_s {
                        Some(cur) if cur.as_str() <= lo => cur,
                        _ => lo.to_string(),
                    });
                    max_s = Some(match max_s {
                        Some(cur) if cur.as_str() >= hi => cur,
                        _ => hi.to_string(),
                    });
                } else if let Some((lo, hi)) = st.min_max_i64(dt_leaf, order) {
                    min_i = Some(min_i.map_or(lo, |c| c.min(lo)));
                    max_i = Some(max_i.map_or(hi, |c| c.max(hi)));
                }
            }
        }
        match (min_s, max_s, min_i, max_i) {
            (Some(a), Some(b), _, _) => Some(json!([a, b])),
            (_, _, Some(a), Some(b)) => Some(json!([a.to_string(), b.to_string()])),
            _ => None,
        }
    });

    Ok(json!({
        "kind": "geoparquet",
        "uri": uri,
        "num_rows": meta.num_rows(),
        "row_group_count": meta.row_groups().len(),
        "spatial_bounds": spatial_bounds,
        "temporal_span": temporal_span,
        "geo": geo.as_ref().map(|g| json!({
            "version": g.version(),
            "primary_column": g.primary_column(),
            "encoding": g.primary().map(|p| p.encoding()),
            "geometry_types": g.primary().map(|p| p.geometry_types()),
            "bbox": g.primary().and_then(|p| p.bbox()),
        })),
        "asset_keys": asset_keys,
        "columns": columns,
    }))
}

/// Format an inspect JSON value as a concise human-readable terminal summary.
pub fn format_inspect_human(val: &Value) -> String {
    let kind = val.get("kind").and_then(Value::as_str).unwrap_or("unknown");
    let uri = val.get("uri").and_then(Value::as_str).unwrap_or("");
    let mut out = format!("Dataset: {uri}\nKind:    {kind}\n");
    match kind {
        "cog" => {
            let w = val.get("width").and_then(Value::as_u64).unwrap_or(0);
            let h = val.get("height").and_then(Value::as_u64).unwrap_or(0);
            let b = val.get("bands").and_then(Value::as_u64).unwrap_or(0);
            let dt = val.get("dtype").and_then(Value::as_str).unwrap_or("?");
            let crs = val
                .get("crs")
                .and_then(|c| c.get("code"))
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let comp = val
                .get("compression")
                .and_then(Value::as_str)
                .unwrap_or("?");
            let ovr = val
                .get("overview_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            out.push_str(&format!(
                "CRS:     {crs}\nShape:   {b} x {h} x {w} ({dt})\nCodec:   {comp}\nOverviews: {ovr}\n"
            ));
        }
        "geoparquet" => {
            let rows = val.get("num_rows").and_then(Value::as_i64).unwrap_or(0);
            let rgs = val
                .get("row_group_count")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            out.push_str(&format!("Rows:    {rows} ({rgs} row groups)\n"));
            if let Some(bb) = val.get("spatial_bounds")
                && !bb.is_null()
            {
                out.push_str(&format!("Bounds:  {bb}\n"));
            }
        }
        "zarr" => {
            let w = val.get("width").and_then(Value::as_u64).unwrap_or(0);
            let h = val.get("height").and_then(Value::as_u64).unwrap_or(0);
            let t = val
                .get("time_steps")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| val.get("info").map(extract_zarr_time_steps).unwrap_or(0));
            out.push_str(&format!("Grid:    {w} x {h} (time_steps={t})\n"));
        }
        _ => {
            out.push_str(&serde_json::to_string_pretty(val).unwrap_or_default());
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests;
