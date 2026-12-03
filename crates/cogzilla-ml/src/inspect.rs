//! `cogzilla-ml inspect <URI> [--json]` — instant 1-RTT terminal & JSON inspector for
//! COG / GeoTIFF, Zarr (v2/v3/sharded/Kerchunk), STAC Items, and STAC-GeoParquet datasets.

use std::sync::Arc;

use cogzilla_tiler::parquet::{
    FooterParse, SPECULATIVE_FOOTER_BYTES, aggregate_spatial_bounds,
    extract_rg_bbox_evidence_with_meta, find_bbox_cols, is_geoparquet_path, parse_file_metadata,
    parse_footer_from_tail, parse_geo_metadata,
};
use cogzilla_tiler::{
    ByteStore, CogBlockStore, CogReader, DatasetReader, TilerContext, ZarrByteStore, ZarrCaches,
    ZarrAssetOpenOpts, build_zarr_asset_info_value, open_zarr_asset,
};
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
    S: CogBlockStore + ByteStore + ZarrByteStore + Clone + 'static,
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

    let native_bounds = [
        gt.c.min(gt.c + gt.a * f64::from(full.width)),
        (gt.f + gt.e * f64::from(full.height)).min(gt.f),
        gt.c.max(gt.c + gt.a * f64::from(full.width)),
        (gt.f + gt.e * f64::from(full.height)).max(gt.f),
    ];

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
    S: ZarrByteStore + ByteStore + Clone + 'static,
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
    let total_size = store
        .get_size(uri)
        .await?
        .ok_or_else(|| MlError::InvalidArgument(format!("unable to determine size of {uri:?}")))?;
    let tail_len = SPECULATIVE_FOOTER_BYTES.min(total_size);
    let tail_start = total_size.saturating_sub(tail_len);
    let tail = store.get_range(uri, tail_start, tail_len).await?;
    let meta = match parse_footer_from_tail(&tail.bytes, total_size)? {
        FooterParse::Complete(m) => m,
        FooterParse::NeedBytes { offset, length } => {
            let full = store.get_range(uri, offset, length).await?;
            parse_file_metadata(&full.bytes)?
        }
    };

    let geo = parse_geo_metadata(&meta)?;
    let covering = geo
        .as_ref()
        .and_then(|g| g.primary())
        .and_then(|c| c.covering_bbox.as_ref());
    let bbox_cols = find_bbox_cols(&meta, covering);
    let rg_bounds: Vec<cogzilla_tiler::parquet::SpatialBoundEvidence> = meta
        .row_groups
        .iter()
        .map(|rg| extract_rg_bbox_evidence_with_meta(rg, bbox_cols, &meta))
        .collect();
    let spatial_bounds = aggregate_spatial_bounds(&rg_bounds).known_outer_bound();

    let columns: Vec<Value> = meta
        .leaves
        .iter()
        .map(|l| {
            json!({
                "path": l.path.join("."),
                "physical_type": format!("{:?}", l.physical_type),
                "logical_type": l.logical_type.map(|lt| format!("{lt:?}")),
            })
        })
        .collect();

    let mut asset_keys: Vec<String> = meta
        .leaves
        .iter()
        .filter_map(|l| {
            if l.path.len() >= 2 && l.path[0] == "assets" {
                Some(l.path[1].clone())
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
        let order = meta.column_order(dt_leaf.leaf_index);
        for rg in &meta.row_groups {
            let st = rg
                .columns
                .get(dt_leaf.leaf_index)
                .and_then(|c| c.meta_data.as_ref())
                .and_then(|m| m.statistics.as_ref());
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
        "num_rows": meta.num_rows,
        "row_group_count": meta.row_groups.len(),
        "spatial_bounds": spatial_bounds,
        "temporal_span": temporal_span,
        "geo": geo.as_ref().map(|g| json!({
            "version": g.version,
            "primary_column": g.primary_column,
            "encoding": g.primary().map(|p| p.encoding.as_str()),
            "geometry_types": g.primary().map(|p| &p.geometry_types),
            "bbox": g.primary().and_then(|p| p.bbox),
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
            let comp = val.get("compression").and_then(Value::as_str).unwrap_or("?");
            let ovr = val.get("overview_count").and_then(Value::as_u64).unwrap_or(0);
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
                .unwrap_or_else(|| {
                    val.get("info")
                        .map(extract_zarr_time_steps)
                        .unwrap_or(0)
                });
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
mod tests {
    use super::*;
    use cogzilla_tiler::MemoryByteStore;
    use cogzilla_tiler::parquet::writer::{
        GeoParquetV11Spec, ParquetWriterOptions, WriteColumn, WriteColumnData,
        encode_wkb_bbox_polygon, write_geoparquet,
    };

    #[test]
    fn format_inspect_human_reads_zarr_time_steps_from_nested_info() {
        let v_nested = json!({
            "kind": "zarr",
            "uri": "mem://cube.zarr",
            "width": 128,
            "height": 64,
            "info": {
                "time_steps": 12
            }
        });
        let s1 = format_inspect_human(&v_nested);
        assert!(s1.contains("time_steps=12"), "unexpected output: {s1}");

        let v_dims = json!({
            "kind": "zarr",
            "uri": "mem://cube.zarr",
            "width": 128,
            "height": 64,
            "info": {
                "non_spatial_dimensions": [
                    { "axis": 0, "name": "time", "size": 24 }
                ]
            }
        });
        let s2 = format_inspect_human(&v_dims);
        assert!(s2.contains("time_steps=24"), "unexpected output: {s2}");
    }

    #[tokio::test]
    async fn inspect_parquet_temporal_span_compares_i64_numerically() {
        let bb = [-122.5, 37.7, -122.4, 37.8];
        // Two row groups (max_row_group_rows = 1) with values 9 and 100:
        // lexicographic string comparison would wrongly say min="100", max="9".
        let cols = vec![
            WriteColumn::required("datetime", WriteColumnData::Int64(vec![Some(9), Some(100)])),
            WriteColumn::required("bbox", WriteColumnData::BboxStruct(vec![bb, bb])),
            WriteColumn::required(
                "geometry",
                WriteColumnData::Binary(vec![
                    Some(encode_wkb_bbox_polygon(bb)),
                    Some(encode_wkb_bbox_polygon(bb)),
                ]),
            ),
        ];
        let geo = GeoParquetV11Spec {
            primary_column: "geometry".into(),
            geometry_types: vec!["Polygon".into()],
            bbox: Some(bb),
            bbox_column: Some("bbox".into()),
            crs: None,
        };
        let opts = ParquetWriterOptions {
            row_group_size: 1,
            ..Default::default()
        };
        let parquet_bytes = write_geoparquet(&cols, &geo, opts).unwrap();

        let store = MemoryByteStore::new();
        store.insert("mem://ts.parquet", parquet_bytes);
        let val = inspect_uri_with_store(store, "mem://ts.parquet", &InspectOptions::default())
            .await
            .unwrap();
        assert_eq!(val["temporal_span"], json!(["9", "100"]));
    }

    #[tokio::test]
    async fn inspect_surfaces_stac_item_errors_instead_of_falling_through_to_cog() {
        let store = MemoryByteStore::new();
        store.insert("mem://broken_item.json", b"{not valid json".to_vec());
        let err = inspect_uri_with_store(store, "mem://broken_item.json", &InspectOptions::default())
            .await
            .unwrap_err();
        assert!(
            matches!(err, MlError::Json(_)),
            "expected JSON error from inspect_stac_item, got: {err:?}"
        );
    }

    #[test]
    fn is_zarr_uri_detects_all_zarr_conventions() {
        for z in [
            "s3://bucket/cube.zarr",
            "s3://bucket/cube.zarr/",
            "mem://cube/zarr.json",
            "mem://cube/.zmetadata",
            "mem://cube/.zgroup",
            "mem://cube/.zarray",
            "s3://bucket/cube.zarr/temperature",
        ] {
            assert!(is_zarr_uri(z), "expected zarr URI: {z}");
        }
        for non_z in [
            "scene.tif",
            "catalog.parquet",
            "item.json",
            "s3://bucket/notzarr/file.tif",
        ] {
            assert!(!is_zarr_uri(non_z), "unexpected zarr URI: {non_z}");
        }
    }

    #[tokio::test]
    async fn inspect_temp_geotiff_on_disk_reports_exact_metadata_and_cleans_up() {
        use cogzilla_tiler::CogStore;
        use cogzilla_tiler::geotiff::{
            BigTiffMode, GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec,
            GeoTiffWriteOptions, write_geotiff_tiled_with_options,
        };

        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let path = std::env::temp_dir().join(format!(
            "cogzilla_ml_inspect_fixture_{}.tif",
            std::process::id()
        ));
        let guard = TempFileGuard(path.clone());

        // 2-band 16x16 tiled GeoTIFF in EPSG:32610 @ 10m with explicit nodata=-9999.0
        let spec = GeoTiffSpec {
            width: 16,
            height: 16,
            bands: 2,
            sample: GeoTiffSample::F32,
            sample_format_tag: true,
            layout: GeoTiffLayout::Planar,
            photometric: GeoTiffPhotometric::MinIsBlack,
            extra_samples: &[0],
            nodata: Some("-9999"),
            bbox: [500_000.0, 4_199_840.0, 500_160.0, 4_200_000.0],
            epsg: 32610,
        };
        let opts = GeoTiffWriteOptions {
            compression: cogzilla_tiler::Compression::Deflate,
            predictor: None,
            tile_size: Some(16),
            overviews: false,
            zstd_level: 3,
            bigtiff: BigTiffMode::Auto,
        };
        let tif_bytes = write_geotiff_tiled_with_options(&spec, opts, |_tx, _ty, band, dst| {
            let val = if band == 0 { 12.5f32 } else { 42.0f32 }.to_le_bytes();
            for chunk in dst.chunks_exact_mut(4) {
                chunk.copy_from_slice(&val);
            }
        });
        std::fs::write(&guard.0, &tif_bytes).unwrap();

        let uri = guard.0.to_string_lossy().to_string();
        let store = CogStore::new(4 * 1024 * 1024);
        let val = inspect_uri_with_store(store, &uri, &InspectOptions::default())
            .await
            .unwrap();

        assert_eq!(val["kind"], "cog");
        assert_eq!(val["crs"]["epsg"], 32610);
        assert_eq!(val["crs"]["code"], "EPSG:32610");
        assert_eq!(val["width"], 16);
        assert_eq!(val["height"], 16);
        assert_eq!(val["bands"], 2);
        assert_eq!(val["dtype"], "float32");
        assert_eq!(val["nodata"], -9999.0);
        assert_eq!(val["resolution"], json!([10.0, 10.0]));
        assert_eq!(val["is_cog_tiled"], true);
        assert_eq!(val["overview_count"], 0);

        let human = format_inspect_human(&val);
        assert!(human.contains("Kind:    cog"), "got:\n{human}");
        assert!(human.contains("CRS:     EPSG:32610"), "got:\n{human}");
        assert!(human.contains("Shape:   2 x 16 x 16 (float32)"), "got:\n{human}");
    }

    #[tokio::test]
    async fn inspect_valid_and_non_stac_json_and_human_formatting() {
        let store = MemoryByteStore::new();
        let stac_item = json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": "S2A_TILE_01",
            "collection": "sentinel-2-l2a",
            "bbox": [-122.5, 37.7, -122.4, 37.8],
            "properties": { "datetime": "2024-06-01T18:00:00Z" },
            "assets": {
                "B04": { "href": "s3://bucket/B04.tif" },
                "B08": { "href": "s3://bucket/B08.tif" }
            }
        });
        store.insert("mem://item.json", serde_json::to_vec(&stac_item).unwrap());
        let val = inspect_uri_with_store(store.clone(), "mem://item.json", &InspectOptions::default())
            .await
            .unwrap();
        assert_eq!(val["kind"], "stac_item");
        assert_eq!(val["id"], "S2A_TILE_01");
        assert_eq!(val["collection"], "sentinel-2-l2a");
        assert_eq!(val["datetime"], "2024-06-01T18:00:00Z");
        let keys = val["asset_keys"].as_array().unwrap();
        assert_eq!(keys.len(), 2);

        let human = format_inspect_human(&val);
        assert!(human.contains("Kind:    stac_item"));
        assert!(human.contains("S2A_TILE_01"));

        // Valid JSON that is not a STAC Item must return InvalidArgument.
        store.insert("mem://plain.json", br#"{"hello":"world"}"#.to_vec());
        let err = inspect_uri_with_store(store, "mem://plain.json", &InspectOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(err, MlError::InvalidArgument(_)), "got: {err:?}");
    }
}
