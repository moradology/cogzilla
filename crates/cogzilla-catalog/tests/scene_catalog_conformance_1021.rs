//! Cross-backend [`SceneCatalog`] conformance test suite (`Part of #1021`).
//!
//! Constructs the **exact same 4-scene fixture** (with distinct bboxes, datetimes, and assets)
//! across all concrete `SceneCatalog` implementations in `cogzilla-catalog`:
//! - [`InMemoryCatalog`] (with per-scene datetimes)
//! - [`MosaicJsonCatalog`]
//! - [`GeoparquetCatalog<MemoryByteStore>`] (under `native-io` on non-WASM targets)
//!
//! Verifies that bbox filtering, datetime filtering, limit enforcement (`scan_limit`),
//! deterministic scene ordering, and explicit unsupported-filter errors agree across backends.

use cogzilla_catalog::{
    CatalogError, CatalogQuery, DatetimeRange, InMemoryCatalog, MosaicJsonCatalog, SceneCatalog,
    SceneEntry, parse_iso_datetime_bounds_ns, tile_to_quadkey, wgs84_bbox_to_3857,
};
use cogzilla_proj::{TileCoord, WEB_MERCATOR_R, tile_bounds_3857};

/// Canonical 4-scene fixture shared verbatim across all `SceneCatalog` backends.
#[derive(Clone, Copy)]
struct SharedScene {
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    id: &'static str,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    collection: &'static str,
    bbox_wgs84: [f64; 4],
    datetime_iso: &'static str,
    priority: i64,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    cloud_cover: f64,
    red_href: &'static str,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    nir_href: &'static str,
}

fn tile_bbox_3857(tc: TileCoord) -> [f64; 4] {
    let (min_x, min_y, max_x, max_y) = tile_bounds_3857(tc);
    [min_x, min_y, max_x, max_y]
}

fn epsg3857_to_wgs84_bbox(b: [f64; 4]) -> [f64; 4] {
    let x_to_lon = |x: f64| (x / WEB_MERCATOR_R).to_degrees();
    let y_to_lat = |y: f64| {
        (2.0 * (y / WEB_MERCATOR_R).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees()
    };
    [
        x_to_lon(b[0]),
        y_to_lat(b[1]),
        x_to_lon(b[2]),
        y_to_lat(b[3]),
    ]
}

fn shrink_bbox(b: [f64; 4], frac: f64) -> [f64; 4] {
    let dx = (b[2] - b[0]) * frac;
    let dy = (b[3] - b[1]) * frac;
    [b[0] + dx, b[1] + dy, b[2] - dx, b[3] - dy]
}

/// Tile A (West region: 3 overlapping scenes at distinct datetimes) and Tile B (East region: 1 scene),
/// plus a disjoint probe tile C.
const TILE_WEST: TileCoord = TileCoord { z: 6, x: 10, y: 24 };
const TILE_EAST: TileCoord = TileCoord { z: 6, x: 35, y: 22 };
const TILE_DISJOINT: TileCoord = TileCoord { z: 6, x: 50, y: 45 };

fn shared_scenes() -> [SharedScene; 4] {
    let west_wgs84 = epsg3857_to_wgs84_bbox(tile_bbox_3857(TILE_WEST));
    let east_wgs84 = epsg3857_to_wgs84_bbox(tile_bbox_3857(TILE_EAST));

    // Three scenes in the West region with distinct sub-bboxes that all cover the West tile center,
    // plus one disjoint scene in the East region.
    let w_dx = (west_wgs84[2] - west_wgs84[0]) * 0.05;
    let w_dy = (west_wgs84[3] - west_wgs84[1]) * 0.05;

    [
        SharedScene {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            id: "scene_mar",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            collection: "sentinel-2-l2a",
            bbox_wgs84: [
                west_wgs84[0] + w_dx,
                west_wgs84[1] + w_dy,
                west_wgs84[2] - w_dx * 0.5,
                west_wgs84[3] - w_dy * 0.5,
            ],
            datetime_iso: "2024-03-15T12:00:00Z",
            priority: 10,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cloud_cover: 5.0,
            red_href: "https://cdn.example/1021/s1_mar_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/1021/s1_mar_nir.tif",
        },
        SharedScene {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            id: "scene_jun",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            collection: "sentinel-2-l2a",
            bbox_wgs84: [
                west_wgs84[0] + w_dx * 0.5,
                west_wgs84[1] + w_dy,
                west_wgs84[2] - w_dx,
                west_wgs84[3] - w_dy,
            ],
            datetime_iso: "2024-06-15T12:00:00Z",
            priority: 20,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cloud_cover: 15.0,
            red_href: "https://cdn.example/1021/s2_jun_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/1021/s2_jun_nir.tif",
        },
        SharedScene {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            id: "scene_sep",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            collection: "sentinel-2-l2a",
            bbox_wgs84: [
                west_wgs84[0] + w_dx,
                west_wgs84[1] + w_dy * 0.5,
                west_wgs84[2] - w_dx,
                west_wgs84[3] - w_dy * 0.5,
            ],
            datetime_iso: "2024-09-15T12:00:00Z",
            priority: 30,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cloud_cover: 40.0,
            red_href: "https://cdn.example/1021/s3_sep_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/1021/s3_sep_nir.tif",
        },
        SharedScene {
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            id: "scene_dec",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            collection: "landsat-c2-l2",
            bbox_wgs84: shrink_bbox(east_wgs84, 0.05),
            datetime_iso: "2024-12-15T12:00:00Z",
            priority: 40,
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            cloud_cover: 2.0,
            red_href: "https://cdn.example/1021/s4_dec_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/1021/s4_dec_nir.tif",
        },
    ]
}

struct BackendCapabilities {
    name: &'static str,
    supports_datetime: bool,
    supports_cql2_and_collections: bool,
    supports_named_assets: bool,
}

/// Shared conformance harness exercising bbox filtering, datetime filtering, limit enforcement,
/// deterministic ordering, and unsupported-filter error behavior.
async fn run_scene_catalog_conformance<C: SceneCatalog + ?Sized>(
    catalog: &C,
    caps: &BackendCapabilities,
) -> Vec<String> {
    let name = caps.name;
    let west_probe = shrink_bbox(tile_bbox_3857(TILE_WEST), 0.25);
    let east_probe = shrink_bbox(tile_bbox_3857(TILE_EAST), 0.25);
    let disjoint_probe = shrink_bbox(tile_bbox_3857(TILE_DISJOINT), 0.25);

    let expected_west = vec![
        "https://cdn.example/1021/s3_sep_red.tif".to_string(),
        "https://cdn.example/1021/s2_jun_red.tif".to_string(),
        "https://cdn.example/1021/s1_mar_red.tif".to_string(),
    ];
    let expected_east = vec!["https://cdn.example/1021/s4_dec_red.tif".to_string()];

    // 1. Bbox filtering (West overlap, East single scene, Disjoint empty)
    let west_hits = catalog
        .query_bbox_3857_async(
            west_probe[0],
            west_probe[1],
            west_probe[2],
            west_probe[3],
            None,
        )
        .await
        .unwrap_or_else(|e| panic!("{name}: west bbox query failed: {e}"));
    assert_eq!(west_hits, expected_west, "{name}: west bbox hits mismatch");

    let east_hits = catalog
        .query_bbox_3857_async(
            east_probe[0],
            east_probe[1],
            east_probe[2],
            east_probe[3],
            None,
        )
        .await
        .unwrap_or_else(|e| panic!("{name}: east bbox query failed: {e}"));
    assert_eq!(east_hits, expected_east, "{name}: east bbox hits mismatch");

    let disjoint_hits = catalog
        .query_bbox_3857_async(
            disjoint_probe[0],
            disjoint_probe[1],
            disjoint_probe[2],
            disjoint_probe[3],
            None,
        )
        .await
        .unwrap_or_else(|e| panic!("{name}: disjoint bbox query failed: {e}"));
    assert!(
        disjoint_hits.is_empty(),
        "{name}: disjoint bbox must return empty, got {disjoint_hits:?}"
    );

    // 2. Deterministic scene ordering across repeated identical queries
    for round in 0..3 {
        let q = CatalogQuery {
            bbox_3857: west_probe,
            ..Default::default()
        };
        let scenes = catalog
            .query_scenes_3857_async(&q)
            .await
            .unwrap_or_else(|e| panic!("{name}: repeated query round {round} failed: {e}"));
        let hrefs: Vec<String> = scenes
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            hrefs, expected_west,
            "{name}: ordering drifted on round {round}"
        );
    }

    // 3. Datetime filtering (supported vs explicit BadRequest when unsupported)
    let summer_fall = "2024-06-01T00:00:00Z/2024-09-30T23:59:59Z";
    let empty_window = "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z";
    if caps.supports_datetime {
        let dt_range = DatetimeRange::parse(summer_fall).expect("valid range");
        let dt_hits = catalog
            .query_bbox_3857_in_datetime_async(
                west_probe[0],
                west_probe[1],
                west_probe[2],
                west_probe[3],
                &dt_range,
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("{name}: datetime query failed: {e}"));
        assert_eq!(
            dt_hits,
            vec![
                "https://cdn.example/1021/s3_sep_red.tif".to_string(),
                "https://cdn.example/1021/s2_jun_red.tif".to_string(),
            ],
            "{name}: datetime window hits mismatch"
        );

        let q_empty_dt = CatalogQuery {
            bbox_3857: west_probe,
            datetime: Some(empty_window.to_string()),
            ..Default::default()
        };
        let empty_dt_scenes = catalog
            .query_scenes_3857_async(&q_empty_dt)
            .await
            .unwrap_or_else(|e| panic!("{name}: disjoint datetime query failed: {e}"));
        assert!(
            empty_dt_scenes.is_empty(),
            "{name}: disjoint datetime window must be empty"
        );
    } else {
        let dt_range = DatetimeRange::parse(summer_fall).expect("valid range");
        let err = catalog
            .query_bbox_3857_in_datetime_async(
                west_probe[0],
                west_probe[1],
                west_probe[2],
                west_probe[3],
                &dt_range,
                None,
            )
            .await
            .expect_err("unsupported datetime query must fail");
        assert!(
            matches!(err, CatalogError::BadRequest(_)),
            "{name}: expected BadRequest for unsupported datetime filter, got {err:?}"
        );
    }

    // 4. Limit enforcement (`CatalogQuery::scan_limit`) — must agree across all backends
    let q_limited = CatalogQuery {
        bbox_3857: west_probe,
        scan_limit: Some(2),
        ..Default::default()
    };
    let limited_scenes = catalog
        .query_scenes_3857_async(&q_limited)
        .await
        .unwrap_or_else(|e| panic!("{name}: scan_limit query failed: {e}"));
    let limited_hrefs: Vec<String> = limited_scenes
        .iter()
        .filter_map(|s| s.primary_href().map(str::to_string))
        .collect();
    assert_eq!(
        limited_hrefs,
        vec![
            "https://cdn.example/1021/s3_sep_red.tif".to_string(),
            "https://cdn.example/1021/s2_jun_red.tif".to_string(),
        ],
        "{name}: scan_limit=2 must return top 2 ordered scenes"
    );

    // 5. CQL2 / collection filter support vs explicit BadRequest
    let q_cql = CatalogQuery {
        bbox_3857: west_probe,
        filter: Some("eo:cloud_cover <= 20".to_string()),
        ..Default::default()
    };
    if caps.supports_cql2_and_collections {
        let cql_scenes = catalog
            .query_scenes_3857_async(&q_cql)
            .await
            .unwrap_or_else(|e| panic!("{name}: CQL2 query failed: {e}"));
        let cql_hrefs: Vec<String> = cql_scenes
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            cql_hrefs,
            vec![
                "https://cdn.example/1021/s2_jun_red.tif".to_string(),
                "https://cdn.example/1021/s1_mar_red.tif".to_string(),
            ],
            "{name}: CQL2 cloud_cover <= 20 mismatch"
        );
    } else {
        let err = catalog
            .query_scenes_3857_async(&q_cql)
            .await
            .expect_err("unsupported CQL2 query must fail");
        assert!(
            matches!(err, CatalogError::BadRequest(_)),
            "{name}: expected BadRequest for unsupported CQL2 filter, got {err:?}"
        );
    }

    // 6. Named-asset capability flag matches backend
    assert_eq!(
        catalog.supports_named_assets(),
        caps.supports_named_assets,
        "{name}: supports_named_assets() mismatch"
    );

    west_hits
}

fn build_in_memory_catalog(scenes: &[SharedScene; 4]) -> InMemoryCatalog {
    let entries = scenes
        .iter()
        .map(|s| {
            let dt = parse_iso_datetime_bounds_ns(s.datetime_iso).expect("valid ISO datetime");
            (
                SceneEntry {
                    uri: s.red_href.to_string(),
                    bbox_3857: wgs84_bbox_to_3857(s.bbox_wgs84),
                    priority: s.priority,
                },
                Some(dt),
            )
        })
        .collect();
    InMemoryCatalog::new_with_datetimes(entries)
}

fn build_mosaic_json_catalog(scenes: &[SharedScene; 4]) -> MosaicJsonCatalog {
    let qk_west = tile_to_quadkey(TILE_WEST.z, TILE_WEST.x, TILE_WEST.y);
    let qk_east = tile_to_quadkey(TILE_EAST.z, TILE_EAST.x, TILE_EAST.y);
    let west_wgs84 = epsg3857_to_wgs84_bbox(tile_bbox_3857(TILE_WEST));
    let east_wgs84 = epsg3857_to_wgs84_bbox(tile_bbox_3857(TILE_EAST));
    let bounds = [
        west_wgs84[0].min(east_wgs84[0]),
        west_wgs84[1].min(east_wgs84[1]),
        west_wgs84[2].max(east_wgs84[2]),
        west_wgs84[3].max(east_wgs84[3]),
    ];

    let doc = serde_json::json!({
        "mosaicjson": "0.0.3",
        "minzoom": 6,
        "maxzoom": 14,
        "quadkey_zoom": 6,
        "bounds": bounds,
        "tiles": {
            qk_west: [scenes[2].red_href, scenes[1].red_href, scenes[0].red_href],
            qk_east: [scenes[3].red_href],
        }
    });
    MosaicJsonCatalog::from_json_str(&doc.to_string()).expect("valid MosaicJsonCatalog")
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
mod geoparquet_fixture {
    use std::sync::Arc;

    use cogzilla_catalog::{GeoparquetCatalog, GeoparquetOptions, parse_iso_datetime_bounds_ns};
    use cogzilla_io::MemoryByteStore;
    use cogzilla_parquet::compact::{CompactType, CompactWriter};
    use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};

    use super::SharedScene;

    fn encode_data_page(payload: &[u8], n: usize) -> (Vec<u8>, usize, usize) {
        cogzilla_parquet::writer::wrap_data_page_v1(payload.len(), payload, n, Encoding::Plain)
    }

    fn build_stac_geoparquet_bytes(scenes: &[SharedScene; 4]) -> Vec<u8> {
        let mut pfile = Vec::from(PARQUET_MAGIC);
        let n = scenes.len();

        let xmins: Vec<f64> = scenes.iter().map(|s| s.bbox_wgs84[0]).collect();
        let ymins: Vec<f64> = scenes.iter().map(|s| s.bbox_wgs84[1]).collect();
        let xmaxs: Vec<f64> = scenes.iter().map(|s| s.bbox_wgs84[2]).collect();
        let ymaxs: Vec<f64> = scenes.iter().map(|s| s.bbox_wgs84[3]).collect();
        let ids: Vec<&str> = scenes.iter().map(|s| s.id).collect();
        let colls: Vec<&str> = scenes.iter().map(|s| s.collection).collect();
        let dts: Vec<i64> = scenes
            .iter()
            .map(|s| (parse_iso_datetime_bounds_ns(s.datetime_iso).unwrap().0 / 1_000_000) as i64)
            .collect();
        let clouds: Vec<f64> = scenes.iter().map(|s| s.cloud_cover).collect();
        let reds: Vec<&str> = scenes.iter().map(|s| s.red_href).collect();
        let nirs: Vec<&str> = scenes.iter().map(|s| s.nir_href).collect();

        let overall_bbox = [
            xmins.iter().copied().fold(f64::INFINITY, f64::min),
            ymins.iter().copied().fold(f64::INFINITY, f64::min),
            xmaxs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            ymaxs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ];

        struct ColOut {
            pt: PhysicalType,
            path: Vec<&'static str>,
            off: i64,
            uncomp: usize,
            comp: usize,
            nvals: usize,
            min_v: Vec<u8>,
            max_v: Vec<u8>,
        }

        let mut cols = Vec::new();
        let push_f64 =
            |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[f64]| {
                let mut raw = Vec::with_capacity(vals.len() * 8);
                for v in vals {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let off = pfile.len() as i64;
                let (pg, u, c) = encode_data_page(&raw, vals.len());
                pfile.extend_from_slice(&pg);
                let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                cols.push(ColOut {
                    pt: PhysicalType::Double,
                    path,
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: vals.len(),
                    min_v: mn.to_le_bytes().to_vec(),
                    max_v: mx.to_le_bytes().to_vec(),
                });
            };
        let push_str = |pfile: &mut Vec<u8>,
                        cols: &mut Vec<ColOut>,
                        path: Vec<&'static str>,
                        vals: &[&str]| {
            let mut raw = Vec::new();
            for s in vals {
                raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
                raw.extend_from_slice(s.as_bytes());
            }
            let off = pfile.len() as i64;
            let (pg, u, c) = encode_data_page(&raw, vals.len());
            pfile.extend_from_slice(&pg);
            let mn = *vals.iter().min().unwrap();
            let mx = *vals.iter().max().unwrap();
            cols.push(ColOut {
                pt: PhysicalType::ByteArray,
                path,
                off,
                uncomp: u,
                comp: c,
                nvals: vals.len(),
                min_v: mn.as_bytes().to_vec(),
                max_v: mx.as_bytes().to_vec(),
            });
        };

        push_f64(&mut pfile, &mut cols, vec!["bbox", "xmin"], &xmins);
        push_f64(&mut pfile, &mut cols, vec!["bbox", "ymin"], &ymins);
        push_f64(&mut pfile, &mut cols, vec!["bbox", "xmax"], &xmaxs);
        push_f64(&mut pfile, &mut cols, vec!["bbox", "ymax"], &ymaxs);
        push_str(&mut pfile, &mut cols, vec!["id"], &ids);
        push_str(&mut pfile, &mut cols, vec!["collection"], &colls);
        {
            let mut raw = Vec::with_capacity(dts.len() * 8);
            for v in &dts {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            let off = pfile.len() as i64;
            let (pg, u, c) = encode_data_page(&raw, dts.len());
            pfile.extend_from_slice(&pg);
            let mn = *dts.iter().min().unwrap();
            let mx = *dts.iter().max().unwrap();
            cols.push(ColOut {
                pt: PhysicalType::Int64,
                path: vec!["datetime"],
                off,
                uncomp: u,
                comp: c,
                nvals: dts.len(),
                min_v: mn.to_le_bytes().to_vec(),
                max_v: mx.to_le_bytes().to_vec(),
            });
        }
        push_f64(&mut pfile, &mut cols, vec!["eo:cloud_cover"], &clouds);
        push_str(&mut pfile, &mut cols, vec!["assets", "red", "href"], &reds);
        push_str(&mut pfile, &mut cols, vec!["assets", "nir", "href"], &nirs);

        let mut fmd = CompactWriter::new();
        let mut fl = 0;
        fmd.write_i32_field(&mut fl, 1, 2);
        fmd.write_field_hdr(&mut fl, 2, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 15);

        let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
            let mut l = 0;
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_i32_field(&mut l, 5, kids);
            w.write_stop();
        };
        let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
            let mut l = 0;
            w.write_i32_field(&mut l, 1, pt as i32);
            w.write_i32_field(&mut l, 3, rep as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_stop();
        };
        let write_ts_leaf = |w: &mut CompactWriter, name: &str| {
            let mut l = 0;
            w.write_i32_field(&mut l, 1, PhysicalType::Int64 as i32);
            w.write_i32_field(&mut l, 3, Repetition::Required as i32);
            w.write_str_field(&mut l, 4, name);
            w.write_field_hdr(&mut l, 10, CompactType::Struct);
            let mut lt = 0;
            w.write_field_hdr(&mut lt, 8, CompactType::Struct);
            let mut ts = 0;
            w.write_field_hdr(&mut ts, 1, CompactType::BoolTrue);
            w.write_field_hdr(&mut ts, 2, CompactType::Struct);
            let mut unit = 0;
            w.write_field_hdr(&mut unit, 1, CompactType::Struct); // MILLIS
            w.write_stop();
            w.write_stop();
            w.write_stop();
            w.write_stop();
            w.write_stop();
        };

        write_group(&mut fmd, "schema", Repetition::Required, 6);
        write_group(&mut fmd, "bbox", Repetition::Required, 4);
        write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
        write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
        write_leaf(
            &mut fmd,
            "id",
            PhysicalType::ByteArray,
            Repetition::Required,
        );
        write_leaf(
            &mut fmd,
            "collection",
            PhysicalType::ByteArray,
            Repetition::Required,
        );
        write_ts_leaf(&mut fmd, "datetime");
        write_leaf(
            &mut fmd,
            "eo:cloud_cover",
            PhysicalType::Double,
            Repetition::Required,
        );
        write_group(&mut fmd, "assets", Repetition::Required, 2);
        write_group(&mut fmd, "red", Repetition::Required, 1);
        write_leaf(
            &mut fmd,
            "href",
            PhysicalType::ByteArray,
            Repetition::Required,
        );
        write_group(&mut fmd, "nir", Repetition::Required, 1);
        write_leaf(
            &mut fmd,
            "href",
            PhysicalType::ByteArray,
            Repetition::Required,
        );

        fmd.write_i64_field(&mut fl, 3, n as i64);
        fmd.write_field_hdr(&mut fl, 4, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        {
            let mut rl = 0;
            fmd.write_field_hdr(&mut rl, 1, CompactType::List);
            fmd.write_list_header(CompactType::Struct, cols.len());
            for c in &cols {
                let mut cc = 0;
                fmd.write_i64_field(&mut cc, 2, c.off);
                fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
                let mut cm = 0;
                fmd.write_i32_field(&mut cm, 1, c.pt as i32);
                fmd.write_field_hdr(&mut cm, 2, CompactType::List);
                fmd.write_list_header(CompactType::I32, 1);
                fmd.write_i32(Encoding::Plain as i32);
                fmd.write_field_hdr(&mut cm, 3, CompactType::List);
                fmd.write_list_header(CompactType::Binary, c.path.len());
                for seg in &c.path {
                    fmd.write_binary(seg.as_bytes());
                }
                fmd.write_i32_field(&mut cm, 4, CompressionCodec::Uncompressed as i32);
                fmd.write_i64_field(&mut cm, 5, c.nvals as i64);
                fmd.write_i64_field(&mut cm, 6, c.uncomp as i64);
                fmd.write_i64_field(&mut cm, 7, c.comp as i64);
                fmd.write_i64_field(&mut cm, 9, c.off);
                fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                let mut st = 0;
                fmd.write_i64_field(&mut st, 3, 0);
                fmd.write_binary_field(&mut st, 5, &c.max_v);
                fmd.write_binary_field(&mut st, 6, &c.min_v);
                if matches!(c.pt, PhysicalType::Float | PhysicalType::Double) {
                    fmd.write_i64_field(&mut st, 9, 0);
                }
                fmd.write_stop();
                fmd.write_stop();
                fmd.write_stop();
            }
            fmd.write_i64_field(&mut rl, 2, 256);
            fmd.write_i64_field(&mut rl, 3, n as i64);
            fmd.write_stop();
        }

        let geo_json = serde_json::json!({
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Polygon"],
                    "crs": {
                        "id": { "authority": "OGC", "code": "CRS84" },
                        "name": "WGS 84 (CRS84)"
                    },
                    "bbox": overall_bbox
                }
            }
        });
        fmd.write_field_hdr(&mut fl, 5, CompactType::List);
        fmd.write_list_header(CompactType::Struct, 1);
        let mut kl = 0;
        fmd.write_str_field(&mut kl, 1, "geo");
        fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
        fmd.write_stop();

        fmd.write_field_hdr(&mut fl, 7, CompactType::List);
        fmd.write_list_header(CompactType::Struct, cols.len());
        for _ in 0..cols.len() {
            let mut co = 0;
            fmd.write_field_hdr(&mut co, 1, CompactType::Struct);
            fmd.write_stop();
            fmd.write_stop();
        }
        fmd.write_stop();

        pfile.extend_from_slice(&fmd.buf);
        pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
        pfile.extend_from_slice(PARQUET_MAGIC);
        pfile
    }

    pub async fn open_geoparquet_catalog(
        scenes: &[SharedScene; 4],
    ) -> Arc<GeoparquetCatalog<MemoryByteStore>> {
        let store = Arc::new(MemoryByteStore::new());
        let uri = "https://cdn.example/1021/shared_scenes.parquet";
        store.insert(uri, build_stac_geoparquet_bytes(scenes));
        GeoparquetCatalog::open(
            store,
            uri,
            GeoparquetOptions {
                sort_by_datetime: true,
                ..Default::default()
            },
        )
        .await
        .expect("open GeoparquetCatalog<MemoryByteStore>")
    }
}

#[tokio::test]
async fn scene_catalog_conformance_in_memory_1021() {
    let scenes = shared_scenes();
    let catalog = build_in_memory_catalog(&scenes);
    assert_eq!(catalog.len(), 4);
    run_scene_catalog_conformance(
        &catalog,
        &BackendCapabilities {
            name: "InMemoryCatalog",
            supports_datetime: true,
            supports_cql2_and_collections: false,
            supports_named_assets: false,
        },
    )
    .await;
}

#[tokio::test]
async fn scene_catalog_conformance_mosaic_json_1021() {
    let scenes = shared_scenes();
    let catalog = build_mosaic_json_catalog(&scenes);
    assert_eq!(catalog.len(), 2, "MosaicJsonCatalog::len() counts tiles");
    run_scene_catalog_conformance(
        &catalog,
        &BackendCapabilities {
            name: "MosaicJsonCatalog",
            supports_datetime: false,
            supports_cql2_and_collections: false,
            supports_named_assets: false,
        },
    )
    .await;
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn scene_catalog_conformance_geoparquet_1021() {
    let scenes = shared_scenes();
    let catalog = geoparquet_fixture::open_geoparquet_catalog(&scenes).await;
    assert_eq!(catalog.len(), 4);
    run_scene_catalog_conformance(
        catalog.as_ref(),
        &BackendCapabilities {
            name: "GeoparquetCatalog<MemoryByteStore>",
            supports_datetime: true,
            supports_cql2_and_collections: true,
            supports_named_assets: true,
        },
    )
    .await;
}

#[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
#[tokio::test]
async fn scene_catalog_cross_backend_agreement_1021() {
    let scenes = shared_scenes();
    let inmem = build_in_memory_catalog(&scenes);
    let mosaic = build_mosaic_json_catalog(&scenes);
    let geoparquet = geoparquet_fixture::open_geoparquet_catalog(&scenes).await;

    let inmem_west = run_scene_catalog_conformance(
        &inmem,
        &BackendCapabilities {
            name: "InMemoryCatalog",
            supports_datetime: true,
            supports_cql2_and_collections: false,
            supports_named_assets: false,
        },
    )
    .await;
    let mosaic_west = run_scene_catalog_conformance(
        &mosaic,
        &BackendCapabilities {
            name: "MosaicJsonCatalog",
            supports_datetime: false,
            supports_cql2_and_collections: false,
            supports_named_assets: false,
        },
    )
    .await;
    let geoparquet_west = run_scene_catalog_conformance(
        geoparquet.as_ref(),
        &BackendCapabilities {
            name: "GeoparquetCatalog<MemoryByteStore>",
            supports_datetime: true,
            supports_cql2_and_collections: true,
            supports_named_assets: true,
        },
    )
    .await;

    assert_eq!(
        inmem_west, mosaic_west,
        "InMemoryCatalog and MosaicJsonCatalog must return identical ordered URIs"
    );
    assert_eq!(
        inmem_west, geoparquet_west,
        "InMemoryCatalog and GeoparquetCatalog must return identical ordered URIs"
    );

    // Cross-backend named-asset check on GeoParquet: requesting `nir` resolves nir_hrefs.
    let west_probe = shrink_bbox(tile_bbox_3857(TILE_WEST), 0.25);
    let q_nir = CatalogQuery {
        bbox_3857: west_probe,
        assets: vec!["nir".to_string()],
        ..Default::default()
    };
    let nir_scenes = geoparquet
        .query_scenes_3857_async(&q_nir)
        .await
        .expect("geoparquet nir query");
    let nir_hrefs: Vec<&str> = nir_scenes
        .iter()
        .filter_map(|s| s.assets.get("nir").map(String::as_str))
        .collect();
    assert_eq!(
        nir_hrefs,
        vec![
            "https://cdn.example/1021/s3_sep_nir.tif",
            "https://cdn.example/1021/s2_jun_nir.tif",
            "https://cdn.example/1021/s1_mar_nir.tif",
        ]
    );
}
