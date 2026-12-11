//! Reusable [`SceneCatalog`] trait conformance suite verified across catalog backends:
//! - [`InMemoryCatalog`]
//! - [`MosaicJsonCatalog`]
//! - [`GeoparquetCatalog<MemoryByteStore>`] (under `native-io` on non-WASM targets)
//!
//! Covers per-backend metadata/bounds invariants, spatial bbox queries (sync & async),
//! deterministic scene ordering, `scan_limit` enforcement, temporal range filtering,
//! CQL2 property filtering, named-asset resolution, and cross-backend agreement over a
//! canonical shared 4-scene fixture.

use cogzilla_catalog::{
    CatalogError, CatalogQuery, DatetimeRange, InMemoryCatalog, MosaicJsonCatalog, SceneCatalog,
    SceneEntry, parse_iso_datetime_bounds_ns, tile_to_quadkey, wgs84_bbox_to_3857,
};
use cogzilla_proj::{TileCoord, WEB_MERCATOR_R, tile_bounds_3857};

struct DatetimeConformance<'a> {
    matching_range: &'a str,
    expected_matching_uris: &'a [&'a str],
    disjoint_range: &'a str,
}

struct Cql2Conformance<'a> {
    matching_filter: &'a str,
    expected_matching_uris: &'a [&'a str],
    non_matching_filter: &'a str,
    invalid_filter: &'a str,
}

struct ConformanceSpec<'a> {
    backend: &'a str,
    expected_len: usize,
    supports_sync_query: bool,
    supports_named_assets: bool,
    inside_bbox_3857: [f64; 4],
    expected_inside_uris: &'a [&'a str],
    disjoint_bbox_3857: [f64; 4],
    scan_limit: Option<(usize, &'a [&'a str])>,
    datetime: Option<DatetimeConformance<'a>>,
    cql2: Option<Cql2Conformance<'a>>,
}

async fn assert_scene_catalog_conformance<C: SceneCatalog + ?Sized>(
    catalog: &C,
    spec: &ConformanceSpec<'_>,
) {
    let name = spec.backend;

    // 1. Metadata & bounds invariants
    assert_eq!(catalog.len(), spec.expected_len, "{name}: len() mismatch");
    assert_eq!(
        catalog.is_empty(),
        spec.expected_len == 0,
        "{name}: is_empty() disagrees with len()"
    );
    assert!(
        catalog.minzoom() <= catalog.maxzoom(),
        "{name}: minzoom ({}) > maxzoom ({})",
        catalog.minzoom(),
        catalog.maxzoom()
    );
    assert!(
        !catalog.doc_version().is_empty(),
        "{name}: doc_version() must be non-empty"
    );
    assert_eq!(
        catalog.supports_named_assets(),
        spec.supports_named_assets,
        "{name}: supports_named_assets() mismatch"
    );

    let bounds = catalog
        .bounds_wgs84()
        .unwrap_or_else(|| panic!("{name}: non-empty catalog must return Some(bounds_wgs84)"));
    assert!(
        bounds.iter().all(|v| v.is_finite()),
        "{name}: bounds_wgs84 must be finite, got {bounds:?}"
    );
    assert!(
        bounds[0] < bounds[2] && bounds[1] < bounds[3],
        "{name}: bounds_wgs84 must have west < east and south < north, got {bounds:?}"
    );
    assert!(
        bounds[0] >= -180.0 && bounds[2] <= 180.0 && bounds[1] >= -90.0 && bounds[3] <= 90.0,
        "{name}: bounds_wgs84 out of WGS84 range, got {bounds:?}"
    );

    let info = catalog.info_json();
    assert!(
        info.is_object(),
        "{name}: info_json() must be a JSON object"
    );
    assert_eq!(
        info.get("bounds").and_then(|v| v.as_array()).map(Vec::len),
        Some(4),
        "{name}: info_json().bounds must be a 4-element array, got {info}"
    );
    assert_eq!(
        info.get("minzoom").and_then(|v| v.as_u64()),
        Some(u64::from(catalog.minzoom())),
        "{name}: info_json().minzoom must match minzoom()"
    );
    assert_eq!(
        info.get("maxzoom").and_then(|v| v.as_u64()),
        Some(u64::from(catalog.maxzoom())),
        "{name}: info_json().maxzoom must match maxzoom()"
    );
    assert_eq!(
        info.get("mosaic_tilematrixset").and_then(|v| v.as_str()),
        Some("WebMercatorQuad"),
        "{name}: info_json().mosaic_tilematrixset mismatch"
    );
    assert!(
        info.get("crs").and_then(|v| v.as_str()).is_some(),
        "{name}: info_json().crs must be present"
    );

    // 2. Spatial query inside scene footprint + deterministic ordering across repeated queries
    let expected_inside: Vec<String> = spec
        .expected_inside_uris
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let in_bb = spec.inside_bbox_3857;
    if spec.supports_sync_query {
        let sync_hits = catalog.query_bbox_3857(in_bb[0], in_bb[1], in_bb[2], in_bb[3]);
        assert_eq!(
            sync_hits, expected_inside,
            "{name}: sync query_bbox_3857 inside footprint mismatch"
        );
        let uri_hits: Vec<String> = catalog
            .query_bbox_3857_uris(in_bb[0], in_bb[1], in_bb[2], in_bb[3])
            .into_iter()
            .map(|u| u.as_ref().to_owned())
            .collect();
        assert_eq!(
            uri_hits, expected_inside,
            "{name}: query_bbox_3857_uris inside footprint mismatch"
        );
    }
    let lookup_bbox = catalog.lookup_bbox_3857(in_bb[0], in_bb[1], in_bb[2], in_bb[3], None);
    assert_eq!(
        lookup_bbox.is_ready(),
        spec.supports_sync_query,
        "{name}: lookup_bbox_3857.is_ready() mismatch"
    );
    let lookup_bbox_hits: Vec<String> = lookup_bbox
        .await
        .unwrap_or_else(|e| panic!("{name}: lookup_bbox_3857 inside failed: {e}"))
        .into_iter()
        .map(|u| u.as_ref().to_owned())
        .collect();
    assert_eq!(
        lookup_bbox_hits, expected_inside,
        "{name}: lookup_bbox_3857 inside footprint mismatch"
    );
    let async_hits = catalog
        .query_bbox_3857_async(in_bb[0], in_bb[1], in_bb[2], in_bb[3], None)
        .await
        .unwrap_or_else(|e| panic!("{name}: query_bbox_3857_async inside failed: {e}"));
    assert_eq!(
        async_hits, expected_inside,
        "{name}: query_bbox_3857_async inside footprint mismatch"
    );

    for round in 0..3 {
        let q_inside = CatalogQuery {
            bbox_3857: in_bb,
            ..Default::default()
        };
        let lookup_scenes = catalog.lookup_scenes_3857(&q_inside);
        assert_eq!(
            lookup_scenes.is_ready(),
            spec.supports_sync_query,
            "{name}: lookup_scenes_3857.is_ready() mismatch"
        );
        let scenes_inside = lookup_scenes.await.unwrap_or_else(|e| {
            panic!("{name}: lookup_scenes_3857 inside round {round} failed: {e}")
        });
        let scene_hrefs: Vec<String> = scenes_inside
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            scene_hrefs, expected_inside,
            "{name}: lookup_scenes_3857 primary_hrefs mismatch on round {round}"
        );

        let lookup_uris = catalog.lookup_scene_uris_3857(&q_inside);
        assert_eq!(
            lookup_uris.is_ready(),
            spec.supports_sync_query,
            "{name}: lookup_scene_uris_3857.is_ready() mismatch"
        );
        let uri_groups = lookup_uris.await.unwrap_or_else(|e| {
            panic!("{name}: lookup_scene_uris_3857 inside round {round} failed: {e}")
        });
        let resolved_firsts: Vec<String> = uri_groups
            .iter()
            .filter_map(|g| g.first_str().map(str::to_owned))
            .collect();
        assert_eq!(
            resolved_firsts, expected_inside,
            "{name}: lookup_scene_uris_3857 mismatch on round {round}"
        );
    }

    // 3. Spatial query disjoint / outside footprint returns empty
    let out_bb = spec.disjoint_bbox_3857;
    if spec.supports_sync_query {
        let sync_disjoint = catalog.query_bbox_3857(out_bb[0], out_bb[1], out_bb[2], out_bb[3]);
        assert!(
            sync_disjoint.is_empty(),
            "{name}: sync query_bbox_3857 outside footprint must be empty, got {sync_disjoint:?}"
        );
    }
    let async_disjoint = catalog
        .query_bbox_3857_async(out_bb[0], out_bb[1], out_bb[2], out_bb[3], None)
        .await
        .unwrap_or_else(|e| panic!("{name}: query_bbox_3857_async outside failed: {e}"));
    assert!(
        async_disjoint.is_empty(),
        "{name}: query_bbox_3857_async outside footprint must be empty, got {async_disjoint:?}"
    );
    let q_disjoint = CatalogQuery {
        bbox_3857: out_bb,
        ..Default::default()
    };
    let scenes_disjoint = catalog
        .query_scenes_3857_async(&q_disjoint)
        .await
        .unwrap_or_else(|e| panic!("{name}: query_scenes_3857_async outside failed: {e}"));
    assert!(
        scenes_disjoint.is_empty(),
        "{name}: query_scenes_3857_async outside footprint must be empty, got {scenes_disjoint:?}"
    );

    // 4. Limit enforcement (`CatalogQuery::scan_limit`)
    if let Some((limit, expected_limited_uris)) = spec.scan_limit {
        let expected_limited: Vec<String> = expected_limited_uris
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let q_limited = CatalogQuery {
            bbox_3857: in_bb,
            scan_limit: Some(limit),
            ..Default::default()
        };
        let limited_scenes = catalog
            .query_scenes_3857_async(&q_limited)
            .await
            .unwrap_or_else(|e| panic!("{name}: scan_limit={limit} query failed: {e}"));
        let limited_hrefs: Vec<String> = limited_scenes
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            limited_hrefs, expected_limited,
            "{name}: scan_limit={limit} must return top {limit} ordered scenes"
        );
    }

    // 5. Temporal range filtering (`query_bbox_3857_in_datetime_async` & `CatalogQuery::datetime`)
    if let Some(dt) = &spec.datetime {
        let expected_dt: Vec<String> = dt
            .expected_matching_uris
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let matching_range = DatetimeRange::parse(dt.matching_range)
            .unwrap_or_else(|e| panic!("{name}: invalid test matching_range: {e}"));
        let disjoint_range = DatetimeRange::parse(dt.disjoint_range)
            .unwrap_or_else(|e| panic!("{name}: invalid test disjoint_range: {e}"));

        let dt_hits = catalog
            .query_bbox_3857_in_datetime_async(
                in_bb[0],
                in_bb[1],
                in_bb[2],
                in_bb[3],
                &matching_range,
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("{name}: matching datetime query failed: {e}"));
        assert_eq!(
            dt_hits, expected_dt,
            "{name}: query_bbox_3857_in_datetime_async matching window mismatch"
        );

        let dt_empty = catalog
            .query_bbox_3857_in_datetime_async(
                in_bb[0],
                in_bb[1],
                in_bb[2],
                in_bb[3],
                &disjoint_range,
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("{name}: disjoint datetime query failed: {e}"));
        assert!(
            dt_empty.is_empty(),
            "{name}: query_bbox_3857_in_datetime_async disjoint window must be empty, got {dt_empty:?}"
        );

        let dt_spatial_miss = catalog
            .query_bbox_3857_in_datetime_async(
                out_bb[0],
                out_bb[1],
                out_bb[2],
                out_bb[3],
                &matching_range,
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("{name}: spatial-miss datetime query failed: {e}"));
        assert!(
            dt_spatial_miss.is_empty(),
            "{name}: matching datetime on disjoint bbox must be empty, got {dt_spatial_miss:?}"
        );

        let q_dt_match = CatalogQuery {
            bbox_3857: in_bb,
            datetime: Some(dt.matching_range.to_string()),
            ..Default::default()
        };
        let dt_scenes = catalog
            .query_scenes_3857_async(&q_dt_match)
            .await
            .unwrap_or_else(|e| panic!("{name}: query_scenes_3857_async datetime failed: {e}"));
        let dt_scene_hrefs: Vec<String> = dt_scenes
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            dt_scene_hrefs, expected_dt,
            "{name}: query_scenes_3857_async datetime filter mismatch"
        );

        let q_dt_miss = CatalogQuery {
            bbox_3857: in_bb,
            datetime: Some(dt.disjoint_range.to_string()),
            ..Default::default()
        };
        let dt_scenes_empty = catalog
            .query_scenes_3857_async(&q_dt_miss)
            .await
            .unwrap_or_else(|e| {
                panic!("{name}: query_scenes_3857_async disjoint datetime failed: {e}")
            });
        assert!(
            dt_scenes_empty.is_empty(),
            "{name}: query_scenes_3857_async disjoint datetime must be empty, got {dt_scenes_empty:?}"
        );
    } else {
        // Backends without per-scene timestamps must fail loud with BadRequest
        let probe_range = DatetimeRange::parse("2024-06-01/2024-06-30").unwrap();
        let err = catalog
            .query_bbox_3857_in_datetime_async(
                in_bb[0],
                in_bb[1],
                in_bb[2],
                in_bb[3],
                &probe_range,
                None,
            )
            .await
            .expect_err(&format!(
                "{name}: expected BadRequest for unsupported datetime query"
            ));
        assert!(
            matches!(err, CatalogError::BadRequest(_)),
            "{name}: expected CatalogError::BadRequest for unsupported datetime query, got {err:?}"
        );

        let q_dt = CatalogQuery {
            bbox_3857: in_bb,
            datetime: Some("2024-06-01/2024-06-30".to_string()),
            ..Default::default()
        };
        let err_scenes = catalog
            .query_scenes_3857_async(&q_dt)
            .await
            .expect_err(&format!(
                "{name}: expected BadRequest for unsupported query_scenes datetime"
            ));
        assert!(
            matches!(err_scenes, CatalogError::BadRequest(_)),
            "{name}: expected CatalogError::BadRequest for query_scenes datetime, got {err_scenes:?}"
        );
    }

    // 6. CQL2 property filtering
    if let Some(cql2) = &spec.cql2 {
        let expected_cql2: Vec<String> = cql2
            .expected_matching_uris
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        let q_match = CatalogQuery {
            bbox_3857: in_bb,
            filter: Some(cql2.matching_filter.to_string()),
            filter_lang: Some("cql2-text".to_string()),
            ..Default::default()
        };
        let matched = catalog
            .query_scenes_3857_async(&q_match)
            .await
            .unwrap_or_else(|e| panic!("{name}: matching CQL2 query failed: {e}"));
        let matched_hrefs: Vec<String> = matched
            .iter()
            .filter_map(|s| s.primary_href().map(str::to_string))
            .collect();
        assert_eq!(
            matched_hrefs, expected_cql2,
            "{name}: CQL2 matching filter returned wrong scenes"
        );

        let q_non_match = CatalogQuery {
            bbox_3857: in_bb,
            filter: Some(cql2.non_matching_filter.to_string()),
            filter_lang: Some("cql2-text".to_string()),
            ..Default::default()
        };
        let non_matched = catalog
            .query_scenes_3857_async(&q_non_match)
            .await
            .unwrap_or_else(|e| panic!("{name}: non-matching CQL2 query failed: {e}"));
        assert!(
            non_matched.is_empty(),
            "{name}: CQL2 non-matching filter must be empty, got {non_matched:?}"
        );

        let q_spatial_miss = CatalogQuery {
            bbox_3857: out_bb,
            filter: Some(cql2.matching_filter.to_string()),
            filter_lang: Some("cql2-text".to_string()),
            ..Default::default()
        };
        let spatial_miss = catalog
            .query_scenes_3857_async(&q_spatial_miss)
            .await
            .unwrap_or_else(|e| panic!("{name}: spatial-miss CQL2 query failed: {e}"));
        assert!(
            spatial_miss.is_empty(),
            "{name}: matching CQL2 on disjoint bbox must be empty, got {spatial_miss:?}"
        );

        let q_invalid = CatalogQuery {
            bbox_3857: in_bb,
            filter: Some(cql2.invalid_filter.to_string()),
            filter_lang: Some("cql2-text".to_string()),
            ..Default::default()
        };
        let invalid_err = catalog
            .query_scenes_3857_async(&q_invalid)
            .await
            .expect_err(&format!("{name}: malformed CQL2 filter must fail loudly"));
        assert!(
            matches!(
                invalid_err,
                CatalogError::InvalidCql2(_) | CatalogError::BadRequest(_)
            ),
            "{name}: expected CatalogError::InvalidCql2 or BadRequest, got {invalid_err:?}"
        );
    } else {
        // Backends without CQL2 support must fail loud with BadRequest
        let q_cql2 = CatalogQuery {
            bbox_3857: in_bb,
            filter: Some("eo:cloud_cover < 10".to_string()),
            filter_lang: Some("cql2-text".to_string()),
            ..Default::default()
        };
        let err = catalog
            .query_scenes_3857_async(&q_cql2)
            .await
            .expect_err(&format!(
                "{name}: expected BadRequest for unsupported CQL2 filter"
            ));
        assert!(
            matches!(err, CatalogError::BadRequest(_)),
            "{name}: expected CatalogError::BadRequest for unsupported CQL2 filter, got {err:?}"
        );
    }
}

#[tokio::test]
async fn in_memory_catalog_conformance() {
    let fc = r#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "bbox": [-122.6, 37.6, -122.2, 37.9],
                "properties": { "datetime": "2024-06-15T12:00:00Z" },
                "assets": { "visual": { "href": "https://cdn.example/june.tif" } }
            },
            {
                "type": "Feature",
                "bbox": [-122.6, 37.6, -122.2, 37.9],
                "properties": { "datetime": "2024-09-15T12:00:00Z" },
                "assets": { "visual": { "href": "https://cdn.example/sept.tif" } }
            }
        ]
    }"#;
    let catalog = InMemoryCatalog::from_json_str(fc).expect("valid STAC FeatureCollection");

    let spec = ConformanceSpec {
        backend: "InMemoryCatalog",
        expected_len: 2,
        supports_sync_query: true,
        supports_named_assets: false,
        inside_bbox_3857: wgs84_bbox_to_3857([-122.45, 37.70, -122.35, 37.80]),
        expected_inside_uris: &[
            "https://cdn.example/sept.tif",
            "https://cdn.example/june.tif",
        ],
        disjoint_bbox_3857: wgs84_bbox_to_3857([10.0, 10.0, 11.0, 11.0]),
        scan_limit: Some((1, &["https://cdn.example/sept.tif"])),
        datetime: Some(DatetimeConformance {
            matching_range: "2024-06-01/2024-06-30",
            expected_matching_uris: &["https://cdn.example/june.tif"],
            disjoint_range: "2023-01-01/2023-12-31",
        }),
        cql2: None,
    };

    assert_scene_catalog_conformance(&catalog, &spec).await;
}

#[tokio::test]
async fn mosaic_json_catalog_conformance() {
    let target_tile = TileCoord::new(12, 655, 1583);
    let qk = tile_to_quadkey(target_tile.z, target_tile.x, target_tile.y);
    let json = serde_json::json!({
        "mosaicjson": "0.0.3",
        "version": "1.0.0",
        "name": "conformance-mosaic",
        "minzoom": 10,
        "maxzoom": 16,
        "quadkey_zoom": 12,
        "bounds": [-123.0, 37.0, -122.0, 38.0],
        "tiles": {
            qk: ["https://cdn.example/front.tif", "https://cdn.example/back.tif"]
        }
    })
    .to_string();
    let catalog = MosaicJsonCatalog::from_json_str(&json).expect("valid MosaicJSON");

    let [ix0, iy0, ix1, iy1] = tile_bounds_3857(target_tile).to_array();
    let [ox0, oy0, ox1, oy1] = tile_bounds_3857(TileCoord::new(12, 10, 10)).to_array();

    let spec = ConformanceSpec {
        backend: "MosaicJsonCatalog",
        expected_len: 1,
        supports_sync_query: true,
        supports_named_assets: false,
        inside_bbox_3857: [ix0, iy0, ix1, iy1],
        expected_inside_uris: &[
            "https://cdn.example/front.tif",
            "https://cdn.example/back.tif",
        ],
        disjoint_bbox_3857: [ox0, oy0, ox1, oy1],
        scan_limit: Some((1, &["https://cdn.example/front.tif"])),
        datetime: None,
        cql2: None,
    };

    assert_scene_catalog_conformance(&catalog, &spec).await;
}

// ── Cross-backend shared 4-scene fixture & agreement checks ────────────────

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
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    platform: &'static str,
    red_href: &'static str,
    #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
    nir_href: &'static str,
}

fn tile_bbox_3857(tc: TileCoord) -> [f64; 4] {
    let [min_x, min_y, max_x, max_y] = tile_bounds_3857(tc).to_array();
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
const TILE_WEST: TileCoord = TileCoord::new(6, 10, 24);
const TILE_EAST: TileCoord = TileCoord::new(6, 35, 22);
const TILE_DISJOINT: TileCoord = TileCoord::new(6, 50, 45);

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
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            platform: "sentinel-2a",
            red_href: "https://cdn.example/shared/s1_mar_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/shared/s1_mar_nir.tif",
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
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            platform: "sentinel-2b",
            red_href: "https://cdn.example/shared/s2_jun_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/shared/s2_jun_nir.tif",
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
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            platform: "sentinel-2a",
            red_href: "https://cdn.example/shared/s3_sep_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/shared/s3_sep_nir.tif",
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
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            platform: "landsat-8",
            red_href: "https://cdn.example/shared/s4_dec_red.tif",
            #[cfg(all(feature = "native-io", not(target_arch = "wasm32")))]
            nir_href: "https://cdn.example/shared/s4_dec_nir.tif",
        },
    ]
}

fn build_shared_in_memory_catalog(scenes: &[SharedScene; 4]) -> InMemoryCatalog {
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

fn build_shared_mosaic_json_catalog(scenes: &[SharedScene; 4]) -> MosaicJsonCatalog {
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

/// Run the full conformance suite + East-tile spatial check against a backend built from
/// `shared_scenes()`, returning the ordered West-tile URIs for cross-backend equality checks.
async fn verify_shared_fixture_backend<C: SceneCatalog + ?Sized>(
    catalog: &C,
    backend: &str,
    expected_len: usize,
    supports_sync_query: bool,
    supports_datetime: bool,
    supports_cql2: bool,
    supports_named_assets: bool,
) -> Vec<String> {
    let west_probe = shrink_bbox(tile_bbox_3857(TILE_WEST), 0.25);
    let east_probe = shrink_bbox(tile_bbox_3857(TILE_EAST), 0.25);
    let disjoint_probe = shrink_bbox(tile_bbox_3857(TILE_DISJOINT), 0.25);

    let spec = ConformanceSpec {
        backend,
        expected_len,
        supports_sync_query,
        supports_named_assets,
        inside_bbox_3857: west_probe,
        expected_inside_uris: &[
            "https://cdn.example/shared/s3_sep_red.tif",
            "https://cdn.example/shared/s2_jun_red.tif",
            "https://cdn.example/shared/s1_mar_red.tif",
        ],
        disjoint_bbox_3857: disjoint_probe,
        scan_limit: Some((
            2,
            &[
                "https://cdn.example/shared/s3_sep_red.tif",
                "https://cdn.example/shared/s2_jun_red.tif",
            ],
        )),
        datetime: supports_datetime.then_some(DatetimeConformance {
            matching_range: "2024-06-01T00:00:00Z/2024-09-30T23:59:59Z",
            expected_matching_uris: &[
                "https://cdn.example/shared/s3_sep_red.tif",
                "https://cdn.example/shared/s2_jun_red.tif",
            ],
            disjoint_range: "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
        }),
        cql2: supports_cql2.then_some(Cql2Conformance {
            matching_filter: "eo:cloud_cover <= 20",
            expected_matching_uris: &[
                "https://cdn.example/shared/s2_jun_red.tif",
                "https://cdn.example/shared/s1_mar_red.tif",
            ],
            non_matching_filter: "eo:cloud_cover < 1",
            invalid_filter: "(eo:cloud_cover <= 20",
        }),
    };

    assert_scene_catalog_conformance(catalog, &spec).await;

    let east_hits = catalog
        .query_bbox_3857_async(
            east_probe[0],
            east_probe[1],
            east_probe[2],
            east_probe[3],
            None,
        )
        .await
        .unwrap_or_else(|e| panic!("{backend}: east bbox query failed: {e}"));
    assert_eq!(
        east_hits,
        vec!["https://cdn.example/shared/s4_dec_red.tif".to_string()],
        "{backend}: east bbox hits mismatch"
    );

    catalog
        .query_bbox_3857_async(
            west_probe[0],
            west_probe[1],
            west_probe[2],
            west_probe[3],
            None,
        )
        .await
        .expect("west bbox query")
}

#[tokio::test]
async fn scene_catalog_cross_backend_in_memory_and_mosaic_agreement() {
    let scenes = shared_scenes();
    let inmem = build_shared_in_memory_catalog(&scenes);
    let mosaic = build_shared_mosaic_json_catalog(&scenes);

    let inmem_west =
        verify_shared_fixture_backend(&inmem, "InMemoryCatalog", 4, true, true, false, false).await;
    let mosaic_west =
        verify_shared_fixture_backend(&mosaic, "MosaicJsonCatalog", 2, true, false, false, false)
            .await;

    assert_eq!(
        inmem_west, mosaic_west,
        "InMemoryCatalog and MosaicJsonCatalog must return identical ordered URIs"
    );
}

#[cfg(all(
    feature = "parquet",
    feature = "native-io",
    not(target_arch = "wasm32")
))]
mod geoparquet_conformance {
    use super::*;
    use std::sync::Arc;

    use cogzilla_catalog::parquet_fixture::{
        FixtureChunk, FixtureColumnOrders, FixtureSchema, ParquetFixtureBuilder,
    };
    use cogzilla_catalog::{GeoparquetCatalog, GeoparquetOptions, parse_iso_datetime_bounds_ns};
    use cogzilla_io::MemoryByteStore;
    use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};

    struct StacRow<'a> {
        id: &'a str,
        collection: &'a str,
        bbox: [f64; 4],
        datetime_ms: i64,
        cloud_cover: f64,
        platform: &'a str,
        red_href: &'a str,
        nir_href: &'a str,
    }

    fn uncompressed_page(num_values: usize, raw: &[u8]) -> (Vec<u8>, usize, usize) {
        cogzilla_catalog::parquet_fixture::writer::wrap_data_page_v1(
            raw.len(),
            raw,
            num_values,
            Encoding::Plain,
        )
    }

    fn f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        uncompressed_page(vals.len(), &raw)
    }

    fn i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        uncompressed_page(vals.len(), &raw)
    }

    fn str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
        let mut raw = Vec::new();
        for s in vals {
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(s.as_bytes());
        }
        uncompressed_page(vals.len(), &raw)
    }

    /// Build a minimal self-contained STAC-GeoParquet file in memory with bbox, datetime
    /// (`TIMESTAMP(MILLIS)`), `eo:cloud_cover`, `platform`, `collection`, `id`, and
    /// `STRUCT<red, nir>` assets.
    fn build_stac_geoparquet_bytes(rg_rows: &[Vec<StacRow<'_>>]) -> Vec<u8> {
        let mut fb = ParquetFixtureBuilder::new();
        let mut overall_bbox = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];

        let push = |fb: &mut ParquetFixtureBuilder,
                    cols: &mut Vec<FixtureChunk>,
                    pt: PhysicalType,
                    path: &[&str],
                    page: (Vec<u8>, usize, usize),
                    num_values: usize,
                    mn: Vec<u8>,
                    mx: Vec<u8>| {
            let offset = fb.write_page_bytes(&page.0);
            cols.push(FixtureChunk {
                pt,
                path: path.iter().map(|s| (*s).to_string()).collect(),
                codec: CompressionCodec::Uncompressed,
                encoding: Encoding::Plain,
                offset,
                uncomp: page.1,
                comp: page.2,
                num_values,
                min_value: Some(mn),
                max_value: Some(mx),
                null_count: Some(0),
            });
        };

        for rows in rg_rows {
            let rg_start = fb.len();
            let n = rows.len();
            let (mut xmins, mut ymins, mut xmaxs, mut ymaxs) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            let (mut ids, mut colls, mut dts, mut clouds, mut plats, mut reds, mut nirs) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            for r in rows {
                overall_bbox[0] = overall_bbox[0].min(r.bbox[0]);
                overall_bbox[1] = overall_bbox[1].min(r.bbox[1]);
                overall_bbox[2] = overall_bbox[2].max(r.bbox[2]);
                overall_bbox[3] = overall_bbox[3].max(r.bbox[3]);
                xmins.push(r.bbox[0]);
                ymins.push(r.bbox[1]);
                xmaxs.push(r.bbox[2]);
                ymaxs.push(r.bbox[3]);
                ids.push(r.id);
                colls.push(r.collection);
                dts.push(r.datetime_ms);
                clouds.push(r.cloud_cover);
                plats.push(r.platform);
                reds.push(r.red_href);
                nirs.push(r.nir_href);
            }
            let mut cols = Vec::new();
            let push_f64 = |fb: &mut ParquetFixtureBuilder,
                            cols: &mut Vec<FixtureChunk>,
                            path: &[&str],
                            vals: &[f64]| {
                let mn = vals
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
                    .to_le_bytes()
                    .to_vec();
                let mx = vals
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)
                    .to_le_bytes()
                    .to_vec();
                push(
                    fb,
                    cols,
                    PhysicalType::Double,
                    path,
                    f64_page(vals),
                    vals.len(),
                    mn,
                    mx,
                );
            };
            let push_str = |fb: &mut ParquetFixtureBuilder,
                            cols: &mut Vec<FixtureChunk>,
                            path: &[&str],
                            vals: &[&str]| {
                let mn = (*vals.iter().min().unwrap()).as_bytes().to_vec();
                let mx = (*vals.iter().max().unwrap()).as_bytes().to_vec();
                push(
                    fb,
                    cols,
                    PhysicalType::ByteArray,
                    path,
                    str_page(vals),
                    vals.len(),
                    mn,
                    mx,
                );
            };
            push_f64(&mut fb, &mut cols, &["bbox", "xmin"], &xmins);
            push_f64(&mut fb, &mut cols, &["bbox", "ymin"], &ymins);
            push_f64(&mut fb, &mut cols, &["bbox", "xmax"], &xmaxs);
            push_f64(&mut fb, &mut cols, &["bbox", "ymax"], &ymaxs);
            push_str(&mut fb, &mut cols, &["id"], &ids);
            push_str(&mut fb, &mut cols, &["collection"], &colls);
            push(
                &mut fb,
                &mut cols,
                PhysicalType::Int64,
                &["datetime"],
                i64_page(&dts),
                dts.len(),
                (*dts.iter().min().unwrap()).to_le_bytes().to_vec(),
                (*dts.iter().max().unwrap()).to_le_bytes().to_vec(),
            );
            push_f64(&mut fb, &mut cols, &["eo:cloud_cover"], &clouds);
            push_str(&mut fb, &mut cols, &["platform"], &plats);
            push_str(&mut fb, &mut cols, &["assets", "red", "href"], &reds);
            push_str(&mut fb, &mut cols, &["assets", "nir", "href"], &nirs);
            fb.push_row_group(rg_start, n as i64, 256, cols);
        }

        fb.set_schema(vec![
            FixtureSchema::group("schema", Repetition::Required, 7),
            FixtureSchema::group("bbox", Repetition::Required, 4),
            FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("id", PhysicalType::ByteArray, Repetition::Required),
            FixtureSchema::leaf("collection", PhysicalType::ByteArray, Repetition::Required),
            FixtureSchema::timestamp_millis("datetime"),
            FixtureSchema::leaf("eo:cloud_cover", PhysicalType::Double, Repetition::Required),
            FixtureSchema::leaf("platform", PhysicalType::ByteArray, Repetition::Required),
            FixtureSchema::group("assets", Repetition::Required, 2),
            FixtureSchema::group("red", Repetition::Required, 1),
            FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
            FixtureSchema::group("nir", Repetition::Required, 1),
            FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
        ]);
        fb.add_kv(
            "geo",
            serde_json::json!({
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
            })
            .to_string(),
        );
        fb.set_column_orders(FixtureColumnOrders::TypeDefined(11));
        fb.finish().0
    }

    async fn open_geoparquet_from_rows(
        uri: &str,
        rg_rows: &[Vec<StacRow<'_>>],
    ) -> Arc<GeoparquetCatalog<MemoryByteStore>> {
        let store = Arc::new(MemoryByteStore::new());
        store.insert(uri, build_stac_geoparquet_bytes(rg_rows));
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

    #[tokio::test]
    async fn geoparquet_memory_store_catalog_conformance() {
        let ts_june_ms = (parse_iso_datetime_bounds_ns("2024-06-15T12:00:00Z")
            .unwrap()
            .0
            / 1_000_000) as i64;
        let ts_sept_ms = (parse_iso_datetime_bounds_ns("2024-09-15T12:00:00Z")
            .unwrap()
            .0
            / 1_000_000) as i64;

        let catalog = open_geoparquet_from_rows(
            "https://cdn.example/conformance_items.parquet",
            &[
                vec![StacRow {
                    id: "item_june_clear",
                    collection: "sentinel-2-l2a",
                    bbox: [-122.6, 37.6, -122.35, 37.9],
                    datetime_ms: ts_june_ms,
                    cloud_cover: 8.0,
                    platform: "sentinel-2b",
                    red_href: "https://cdn.example/june_red.tif",
                    nir_href: "https://cdn.example/june_nir.tif",
                }],
                vec![StacRow {
                    id: "item_sept_cloudy",
                    collection: "sentinel-2-l2a",
                    bbox: [-122.45, 37.6, -122.2, 37.9],
                    datetime_ms: ts_sept_ms,
                    cloud_cover: 45.0,
                    platform: "sentinel-2a",
                    red_href: "https://cdn.example/sept_red.tif",
                    nir_href: "https://cdn.example/sept_nir.tif",
                }],
            ],
        )
        .await;

        let spec = ConformanceSpec {
            backend: "GeoparquetCatalog<MemoryByteStore>",
            expected_len: 2,
            supports_sync_query: false,
            supports_named_assets: true,
            inside_bbox_3857: wgs84_bbox_to_3857([-122.50, 37.70, -122.30, 37.80]),
            expected_inside_uris: &[
                "https://cdn.example/sept_red.tif",
                "https://cdn.example/june_red.tif",
            ],
            disjoint_bbox_3857: wgs84_bbox_to_3857([10.0, 10.0, 11.0, 11.0]),
            scan_limit: Some((1, &["https://cdn.example/sept_red.tif"])),
            datetime: Some(DatetimeConformance {
                matching_range: "2024-06-01/2024-06-30",
                expected_matching_uris: &["https://cdn.example/june_red.tif"],
                disjoint_range: "2023-01-01/2023-12-31",
            }),
            cql2: Some(Cql2Conformance {
                matching_filter: "eo:cloud_cover <= 15 AND platform = 'sentinel-2b'",
                expected_matching_uris: &["https://cdn.example/june_red.tif"],
                non_matching_filter: "eo:cloud_cover < 5",
                invalid_filter: "(eo:cloud_cover < 10",
            }),
        };

        assert_scene_catalog_conformance(catalog.as_ref(), &spec).await;
    }

    #[tokio::test]
    async fn scene_catalog_cross_backend_agreement() {
        let scenes = shared_scenes();
        let inmem = build_shared_in_memory_catalog(&scenes);
        let mosaic = build_shared_mosaic_json_catalog(&scenes);
        let rows: Vec<StacRow<'_>> = scenes
            .iter()
            .map(|s| StacRow {
                id: s.id,
                collection: s.collection,
                bbox: s.bbox_wgs84,
                datetime_ms: (parse_iso_datetime_bounds_ns(s.datetime_iso).unwrap().0 / 1_000_000)
                    as i64,
                cloud_cover: s.cloud_cover,
                platform: s.platform,
                red_href: s.red_href,
                nir_href: s.nir_href,
            })
            .collect();
        let geoparquet =
            open_geoparquet_from_rows("https://cdn.example/shared/scenes.parquet", &[rows]).await;

        let inmem_west =
            verify_shared_fixture_backend(&inmem, "InMemoryCatalog", 4, true, true, false, false)
                .await;
        let mosaic_west = verify_shared_fixture_backend(
            &mosaic,
            "MosaicJsonCatalog",
            2,
            true,
            false,
            false,
            false,
        )
        .await;
        let geoparquet_west = verify_shared_fixture_backend(
            geoparquet.as_ref(),
            "GeoparquetCatalog<MemoryByteStore>",
            4,
            false,
            true,
            true,
            true,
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
                "https://cdn.example/shared/s3_sep_nir.tif",
                "https://cdn.example/shared/s2_jun_nir.tif",
                "https://cdn.example/shared/s1_mar_nir.tif",
            ]
        );
    }
}
