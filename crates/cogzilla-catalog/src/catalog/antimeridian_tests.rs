//! Antimeridian-crossing footprints in [`InMemoryCatalog`] (#2753): split scenes must only
//! match (and only consume `scan_limit`) inside their real footprint, and count once.

use super::*;

/// Index WGS84 scenes `(uri, bbox, priority, start_ns)` through the same split as the loaders.
fn catalog(spec: &[(String, [f64; 4], i64, Option<i128>)]) -> InMemoryCatalog {
    InMemoryCatalog::build_index(
        spec.iter()
            .map(|(uri, bb, priority, dt)| {
                let (bbox_3857, west) = wgs84_bbox_to_3857_parts(*bb);
                let entry = SceneEntry {
                    uri: uri.clone(),
                    bbox_3857,
                    priority: *priority,
                };
                ((entry, dt.map(|t| (t, t)), None), west)
            })
            .collect(),
    )
}

fn query(qb: [f64; 4], scan_limit: Option<usize>, sort: Option<bool>) -> CatalogQuery {
    CatalogQuery {
        bbox_3857: wgs84_bbox_to_3857(qb),
        wgs84_bbox: Some(qb),
        scan_limit,
        sort_by_datetime: sort,
        ..Default::default()
    }
}

fn run(cat: &InMemoryCatalog, q: &CatalogQuery) -> Vec<String> {
    let scenes: Vec<String> = cat
        .query_scenes_3857_sync(q)
        .unwrap()
        .iter()
        .map(|s| s.primary_href().unwrap().to_owned())
        .collect();
    let uris: Vec<String> = cat
        .query_scene_uris_3857_sync(q)
        .unwrap()
        .iter()
        .map(|u| u.as_slice()[0].as_ref().to_owned())
        .collect();
    assert_eq!(scenes, uris, "scene and URI paths disagree for {q:?}");
    scenes
}

#[test]
fn antimeridian_scene_does_not_consume_scan_limit_outside_footprint() {
    let spec = [
        ("/a.tif".to_owned(), [170.0, -10.0, -170.0, 10.0], 10, None),
        ("/b.tif".to_owned(), [-5.0, -10.0, 5.0, 10.0], 1, None),
    ];
    let cat = catalog(&spec);
    let cases: [([f64; 4], &[&str]); 5] = [
        ([0.0, 0.0, 0.0, 0.0], &["/b.tif"]),
        ([175.0, 0.0, 175.0, 0.0], &["/a.tif"]),
        ([-175.0, 0.0, -175.0, 0.0], &["/a.tif"]),
        // Spans both halves of A: A must be counted once, so limit 2 reaches only A.
        ([175.0, -1.0, -175.0, 1.0], &["/a.tif"]),
        ([-180.0, -1.0, 180.0, 1.0], &["/a.tif", "/b.tif"]),
    ];
    for (qb, want) in cases {
        assert_eq!(
            run(&cat, &query(qb, Some(1), None)),
            want[..1],
            "limit 1 at {qb:?}"
        );
        assert_eq!(
            run(&cat, &query(qb, Some(2), None)),
            want,
            "limit 2 at {qb:?}"
        );
        assert_eq!(
            run(&cat, &query(qb, None, None)),
            want,
            "no limit at {qb:?}"
        );
    }
    // The 3857 envelope query still sees each scene once.
    assert_eq!(
        cat.query_bbox_3857(-ORIGIN_SHIFT, -1.0, ORIGIN_SHIFT, 1.0),
        ["/a.tif", "/b.tif"]
    );
    // JSON loaders take the same split path.
    let json = r#"[{"url":"/a.tif","bbox":[170,-10,-170,10],"priority":10},
                   {"url":"/b.tif","bbox":[-5,-10,5,10],"priority":1}]"#;
    let loaded = InMemoryCatalog::from_json_str(json).unwrap();
    assert_eq!(run(&loaded, &query([0.0; 4], Some(1), None)), ["/b.tif"]);
}

/// Closed longitude intervals on `[-180, 180]` covered by a WGS84 west/east pair, with
/// `±180` treated as distinct edges (matching EPSG:3857 x extents).
fn oracle_lon_intervals(w: f64, e: f64) -> Vec<(f64, f64)> {
    if e - w >= 360.0 {
        vec![(-180.0, 180.0)]
    } else if w > e {
        vec![(w, 180.0), (-180.0, e)]
    } else if w < -180.0 {
        vec![(w + 360.0, 180.0), (-180.0, e)]
    } else if e > 180.0 {
        vec![(w, 180.0), (-180.0, e - 360.0)]
    } else {
        vec![(w, e)]
    }
}

fn oracle_intersects(a: [f64; 4], b: [f64; 4]) -> bool {
    let lat = a[1] <= b[3] && b[1] <= a[3];
    lat && oracle_lon_intervals(a[0], a[2]).iter().any(|&(a0, a1)| {
        oracle_lon_intervals(b[0], b[2])
            .iter()
            .any(|&(b0, b1)| a0 <= b1 && b0 <= a1)
    })
}

#[test]
fn antimeridian_differential_oracle_matches_exact_wgs84_selection() {
    let mut state: u64 = 0x2753_2753;
    let mut next = |n: u64| -> u64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % n
    };
    let fixed_lons: [(f64, f64); 9] = [
        (170.0, -170.0),
        (179.0, -179.0),
        (-180.0, 180.0),
        (170.0, 180.0),
        (-180.0, -170.0),
        (170.0, 190.0),
        (-190.0, -170.0),
        (-5.0, 5.0),
        (-170.0, -175.0),
    ];
    let mut spec = Vec::new();
    for i in 0..60 {
        let (w, e) = if i < fixed_lons.len() {
            fixed_lons[i]
        } else {
            let w = next(72) as f64 * 5.0 - 180.0;
            let len = [0.0, 5.0, 10.0, 40.0, 120.0][next(5) as usize];
            let e = w + len;
            // Wrap the east edge so long boxes become antimeridian-crossing `w > e` boxes.
            (w, if e > 180.0 { e - 360.0 } else { e })
        };
        let s = next(24) as f64 * 5.0 - 60.0;
        let n = (s + [0.0, 5.0, 20.0, 60.0][next(4) as usize]).min(60.0);
        let dt = (next(4) != 0).then(|| next(6) as i128 * 1_000_000_000);
        spec.push((format!("/s{i}.tif"), [w, s, e, n], next(5) as i64, dt));
    }
    let cat = catalog(&spec);

    // Priority order (stable by input order), as the index assigns scene ids.
    let mut by_priority: Vec<usize> = (0..spec.len()).collect();
    by_priority.sort_by_key(|&i| std::cmp::Reverse(spec[i].2));

    let mut queries: Vec<[f64; 4]> = vec![
        [0.0, 0.0, 0.0, 0.0],
        [180.0, 0.0, 180.0, 0.0],
        [-180.0, 0.0, -180.0, 0.0],
        [175.0, -5.0, -175.0, 5.0],
        [179.0, -60.0, -179.0, 60.0],
        [170.0, -10.0, 180.0, 10.0],
        [-180.0, -10.0, -170.0, 10.0],
        [-180.0, -60.0, 180.0, 60.0],
        [170.0, -20.0, 190.0, 20.0],
        [-190.0, -20.0, -170.0, 20.0],
        [100.0, -30.0, -100.0, 30.0],
    ];
    for _ in 0..120 {
        let w = next(72) as f64 * 5.0 - 180.0 + [0.0, 2.5][next(2) as usize];
        let len = [0.0, 1.0, 5.0, 30.0, 150.0, 300.0][next(6) as usize];
        let e = w + len;
        let e = if e > 180.0 && next(2) == 0 {
            e - 360.0
        } else {
            e.min(180.0)
        };
        let s = next(24) as f64 * 5.0 - 60.0;
        let n = (s + [0.0, 5.0, 30.0][next(3) as usize]).min(60.0);
        queries.push([w, s, e, n]);
    }

    let mut nonempty = 0;
    for qb in &queries {
        let hits: Vec<usize> = by_priority
            .iter()
            .copied()
            .filter(|&i| oracle_intersects(spec[i].1, *qb))
            .collect();
        nonempty += usize::from(!hits.is_empty());
        for sort in [None, Some(true)] {
            let mut ordered = hits.clone();
            if sort == Some(true) {
                // Stable: priority order breaks ties; undated scenes sort last.
                ordered.sort_by_key(|&i| std::cmp::Reverse(spec[i].3));
            }
            for limit in [Some(0), Some(1), Some(2), Some(5), None] {
                let want: Vec<String> = ordered
                    .iter()
                    .take(limit.unwrap_or(usize::MAX))
                    .map(|&i| spec[i].0.clone())
                    .collect();
                let got = run(&cat, &query(*qb, limit, sort));
                assert_eq!(got, want, "query {qb:?} limit {limit:?} sort {sort:?}");
            }
        }
    }
    assert!(
        nonempty > queries.len() / 2,
        "oracle too sparse: {nonempty}"
    );
}
