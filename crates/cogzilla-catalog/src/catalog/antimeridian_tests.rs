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
/// `±180` treated as distinct edges (matching EPSG:3857 x extents) and shifted boxes
/// normalized by whole 360° turns.
fn oracle_lon_intervals(w: f64, e: f64) -> Vec<(f64, f64)> {
    if w > e {
        return vec![(w, 180.0), (-180.0, e)];
    }
    let span = e - w;
    if span >= 360.0 - 1e-9 {
        return vec![(-180.0, 180.0)];
    }
    if (-180.0..=180.0).contains(&w) && (-180.0..=180.0).contains(&e) {
        return vec![(w, e)];
    }
    let mut shift = ((w + 180.0) / 360.0).floor() * 360.0;
    let mut wn = w - shift;
    if wn >= 180.0 {
        shift += 360.0;
        wn = w - shift;
    } else if wn < -180.0 {
        shift -= 360.0;
        wn = w - shift;
    }
    let en = e - shift;
    if en <= 180.0 {
        vec![(wn, en)]
    } else {
        vec![(wn, 180.0), (-180.0, e - (shift + 360.0))]
    }
}

#[test]
fn shifted_and_ulp_excursion_longitudes_do_not_consume_greenwich_scan_limit() {
    let one_ulp_past_pos180 = f64::from_bits(180.0_f64.to_bits() + 1);
    let one_ulp_past_neg180 = -one_ulp_past_pos180;
    let shifted_cases: &[([f64; 4], [f64; 4])] = &[
        ([550.0, -10.0, 560.0, 10.0], [-165.0, 0.0, -165.0, 0.0]),
        ([-560.0, -10.0, -550.0, 10.0], [165.0, 0.0, 165.0, 0.0]),
        ([180.0, -10.0, 190.0, 10.0], [-175.0, 0.0, -175.0, 0.0]),
        ([-190.0, -10.0, -180.0, 10.0], [175.0, 0.0, 175.0, 0.0]),
        ([530.0, -10.0, 550.0, 10.0], [175.0, 0.0, 175.0, 0.0]),
        (
            [one_ulp_past_pos180, -10.0, one_ulp_past_pos180, 10.0],
            [-180.0, -10.0, -179.0, 10.0],
        ),
        (
            [one_ulp_past_neg180, -10.0, one_ulp_past_neg180, 10.0],
            [179.0, -10.0, 180.0, 10.0],
        ),
    ];

    for &(shifted_bbox, hit_query) in shifted_cases {
        let cat = catalog(&[
            ("/shifted.tif".into(), shifted_bbox, 10, None),
            ("/greenwich.tif".into(), [-5.0, -10.0, 5.0, 10.0], 1, None),
        ]);
        // Must not consume scan_limit=1 at Greenwich.
        assert_eq!(
            run(&cat, &query([0.0, 0.0, 0.0, 0.0], Some(1), None)),
            ["/greenwich.tif"],
            "shifted_bbox={shifted_bbox:?} leaked into Greenwich"
        );
        // Must still match inside its normalized footprint.
        assert_eq!(
            run(&cat, &query(hit_query, Some(1), None)),
            ["/shifted.tif"],
            "shifted_bbox={shifted_bbox:?} missed hit_query={hit_query:?}"
        );
    }

    // 1-ULP excursion on a wide box [-100, 180 + 1 ULP] must keep the western sliver at -180.
    let ulp_wide = catalog(&[(
        "/ulp_wide.tif".into(),
        [-100.0, -10.0, one_ulp_past_pos180, 10.0],
        10,
        None,
    )]);
    assert_eq!(
        run(&ulp_wide, &query([-180.0, 0.0, -180.0, 0.0], Some(1), None)),
        ["/ulp_wide.tif"]
    );

    // Shifted query [550, 560] must normalize to [-170, -160] and not match Greenwich.
    let shifted_q_cat = catalog(&[
        ("/greenwich.tif".into(), [-5.0, -10.0, 5.0, 10.0], 10, None),
        ("/target.tif".into(), [-170.0, -10.0, -160.0, 10.0], 1, None),
    ]);
    assert_eq!(
        run(
            &shifted_q_cat,
            &query([550.0, -10.0, 560.0, 10.0], Some(1), None)
        ),
        ["/target.tif"]
    );

    // Boundary checks: [180, 190] -> [-180, -170] (no +180 sliver), and
    // [-190, -180] -> [170, 180] (no -180 sliver).
    let cat_pos = catalog(&[(
        "/shifted_east.tif".into(),
        [180.0, -10.0, 190.0, 10.0],
        10,
        None,
    )]);
    assert_eq!(
        run(&cat_pos, &query([-180.0, 0.0, -180.0, 0.0], Some(1), None)),
        ["/shifted_east.tif"]
    );
    assert!(
        run(&cat_pos, &query([180.0, 0.0, 180.0, 0.0], Some(1), None)).is_empty(),
        "[180, 190] should normalize to [-180, -170] without a degenerate [180, 180] sliver"
    );

    let cat_neg = catalog(&[(
        "/shifted_west.tif".into(),
        [-190.0, -10.0, -180.0, 10.0],
        10,
        None,
    )]);
    assert_eq!(
        run(&cat_neg, &query([180.0, 0.0, 180.0, 0.0], Some(1), None)),
        ["/shifted_west.tif"]
    );
    assert!(
        run(&cat_neg, &query([-180.0, 0.0, -180.0, 0.0], Some(1), None)).is_empty(),
        "[-190, -180] should normalize to [170, 180] without a degenerate [-180, -180] sliver"
    );

    // Exact inclusive eastern endpoint for negative shifted crossings (e.g. [-190, 0.2]):
    // shift = -360, so e - (shift + 360) == 0.2 exactly (not (0.2 + 360) - 360).
    let neg_cross = catalog(&[(
        "/neg_cross.tif".into(),
        [-190.0, -10.0, 0.2, 10.0],
        10,
        None,
    )]);
    assert_eq!(
        run(&neg_cross, &query([0.2, 0.0, 0.2, 0.0], Some(1), None)),
        ["/neg_cross.tif"]
    );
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

#[test]
fn stac_feature_collection_splits_fiji_before_scan_limit() {
    let cat = InMemoryCatalog::from_json_str(
        r#"{
        "type":"FeatureCollection",
        "features":[
            {"type":"Feature","bbox":[170,-10,-170,10],"properties":{"priority":10},
             "assets":{"data":{"href":"/fiji.tif"}}},
            {"type":"Feature","bbox":[-1,-1,1,1],"properties":{"priority":1},
             "assets":{"data":{"href":"/greenwich.tif"}}}
        ]
    }"#,
    )
    .unwrap();
    let q = CatalogQuery {
        bbox_3857: [-1000., -1000., 1000., 1000.],
        scan_limit: Some(1),
        ..Default::default()
    };
    assert_eq!(run(&cat, &q), ["/greenwich.tif"]);
    for lon in [-175., 175.] {
        assert_eq!(
            run(&cat, &query([lon, 0., lon, 0.], None, None)),
            ["/fiji.tif"]
        );
    }
    let world = CatalogQuery {
        bbox_3857: [-ORIGIN_SHIFT, -1000., ORIGIN_SHIFT, 1000.],
        scan_limit: Some(2),
        ..Default::default()
    };
    assert_eq!(run(&cat, &world), ["/fiji.tif", "/greenwich.tif"]);
}
