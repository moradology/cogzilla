//! Uneven 1-D longitude and latitude axes across `/zarr/*` routes (#3281).

use super::test_fixtures::{TempDirGuard, make_temp_dir, write_geo_zarr_v3_grid};
use super::tests::{read_npy_f32, zarr_get, zarr_req};
use super::*;
use cogzilla_zarr::fixture::ZarrFixtureBuilder;
use hyper::{Method, StatusCode};
use serde_json::{Value, json};

const LONS: [f64; 9] = [5., 25., 60., 100., 150., 200., 250., 300., 350.];
const LATS: [f64; 4] = [60., 20., -10., -70.];

fn engine() -> Arc<crate::TileEngine> {
    Arc::new(crate::TileEngine::new(8 * 1024 * 1024))
}

/// A store whose samples hold their column index.
fn column_store(tag: &str, xs: &[f64], ys: &[f64]) -> (TempDirGuard, String) {
    let dir = make_temp_dir(tag);
    let vals: Vec<f32> = (0..xs.len() * ys.len())
        .map(|i| (i % xs.len()) as f32)
        .collect();
    let url = write_geo_zarr_v3_grid(&dir.0, xs, ys, &vals);
    (dir, url)
}

async fn npy(engine: &Arc<crate::TileEngine>, uri: &str) -> Vec<f32> {
    let (st, _, body) = zarr_get(engine, uri).await;
    assert_eq!(st, StatusCode::OK, "{uri}: {body:?}");
    read_npy_f32(&body)
}

async fn band_stats(
    engine: &Arc<crate::TileEngine>,
    url: &str,
    query: &str,
    geometry: Value,
) -> Value {
    let uri = format!("/zarr/statistics?url={url}&variable=band&{query}");
    let feature = json!({"type": "Feature", "properties": {}, "geometry": geometry});
    let (st, _, body) = zarr_req(
        engine,
        Method::POST,
        &uri,
        Some(("content-type", "application/json")),
        Bytes::from(feature.to_string()),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{uri}: {body:?}");
    let body: Value = serde_json::from_slice(&body).unwrap();
    body["properties"]["statistics"]["b1"].clone()
}

fn rect([w, s, e, n]: [f64; 4]) -> Value {
    json!([[[w, s], [e, s], [e, n], [w, n], [w, s]]])
}

fn circular_nearest(xs: &[f64], lon: f64) -> f32 {
    let distance = |x: f64| {
        let d = (x - lon).rem_euclid(360.);
        d.min(360. - d)
    };
    (0..xs.len())
        .min_by(|&a, &b| distance(xs[a]).total_cmp(&distance(xs[b])))
        .unwrap() as f32
}

#[tokio::test]
async fn point_and_tiles_pick_the_circular_nearest_column() {
    let engine = engine();
    let mut descending = LONS.to_vec();
    descending.reverse();
    for xs in [LONS.to_vec(), descending] {
        let (_dir, url) = column_store("uneven_nearest", &xs, &LATS);
        for lon in [-4.9, -2.6, -2.4, 0., 4., -10., 179.9, -179.9] {
            let uri = format!("/zarr/point/{lon},0?url={url}&variable=band");
            let (st, _, body) = zarr_get(&engine, &uri).await;
            assert_eq!(st, StatusCode::OK, "{uri}: {body:?}");
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                body["values"][0].as_f64().unwrap() as f32,
                circular_nearest(&xs, lon),
                "{lon}"
            );
        }
        // Both tile matrix sets place columns linearly in longitude.
        for (tile, west, width) in [
            ("WebMercatorQuad/0/0/0", -180., 360.),
            ("WebMercatorQuad/1/0/0", -180., 180.),
            ("WebMercatorQuad/1/1/0", 0., 180.),
            ("WorldCRS84Quad/0/0/0", -180., 180.),
            ("WorldCRS84Quad/0/1/0", 0., 180.),
        ] {
            let plane = npy(
                &engine,
                &format!(
                    "/zarr/tiles/{tile}.npy?url={url}&variable=band&return_mask=false\
                     &resampling=nearest"
                ),
            )
            .await;
            assert_eq!(plane.len(), 256 * 256);
            for (px, &got) in plane[128 * 256..129 * 256].iter().enumerate() {
                let lon = west + (px as f64 + 0.5) * width / 256.;
                assert_eq!(
                    got,
                    circular_nearest(&xs, lon),
                    "{tile} column {px} ({lon})"
                );
            }
        }
    }
}

#[tokio::test]
async fn bbox_is_the_same_a_full_turn_away() {
    let engine = engine();
    let (_dir, url) = column_store("uneven_bbox", &LONS, &LATS);
    for resampling in ["nearest", "bilinear", "cubic", "average"] {
        // The second pair ends exactly on the seam.
        for (a, b) in [
            ("-6,-5,0,5", "354,-5,360,5"),
            ("-10.5,-5,-2.5,5", "349.5,-5,357.5,5"),
        ] {
            let mut planes = Vec::new();
            for bbox in [a, b] {
                planes.push(
                    npy(
                        &engine,
                        &format!(
                            "/zarr/bbox/{bbox}/24x8.npy?url={url}&variable=band\
                             &return_mask=false&resampling={resampling}"
                        ),
                    )
                    .await,
                );
            }
            assert!(planes[0].iter().all(|v| v.is_finite()), "{resampling} {a}");
            for (i, (x, y)) in planes[0].iter().zip(&planes[1]).enumerate() {
                assert!((x - y).abs() < 1e-5, "{resampling} {a} [{i}]: {x} vs {y}");
            }
        }
    }
    // Bilinear blends columns 8 (350°) and 0 (5°) over the 15° between them.
    let plane = npy(
        &engine,
        &format!(
            "/zarr/bbox/-10,-5,5,5/15x4.npy?url={url}&variable=band&return_mask=false\
             &resampling=bilinear"
        ),
    )
    .await;
    for (px, got) in plane[..15].iter().enumerate() {
        let want = 8. * (1. - (px as f32 + 0.5) / 15.);
        assert!((got - want).abs() < 1e-4, "column {px}: {got} vs {want}");
    }
}

#[tokio::test]
async fn statistics_do_not_double_count_the_seam() {
    let engine = engine();
    let (_dir, url) = column_store("uneven_seam_stats", &LONS, &LATS);
    // Row 2 spans [-40, 5]. The seam at -2.5° splits the box between cells of 32.5° and 17.5°.
    let rows = 9. / 45.;
    let (west, east) = (3.5 / 32.5 * rows, 2.5 / 17.5 * rows);
    let (a, b) = (rect([-6., -9., 0., 0.]), rect([354., -9., 360., 0.]));
    for geometry in [
        json!({"type": "Polygon", "coordinates": a}),
        json!({"type": "Polygon", "coordinates": b}),
    ] {
        let st = band_stats(&engine, &url, "area_weighted=false", geometry.clone()).await;
        let count = st["count"].as_f64().unwrap();
        assert!((count - west - east).abs() < 1e-6, "{st}");
        let mean = st["mean"].as_f64().unwrap();
        assert!((mean - 8. * west / (west + east)).abs() < 1e-4, "{st}");
        assert!(
            (st["valid_percent"].as_f64().unwrap() - 100.).abs() < 1e-6,
            "{st}"
        );
        // Weighted by ground area, the shares follow degrees of longitude.
        let st = band_stats(&engine, &url, "area_weighted=true", geometry).await;
        let mean = st["mean"].as_f64().unwrap();
        assert!((mean - 8. * 3.5 / 6.).abs() < 1e-4, "{st}");
    }
    // Two whole cells across the seam, one of them written again a full turn away, count once.
    let (a, b) = (rect([-35., -40., 15., 5.]), rect([325., -40., 357.5, 5.]));
    let geometry = json!({"type": "MultiPolygon", "coordinates": [a, b]});
    for (weighted, west_share) in [("false", 0.5), ("true", 32.5 / 50.)] {
        let query = format!("area_weighted={weighted}");
        let st = band_stats(&engine, &url, &query, geometry.clone()).await;
        assert!(
            (st["mean"].as_f64().unwrap() - 8. * west_share).abs() < 1e-4,
            "{st}"
        );
        assert_eq!(st["valid_pixels"], 2., "{st}");
        assert!(
            (st["valid_percent"].as_f64().unwrap() - 100.).abs() < 1e-6,
            "{st}"
        );
        if weighted == "false" {
            assert_eq!(st["count"], 2., "{st}");
        }
    }
}

#[tokio::test]
async fn regional_axis_is_not_periodic() {
    let engine = engine();
    let (_dir, url) = column_store("uneven_regional", &[150., 170., 210.], &LATS);
    for (lon, want) in [
        (-150., Some(2.)),
        (145., Some(0.)),
        (0., None),
        (120., None),
    ] {
        let uri = format!("/zarr/point/{lon},0?url={url}&variable=band");
        let (st, _, body) = zarr_get(&engine, &uri).await;
        let value = serde_json::from_slice::<Value>(&body).unwrap()["values"][0].as_f64();
        assert_eq!(st == StatusCode::OK, want.is_some(), "{lon}: {body:?}");
        assert_eq!(value, want, "{lon}");
    }
    let plane = npy(
        &engine,
        &format!(
            "/zarr/tiles/WorldCRS84Quad/0/1/0.npy?url={url}&variable=band&return_mask=false\
             &resampling=nearest"
        ),
    )
    .await;
    for (px, got) in plane[128 * 256..129 * 256].iter().enumerate() {
        let lon = (px as f64 + 0.5) * 180. / 256.;
        assert_eq!(got.is_finite(), lon > 140., "{lon}: {got}");
    }
}

/// A store on lon `[10, 12, 18, 30]` and lat `[8, 6, 0]`, optionally with declared cell bounds
/// whose centers sit off the middle. Returns its cell edges.
fn uneven_store(tag: &str, declared: bool, flip: bool) -> (TempDirGuard, String, [Vec<f64>; 2]) {
    let (mut xs, mut ys) = (vec![10., 12., 18., 30.], vec![8., 6., 0.]);
    let (mut ex, mut ey) = if declared {
        (vec![9., 11.5, 13., 27., 31.], vec![8.5, 7.5, 2., -1.])
    } else {
        (vec![9., 11., 15., 24., 36.], vec![9., 7., 3., -3.])
    };
    if flip {
        for v in [&mut xs, &mut ys, &mut ex, &mut ey] {
            v.reverse();
        }
    }
    let vals: Vec<f32> = (0..12u8).map(f32::from).collect();
    let (dir, url) = bounded_store(tag, [&xs, &ys], declared.then_some([&ex, &ey]), &vals);
    (dir, url, [ex, ey])
}

/// A store of `vals` on `[x, y]` centers, optionally with the cell edges as CF bounds.
fn bounded_store(
    tag: &str,
    [xs, ys]: [&[f64]; 2],
    edges: Option<[&[f64]; 2]>,
    vals: &[f32],
) -> (TempDirGuard, String) {
    let bytes = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut store = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"crs": "EPSG:4326"}));
    for (i, (name, centers)) in [("x", xs), ("y", ys)].into_iter().enumerate() {
        let bounds_name = format!("{name}_bounds");
        let attrs = if edges.is_some() {
            json!({"bounds": bounds_name})
        } else {
            json!({})
        };
        store = store.coord_f64(name, centers, attrs);
        if let Some(edges) = edges.map(|e| e[i]) {
            let n = centers.len() as u64;
            let pairs: Vec<f64> = edges.windows(2).flat_map(|w| [w[0], w[1]]).collect();
            store = store
                .array_meta(
                    &bounds_name,
                    &[n, 2],
                    &[n, 2],
                    "float64",
                    &[name, "nv"],
                    json!("NaN"),
                    json!({}),
                )
                .chunk(&bounds_name, &[0, 0], bytes(&pairs));
        }
    }
    let shape = [ys.len() as u64, xs.len() as u64];
    let dir = make_temp_dir(tag);
    store
        .array_meta(
            "band",
            &shape,
            &shape,
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk(
            "band",
            &[0, 0],
            vals.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .write_to_dir(&dir.0);
    let url = dir.0.to_string_lossy().to_string();
    (dir, url)
}

#[tokio::test]
async fn statistics_coverage_is_proportional_to_area() {
    let engine = engine();
    for (declared, flip) in [(false, false), (false, true), (true, false), (true, true)] {
        let (_dir, url, [ex, ey]) = uneven_store("uneven_coverage", declared, flip);
        let at = |edges: &[f64], i: usize, t: f64| edges[i] + t * (edges[i + 1] - edges[i]);
        for weighted in ["area_weighted=false", "area_weighted=true"] {
            let case = format!("declared={declared} flip={flip} {weighted}");
            // 20% by 10% of every cell, off its center.
            for (x, y) in (0..4).flat_map(|x| (0..3).map(move |y| (x, y))) {
                let (x0, x1) = (at(&ex, x, 0.65), at(&ex, x, 0.85));
                let (y0, y1) = (at(&ey, y, 0.1), at(&ey, y, 0.2));
                let ring = rect([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]);
                let polygon = json!({"type": "Polygon", "coordinates": ring});
                let st = band_stats(&engine, &url, weighted, polygon).await;
                assert_eq!(st["mean"], (y * 4 + x) as f64, "{case}: {st}");
                if weighted == "area_weighted=false" {
                    let count = st["count"].as_f64().unwrap();
                    assert!((count - 0.02).abs() < 1e-9, "{case} ({x}, {y}): {st}");
                }
                let want = cogzilla_zonal_area([x0, y0], [x1, y1]);
                if let Some(area) = st["area"].as_f64() {
                    assert!(
                        (area - want).abs() < 1e-6 * want,
                        "{case}: {area} vs {want}"
                    );
                }
            }
            // Half of column 0, all of columns 1 and 2, a quarter of column 3; same for rows.
            let (cx, cy) = ([0.5, 1., 1., 0.25], [0.25, 1., 0.5]);
            let (x0, x1) = (at(&ex, 0, 0.5), at(&ex, 3, 0.25));
            let (y0, y1) = (at(&ey, 0, 0.75), at(&ey, 2, 0.5));
            let ring = rect([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]);
            let polygon = json!({"type": "Polygon", "coordinates": ring});
            let st = band_stats(&engine, &url, weighted, polygon).await;
            let mut sums = (0., 0.);
            for (x, y) in (0..4).flat_map(|x| (0..3).map(move |y| (x, y))) {
                let mut weight = cx[x] * cy[y];
                if weighted == "area_weighted=true" {
                    let edge = |e: &[f64], i, last: usize, lo: f64, hi: f64| {
                        let a = if i == 0 { at(e, 0, lo) } else { e[i] };
                        let b = if i == last { at(e, last, hi) } else { e[i + 1] };
                        (a, b)
                    };
                    let (xa, xb) = edge(&ex, x, 3, 0.5, 0.25);
                    let (ya, yb) = edge(&ey, y, 2, 0.75, 0.5);
                    weight = cogzilla_zonal_area([xa, ya], [xb, yb]);
                }
                sums.0 += weight;
                sums.1 += weight * (y * 4 + x) as f64;
            }
            let mean = st["mean"].as_f64().unwrap();
            assert!((mean - sums.1 / sums.0).abs() < 1e-5, "{case}: {st}");
            if weighted == "area_weighted=false" {
                let count = st["count"].as_f64().unwrap();
                assert!(
                    (count - sums.0).abs() < 1e-6,
                    "{case}: {count} vs {}",
                    sums.0
                );
            }
        }
    }
}

fn cogzilla_zonal_area(a: [f64; 2], b: [f64; 2]) -> f64 {
    cogzilla_zonal::wgs84::geographic_cell_area_m2(a, b).abs()
}

/// Declared CF bounds own their cells, even where the center across the seam is nearer.
#[tokio::test]
async fn declared_bounds_decide_the_seam() {
    let engine = engine();
    let xs = [5., 15., 60., 100., 150., 200., 250., 300., 350.];
    // The last cell reaches 15° past the start of the first one.
    let ex = [0., 10., 37.5, 80., 125., 175., 225., 275., 325., 375.];
    let ey = [80., 40., 5., -40., -90.];
    let vals: Vec<f32> = (0..36u8).map(|i| f32::from(i % 9)).collect();
    let (_dir, url) = bounded_store("declared_seam", [&xs, &LATS], Some([&ex, &ey]), &vals);
    for (lon, want) in [(-1., 8.), (359., 8.), (1., 0.), (10.5, 1.)] {
        let uri = format!("/zarr/point/{lon},0?url={url}&variable=band");
        let (st, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(st, StatusCode::OK, "{uri}: {body:?}");
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["values"][0], want, "{lon}");
    }
    // Coverage agrees with the point values: 2° of a 35° cell and 1° of a 10° one.
    let polygon = json!({"type": "Polygon", "coordinates": rect([-2., -9., 1., 0.])});
    let st = band_stats(&engine, &url, "area_weighted=false", polygon).await;
    let (west, east) = (2. / 35. * 0.2, 1. / 10. * 0.2);
    let (count, mean) = (st["count"].as_f64().unwrap(), st["mean"].as_f64().unwrap());
    assert!((count - west - east).abs() < 1e-6, "{st}");
    assert!((mean - 8. * west / (west + east)).abs() < 1e-4, "{st}");

    // Interpolation runs from center to center and meets halfway on the declared edge.
    for resampling in ["bilinear", "cubic"] {
        let mut planes = Vec::new();
        for bbox in ["-10,-5,5,5", "350,-5,365,5"] {
            let uri = format!(
                "/zarr/bbox/{bbox}/150x4.npy?url={url}&variable=band&return_mask=false\
                 &resampling={resampling}"
            );
            planes.push(npy(&engine, &uri).await[..150].to_vec());
        }
        for (px, (a, b)) in planes[0].iter().zip(&planes[1]).enumerate() {
            assert!((a - b).abs() < 1e-4, "{resampling} [{px}]: {a} vs {b}");
            if resampling == "bilinear" {
                let lon = -10. + (px as f32 + 0.5) * 0.1;
                let t = if lon < 0. {
                    0.5 * (lon + 10.) / 10.
                } else {
                    0.5 + 0.5 * lon / 5.
                };
                assert!((a - 8. * (1. - t)).abs() < 1e-3, "{lon}: {a}");
            }
        }
        for (px, w) in planes[0].windows(2).enumerate() {
            assert!((w[0] - w[1]).abs() < 0.25, "{resampling} [{px}]: {w:?}");
        }
    }
}
