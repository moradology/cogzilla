//! `/zarr` vector-field algorithms over `variables=u,v`.

use super::test_fixtures::make_temp_dir;
use super::tests::zarr_get;
use crate::TileEngine;
use hyper::StatusCode;
use serde_json::json;
use std::sync::Arc;

/// A global 5.625° EPSG:4326 store with `u` (5..20 m/s westerlies varying by column) and `v`
/// (2 m/s; `v20`, 20 m/s) on `(y, x)`, and `small`, a coarser variable on its own `(y2, x2)` grid.
fn write_uv_store(dir: &std::path::Path) -> String {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let (nx, ny) = (64usize, 32usize);
    let axis = |n: usize, start: f64, step: f64| -> Vec<f64> {
        (0..n).map(|i| start + i as f64 * step).collect()
    };
    let bytes = |f: &dyn Fn(usize) -> f32, n: usize| -> Vec<u8> {
        (0..n).flat_map(|i| f(i).to_le_bytes()).collect()
    };
    let shape = [ny as u64, nx as u64];
    ZarrFixtureBuilder::v3()
        .consolidated(true)
        .group_attrs(json!({"crs": "EPSG:4326"}))
        .coord_f64("x", &axis(nx, -177.1875, 5.625), json!({}))
        .coord_f64("y", &axis(ny, 87.1875, -5.625), json!({}))
        .coord_f64("x2", &axis(nx / 2, -174.375, 11.25), json!({}))
        .coord_f64("y2", &axis(ny / 2, 84.375, -11.25), json!({}))
        .array_meta(
            "u",
            &shape,
            &shape,
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk(
            "u",
            &[0, 0],
            bytes(&|i| 5.0 + (i % nx % 4) as f32 * 5.0, nx * ny),
        )
        .array_meta(
            "v",
            &shape,
            &shape,
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("v", &[0, 0], bytes(&|_| 2.0, nx * ny))
        .array_meta(
            "v20",
            &shape,
            &shape,
            "float32",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk("v20", &[0, 0], bytes(&|_| 20.0, nx * ny))
        .array_meta(
            "small",
            &[16, 32],
            &[16, 32],
            "float32",
            &["y2", "x2"],
            json!("NaN"),
            json!({}),
        )
        .chunk("small", &[0, 0], bytes(&|_| 1.0, 16 * 32))
        .write_to_dir(dir);
    dir.to_string_lossy().to_string()
}

fn png_rgba(body: &[u8]) -> (u32, u32, Vec<u8>) {
    cogzilla_codec::decode_png_rgba(body).unwrap()
}

#[tokio::test]
async fn zarr_uv_glyph_tiles_join_seamlessly_and_match_one_bbox_render() {
    let tmp = make_temp_dir("uv_seam");
    let url = write_uv_store(&tmp.0);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for alg in ["wind_barbs", "quiver"] {
        let q = format!("url={url}&variables=u,v&algorithm={alg}");
        let get = async |uri: String| {
            let (st, _, body) = zarr_get(&engine, &uri).await;
            assert_eq!(
                st,
                StatusCode::OK,
                "{uri}: {}",
                String::from_utf8_lossy(&body)
            );
            png_rgba(&body)
        };
        let (_, _, left) = get(format!("/zarr/tiles/WebMercatorQuad/1/0/0.png?{q}")).await;
        let (_, _, right) = get(format!("/zarr/tiles/WebMercatorQuad/1/1/0.png?{q}")).await;
        let w = 20_037_508.342_789_244_f64;
        let (bw, bh, whole) = get(format!(
            "/zarr/bbox/{:?},0,{w:?},{w:?}/512x256.png?{q}&coord_crs=EPSG:3857&dst_crs=EPSG:3857",
            -w
        ))
        .await;
        assert_eq!((bw, bh), (512, 256));
        let row =
            |img: &[u8], width: usize, y: usize| img[y * width * 4..(y + 1) * width * 4].to_vec();
        for y in 0..256 {
            assert_eq!(
                [row(&left, 256, y), row(&right, 256, y)].concat(),
                row(&whole, 512, y),
                "{alg}: row {y}"
            );
        }
        // Some glyph crosses the seam: both sides of it are drawn in the same row.
        let alpha = |img: &[u8], x: usize, y: usize| img[(y * 256 + x) * 4 + 3];
        assert!(
            (0..256).any(|y| alpha(&left, 255, y) > 0 && alpha(&right, 0, y) > 0),
            "{alg}: no glyph crosses the seam"
        );
        assert!(
            left.chunks_exact(4).any(|p| p[3] == 0) && left.chunks_exact(4).any(|p| p[3] == 255)
        );

        // Repeated `variables=` reads the same pair as the comma-separated list.
        let repeated = format!(
            "/zarr/tiles/WebMercatorQuad/1/0/0.png?url={url}&variables=u&variables=v&algorithm={alg}"
        );
        assert_eq!(get(repeated).await.2, left);
    }

    let (st, _, npy) = zarr_get(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.npy?url={url}&variables=u,v&algorithm=vorticity"
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&npy));
    assert!(String::from_utf8_lossy(&npy[..128]).contains("(2, 256, 256)"));
    let (st, _, png) = zarr_get(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variables=u,v&algorithm=wind_png"
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(png_rgba(&png).0, 256);

    for bad in [
        "variables=u,small&algorithm=wind_barbs",
        "variables=u&algorithm=wind_barbs",
        "variables=u,v",
        "algorithm=quiver",
        "variables=u,v&variable=u&algorithm=quiver",
        "variables=u,v&algorithm=wind_barbs&algorithm_params=%7B%22spacing%22%3A4%7D",
    ] {
        let (st, _, body) = zarr_get(
            &engine,
            &format!("/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&{bad}"),
        )
        .await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "{bad}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    let (st, _, _) = zarr_get(
        &engine,
        &format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.npy?url={url}&variables=u,v&algorithm=wind_barbs"
        ),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
}

fn pixel_col(img: &[u8], width: usize, x: usize) -> Vec<u8> {
    img.chunks_exact(width * 4)
        .flat_map(|row| row[x * 4..x * 4 + 4].to_vec())
        .collect()
}

#[tokio::test]
async fn zarr_glyphs_keep_the_lattice_across_the_origin_with_a_half_pixel_buffer() {
    let tmp = make_temp_dir("uv_half_px");
    let url = write_uv_store(&tmp.0);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    // z2 tiles 2 and 3 meet at global pixel 256 east of the CRS origin; buffered by half a pixel,
    // their padded origins straddle it (-46.5 and 209.5 pixels): a 257-pixel tile each, sharing
    // the column centred on the seam.
    let get = async |x: u32| {
        let uri = format!(
            "/zarr/tiles/WebMercatorQuad/2/{x}/1.png?url={url}&variables=u,v20&algorithm=wind_barbs&buffer=0.5"
        );
        let (st, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(
            st,
            StatusCode::OK,
            "{uri}: {}",
            String::from_utf8_lossy(&body)
        );
        png_rgba(&body)
    };
    let ((lw, _, left), (_, _, right)) = (get(2).await, get(3).await);
    assert_eq!(lw, 257);
    let (shared_l, shared_r) = (pixel_col(&left, 257, 256), pixel_col(&right, 257, 0));
    assert!(
        shared_l.chunks_exact(4).any(|p| p[3] > 0),
        "a glyph crosses the seam"
    );
    assert_eq!(shared_l, shared_r);
}

/// Store with CF transverse Mercator `u`, `v` (central meridian 3°E) and `v9` (9°E) on the same
/// metre axes: identical numbers, different places.
fn write_cf_store(dir: &std::path::Path) -> String {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;
    let n = 16usize;
    let xs: Vec<f64> = (0..n)
        .map(|i| 300_000.0 + (i as f64 + 0.5) * 25_000.0)
        .collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| 5_400_000.0 - (i as f64 + 0.5) * 25_000.0)
        .collect();
    let tm = |lon0: f64| {
        json!({
            "grid_mapping_name": "transverse_mercator", "latitude_of_projection_origin": 0.0,
            "longitude_of_central_meridian": lon0, "scale_factor_at_central_meridian": 0.9996,
            "false_easting": 500_000.0, "false_northing": 0.0,
            "semi_major_axis": 6_378_137.0, "inverse_flattening": 298.257_223_563,
        })
    };
    let plane: Vec<u8> = (0..n * n).flat_map(|_| 10.0f32.to_le_bytes()).collect();
    let mut b = ZarrFixtureBuilder::v3()
        .consolidated(true)
        .coord_f64("x", &xs, json!({"axis": "X", "units": "m"}))
        .coord_f64("y", &ys, json!({"axis": "Y", "units": "m"}))
        .array_meta("gm3", &[], &[], "int32", &[], json!(0), tm(3.0))
        .array_meta("gm9", &[], &[], "int32", &[], json!(0), tm(9.0));
    for (name, gm) in [("u", "gm3"), ("v", "gm3"), ("v9", "gm9")] {
        let shape = [n as u64, n as u64];
        b = b
            .array_meta(
                name,
                &shape,
                &shape,
                "float32",
                &["y", "x"],
                json!("NaN"),
                json!({"grid_mapping": gm}),
            )
            .chunk(name, &[0, 0], plane.clone());
    }
    b.write_to_dir(dir);
    dir.to_string_lossy().to_string()
}

#[tokio::test]
async fn zarr_vector_pairs_refuse_other_projections_expressions_and_extra_bidx() {
    let tmp = make_temp_dir("uv_cf");
    let url = write_cf_store(&tmp.0);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let bbox = |vars: &str| {
        format!(
            "/zarr/bbox/-10,40,25,55/256x128.png?url={url}&variables={vars}&algorithm=quiver&uv_frame=earth"
        )
    };
    let (st, _, body) = zarr_get(&engine, &bbox("u,v")).await;
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    // Same axes, shape, EPSG (none) and CF name: only the central meridian differs.
    let (st, _, body) = zarr_get(&engine, &bbox("u,v9")).await;
    assert_eq!(
        st,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&body)
    );

    let tmp = make_temp_dir("uv_reject");
    let url = write_uv_store(&tmp.0);
    for bad in ["expression=b1*2", "bidx=1&bidx=2"] {
        let uri = format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.png?url={url}&variables=u,v&algorithm=wind_barbs&{bad}"
        );
        let (st, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(
            st,
            StatusCode::BAD_REQUEST,
            "{bad}: {}",
            String::from_utf8_lossy(&body)
        );
    }
}

#[test]
fn buffered_tile_size_is_checked_for_every_tile_path() {
    use super::render::buffered_tile_dim;
    assert_eq!(
        buffered_tile_dim(256, 0.5, 4096, "WebMercatorQuad").unwrap(),
        257
    );
    assert!(buffered_tile_dim(4096, 256.0, 4096, "WebMercatorQuad").is_err());
}

#[tokio::test]
async fn zarr_float64_vector_tiles_preserve_contours_and_band_areas() {
    use cogzilla_zarr::fixture::ZarrFixtureBuilder;

    let tmp = make_temp_dir("wide_vector");
    let base = 1e9_f64;
    let high = base + 2.;
    ZarrFixtureBuilder::v2()
        .consolidated(true)
        .lat_lon_f64(&[45., -45.], &[-90., 90.])
        .array_meta(
            "z",
            &[2, 2],
            &[2, 2],
            "<f8",
            &["y", "x"],
            json!("NaN"),
            json!({}),
        )
        .chunk(
            "z",
            &[0, 0],
            [base, high, base, high]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .write_to_dir(&tmp.0);

    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for (algorithm, count) in [("contours", 1), ("isobands", 2)] {
        let uri = format!(
            "/zarr/tiles/WebMercatorQuad/0/0/0.geojson?url={}&variable=z&algorithm={algorithm}&increment=1&minz=1000000000.5&maxz=1000000001.5&buffer=0&resample=nearest",
            tmp.0.display()
        );
        let (status, _, body) = zarr_get(&engine, &uri).await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let fc: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let features = fc["features"].as_array().unwrap();
        assert_eq!(features.len(), count, "{algorithm}");
        if algorithm == "isobands" {
            for feature in features {
                let polygons: Vec<Vec<Vec<[f64; 2]>>> =
                    serde_json::from_value(feature["geometry"]["coordinates"].clone()).unwrap();
                let twice_area = polygons[0][0]
                    .windows(2)
                    .map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1])
                    .sum::<f64>();
                assert!(twice_area.abs() > 0.);
            }
        }
    }
}

#[tokio::test]
async fn zarr_uv_tiles_resample_by_crs_3289() {
    let tmp = make_temp_dir("uv_resample");
    let url = write_uv_store(&tmp.0);
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    for (tile, warps) in [
        ("WorldCRS84Quad/5/32/15", true),
        ("WGS1984Quad/5/32/15", false),
    ] {
        let get = async |query: &str| {
            let uri = format!(
                "/zarr/tiles/{tile}.npy?url={url}&variables=u,v&algorithm=divergence&{query}"
            );
            let (status, _, body) = zarr_get(&engine, &uri).await;
            let msg = String::from_utf8_lossy(&body);
            assert_eq!(status, StatusCode::OK, "{uri}: {msg}");
            body
        };
        let nearest = get("resampling=nearest&reproject=nearest").await;
        let bilinear = get("resampling=bilinear&reproject=bilinear").await;
        assert_ne!(nearest, bilinear, "{tile}: modes look alike");
        let want = if warps { &bilinear } else { &nearest };
        for query in [
            "reproject=bilinear&resampling=nearest",
            "resampling=nearest&reproject=bilinear",
        ] {
            assert!(get(query).await == *want, "{tile}?{query}");
        }
    }
}
