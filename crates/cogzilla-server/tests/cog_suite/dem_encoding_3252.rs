//! Check the actual HTTP payloads against the unstyled hillshade and exact DEM codes.

use crate::common::{TempDir, decode_png_rgba, get, parse_npy, post_json_raw, test_engine};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use serde_json::json;

const TILE: &str = "tiles/WebMercatorQuad/12/655/1583";

fn dem() -> GeoTiffBuilder {
    GeoTiffBuilder::new(256, 256)
        .options(cogzilla_tiff::geotiff::GeoTiffWriteOptions {
            tile_size: Some(128),
            ..Default::default()
        })
        .epsg(3857)
        .bounds(tile_bounds_3857(TileCoord::new(12, 655, 1583)).to_array())
}

#[tokio::test]
async fn hillshade_default_is_identity_and_explicit_gray_is_matplotlib() {
    let dir = TempDir::new("hillshade_3252");
    let path = dir.join("slopes.tif");
    // With horizontal light from the west, shade = floor(127.5 * (1 + gx/hypot(gx, 1))).
    // Invert it to reach all 24 non-identity entries along x=128.
    let data = dem().build_typed_f64_fn(SampleType::Float32, 1, |_, x, y| {
        let dot = ((f64::from(y) + 0.5) / 127.5 - 1.0).min(0.999);
        (f64::from(x) - 128.0) * dot / (1.0 - dot * dot).sqrt()
    });
    std::fs::write(&path, data).unwrap();
    let engine = test_engine();
    // rio-tiler's matplotlib gray ramp subtracts one at these indices.
    const DARKER: [u8; 24] = [
        33, 37, 41, 45, 49, 53, 57, 61, 66, 74, 82, 90, 98, 106, 114, 122, 132, 148, 164, 180, 196,
        212, 228, 244,
    ];
    for route in [TILE, "preview/256x256"] {
        let uri = |ext: &str| {
            format!(
                "/cog/{route}.{ext}?url={}&algorithm=hillshade&algorithm_params=%7B%22azimuth%22%3A270%2C%22angle_altitude%22%3A0%7D&resampling=nearest&return_mask=false",
                path.display()
            )
        };
        let raw = get(&engine, &uri("npy")).await;
        let default = get(&engine, &uri("png")).await;
        let named = get(&engine, &format!("{}&colormap_name=gray", uri("png"))).await;
        for r in [&raw, &default, &named] {
            assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        }
        let npy = parse_npy(&raw.body);
        assert_eq!(npy.descr, "|u1");
        assert_eq!(npy.shape, [1, 256, 256]);
        let (_, _, default) = decode_png_rgba(&default.body);
        let (_, _, named) = decode_png_rgba(&named.body);
        assert!(DARKER.iter().all(|v| npy.body.contains(v)));
        for (i, &v) in npy.body.iter().enumerate() {
            let g = v - u8::from(DARKER.contains(&v));
            assert_eq!(named[i * 4..][..4], [g, g, g, 255], "{route} gray {v}");
            assert_eq!(default[i * 4..][..4], [v, v, v, 255], "{route} default {v}");
        }
    }
}

#[tokio::test]
async fn terrainrgb_float64_half_steps() {
    let dir = TempDir::new("terrainrgb_3252");
    let path = dir.join("ties.tif");
    let data = dem().build_typed_f64_fn(SampleType::Float64, 1, |_, x, _| {
        [372.85, -0.05][(x / 128) as usize]
    });
    std::fs::write(&path, data).unwrap();
    let engine = test_engine();
    let [w, s, e, n] = tile_bounds_3857(TileCoord::new(12, 655, 1583)).to_array();
    let polygon = json!({"type":"Polygon","coordinates":[[[w,s],[e,s],[e,n],[w,n],[w,s]]]});
    for route in [
        TILE,
        "preview/256x256",
        &format!("bbox/{w},{s},{e},{n}/256x256"),
        "feature/256x256",
    ] {
        for (ext, mode) in [
            ("npy", "nearest"),
            ("png", "nearest"),
            ("npy", "bilinear"),
            ("png", "bilinear"),
        ] {
            let crs = if route.starts_with("feature") || route.starts_with("bbox") {
                "&coord_crs=EPSG:3857&dst_crs=EPSG:3857"
            } else {
                ""
            };
            let uri = format!(
                "/cog/{route}.{ext}?url={}&algorithm=terrainrgb&resampling={mode}&return_mask=false{crs}",
                path.display()
            );
            let response = if route.starts_with("feature") {
                post_json_raw(&engine, &uri, &polygon).await
            } else {
                get(&engine, &uri).await
            };
            assert_eq!(
                response.status,
                200,
                "{uri} {}",
                String::from_utf8_lossy(&response.body)
            );
            assert_terrain_pixels(&response.body, ext, 256);
        }
    }
}

fn assert_terrain_pixels(body: &[u8], ext: &str, size: usize) {
    let pixels = size * size;
    let expected = |i: usize| {
        if i % size < size / 2 {
            [1, 149, 48]
        } else {
            [1, 134, 160]
        }
    };
    if ext == "f32" {
        let planes: Vec<_> = body
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(planes.len(), pixels * 3);
        for i in 0..pixels {
            assert_eq!(
                [0, 1, 2].map(|c| planes[c * pixels + i]),
                expected(i).map(f32::from)
            );
        }
    } else if ext == "npy" {
        let npy = parse_npy(body);
        assert_eq!(npy.shape, [3, size, size]);
        assert_eq!(npy.descr, "|u1");
        for i in 0..pixels {
            let rgb = [0, 1, 2].map(|c| npy.body[c * pixels + i]);
            assert_eq!(rgb, expected(i), "NPY pixel {i}");
        }
    } else {
        let (width, height, rgba) = decode_png_rgba(body);
        assert_eq!((width as usize, height as usize), (size, size));
        for (i, px) in rgba.chunks_exact(4).enumerate() {
            let [r, g, b] = expected(i);
            assert_eq!(px, [r, g, b, 255], "PNG pixel {i}");
        }
    }
}

#[tokio::test]
async fn zarr_terrainrgb_float64_half_steps() {
    let dir = TempDir::new("zarr_terrainrgb_3252");
    let path = dir.join("dem.zarr");
    let row = [372.85_f64, 372.85, -0.05, -0.05];
    cogzilla_zarr::fixture::ZarrFixtureBuilder::v3()
        .lat_lon_f64(&[3.5, 2.5, 1.5, 0.5], &[0.5, 1.5, 2.5, 3.5])
        .array_meta(
            "dem",
            &[4, 4],
            &[4, 4],
            "float64",
            &["y", "x"],
            json!(0),
            json!({}),
        )
        .chunk(
            "dem",
            &[0, 0],
            row.repeat(4)
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .write_to_dir(&path);
    let engine = test_engine();
    for ext in ["npy", "png", "f32"] {
        let uri = format!(
            "/zarr/preview/4x4.{ext}?url={}&variable=dem&algorithm=terrainrgb&resampling=nearest&return_mask=false",
            path.display()
        );
        let response = get(&engine, &uri).await;
        assert_eq!(
            response.status,
            200,
            "{uri} {}",
            String::from_utf8_lossy(&response.body)
        );
        assert_terrain_pixels(&response.body, ext, 4);
    }
}
