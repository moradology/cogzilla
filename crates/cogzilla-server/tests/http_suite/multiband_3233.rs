//! Numeric stack and per-band First parity with rio-tiler 9.6.1.
use crate::common::{
    TempDir, get, npy_elem_bytes, parse_npy, read_npy_elem_as_f64, test_engine,
    write_stac_item_json,
};
use cogzilla_proj::{TileCoord, tile_bounds_3857};
use cogzilla_raster::SampleType;
use cogzilla_server::TileEngine;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

const BOUNDS: [f64; 4] = [
    -122.6953125,
    37.71859032558816,
    -122.34375,
    37.996162679728116,
];
const TILE: &str = "tiles/WebMercatorQuad/10/163/395";
const SIDE: usize = 256;

fn source() -> GeoTiffBuilder {
    GeoTiffBuilder::new(16, 16)
        .bounds(tile_bounds_3857(TileCoord::new(10, 163, 395)).to_array())
        .epsg(3857)
}

fn mosaic(dir: &TempDir, front: &Path, rear: &Path) -> PathBuf {
    let path = dir.join("mosaic.json");
    fs::write(
        &path,
        json!({
            "mosaicjson":"0.0.3", "minzoom":8, "maxzoom":12, "quadkey_zoom":10,
            "bounds":BOUNDS, "center":[-122.5,37.85,10], "tiles":{"0230102033":[front,rear]}
        })
        .to_string(),
    )
    .unwrap();
    path
}

async fn read_tile(
    engine: &Arc<TileEngine>,
    url: &str,
    kind: SampleType,
    bands: usize,
) -> Vec<f64> {
    let resp = get(engine, url).await;
    assert_eq!(
        resp.status,
        200,
        "{url}: {}",
        String::from_utf8_lossy(&resp.body)
    );
    if url.contains(".npy?") {
        let npy = parse_npy(&resp.body);
        assert_eq!(npy.shape, [bands, SIDE, SIDE], "{url}");
        assert_eq!(npy.descr, kind.npy_descr(), "{url}");
        assert_eq!(
            npy.body.len(),
            bands * SIDE * SIDE * npy_elem_bytes(&npy.descr)
        );
        return npy
            .body
            .chunks_exact(npy_elem_bytes(&npy.descr))
            .map(|v| read_npy_elem_as_f64(&npy.descr, v))
            .collect();
    }
    let index = cogzilla_tiff::parse_cog(&resp.body).unwrap();
    let ifd = index.full_res();
    assert_eq!(ifd.sample_type, kind, "{url}");
    assert_eq!(
        usize::from(cogzilla_tiler::output::select::data_band_count(ifd)),
        bands,
        "{url}"
    );
    use cogzilla_raster::{BandIndex, SampleValue};
    let mut values = Vec::with_capacity(bands * SIDE * SIDE);
    for b in 1..=bands as u16 {
        let block = index
            .block(0, (0, 0), BandIndex::new(b).unwrap())
            .unwrap()
            .unwrap();
        let plane = block.decode_from_slice(&resp.body).unwrap();
        assert_eq!(plane.len(), SIDE * SIDE);
        for i in 0..SIDE * SIDE {
            let sample = plane.sample(i).unwrap();
            assert!(sample.valid, "{url} invalid band {b} sample {i}");
            values.push(match sample.value {
                SampleValue::U8(v) => f64::from(v),
                SampleValue::U16(v) => f64::from(v),
                SampleValue::F64(v) => v,
                other => panic!("unexpected sample {other:?}"),
            });
        }
    }
    values
}

#[tokio::test]
async fn stac_npy_uses_each_assets_own_nodata() {
    let dir = TempDir::new("stac_fills");
    let a = dir.join("a.tif");
    let b = dir.join("b.tif");
    let item = dir.join("item.json");
    fs::write(
        &a,
        source()
            .nodata(Some(-2.))
            .build_typed_f64_fn(
                SampleType::Int32,
                1,
                |_, x, _| if x < 8 { -2. } else { 16_777_217. },
            ),
    )
    .unwrap();
    fs::write(
        &b,
        source()
            .nodata(Some(-9999.))
            .build_typed_f64_fn(
                SampleType::Float64,
                1,
                |_, x, _| if x >= 8 { -9999. } else { 23.125 },
            ),
    )
    .unwrap();
    write_stac_item_json(&item, "stack", BOUNDS, &[("a", &a), ("b", &b)]);
    let engine = test_engine();
    for (first, second, left, right) in [
        ("a", "b", [-2., 23.125], [16_777_217., -9999.]),
        ("b", "a", [23.125, -2.], [-9999., 16_777_217.]),
    ] {
        let query = format!(
            "url={}&assets={first}&assets={second}&return_mask=false&resampling=nearest",
            item.display()
        );
        let url = format!("/stac/{TILE}.npy?{query}");
        let values = read_tile(&engine, &url, SampleType::Float64, 2).await;
        for (i, v) in values.iter().enumerate() {
            let expected = if i % SIDE < SIDE / 2 { left } else { right };
            assert_eq!(*v, expected[i / (SIDE * SIDE)], "{url} sample {i}");
        }
        for (extra, expected) in [("", None), ("&nodata=-7", Some(-7.))] {
            let tif = get(&engine, &format!("/stac/{TILE}.tif?{query}{extra}")).await;
            assert_eq!(tif.status, 200);
            let idx = cogzilla_tiff::parse_cog(&tif.body).unwrap();
            assert_eq!(idx.nodata_f64, expected);
        }
    }
}

#[tokio::test]
async fn first_fills_only_missing_bands() {
    for (kind, high) in [
        (SampleType::Uint16, 1000.),
        (SampleType::Float64, 1000.),
        (SampleType::Uint8, 100.),
    ] {
        let dir = TempDir::new("first_holes");
        let front = dir.join("front.tif");
        let rear = dir.join("rear.tif");
        fs::write(
            &front,
            source()
                .nodata(Some(0.))
                .build_typed_f64_fn(kind, 3, |b, x, _| if b == 0 && x < 8 { 0. } else { high }),
        )
        .unwrap();
        fs::write(
            &rear,
            source()
                .nodata(Some(0.))
                .build_typed_f64_fn(kind, 3, |_, _, _| 7.),
        )
        .unwrap();
        let path = mosaic(&dir, &front, &rear);
        let engine = test_engine();
        for (ext, mask) in [("npy", false), ("tif", false), ("npy", true), ("tif", true)] {
            let url = format!(
                "/mosaicjson/{TILE}.{ext}?url={}&pixel_selection=first&resampling=nearest&return_mask={mask}",
                path.display()
            );
            let planes = 3 + usize::from(mask && ext == "npy");
            let values = read_tile(&engine, &url, kind, planes).await;
            let (data, alpha) = values.split_at(3 * SIDE * SIDE);
            assert!(alpha.iter().all(|&v| v > 0.), "{url}");
            for (i, v) in data.iter().enumerate() {
                let expected = if i < SIDE * SIDE && i % SIDE < SIDE / 2 {
                    7.
                } else {
                    high
                };
                assert_eq!(*v, expected, "{kind:?} {url} sample {i}");
            }
        }
    }
}

#[tokio::test]
async fn full_stack_default_and_explicit_bidx() {
    let dir = TempDir::new("wide_stack");
    let path = dir.join("stack.tif");
    let rear = dir.join("rear.tif");
    let kind = SampleType::Uint16;
    fs::write(
        &path,
        source().build_typed_f64_fn(kind, 16, |b, _, _| (b + 1) as f64),
    )
    .unwrap();
    fs::write(&rear, source().build_typed_f64_fn(kind, 16, |_, _, _| 99.)).unwrap();
    let catalog = mosaic(&dir, &path, &rear);
    let engine = test_engine();
    let bidx = (1..=16).map(|b| format!("&bidx={b}")).collect::<String>();
    for (route, file) in [("cog", &path), ("mosaicjson", &catalog)] {
        for ext in ["npy", "tif"] {
            for selection in ["", "&return_mask=false", bidx.as_str()] {
                let url = format!("/{route}/{TILE}.{ext}?url={}{selection}", file.display());
                let mask = ext == "npy" && selection != "&return_mask=false";
                let values = read_tile(&engine, &url, kind, 16 + usize::from(mask)).await;
                let (data, alpha) = values.split_at(16 * SIDE * SIDE);
                assert!(alpha.iter().all(|&v| v == f64::from(u16::MAX)), "{url}");
                for (i, v) in data.iter().enumerate() {
                    assert_eq!(*v, (i / (SIDE * SIDE) + 1) as f64, "{url} sample {i}");
                }
            }
        }
        assert_eq!(
            get(
                &engine,
                &format!("/{route}/{TILE}.png?url={}{bidx}", file.display())
            )
            .await
            .status,
            400
        );
    }
}

#[tokio::test]
async fn stac_float32_npy_follows_expanded_and_reordered_asset_bands() {
    let dir = TempDir::new("stac_slots");
    let a = dir.join("a.tif");
    let b = dir.join("b.tif");
    let item = dir.join("item.json");
    fs::write(
        &a,
        source()
            .nodata(Some(-2.))
            .build_f32_fn(2, |band, x, _| if x < 8 { -2. } else { 10. + band as f32 }),
    )
    .unwrap();
    fs::write(
        &b,
        source().build_f32_fn(1, |_, x, _| if x < 8 { f32::NAN } else { 20. }),
    )
    .unwrap();
    write_stac_item_json(&item, "stack", BOUNDS, &[("a", &a), ("b", &b)]);
    let engine = test_engine();
    for (selection, right) in [
        ("", [10., 11., 20.]),
        ("&bidx=3&bidx=2&bidx=1", [20., 11., 10.]),
        ("&asset_bidx=a%7C2&asset_bidx=b%7C1,1", [11., 20., 20.]),
    ] {
        let url = format!(
            "/stac/{TILE}.npy?url={}&assets=a&assets=b&return_mask=false&resampling=nearest{selection}",
            item.display()
        );
        let values = read_tile(&engine, &url, SampleType::Float32, 3).await;
        for (plane, expected) in values.chunks_exact(SIDE * SIDE).zip(right) {
            assert_eq!(plane[SIDE - 1], expected, "{url}");
            if expected == 20. {
                assert!(plane[0].is_nan(), "{url} {}", plane[0]);
            } else {
                assert_eq!(plane[0], -2., "{url}");
            }
        }
    }
}

#[tokio::test]
async fn numeric_band_limit_rejects_oversized_defaults_without_losing_subset_access() {
    let dir = TempDir::new("stack_limit");
    let path = dir.join("wide.tif");
    let max = cogzilla_tiler::MAX_BIDX_BANDS;
    fs::write(
        &path,
        source().build_f32_fn(max + 1, |b, _, _| (b + 1) as f32),
    )
    .unwrap();
    let engine = test_engine();
    let url = format!("/cog/preview.npy?url={}&return_mask=false", path.display());
    let selection = (2..=max + 1)
        .map(|b| format!("&bidx={b}"))
        .collect::<String>();
    for suffix in [String::new(), format!("{selection}&bidx=1")] {
        let resp = get(&engine, &format!("{url}{suffix}")).await;
        assert_eq!(resp.status, 400);
        assert!(String::from_utf8_lossy(&resp.body).contains("bidx"));
    }
    let resp = get(&engine, &format!("{url}{selection}")).await;
    assert_eq!(resp.status, 200);
    let npy = parse_npy(&resp.body);
    assert_eq!(npy.shape, [max, 16, 16]);
    for (b, plane) in npy.as_f32().chunks_exact(256).enumerate() {
        assert!(plane.iter().all(|&v| v == (b + 2) as f32));
    }
}
