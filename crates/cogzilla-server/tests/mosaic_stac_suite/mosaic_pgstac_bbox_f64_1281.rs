//! Regression tests for GitHub issue #1281:
//! Mosaic (`/mosaicjson`, `/mosaic/{name}`) and pgSTAC (`bbox`, `feature`, `statistics`)
//! must composite wide sources (`uint32`, `int32`, `float64`) in `f64` instead of pushing
//! them through `f32` while keeping the source dtype header.

use crate::common;
use std::fs;
use std::path::Path;

use bytes::BytesMut;
use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_kernel::{ColormapName, OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tiff::geotiff::{GeoTiffLayout, GeoTiffSample, GeoTiffWriteOptions};
use cogzilla_tiler::pgstac_ops::{
    AssetSpec, CrsMosaicParams, Look, PartSize, PlanesTile, StatsPlanesParams, Window,
    burn_polygon_counts, burn_polygon_mask, compute_band_statistics_from_planes,
    compute_feature_stats_planes, render_crs_bbox_mosaic, rings_on_grid,
};
use cogzilla_tiler::style::resolve::StyleInputs;
use cogzilla_zonal::PolygonMask;
use common::{TempDir, get, parse_npy, post_json, post_json_raw, test_engine};
use hyper::StatusCode;
use serde_json::{Value, json};

const W: u32 = 96;
const H: u32 = 64;
const BBOX: [f64; 4] = [0.0, 0.0, 9.6, 6.4];

fn write_wgs84_cog<T>(
    path: &Path,
    sample: GeoTiffSample,
    values: &[T],
    encode: impl Fn(&T, &mut BytesMut),
) {
    assert_eq!(values.len(), (W * H) as usize);
    let bytes =
        GeoTiffBuilder::new(W, H)
            .bounds(BBOX)
            .build_raw(1, sample, GeoTiffLayout::Planar, |buf| {
                for v in values {
                    encode(v, buf);
                }
            });
    fs::write(path, bytes).expect("write wgs84 cog");
}

fn single_scene_mosaicjson(path: &Path) -> Value {
    json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 10,
        "quadkey_zoom": 0,
        "bounds": BBOX,
        "tiles": { "": [path.to_string_lossy()] }
    })
}

fn two_scene_mosaicjson(s1: &Path, s2: &Path) -> Value {
    json!({
        "mosaicjson": "0.0.3",
        "minzoom": 0,
        "maxzoom": 10,
        "quadkey_zoom": 0,
        "bounds": BBOX,
        "tiles": { "": [s1.to_string_lossy(), s2.to_string_lossy()] }
    })
}

fn npy_band0_u32(bytes: &[u8]) -> Vec<u32> {
    let npy = parse_npy(bytes);
    assert_eq!(npy.descr, "<u4", "expected <u4 npy, got {}", npy.descr);
    let n_px = (W * H) as usize;
    assert_eq!(npy.shape[1..], [H as usize, W as usize]);
    npy.body[..n_px * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn npy_band0_i32(bytes: &[u8]) -> Vec<i32> {
    let npy = parse_npy(bytes);
    assert_eq!(npy.descr, "<i4", "expected <i4 npy, got {}", npy.descr);
    let n_px = (W * H) as usize;
    assert_eq!(npy.shape[1..], [H as usize, W as usize]);
    npy.body[..n_px * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn npy_band0_f64(bytes: &[u8]) -> Vec<f64> {
    let npy = parse_npy(bytes);
    assert_eq!(npy.descr, "<f8", "expected <f8 npy, got {}", npy.descr);
    let n_px = (W * H) as usize;
    assert_eq!(npy.shape[1..], [H as usize, W as usize]);
    npy.body[..n_px * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

async fn read_tif_band0_f64(
    engine: &cogzilla_api::TileEngine,
    dir: &Path,
    name: &str,
    bytes: &[u8],
) -> (SampleType, Vec<f64>) {
    let p = dir.join(name);
    fs::write(&p, bytes).expect("write temp tif");
    let cog = engine
        .tiler
        .open_cog(&p.to_string_lossy())
        .await
        .expect("open output tif");
    let ifd = cog.index.full_res();
    let st = ifd.sample_type;
    assert_eq!((ifd.width, ifd.height), (W, H));
    let n_tiles = (ifd.tiles_across * ifd.tiles_down) as usize;
    let idxs: Vec<Option<u32>> = (0..n_tiles).map(|i| Some(i as u32)).collect();
    let blocks = engine
        .tiler
        .get_blocks(&cog, 0, &idxs)
        .await
        .expect("decode output tif blocks");
    let band_refs: Vec<Option<&cogzilla_codec::DecodedBand>> = blocks
        .iter()
        .map(|t| t.as_ref().and_then(|t| t.bands.first()))
        .collect();
    let src = cogzilla_kernel::BandSource::new(
        ifd.width,
        ifd.height,
        ifd.tile_width,
        ifd.tile_height,
        0,
        0,
        ifd.tiles_across,
        ifd.tiles_down,
        &band_refs,
    );
    let mut vals = Vec::with_capacity((W * H) as usize);
    for r in 0..H as i32 {
        for c in 0..W as i32 {
            vals.push(src.sample_f64_checked(c, r));
        }
    }
    (st, vals)
}

fn bbox_feature_geojson() -> Value {
    json!({
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [BBOX[0], BBOX[1]],
                [BBOX[2], BBOX[1]],
                [BBOX[2], BBOX[3]],
                [BBOX[0], BBOX[3]],
                [BBOX[0], BBOX[1]]
            ]]
        }
    })
}

fn uint32_test_grid() -> Vec<u32> {
    let n_px = (W * H) as usize;
    let mut vals: Vec<u32> = (0..n_px as u32).map(|i| 16_777_216 + i).collect();
    // Put the exact sentinel values from issue #1281 in the first five pixels.
    vals[0] = 0;
    vals[1] = 4_294_967_295;
    vals[2] = 16_777_217;
    vals[3] = 4_294_967_294;
    vals[4] = 2_147_483_647;
    vals
}

fn int32_test_grid() -> Vec<i32> {
    let n_px = (W * H) as usize;
    let mut vals: Vec<i32> = (0..n_px as i32).map(|i| 16_777_216 + i).collect();
    vals[0] = 16_777_217;
    vals[1] = 2_147_483_646;
    vals[2] = -16_777_217;
    vals[3] = -2_147_483_647;
    vals
}

fn float64_test_grid() -> Vec<f64> {
    let n_px = (W * H) as usize;
    let mut vals: Vec<f64> = (0..n_px).map(|i| 0.6 + (i as f64) * 1e-12).collect();
    vals[0] = -1e300;
    vals[1] = 1e300;
    vals[2] = 0.6;
    vals[3] = 1.000_000_000_000_000_2;
    vals
}

#[tokio::test]
async fn mosaicjson_and_named_mosaic_bbox_feature_and_stats_preserve_exact_uint32_int32_float64() {
    let dir = TempDir::new("mosaic_bbox_f64_1281");
    let u32_vals = uint32_test_grid();
    let i32_vals = int32_test_grid();
    let f64_vals = float64_test_grid();

    let u32_path = dir.path().join("u32.tif");
    let i32_path = dir.path().join("i32.tif");
    let f64_path = dir.path().join("f64.tif");
    write_wgs84_cog(&u32_path, GeoTiffSample::U32, &u32_vals, |v, b| {
        b.extend_from_slice(&v.to_le_bytes())
    });
    write_wgs84_cog(&i32_path, GeoTiffSample::I32, &i32_vals, |v, b| {
        b.extend_from_slice(&v.to_le_bytes())
    });
    write_wgs84_cog(&f64_path, GeoTiffSample::F64, &f64_vals, |v, b| {
        b.extend_from_slice(&v.to_le_bytes())
    });

    let u32_mj_1 = dir.path().join("u32_1.json");
    let u32_mj_2 = dir.path().join("u32_2.json");
    let i32_mj_2 = dir.path().join("i32_2.json");
    let f64_mj_2 = dir.path().join("f64_2.json");
    let u32_doc_1 = single_scene_mosaicjson(&u32_path);
    let u32_doc_2 = two_scene_mosaicjson(&u32_path, &u32_path);
    let i32_doc_2 = two_scene_mosaicjson(&i32_path, &i32_path);
    let f64_doc_2 = two_scene_mosaicjson(&f64_path, &f64_path);
    fs::write(&u32_mj_1, serde_json::to_vec(&u32_doc_1).unwrap()).unwrap();
    fs::write(&u32_mj_2, serde_json::to_vec(&u32_doc_2).unwrap()).unwrap();
    fs::write(&i32_mj_2, serde_json::to_vec(&i32_doc_2).unwrap()).unwrap();
    fs::write(&f64_mj_2, serde_json::to_vec(&f64_doc_2).unwrap()).unwrap();

    let engine = test_engine();
    for (name, doc) in [
        ("u32_1281", &u32_doc_2),
        ("i32_1281", &i32_doc_2),
        ("f64_1281", &f64_doc_2),
    ] {
        let (st, _) = post_json(
            &engine,
            "/mosaic/register",
            &json!({ "name": name, "catalog": doc }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
    }

    let bbox_seg = format!("{},{},{},{}", BBOX[0], BBOX[1], BBOX[2], BBOX[3]);
    let dims = format!("{W}x{H}");
    let feat = bbox_feature_geojson();

    // 1. uint32 parity with /cog across /mosaicjson/bbox (1-scene, 2-scene, highest), /mosaic/{name}/bbox, /mosaicjson/feature (.npy & .tif)
    let cog_u32_resp = get(
        &engine,
        &format!("/cog/bbox/{bbox_seg}/{dims}.npy?url={}", u32_path.display()),
    )
    .await;
    assert_eq!(cog_u32_resp.status, StatusCode::OK);
    let cog_u32 = npy_band0_u32(&cog_u32_resp.body);
    assert_eq!(
        &cog_u32[..5],
        &[0, 4_294_967_295, 16_777_217, 4_294_967_294, 2_147_483_647]
    );

    for (label, uri) in [
        (
            "mosaicjson 1-scene npy",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}",
                u32_mj_1.display()
            ),
        ),
        (
            "mosaicjson 2-scene npy",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}",
                u32_mj_2.display()
            ),
        ),
        (
            "mosaicjson 2-scene highest npy",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}&pixel_selection=highest",
                u32_mj_2.display()
            ),
        ),
        (
            "named mosaic npy",
            format!("/mosaic/u32_1281/bbox/{bbox_seg}/{dims}.npy"),
        ),
    ] {
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}");
        assert_eq!(
            npy_band0_u32(&resp.body),
            cog_u32,
            "{label} must match /cog bit-for-bit"
        );
    }

    let feat_u32_resp = post_json_raw(
        &engine,
        &format!("/mosaicjson/feature/{dims}.npy?url={}", u32_mj_2.display()),
        &feat,
    )
    .await;
    assert_eq!(feat_u32_resp.status, StatusCode::OK);
    assert_eq!(
        npy_band0_u32(&feat_u32_resp.body),
        cog_u32,
        "mosaicjson feature npy must match /cog"
    );

    for (label, uri, fname) in [
        (
            "mosaicjson u32 tif",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.tif?url={}",
                u32_mj_2.display()
            ),
            "out_u32_mj.tif",
        ),
        (
            "named mosaic u32 tif",
            format!("/mosaic/u32_1281/bbox/{bbox_seg}/{dims}.tif"),
            "out_u32_named.tif",
        ),
    ] {
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}");
        let (out_st, out_vals) = read_tif_band0_f64(&engine, dir.path(), fname, &resp.body).await;
        assert_eq!(out_st, SampleType::Uint32, "{label} dtype");
        let got_u32: Vec<u32> = out_vals.iter().map(|&v| v as u32).collect();
        assert_eq!(
            got_u32, cog_u32,
            "{label} must preserve exact uint32 values"
        );
    }

    // 2. int32 parity with /cog (.npy & .tif)
    let cog_i32_resp = get(
        &engine,
        &format!("/cog/bbox/{bbox_seg}/{dims}.npy?url={}", i32_path.display()),
    )
    .await;
    assert_eq!(cog_i32_resp.status, StatusCode::OK);
    let cog_i32 = npy_band0_i32(&cog_i32_resp.body);
    assert_eq!(
        &cog_i32[..4],
        &[16_777_217, 2_147_483_646, -16_777_217, -2_147_483_647]
    );

    for (label, uri) in [
        (
            "mosaicjson i32 npy",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}",
                i32_mj_2.display()
            ),
        ),
        (
            "named mosaic i32 npy",
            format!("/mosaic/i32_1281/bbox/{bbox_seg}/{dims}.npy"),
        ),
    ] {
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}");
        assert_eq!(
            npy_band0_i32(&resp.body),
            cog_i32,
            "{label} must match /cog bit-for-bit"
        );
    }

    let resp = get(
        &engine,
        &format!(
            "/mosaicjson/bbox/{bbox_seg}/{dims}.tif?url={}",
            i32_mj_2.display()
        ),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let (out_st, out_vals) =
        read_tif_band0_f64(&engine, dir.path(), "out_i32_mj.tif", &resp.body).await;
    assert_eq!(out_st, SampleType::Int32);
    let got_i32: Vec<i32> = out_vals.iter().map(|&v| v as i32).collect();
    assert_eq!(got_i32, cog_i32);

    // 3. float64 parity with /cog (.npy & .tif) — including ±1e300 and 0.6!
    let cog_f64_resp = get(
        &engine,
        &format!("/cog/bbox/{bbox_seg}/{dims}.npy?url={}", f64_path.display()),
    )
    .await;
    assert_eq!(cog_f64_resp.status, StatusCode::OK);
    let cog_f64 = npy_band0_f64(&cog_f64_resp.body);
    assert_eq!(cog_f64[0].to_bits(), (-1e300_f64).to_bits());
    assert_eq!(cog_f64[1].to_bits(), 1e300_f64.to_bits());
    assert_eq!(cog_f64[2].to_bits(), 0.6_f64.to_bits());

    for (label, uri) in [
        (
            "mosaicjson f64 npy",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}",
                f64_mj_2.display()
            ),
        ),
        (
            "mosaicjson f64 highest npy",
            format!(
                "/mosaicjson/bbox/{bbox_seg}/{dims}.npy?url={}&pixel_selection=highest",
                f64_mj_2.display()
            ),
        ),
        (
            "named mosaic f64 npy",
            format!("/mosaic/f64_1281/bbox/{bbox_seg}/{dims}.npy"),
        ),
    ] {
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}");
        let got: Vec<u64> = npy_band0_f64(&resp.body)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let exp: Vec<u64> = cog_f64.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got, exp, "{label} must match /cog bit-for-bit");
    }

    let resp = get(
        &engine,
        &format!(
            "/mosaicjson/bbox/{bbox_seg}/{dims}.tif?url={}",
            f64_mj_2.display()
        ),
    )
    .await;
    assert_eq!(resp.status, StatusCode::OK);
    let (out_st, out_vals) =
        read_tif_band0_f64(&engine, dir.path(), "out_f64_mj.tif", &resp.body).await;
    assert_eq!(out_st, SampleType::Float64);
    assert_eq!(out_vals[0].to_bits(), (-1e300_f64).to_bits());
    assert_eq!(out_vals[1].to_bits(), 1e300_f64.to_bits());
    assert_eq!(out_vals[2].to_bits(), 0.6_f64.to_bits());

    // 4. GET /mosaicjson/statistics and POST /mosaicjson/statistics on uint32 must preserve exact unique count!
    let cog_stats_resp = get(
        &engine,
        &format!(
            "/cog/statistics?url={}&categorical=true",
            u32_path.display()
        ),
    )
    .await;
    assert_eq!(cog_stats_resp.status, StatusCode::OK);
    let cog_stats = cog_stats_resp.json();
    let cog_unique = cog_stats["b1"]["unique"]
        .as_u64()
        .expect("cog unique count");

    for (label, uri) in [
        (
            "GET /mosaicjson/statistics 1-scene",
            format!(
                "/mosaicjson/statistics?url={}&categorical=true",
                u32_mj_1.display()
            ),
        ),
        (
            "GET /mosaicjson/statistics 2-scene",
            format!(
                "/mosaicjson/statistics?url={}&categorical=true",
                u32_mj_2.display()
            ),
        ),
        (
            "GET /mosaic/u32_1281/statistics",
            "/mosaic/u32_1281/statistics?categorical=true".to_string(),
        ),
    ] {
        let resp = get(&engine, &uri).await;
        assert_eq!(resp.status, StatusCode::OK, "{label}");
        let v = resp.json();
        assert_eq!(
            v["b1"]["unique"].as_u64(),
            Some(cog_unique),
            "{label} lost unique uint32 values through f32 quantization"
        );
        assert_eq!(
            v["b1"]["max"].as_f64(),
            Some(4_294_967_295.0),
            "{label} max"
        );
    }

    let (st, post_stats) = post_json(
        &engine,
        &format!(
            "/mosaicjson/statistics?url={}&categorical=true",
            u32_mj_2.display()
        ),
        &feat,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let post_unique = post_stats["properties"]["statistics"]["b1"]["unique"]
        .as_u64()
        .or_else(|| {
            post_stats["properties"]["statistics"]["b1"]["unique"]
                .as_f64()
                .map(|v| v as u64)
        });
    assert_eq!(
        post_unique,
        Some(cog_unique),
        "POST /mosaicjson/statistics 2-scene must preserve exact uint32 unique count (got: {})",
        post_stats["properties"]["statistics"]["b1"]["unique"]
    );
}

#[tokio::test]
async fn pgstac_planes_crs_mosaic_and_stats_ops_preserve_exact_uint32_int32_float64() {
    let dir = TempDir::new("pgstac_bbox_f64_1281");
    let u32_vals = uint32_test_grid();
    let i32_vals = int32_test_grid();
    let f64_vals = float64_test_grid();

    let u32_path = dir.path().join("pg_u32.tif");
    let i32_path = dir.path().join("pg_i32.tif");
    let f64_path = dir.path().join("pg_f64.tif");
    write_wgs84_cog(&u32_path, GeoTiffSample::U32, &u32_vals, |v, b| {
        b.extend_from_slice(&v.to_le_bytes())
    });
    write_wgs84_cog(&i32_path, GeoTiffSample::I32, &i32_vals, |v, b| {
        b.extend_from_slice(&v.to_le_bytes())
    });
    write_wgs84_cog(&f64_path, GeoTiffSample::F64, &f64_vals, |v, b| {
        b.extend_from_slice(&v.to_le_bytes())
    });

    let engine = test_engine();
    let feat = bbox_feature_geojson();
    let (mask, _bbox) = PolygonMask::from_geojson(&feat).expect("polygon mask");
    let look = Look {
        rescale: &[],
        colormap: ColormapName::Grayscale,
        custom: None,
        formula: None,
        asked: Some((OutputFormat::Npy, "application/x-binary")),
        jpeg_quality: 75,
        return_mask: true,
        mapped: false,
    };

    // 1. PlanesTile::picture (.npy) + as_geotiff (.tif) on uint32, int32, float64
    let make_job = |selection: Selection, with_mask: bool| PlanesTile {
        assets: vec![AssetSpec {
            name: "data".into(),
            indexes: None,
            expression: None,
        }],
        as_band: false,
        expression: None,
        selection,
        quality_expr: None,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        nodata: None,
        array: true,
        window: Window::Part {
            bbox: BBOX,
            mercator: false,
            width: W,
            height: H,
            size: PartSize::Exact(W, H),
            mask: with_mask.then(|| {
                (
                    std::sync::Arc::new(mask.clone()),
                    tokio::sync::OnceCell::new(),
                )
            }),
            burn_mask: burn_polygon_mask,
            unscale: false,
        },
        pool: true,
        index: false,
    };

    let u32_scenes = vec![vec![u32_path.to_string_lossy().into_owned()]];
    for (sel, with_mask) in [(Selection::First, false), (Selection::Highest, true)] {
        let job = make_job(sel, with_mask);
        let (npy, ct) = job
            .picture(
                &engine.tiler,
                &u32_scenes,
                W as usize,
                H as usize,
                &look,
                |st, _| st,
            )
            .await
            .expect("pgstac planes u32");
        assert_eq!(ct, "application/x-binary");
        assert_eq!(
            npy_band0_u32(&npy),
            u32_vals,
            "pgstac PlanesTile u32 npy (sel={sel:?}, mask={with_mask})"
        );

        let (tif, tif_ct) = cogzilla_tiler::output::finalize::finalize_staged(
            cogzilla_tiler::output::finalize::StagedInput::Npy {
                bytes: npy,
                width: W,
                height: H,
            },
            cogzilla_tiler::output::finalize::FinalDestination::GeoTiff {
                grid: cogzilla_tiler::output::finalize::FinalGrid {
                    width: W,
                    height: H,
                    bbox: BBOX,
                    epsg: 4326,
                    return_mask: true,
                    tiff_options: GeoTiffWriteOptions::default(),
                },
                nodata: None,
            },
        )
        .unwrap();
        assert_eq!(tif_ct, "image/tiff; application=geotiff");
        let (out_st, out_vals) =
            read_tif_band0_f64(&engine, dir.path(), "pg_out_u32.tif", &tif).await;
        assert_eq!(out_st, SampleType::Uint32);
        let got_u32: Vec<u32> = out_vals.iter().map(|&v| v as u32).collect();
        assert_eq!(got_u32, u32_vals);
    }

    let i32_scenes = vec![vec![i32_path.to_string_lossy().into_owned()]];
    let (i32_npy, _) = make_job(Selection::First, false)
        .picture(
            &engine.tiler,
            &i32_scenes,
            W as usize,
            H as usize,
            &look,
            |st, _| st,
        )
        .await
        .expect("pgstac planes i32");
    assert_eq!(
        npy_band0_i32(&i32_npy),
        i32_vals,
        "pgstac PlanesTile i32 npy"
    );

    let f64_scenes = vec![vec![f64_path.to_string_lossy().into_owned()]];
    let (f64_npy, f64_ct) = make_job(Selection::First, false)
        .picture(
            &engine.tiler,
            &f64_scenes,
            W as usize,
            H as usize,
            &look,
            |st, _| st,
        )
        .await
        .expect("pgstac planes f64");
    let got_f64: Vec<u64> = npy_band0_f64(&f64_npy)
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let exp_f64: Vec<u64> = f64_vals.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_f64, exp_f64, "pgstac PlanesTile f64 npy");

    let _ = f64_ct;
    let (f64_tif, _) = cogzilla_tiler::output::finalize::finalize_staged(
        cogzilla_tiler::output::finalize::StagedInput::Npy {
            bytes: f64_npy,
            width: W,
            height: H,
        },
        cogzilla_tiler::output::finalize::FinalDestination::GeoTiff {
            grid: cogzilla_tiler::output::finalize::FinalGrid {
                width: W,
                height: H,
                bbox: BBOX,
                epsg: 4326,
                return_mask: true,
                tiff_options: GeoTiffWriteOptions::default(),
            },
            nodata: None,
        },
    )
    .unwrap();
    let (out_st, out_vals) =
        read_tif_band0_f64(&engine, dir.path(), "pg_out_f64.tif", &f64_tif).await;
    assert_eq!(out_st, SampleType::Float64);
    assert_eq!(out_vals[0].to_bits(), (-1e300_f64).to_bits());
    assert_eq!(out_vals[1].to_bits(), 1e300_f64.to_bits());
    assert_eq!(out_vals[2].to_bits(), 0.6_f64.to_bits());

    // 2. render_crs_bbox_mosaic (arbitrary CRS path) on float64 & uint32
    for (scenes, expected_st) in [
        (&u32_scenes, SampleType::Uint32),
        (&f64_scenes, SampleType::Float64),
    ] {
        let params = CrsMosaicParams {
            scenes,
            bbox: BBOX,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            fixed_dims: Some((W as usize, H as usize)),
            size: PartSize::Exact(W, H),
            mask: None,
            asset_as_band: false,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            selection: Some(Selection::First),
            quality_expr: None,
            nodata: None,
            unscale: false,
            colormap_explicit: false,
            custom_lut: None,
            color_formula: None,
            has_rescale: false,
            want_array: true,
            tiff: false,
            has_expr: false,
            has_algorithm: false,
            format: Some((OutputFormat::Npy, "application/x-binary")),
            explicit_jpg: false,
            jpeg_quality: 75,
            return_mask: true,
            geotiff_opts: GeoTiffWriteOptions::default(),
            tiff_raw_values: false,
            style: StyleInputs {
                bidx: &[1],
                ..Default::default()
            },
            output_dtype: Some(expected_st),
            array_rule: None,
            array_expr: None,
        };
        let (npy, _) = render_crs_bbox_mosaic(&engine.tiler, &params)
            .await
            .expect("render_crs_bbox_mosaic");
        match expected_st {
            SampleType::Uint32 => {
                assert_eq!(npy_band0_u32(&npy), u32_vals, "render_crs_bbox_mosaic u32")
            }
            SampleType::Float64 => {
                let got: Vec<u64> = npy_band0_f64(&npy).iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, exp_f64, "render_crs_bbox_mosaic f64");
            }
            _ => unreachable!(),
        }
    }

    // 3. compute_feature_stats_planes + compute_band_statistics_from_planes on uint32 & float64
    let assets = [AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    }];
    let stats_params = StatsPlanesParams {
        assets: &assets,
        asset_as_band: false,
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        selection: Some(Selection::First),
        quality_expr: None,
        size: PartSize::Exact(W, H),
        bbox: BBOX,
        mercator: false,
        expression: None,
        single: false,
        algorithm: None,
        unscale: false,
        nodata: None,
        cover_scale: 1,
    };
    let planes = compute_feature_stats_planes(
        &engine.tiler,
        vec![(
            "item-u32".into(),
            vec![u32_path.to_string_lossy().into_owned()],
        )],
        &mask,
        &stats_params,
        burn_polygon_counts,
    )
    .await
    .expect("pgstac stats planes u32")
    .expect("non-empty planes");
    let rings = rings_on_grid(&mask, planes.bounds, (planes.width, planes.height), false);
    let opts = cogzilla_tiler::zonal_grid::StatsOptions {
        categorical: true,
        ..cogzilla_tiler::zonal_grid::StatsOptions::default()
    };
    let stats_json = compute_band_statistics_from_planes(
        planes.canvas,
        &planes.descriptions,
        &rings,
        planes.width,
        planes.height,
        &opts,
        1,
        false,
    )
    .expect("pgstac band stats u32");
    let expected_unique: std::collections::HashSet<u32> = u32_vals.iter().copied().collect();
    let band_obj = stats_json.get("b1").expect("b1 stats object");
    assert_eq!(
        band_obj["unique"].as_f64(),
        Some(expected_unique.len() as f64),
        "pgSTAC statistics lost unique uint32 values through f32 quantization"
    );
    let hist_vals: std::collections::HashSet<u64> = band_obj["histogram"][1]
        .as_array()
        .expect("categorical histogram values")
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    assert_eq!(hist_vals.len(), expected_unique.len());
    assert!(hist_vals.contains(&16_777_217));
    assert!(hist_vals.contains(&4_294_967_294));
    assert!(hist_vals.contains(&2_147_483_647));

    let f64_planes = compute_feature_stats_planes(
        &engine.tiler,
        vec![(
            "item-f64".into(),
            vec![f64_path.to_string_lossy().into_owned()],
        )],
        &mask,
        &stats_params,
        burn_polygon_counts,
    )
    .await
    .expect("pgstac stats planes f64")
    .expect("non-empty f64 planes");
    assert_eq!(f64_planes.canvas[0][0].to_bits(), (-1e300_f64).to_bits());
    assert_eq!(f64_planes.canvas[0][1].to_bits(), 1e300_f64.to_bits());
    assert_eq!(f64_planes.canvas[0][2].to_bits(), 0.6_f64.to_bits());
}
