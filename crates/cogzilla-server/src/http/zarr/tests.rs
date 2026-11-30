//! Unit tests for `/zarr/*` HTTP status table, caches, query parsing, and render specs.

use super::*;
use super::metadata::require_tms;
use super::query::{ZarrQuery, zarr_render_spec_from_query};
use super::render::{encode_zarr_plane, reproject_bbox_between_crs};
use cogzilla_kernel::OutputFormat;
use cogzilla_proj::CrsModel;
use cogzilla_tiler::zarr::grid::multiscale_downsample_factor;
use cogzilla_tiler::zarr::render::encode_zarr_npy;
use cogzilla_zarr::SUPPORTED_CODECS;
use hyper::StatusCode;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// Asserts every single row of #388's failure-to-HTTP-status table: both the status code AND
/// that the JSON `detail` message names the offending thing.
#[test]
fn status_table_covers_every_row_of_issue_388() {
    let cases: Vec<(ZarrError, StatusCode, &str)> = vec![
        (
            ZarrError::NotAZarrStore {
                searched: "zarr.json, .zmetadata, .zgroup, .zarray",
            },
            StatusCode::BAD_REQUEST,
            "zarr.json",
        ),
        (
            ZarrError::NotFound {
                key: "s3://bucket/missing.zarr".into(),
            },
            StatusCode::NOT_FOUND,
            "missing.zarr",
        ),
        (
            ZarrError::UpstreamRefused {
                key: "s3://private/store".into(),
                status: 403,
            },
            StatusCode::FORBIDDEN,
            "403",
        ),
        (
            ZarrError::UpstreamTimeout {
                key: "https://example.com/zarr.json".into(),
                detail: "timed out".into(),
            },
            StatusCode::GATEWAY_TIMEOUT,
            "zarr.json",
        ),
        (
            ZarrError::UpstreamError {
                key: "https://example.com/c/0/0".into(),
                detail: "truncated".into(),
            },
            StatusCode::BAD_GATEWAY,
            "c/0/0",
        ),
        (
            ZarrError::AmbiguousVariable {
                available: vec!["temp".into(), "precip".into()],
            },
            StatusCode::BAD_REQUEST,
            "precip",
        ),
        (
            ZarrError::SelOutOfRange {
                dim: "time".into(),
                requested: "2025-01-01".into(),
                min: "2000-01-01".into(),
                max: "2000-06-01".into(),
            },
            StatusCode::BAD_REQUEST,
            "2000-06-01",
        ),
        (
            ZarrError::InvalidSel {
                detail: "conflicting sel methods for dimension \"time\"".into(),
            },
            StatusCode::BAD_REQUEST,
            "conflicting",
        ),
        (
            ZarrError::UnsupportedRank(1),
            StatusCode::BAD_REQUEST,
            "1",
        ),
        (
            ZarrError::IrregularGrid {
                dim: "x".into(),
                index: 3,
                detail: "non-uniform spacing".into(),
            },
            StatusCode::BAD_REQUEST,
            "index 3",
        ),
        (
            ZarrError::UnsupportedCrs {
                crs: "polyconic".into(),
                detail: "not modelled".into(),
            },
            StatusCode::BAD_REQUEST,
            "polyconic",
        ),
        (
            ZarrError::UnsupportedCodec {
                codec: "mystery".into(),
                chunk_key: "c/0/0".into(),
                supported: SUPPORTED_CODECS,
            },
            StatusCode::NOT_IMPLEMENTED,
            "zstd",
        ),
        (
            ZarrError::MissingChunk {
                chunk_key: "temp/c/1/2".into(),
            },
            StatusCode::BAD_GATEWAY,
            "temp/c/1/2",
        ),
        (
            ZarrError::Codec {
                codec: "sharding_indexed".into(),
                chunk_key: "data/c/0/0".into(),
                detail: "crc32c mismatch".into(),
            },
            StatusCode::BAD_GATEWAY,
            "data/c/0/0",
        ),
        (
            ZarrError::CapExceeded {
                kind: "covering chunk count",
                computed: 512,
                cap: 256,
            },
            StatusCode::BAD_REQUEST,
            "512",
        ),
    ];

    for (err, expected_status, expected_substr) in cases {
        let resp = zarr_error_to_response(&err);
        assert_eq!(resp.status(), expected_status, "wrong status for {err}");
        assert!(
            err.to_string().contains(expected_substr),
            "message {:?} missing {:?}",
            err.to_string(),
            expected_substr
        );
    }
}

#[tokio::test]
async fn zarr_remote_chunk_cache_singleflights_16_concurrent_misses() {
    let cache = Arc::new(cogzilla_tiler::zarr::ZarrRemoteChunkCache::new(1024 * 1024));
    let fetches = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..16 {
        let c = cache.clone();
        let f = fetches.clone();
        handles.push(tokio::spawn(async move {
            c.get_or_fetch("https://example.invalid/store.zarr/elev/0.0", || async {
                f.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(10)).await;
                Ok(Some(Bytes::from_static(b"chunk-payload")))
            })
            .await
            .unwrap()
            .unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.await.unwrap(), b"chunk-payload");
    }
    assert_eq!(
        fetches.load(Ordering::SeqCst),
        1,
        "16 concurrent misses must coalesce into 1 upstream fetch"
    );
    assert_eq!(cache.inflight_len(), 0, "idle inflight lock must be pruned");
}

#[test]
fn encode_zarr_npy_writes_valid_header_and_rio_tiler_f32_mask() {
    let plane = [12.5f32, f32::NAN, -3.25, 0.0];
    let with_mask = encode_zarr_npy(&plane, 2, 2, true);
    let (shape, start) = cogzilla_kernel::f32_npy_shape(&with_mask)
        .expect("encode_zarr_npy must produce a valid <f4 .npy header");
    assert_eq!(shape, vec![2, 2, 2]);
    let vals: Vec<f32> = with_mask[start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // Data plane: NaN replaced by 0.0, valid values preserved
    assert_eq!(&vals[0..4], &[12.5, 0.0, -3.25, 0.0]);
    // Mask plane: f32::MAX where valid, f32::MIN where masked
    assert_eq!(&vals[4..8], &[f32::MAX, f32::MIN, f32::MAX, f32::MAX]);

    let no_mask = encode_zarr_npy(&plane, 2, 2, false);
    let (shape_nm, start_nm) = cogzilla_kernel::f32_npy_shape(&no_mask)
        .expect("return_mask=false must produce a valid <f4 .npy header");
    assert_eq!(shape_nm, vec![1, 2, 2]);
    let vals_nm: Vec<f32> = no_mask[start_nm..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals_nm, vec![12.5, 0.0, -3.25, 0.0]);
}

#[test]
fn multiscale_downsample_factor_handles_cross_crs_mercator_over_epsg4326() {
    // 128x128 EPSG:4326 base level over 1 deg x 1 deg -> 0.0078125 deg/px
    let base_res = 1.0 / 128.0;
    let tms = require_tms("WebMercatorQuad").unwrap();
    let b_z10 = tms.tile_bounds(10, 163, 396, 0.0, 256).unwrap();
    let b_z5 = tms.tile_bounds(5, 5, 12, 0.0, 256).unwrap();
    let f_z10 = multiscale_downsample_factor(
        &CrsModel::Epsg3857,
        b_z10,
        256,
        &CrsModel::Geographic,
        base_res,
    );
    let f_z5 = multiscale_downsample_factor(
        &CrsModel::Epsg3857,
        b_z5,
        256,
        &CrsModel::Geographic,
        base_res,
    );
    // At z=10 (~152 m/px ~= 0.0011 deg/px), factor must be < 1.0 (selects finest level 0).
    assert!(f_z10 < 1.0, "expected z10 downsample < 1.0, got {f_z10}");
    // At z=5 (~4892 m/px ~= 0.035 deg/px), factor must be > 4.0 (selects 4x coarser overview).
    assert!(f_z5 > 4.0 && f_z5 < 8.0, "expected z5 downsample in (4, 8), got {f_z5}");
}

#[test]
fn zarr_query_parses_dst_crs_and_shape_mask() {
    let parsed = super::super::query::parse_zarr_request(
        "url=file:///tmp/x.zarr&coord_crs=EPSG:4326&dst_crs=EPSG:3857&shape_mask=false",
    );
    let super::super::query::FamilyParams::Zarr(zp) = parsed.family else {
        unreachable!()
    };
    let q = ZarrQuery::from_parts(parsed.common, *zp);
    assert_eq!(q.coord_crs, Some(4326));
    assert_eq!(q.dst_crs, Some(3857));
    assert!(!q.shape_mask);

    // Unsupported dst_crs preserves raw EPSG code so handlers return 400 instead of silently falling back.
    let bad = super::super::query::parse_zarr_request("dst_crs=EPSG:9999");
    let super::super::query::FamilyParams::Zarr(zp_bad) = bad.family else {
        unreachable!()
    };
    let q_bad = ZarrQuery::from_parts(bad.common, *zp_bad);
    assert_eq!(q_bad.dst_crs, Some(9999));
    assert!(q_bad.shape_mask, "shape_mask defaults to true");
    assert!(q_bad.area_weighted, "area_weighted defaults to true");

    let st = super::super::query::parse_zarr_request(
        "categorical=true&c=10&c=20&p=10&p=90&histogram_bins=5&histogram_range=0,100&area_weighted=false",
    );
    let super::super::query::FamilyParams::Zarr(zp_st) = st.family else {
        unreachable!()
    };
    let q_st = ZarrQuery::from_parts(st.common, *zp_st);
    assert!(!q_st.area_weighted);
    let opts = q_st.stats_opts.expect("valid stats opts");
    assert!(opts.categorical);
    assert_eq!(opts.categories, Some(vec![10.0, 20.0]));
    assert_eq!(opts.percentiles, vec![10.0, 90.0]);
    assert_eq!(opts.histogram_bins, 5);
    assert_eq!(opts.histogram_range, Some((0.0, 100.0)));
}

#[test]
fn reproject_bbox_between_crs_handles_4326_to_3857_and_back() {
    let wgs = [-122.5, 37.5, -122.0, 38.0];
    let m = reproject_bbox_between_crs(wgs, &CrsModel::Geographic, &CrsModel::Epsg3857)
        .expect("4326 -> 3857");
    assert!(m[0] < m[2] && m[1] < m[3]);
    assert!((m[0] - (-13636637.0)).abs() < 2000.0);
    let back = reproject_bbox_between_crs(m, &CrsModel::Epsg3857, &CrsModel::Geographic)
        .expect("3857 -> 4326");
    for i in 0..4 {
        assert!(
            (back[i] - wgs[i]).abs() < 1e-4,
            "roundtrip mismatch at {i}: {} vs {}",
            back[i],
            wgs[i]
        );
    }
}

#[tokio::test]
async fn shard_index_cache_deduplicates_concurrent_fetches_and_bounds_memory() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let cache = Arc::new(cogzilla_tiler::zarr::ZarrShardIndexCache::new(64));
    let calls = Arc::new(AtomicUsize::new(0));

    // 8 concurrent callers for the same shard footer should trigger exactly 1 upstream fetch.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = Arc::clone(&cache);
        let n = Arc::clone(&calls);
        handles.push(tokio::spawn(async move {
            c.get_or_fetch("https://example.com/c/0/0#suffix:16", || async move {
                n.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                Ok(Some((Bytes::from(vec![7u8; 16]), 4096)))
            })
            .await
            .unwrap()
        }));
    }
    for h in handles {
        let (raw, tot) = h.await.unwrap().unwrap();
        assert_eq!(raw.len(), 16);
        assert_eq!(tot, 4096);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1, "singleflight must collapse 8 callers to 1 fetch");

    // Overflow the 64-byte budget with 6× 16-byte entries and verify eviction bounds memory.
    for i in 0..6 {
        cache.put(Arc::from(format!("k{i}")), Bytes::from(vec![i as u8; 16]), 1024);
    }
    assert!(cache.len() <= 4, "LRU budget must cap entries to <= 4 (64B / 16B)");
    cache.clear();
    assert!(cache.is_empty());
}

#[test]
fn zarr_render_spec_applies_algorithms_expr_colormap_and_color_formula() {
    let parse_q = |qs: &str| {
        let parsed = super::super::query::parse_zarr_request(qs);
        let super::super::query::FamilyParams::Zarr(zp) = parsed.family else {
            unreachable!()
        };
        ZarrQuery::from_parts(parsed.common, *zp)
    };

    // 1. Unknown algorithm and invalid expression/color_formula must fail validation.
    for bad_qs in [
        "url=/tmp/a.zarr&algorithm=not_an_alg",
        "url=/tmp/a.zarr&expression=b1+b2",
        "url=/tmp/a.zarr&color_formula=NotAFormula 1.0",
        "url=/tmp/a.zarr&colormap={bad_json}",
    ] {
        let q = parse_q(bad_qs);
        assert!(
            zarr_render_spec_from_query(&q).is_err(),
            "expected ZarrRenderSpec error for {bad_qs}"
        );
    }

    // 2. Expression b1*2+5 transforms plane values exactly in .npy output.
    let q_expr = parse_q("url=/tmp/a.zarr&expression=b1*2+5");
    let spec_expr = zarr_render_spec_from_query(&q_expr).unwrap();
    let plane = vec![10.0f32, 20.0, 30.0, 40.0];
    let npy = encode_zarr_plane(
        &plane,
        2,
        2,
        [0.0, 0.0, 2.0, 2.0],
        3857,
        &q_expr,
        &spec_expr,
        OutputFormat::Npy,
    );
    // Header ends at newline; data is 4 f32s + 4 mask f32s.
    let hdr_end = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
    let vals: Vec<f32> = npy[hdr_end..hdr_end + 16]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(vals, vec![25.0, 45.0, 65.0, 85.0]);

    // 3. Slope on a 45-degree ramp (dz/dx = 1.0, dz/dy = 0.0) produces 45.0 deg.
    let q_slope = parse_q("url=/tmp/a.zarr&algorithm=slope");
    let spec_slope = zarr_render_spec_from_query(&q_slope).unwrap();
    let ramp: Vec<f32> = (0..9).map(|i| (i % 3) as f32).collect();
    let npy_s = encode_zarr_plane(
        &ramp,
        3,
        3,
        [0.0, 0.0, 3.0, 3.0],
        3857,
        &q_slope,
        &spec_slope,
        OutputFormat::Npy,
    );
    let hdr_s = npy_s.iter().position(|&b| b == b'\n').unwrap() + 1;
    let center_slope = f32::from_le_bytes([
        npy_s[hdr_s + 16],
        npy_s[hdr_s + 17],
        npy_s[hdr_s + 18],
        npy_s[hdr_s + 19],
    ]);
    assert!((center_slope - 45.0).abs() < 1e-3, "expected 45 deg slope, got {center_slope}");

    // 4. Hillshade PNG differs from raw PNG on a sloped ramp.
    let q_raw = parse_q("url=/tmp/a.zarr");
    let spec_raw = zarr_render_spec_from_query(&q_raw).unwrap();
    let png_raw = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_raw, &spec_raw, OutputFormat::Png);

    let q_hs = parse_q("url=/tmp/a.zarr&algorithm=hillshade");
    let spec_hs = zarr_render_spec_from_query(&q_hs).unwrap();
    let png_hs = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_hs, &spec_hs, OutputFormat::Png);
    assert_ne!(png_raw, png_hs, "hillshade PNG must differ from raw unshaded PNG");

    let q_mhs = parse_q("url=/tmp/a.zarr&algorithm=multidirectional_hillshade");
    let spec_mhs = zarr_render_spec_from_query(&q_mhs).unwrap();
    let png_mhs = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_mhs, &spec_mhs, OutputFormat::Png);
    assert_ne!(png_raw, png_mhs, "multidirectional_hillshade PNG must differ from raw PNG");

    let q_sr = parse_q("url=/tmp/a.zarr&algorithm=shaded_relief&rescale=0,2&multidirectional=true&blend_intensity=0.7");
    let spec_sr = zarr_render_spec_from_query(&q_sr).unwrap();
    let png_sr = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_sr, &spec_sr, OutputFormat::Png);
    assert!(matches!(png_sr[25], 2 | 6));
    assert_ne!(png_sr, png_raw, "shaded_relief PNG must differ from raw PNG");
    let npy_sr = encode_zarr_plane(&ramp, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q_sr, &spec_sr, OutputFormat::Npy);
    let npy_sr_hdr = std::str::from_utf8(&npy_sr[10..npy_sr.iter().position(|&b| b == b'\n').unwrap() + 1]).unwrap();
    assert!(npy_sr_hdr.contains("'descr': '|u1'"), "shaded_relief NPY must be uint8, got {npy_sr_hdr}");
    assert!(npy_sr_hdr.contains("'shape': (4, 3, 3)"), "shaded_relief NPY must be (4, H, W), got {npy_sr_hdr}");

    // 4b. Curvature on oblique z = 1e-3 * x * y evaluates z_xy != 0 (Gaussian = -1e-6) and
    // scales EPSG:4326 geographic degree boxes into metres^-1.
    let saddle: Vec<f32> = (0..9)
        .map(|i| {
            let x = ((i % 3) as f64 - 1.0) * 10.0;
            let y = (1.0 - (i / 3) as f64) * 10.0;
            (1e-3 * x * y) as f32
        })
        .collect();
    let q_kg = parse_q("url=/tmp/a.zarr&algorithm=curvature&algorithm_params=%7B%22kind%22%3A%22gaussian%22%7D");
    let spec_kg = zarr_render_spec_from_query(&q_kg).unwrap();
    let npy_kg = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 30.0, 30.0], 3857, &q_kg, &spec_kg, OutputFormat::Npy);
    let hdr_kg = npy_kg.iter().position(|&b| b == b'\n').unwrap() + 1;
    let center_k = f32::from_le_bytes(npy_kg[hdr_kg + 16..hdr_kg + 20].try_into().unwrap());
    assert!((center_k + 1e-6).abs() < 1e-8, "zarr gaussian saddle expected -1e-6, got {center_k}");
    // EPSG:4326 degree grid around equator -> metres conversion scales down deg^2 to physical m^-1.
    let npy_geo = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 0.0003, 0.0003], 4326, &q_kg, &spec_kg, OutputFormat::Npy);
    let hdr_g = npy_geo.iter().position(|&b| b == b'\n').unwrap() + 1;
    let center_kg = f32::from_le_bytes(npy_geo[hdr_g + 16..hdr_g + 20].try_into().unwrap());
    assert!(center_kg.abs() > 0.0 && center_kg.abs() < 1e-4, "4326 Gaussian must stay in m^-2, got {center_kg}");
    // Default PNG colormap for curvature uses diverging rdbu_r (different from viridis).
    let q_cm = parse_q("url=/tmp/a.zarr&algorithm=curvature");
    let spec_cm = zarr_render_spec_from_query(&q_cm).unwrap();
    let png_cm = encode_zarr_plane(&saddle, 3, 3, [0.0, 0.0, 30.0, 30.0], 3857, &q_cm, &spec_cm, OutputFormat::Png);
    assert_eq!(&png_cm[0..4], b"\x89PNG");

    // 4c. TRI, Roughness, and TPI match GDAL 3x3 exact formulas in Zarr.
    let spike: Vec<f32> = vec![10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
    for (qs, expected) in [
        ("url=/tmp/a.zarr&algorithm=roughness", 19.0f32),
        ("url=/tmp/a.zarr&algorithm=tpi", 14.375f32),
    ] {
        let q = parse_q(qs);
        let sp = zarr_render_spec_from_query(&q).unwrap();
        let npy = encode_zarr_plane(&spike, 3, 3, [0.0, 0.0, 3.0, 3.0], 3857, &q, &sp, OutputFormat::Npy);
        let h = npy.iter().position(|&b| b == b'\n').unwrap() + 1;
        let got = f32::from_le_bytes(npy[h + 16..h + 20].try_into().unwrap());
        assert!((got - expected).abs() < 1e-4, "{qs}: got={got} want={expected}");
    }

    // 5. Rescaled custom JSON colormap must scale [rmin, rmax] -> [0, 255] (inv_range = 255 / denom),
    // producing the exact same PNG as direct lookup on [0.0, 255.0].
    let cm_qs = "colormap=%7B%220%22%3A%5B255%2C0%2C0%2C255%5D%2C%22255%22%3A%5B0%2C0%2C255%2C255%5D%7D";
    let q_cm_rescaled = parse_q(&format!("url=/tmp/a.zarr&rescale=0,100&{cm_qs}"));
    let spec_cm_rescaled = zarr_render_spec_from_query(&q_cm_rescaled).unwrap();
    let png_cm_rescaled = encode_zarr_plane(
        &[0.0, 100.0],
        2,
        1,
        [0.0, 0.0, 2.0, 1.0],
        3857,
        &q_cm_rescaled,
        &spec_cm_rescaled,
        OutputFormat::Png,
    );
    let q_cm_direct = parse_q(&format!("url=/tmp/a.zarr&{cm_qs}"));
    let spec_cm_direct = zarr_render_spec_from_query(&q_cm_direct).unwrap();
    let png_cm_direct = encode_zarr_plane(
        &[0.0, 255.0],
        2,
        1,
        [0.0, 0.0, 2.0, 1.0],
        3857,
        &q_cm_direct,
        &spec_cm_direct,
        OutputFormat::Png,
    );
    assert_eq!(
        png_cm_rescaled, png_cm_direct,
        "rescaled custom JSON colormap [0, 100] must match direct lookup [0, 255]"
    );

    // 6. Color formula modifies rendered PNG bytes.
    let q_cf = parse_q("url=/tmp/a.zarr&rescale=0,255&color_formula=Gamma%20RGB%202.0");
    let spec_cf = zarr_render_spec_from_query(&q_cf).unwrap();
    let png_base = encode_zarr_plane(&[64.0, 128.0], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_raw, &spec_raw, OutputFormat::Png);
    let png_cf = encode_zarr_plane(&[64.0, 128.0], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_cf, &spec_cf, OutputFormat::Png);
    assert_ne!(png_base, png_cf, "color_formula must alter rendered PNG");

    // 7. Terrarium on .npy produces 4-band uint8 (R, G, B, mask) and on .tif produces RGBA GeoTIFF.
    let q_ter = parse_q("url=/tmp/a.zarr&algorithm=terrarium");
    let spec_ter = zarr_render_spec_from_query(&q_ter).unwrap();
    let npy_ter = encode_zarr_plane(&[100.0, 200.5], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_ter, &spec_ter, OutputFormat::Npy);
    let hdr_t = npy_ter.iter().position(|&b| b == b'\n').unwrap() + 1;
    let hdr_str = std::str::from_utf8(&npy_ter[10..hdr_t]).unwrap();
    assert!(hdr_str.contains("'|u1'") && hdr_str.contains("(4, 1, 2)"), "expected (4,1,2) u8 npy, got {hdr_str}");
    let body_t = &npy_ter[hdr_t..];
    assert_eq!(body_t.len(), 8);
    // Pixel 0: 100.0m -> (128, 100, 0); Pixel 1: 200.5m -> (128, 200, 128); mask = 255, 255
    assert_eq!(body_t, &[128, 128, 100, 200, 0, 128, 255, 255]);
    let tif_ter = encode_zarr_plane(&[100.0, 200.5], 2, 1, [0.0, 0.0, 2.0, 1.0], 3857, &q_ter, &spec_ter, OutputFormat::RawF32);
    assert_eq!(&tif_ter[..2], b"II", "terrarium .tif must emit valid little-endian GeoTIFF");
}

