use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

use cogzilla_io::MemoryByteStore;
use cogzilla_tiff::fixture::GeoTiffBuilder;
use cogzilla_tms::TmsDef;

use crate::pgstac_ops::warp_math::PartSize;

#[allow(clippy::too_many_arguments)]
fn make_cog(
    bands: usize,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    kind: SampleType,
    nodata: Option<f64>,
    pixel_fn: impl Fn(usize, u32, u32) -> f64,
) -> Vec<u8> {
    GeoTiffBuilder::new(w, h)
        .bounds(bbox)
        .epsg(epsg)
        .nodata(nodata)
        .build_typed_f64_fn(kind, bands, pixel_fn)
}

fn noop_unscale(_req: &mut RenderStyle, _cogs: &[Arc<OpenedCog>]) {}

fn whole_integer(_req: &RenderStyle, st: SampleType) -> bool {
    !matches!(
        st,
        SampleType::Float16 | SampleType::Float32 | SampleType::Float64
    )
}

fn sig_win(dt: &str, sel: &str, scenes: &[(&str, &[&str])]) -> TemporalWindowSig {
    (
        dt.into(),
        sel.into(),
        scenes
            .iter()
            .map(|(n, h)| ((*n).into(), h.iter().map(|s| (*s).into()).collect()))
            .collect(),
    )
}

#[test]
fn temporal_window_cache_sig_is_deterministic_and_length_framed() {
    assert_eq!(temporal_window_cache_sig(&[]), "");
    let entries = vec![
        sig_win("2023-01", "first", &[("c/a", &["s3://x/A.tif"])]),
        sig_win("2024-01", "mean", &[]),
    ];
    assert_eq!(
        temporal_window_cache_sig(&entries),
        "t1(dt=7:2023-01,ps=5:first,scenes=1[(3:c/a,hrefs=1[12:s3://x/A.tif])]);\
         t2(dt=7:2024-01,ps=4:mean,scenes=0[]);"
    );
    assert_eq!(
        temporal_window_cache_sig(&entries),
        temporal_window_cache_sig(&entries.clone())
    );
}

/// #2772: same item, datetime and selection with a moved asset must change the key, and no
/// reordering or regrouping of hrefs across assets, scenes or windows may collide.
#[test]
fn temporal_window_cache_sig_distinguishes_hrefs_order_and_boundaries() {
    let sig = |w: &[TemporalWindowSig]| temporal_window_cache_sig(w);
    let variants = [
        vec![sig_win("d", "first", &[("c/i", &["A.tif"])])],
        vec![sig_win("d", "first", &[("c/i", &["B.tif"])])],
        vec![sig_win("d", "first", &[("c/i", &["A.tif", "B.tif"])])],
        vec![sig_win("d", "first", &[("c/i", &["B.tif", "A.tif"])])],
        vec![sig_win("d", "first", &[("c/i", &["A.tif,B.tif"])])],
        vec![sig_win(
            "d",
            "first",
            &[("c/i", &["A.tif"]), ("c/i", &["B.tif"])],
        )],
        vec![sig_win("d", "first", &[("c/i", &["A.tif"]), ("c/j", &[])])],
        vec![
            sig_win("d", "first", &[("c/i", &["A.tif"])]),
            sig_win("d", "first", &[("c/i", &["B.tif"])]),
        ],
        vec![
            sig_win("d", "first", &[("c/i", &["A.tif"])]),
            sig_win("d", "first", &[]),
        ],
        vec![sig_win("d", "first", &[("c/i", &["A.tif])])"])])],
    ];
    let sigs: Vec<String> = variants.iter().map(|v| sig(v)).collect();
    for (i, a) in sigs.iter().enumerate() {
        for b in &sigs[i + 1..] {
            assert_ne!(a, b);
        }
    }

    // Structural key equality/hashing and canonical encoding never collide on `&`, `,`, `=`,
    // empty strings, Unicode, or repeated/reordered items/hrefs.
    use std::collections::HashSet;
    let extra = [
        vec![sig_win("d", "first", &[("c/i", &[])])],
        vec![sig_win("d", "first", &[("c/i", &[""])])],
        vec![sig_win("d", "first", &[("c/i", &["", ""])])],
        vec![sig_win("d", "first", &[("c/i", &["a=1&b=2,c=3"])])],
        vec![sig_win("d", "first", &[("c/i", &["a=1", "b=2,c=3"])])],
        vec![sig_win("d", "first", &[("c/i", &["🌍=α&β,γ"])])],
        vec![sig_win("d", "first", &[("c/i", &["🌍=α", "β,γ"])])],
        vec![sig_win("d", "first", &[("c/i,c/j", &["A.tif"])])],
        vec![sig_win("d", "first", &[("c/i", &["A.tif", "A.tif"])])],
    ];
    let mut struct_set = HashSet::new();
    let mut sig_set = HashSet::new();
    for v in variants.iter().chain(extra.iter()) {
        let key = PgTemporalWindowsKey::from_sigs(v);
        let enc = temporal_window_cache_sig(v);
        assert_eq!(key.encode_canonical(), enc);
        assert!(struct_set.insert(key));
        assert!(sig_set.insert(enc));
    }
    assert_eq!(struct_set.len(), variants.len() + extra.len());
    assert_eq!(sig_set.len(), variants.len() + extra.len());
}

#[test]
fn resolve_temporal_tile_geom_web_mercator_validation_and_buffer() {
    let wm = TmsDef::by_id("WebMercatorQuad").expect("WebMercatorQuad");

    // Invalid z / x strings
    assert!(matches!(
        resolve_temporal_tile_geom(wm, "bad", "0", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4]),
        Err(Ok("z"))
    ));
    assert!(matches!(
        resolve_temporal_tile_geom(wm, "1", "bad", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4]),
        Err(Ok("x"))
    ));

    // Out-of-bounds z, x, y return Ok(None)
    assert!(
        resolve_temporal_tile_geom(wm, "31", "0", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4])
            .unwrap()
            .is_none()
    );
    assert!(
        resolve_temporal_tile_geom(wm, "2", "4", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4])
            .unwrap()
            .is_none()
    );
    assert!(
        resolve_temporal_tile_geom(wm, "2", "0", 4, 0.0, 256, |_, _, _, _, _| [0.0; 4])
            .unwrap()
            .is_none()
    );

    // Unbuffered tile does not call buffered_3857 and returns exact tile_bounds_3857
    let called = AtomicBool::new(false);
    let geom = resolve_temporal_tile_geom(wm, "2", "1", 1, 0.0, 256, |_, _, _, _, _| {
        called.store(true, Ordering::SeqCst);
        [1.0, 2.0, 3.0, 4.0]
    })
    .unwrap()
    .expect("valid tile");
    assert!(!called.load(Ordering::SeqCst));
    assert_eq!((geom.z, geom.x, geom.y), (2, 1, 1));
    assert!(matches!(geom.dst_crs, CrsModel::WEB_MERCATOR));
    let [w, s, e, n] =
        cogzilla_proj::tile_bounds_3857(cogzilla_proj::TileCoord::new(2, 1, 1)).to_array();
    assert_eq!(geom.buf_bbox, [w, s, e, n]);
    assert_eq!(geom.geom["type"], "Polygon");

    // Buffered tile invokes buffered_3857 callback
    let buffered = resolve_temporal_tile_geom(wm, "2", "1", 1, 2.0, 256, |z, x, y, b, side| {
        assert_eq!((z, x, y, side), (2, 1, 1, 256));
        assert!((b - 2.0).abs() < 1e-6);
        [-10.0, -20.0, 30.0, 40.0]
    })
    .unwrap()
    .expect("valid buffered tile");
    assert_eq!(buffered.buf_bbox, [-10.0, -20.0, 30.0, 40.0]);
}

#[test]
fn resolve_temporal_tile_geom_non_web_mercator_tms() {
    let wgs84 = TmsDef::by_id("WorldCRS84Quad").expect("WorldCRS84Quad");

    // Valid tile at zoom 0, x=0, y=0
    let geom = resolve_temporal_tile_geom(wgs84, "0", "0", 0, 0.0, 256, |_, _, _, _, _| {
        panic!("buffered_3857 must not be called for non-WebMercator TMS")
    })
    .unwrap()
    .expect("valid WorldCRS84Quad tile");
    assert_eq!((geom.z, geom.x, geom.y), (0, 0, 0));
    assert!(matches!(geom.dst_crs, CrsModel::WGS84));
    assert_eq!(geom.geom["type"], "Polygon");
    assert!(geom.buf_bbox[2] > geom.buf_bbox[0]);
    assert!(geom.buf_bbox[3] > geom.buf_bbox[1]);

    // Out-of-bounds y returns Ok(None)
    assert!(
        resolve_temporal_tile_geom(wgs84, "0", "0", 99, 0.0, 256, |_, _, _, _, _| [0.0; 4])
            .unwrap()
            .is_none()
    );

    // Invalid x returns Err(Ok("x"))
    assert!(matches!(
        resolve_temporal_tile_geom(wgs84, "0", "nope", 0, 0.0, 256, |_, _, _, _, _| [0.0; 4]),
        Err(Ok("x"))
    ));
}

#[tokio::test]
async fn resolve_temporal_part_dims_uses_cog_or_fallback() {
    let store = MemoryByteStore::new();
    let uri = "mem://bitemp_part_dims_wgs84.tif";
    let bbox = [0.0, 0.0, 1.0, 1.0];
    store.insert(
        uri,
        make_cog(1, 32, 16, bbox, 4326, SampleType::Uint8, None, |_, _, _| {
            42.0
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    // None first_cog -> fallback
    let dims_none = resolve_temporal_part_dims(
        &tiler,
        None,
        PartSize::Query {
            max_size: Some(64),
            width: None,
            height: None,
        },
        bbox,
        &CrsModel::WGS84,
        || (12, 34),
    )
    .await;
    assert_eq!(dims_none, (12, 34));

    // Unopenable first_cog -> fallback
    let dims_missing = resolve_temporal_part_dims(
        &tiler,
        Some("mem://bitemp_part_dims_missing.tif"),
        PartSize::Query {
            max_size: Some(64),
            width: None,
            height: None,
        },
        bbox,
        &CrsModel::WGS84,
        || (56, 78),
    )
    .await;
    assert_eq!(dims_missing, (56, 78));

    // Valid COG with explicit width/height capped at 4096
    let dims_explicit = resolve_temporal_part_dims(
        &tiler,
        Some(uri),
        PartSize::Query {
            max_size: None,
            width: Some(5000),
            height: Some(20),
        },
        bbox,
        &CrsModel::WGS84,
        || (1, 1),
    )
    .await;
    assert_eq!(dims_explicit, (4096, 20));

    // Valid COG with max_size derives aspect-preserving dims from COG resolution
    let dims_max = resolve_temporal_part_dims(
        &tiler,
        Some(uri),
        PartSize::Query {
            max_size: Some(16),
            width: None,
            height: None,
        },
        bbox,
        &CrsModel::WGS84,
        || (99, 99),
    )
    .await;
    assert!(dims_max.0 >= 1 && dims_max.0 <= 16);
    assert!(dims_max.1 >= 1 && dims_max.1 <= 16);
}

#[tokio::test]
async fn composite_windows_raster_validation_and_empty_errors() {
    let store = MemoryByteStore::new();
    let uri_1b = "mem://bitemp_raster_val_1b.tif";
    let bbox = [0.0, 0.0, 1.0, 1.0];
    store.insert(
        uri_1b,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            10.0
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let assets = [AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    }];
    let asset_names = vec!["data".to_string()];

    // quality_expr rejected when no window uses quality_high/quality_low
    let windows_first = [TemporalWindowScenes {
        selection: Selection::First,
        scenes: vec![("s1".into(), vec![uri_1b.into()])],
    }];
    let err = composite_windows_raster(
        &tiler,
        &windows_first,
        &TemporalRasterParams {
            assets: &assets,
            asset_names: &asset_names,
            bidx: &[],
            expr_raw: "t1_b1",
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            quality_expr: Some("b1"),
            nodata: None,
            unscale: false,
            bbox,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            out_w: 4,
            out_h: 4,
            poly_mask: None,
            max_scenes_per_tile: 10,
        },
        noop_unscale,
        whole_integer,
    )
    .await
    .expect_err("quality_expr with Selection::First must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // All windows empty -> NoContent
    let windows_empty = [
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![],
        },
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![],
        },
    ];
    let err = composite_windows_raster(
        &tiler,
        &windows_empty,
        &TemporalRasterParams {
            assets: &assets,
            asset_names: &asset_names,
            bidx: &[],
            expr_raw: "t2_b1 - t1_b1",
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            quality_expr: None,
            nodata: None,
            unscale: false,
            bbox,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            out_w: 4,
            out_h: 4,
            poly_mask: None,
            max_scenes_per_tile: 10,
        },
        noop_unscale,
        whole_integer,
    )
    .await
    .expect_err("empty windows must return NoContent");
    assert!(matches!(err, TilerError::Empty));

    // Out-of-range bidx -> BadRequest
    let err = composite_windows_raster(
        &tiler,
        &windows_first,
        &TemporalRasterParams {
            assets: &assets,
            asset_names: &asset_names,
            bidx: &[2],
            expr_raw: "t1_b1",
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            quality_expr: None,
            nodata: None,
            unscale: false,
            bbox,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            out_w: 4,
            out_h: 4,
            poly_mask: None,
            max_scenes_per_tile: 10,
        },
        noop_unscale,
        whole_integer,
    )
    .await
    .expect_err("out-of-range bidx must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));

    // LastBandHigh with single-band scene -> BadRequest
    let windows_last = [TemporalWindowScenes {
        selection: Selection::LastBandHigh,
        scenes: vec![("s1".into(), vec![uri_1b.into()])],
    }];
    let err = composite_windows_raster(
        &tiler,
        &windows_last,
        &TemporalRasterParams {
            assets: &assets,
            asset_names: &asset_names,
            bidx: &[],
            expr_raw: "t1_b1",
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            quality_expr: None,
            nodata: None,
            unscale: false,
            bbox,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            out_w: 4,
            out_h: 4,
            poly_mask: None,
            max_scenes_per_tile: 10,
        },
        noop_unscale,
        whole_integer,
    )
    .await
    .expect_err("lastbandhigh with 1 band must fail");
    assert!(matches!(err, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn composite_windows_raster_multi_epoch_selection_and_missing_window() {
    let store = MemoryByteStore::new();
    let bbox = [0.0, 0.0, 1.0, 1.0];
    let uri_t1_a = "mem://bitemp_raster_t1_a.tif";
    let uri_t1_b = "mem://bitemp_raster_t1_b.tif";
    let uri_t2 = "mem://bitemp_raster_t2.tif";
    store.insert(
        uri_t1_a,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            10.0
        }),
    );
    store.insert(
        uri_t1_b,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            30.0
        }),
    );
    store.insert(
        uri_t2,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            50.0
        }),
    );
    let uri_int = "mem://bitemp_int2.tif";
    let uri_flt = "mem://bitemp_flt3.tif";
    store.insert(
        uri_int,
        make_cog(1, 4, 4, bbox, 4326, SampleType::Uint8, None, |_, _, _| 2.0),
    );
    store.insert(
        uri_flt,
        make_cog(1, 4, 4, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            3.0
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let assets = [AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    }];
    let asset_names = vec!["data".to_string()];

    // Window 1 uses Mean across 2 scenes (avg = 20.0); Window 2 uses First (50.0) and short-circuits
    let windows = [
        TemporalWindowScenes {
            selection: Selection::Mean,
            scenes: vec![
                ("a".into(), vec![uri_t1_a.into()]),
                ("b".into(), vec![uri_t1_b.into()]),
            ],
        },
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![
                ("c".into(), vec![uri_t2.into()]),
                ("d_unused".into(), vec![uri_t1_a.into()]),
            ],
        },
    ];
    let comp = composite_windows_raster(
        &tiler,
        &windows,
        &TemporalRasterParams {
            assets: &assets,
            asset_names: &asset_names,
            bidx: &[],
            expr_raw: "t2_b1 - t1_b1; t1_b1 + t2_b1",
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            quality_expr: None,
            nodata: None,
            unscale: false,
            bbox,
            dst_crs: &CrsModel::WGS84,
            dst_epsg: 4326,
            out_w: 4,
            out_h: 4,
            poly_mask: None,
            max_scenes_per_tile: 10,
        },
        noop_unscale,
        whole_integer,
    )
    .await
    .expect("multi-epoch composite");

    assert_eq!(comp.selected.bands, 2);
    assert_eq!(comp.selected.values.len(), 2 * 16);
    assert!(
        comp.selected.values[..16]
            .iter()
            .all(|&v| (v - 30.0).abs() < 1e-3)
    );
    assert!(
        comp.selected.values[16..]
            .iter()
            .all(|&v| (v - 70.0).abs() < 1e-3)
    );
    // Selection::First on window 2 stopped after "c"
    assert_eq!(comp.used_assets, vec!["t1:a", "t1:b", "t2:c"]);
    assert!(comp.failed_assets.is_empty());
    assert_eq!(comp.expr_descs, vec!["t2_b1 - t1_b1", "t1_b1 + t2_b1"]);

    // Missing second window fills t2 with NaN while preserving t1
    let windows_partial = [
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![("a".into(), vec![uri_t1_a.into()])],
        },
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![],
        },
    ];
    let partial_params = TemporalRasterParams {
        assets: &assets,
        asset_names: &asset_names,
        bidx: &[],
        expr_raw: "t1_b1; t2_b1",
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        quality_expr: None,
        nodata: None,
        unscale: false,
        bbox,
        dst_crs: &CrsModel::WGS84,
        dst_epsg: 4326,
        out_w: 2,
        out_h: 2,
        poly_mask: None,
        max_scenes_per_tile: 10,
    };
    let partial_comp = composite_windows_raster(
        &tiler,
        &windows_partial,
        &partial_params,
        noop_unscale,
        whole_integer,
    )
    .await
    .expect("partial window composite");
    assert_eq!(partial_comp.selected.bands, 2);
    assert!(
        partial_comp.selected.values[..4]
            .iter()
            .all(|&v| (v - 10.0).abs() < 1e-3)
    );
    assert!(partial_comp.selected.values[4..].iter().all(|v| v.is_nan()));
    assert_eq!(partial_comp.used_assets, vec!["t1:a"]);

    // Mixed [Uint8(2), Float32(3.0)] Mean must downgrade integer mode to float in BOTH orders.
    let mixed_params = TemporalRasterParams {
        expr_raw: "t1_b1",
        ..partial_params
    };
    for scenes in [
        vec![
            ("int".into(), vec![uri_int.into()]),
            ("flt".into(), vec![uri_flt.into()]),
        ],
        vec![
            ("flt".into(), vec![uri_flt.into()]),
            ("int".into(), vec![uri_int.into()]),
        ],
    ] {
        let win = [TemporalWindowScenes {
            selection: Selection::Mean,
            scenes,
        }];
        let comp =
            composite_windows_raster(&tiler, &win, &mixed_params, noop_unscale, whole_integer)
                .await
                .unwrap();
        assert!(comp.selected.values.iter().all(|&v| (v - 2.5).abs() < 1e-5));
    }

    // Unreadable scene is skipped and recorded in `failed_assets` when another scene succeeds.
    let missing_uri = "mem://bitemp_missing.tif";
    let resilient_win = [TemporalWindowScenes {
        selection: Selection::First,
        scenes: vec![
            ("bad".into(), vec![missing_uri.into()]),
            ("ok".into(), vec![uri_t1_a.into()]),
        ],
    }];
    let resilient = composite_windows_raster(
        &tiler,
        &resilient_win,
        &mixed_params,
        noop_unscale,
        whole_integer,
    )
    .await
    .expect("skippable open error should not abort temporal window");
    assert!(
        resilient
            .selected
            .values
            .iter()
            .all(|&v| (v - 10.0).abs() < 1e-3)
    );
    assert_eq!(resilient.used_assets, vec!["t1:ok"]);
    assert_eq!(resilient.failed_assets, vec![format!("t1:{missing_uri}")]);
}

#[tokio::test]
async fn composite_windows_point_evaluates_epochs_modes_and_errors() {
    let store = MemoryByteStore::new();
    let bbox = [10.0, 20.0, 12.0, 22.0];
    let uri_t1_a = "mem://bitemp_pt_t1_a.tif";
    let uri_t1_b = "mem://bitemp_pt_t1_b.tif";
    let uri_t2 = "mem://bitemp_pt_t2.tif";
    store.insert(
        uri_t1_a,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            10.0
        }),
    );
    store.insert(
        uri_t1_b,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            20.0
        }),
    );
    store.insert(
        uri_t2,
        make_cog(1, 8, 8, bbox, 4326, SampleType::Float32, None, |_, _, _| {
            45.0
        }),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);

    let assets = [AssetSpec {
        name: "data".into(),
        indexes: None,
        expression: None,
    }];
    let asset_names = vec!["data".to_string()];

    // Non-finite longitude -> NoContent
    let windows = [
        TemporalWindowScenes {
            selection: Selection::Mean,
            scenes: vec![
                ("a".into(), vec![uri_t1_a.into()]),
                ("b".into(), vec![uri_t1_b.into()]),
            ],
        },
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![("c".into(), vec![uri_t2.into()])],
        },
    ];
    let err = composite_windows_point(
        &tiler,
        &windows,
        &assets,
        &asset_names,
        false,
        "t2_b1 - t1_b1",
        None,
        None,
        false,
        f64::NAN,
        21.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect_err("NaN lon must return NoContent");
    assert!(matches!(err, TilerError::Empty));

    // Point outside COG bounds -> NoContent
    let err = composite_windows_point(
        &tiler,
        &windows,
        &assets,
        &asset_names,
        false,
        "t2_b1 - t1_b1",
        None,
        None,
        false,
        -50.0,
        -50.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect_err("out-of-bounds point must return NoContent");
    assert!(matches!(err, TilerError::Empty));

    // Point inside COG bounds evaluates Mean on t1 (15.0) and First on t2 (45.0)
    let (vals, names, descs, used) = composite_windows_point(
        &tiler,
        &windows,
        &assets,
        &asset_names,
        false,
        "t2_b1 - t1_b1; t2_b1 / t1_b1",
        None,
        None,
        false,
        11.0,
        21.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect("point composite");
    assert_eq!(names, vec!["b1", "b2"]);
    assert_eq!(descs, vec!["t2_b1 - t1_b1", "t2_b1 / t1_b1"]);
    assert_eq!(used, vec!["t1:a", "t1:b", "t2:c"]);
    assert!((vals[0].as_f64().unwrap() - 30.0).abs() < 1e-6);
    assert!((vals[1].as_f64().unwrap() - 3.0).abs() < 1e-6);

    // Missing second window with t2_b1 - t1_b1 -> all null:
    // Intersection returns NoContent, Union returns [null]
    let windows_one = [
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![("a".into(), vec![uri_t1_a.into()])],
        },
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![],
        },
    ];
    let err_inter = composite_windows_point(
        &tiler,
        &windows_one,
        &assets,
        &asset_names,
        false,
        "t2_b1 - t1_b1",
        None,
        None,
        false,
        11.0,
        21.0,
        EpochFootprintMode::Intersection,
        10,
    )
    .await
    .expect_err("Intersection with all-null result must return NoContent");
    assert!(matches!(err_inter, TilerError::Empty));

    let (vals_union, _, _, _) = composite_windows_point(
        &tiler,
        &windows_one,
        &assets,
        &asset_names,
        false,
        "t2_b1 - t1_b1",
        None,
        None,
        false,
        11.0,
        21.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect("Union with null result returns Ok");
    assert_eq!(vals_union, vec![Value::Null]);

    // LastBandHigh with 1-band asset -> BadRequest
    let windows_last = [TemporalWindowScenes {
        selection: Selection::LastBandHigh,
        scenes: vec![("a".into(), vec![uri_t1_a.into()])],
    }];
    let err_last = composite_windows_point(
        &tiler,
        &windows_last,
        &assets,
        &asset_names,
        false,
        "t1_b1",
        None,
        None,
        false,
        11.0,
        21.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect_err("lastbandhigh with 1 band must fail");
    assert!(matches!(err_last, TilerError::BadRequest(_)));

    // Empty quality_high window with quality_expr: None -> BadRequest (before NoContent).
    let windows_empty_q = [
        TemporalWindowScenes {
            selection: Selection::QualityHigh,
            scenes: vec![],
        },
        TemporalWindowScenes {
            selection: Selection::First,
            scenes: vec![],
        },
    ];
    let err_q_pt = composite_windows_point(
        &tiler,
        &windows_empty_q,
        &assets,
        &asset_names,
        false,
        "t2_b1 - t1_b1",
        None,
        None,
        false,
        11.0,
        21.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect_err("empty quality_high window without quality_expr must fail upfront");
    assert!(matches!(err_q_pt, TilerError::BadRequest(_)));

    let crs_4326 = CrsModel::from_epsg(4326).unwrap();
    let raster_params = TemporalRasterParams {
        assets: &assets,
        asset_names: &asset_names,
        bidx: &[],
        expr_raw: "t2_b1 - t1_b1",
        resampling: ResampleMode::Nearest,
        reproject: ResampleMode::Nearest,
        quality_expr: None,
        nodata: None,
        unscale: false,
        bbox: [10.0, 20.0, 12.0, 22.0],
        dst_crs: &crs_4326,
        dst_epsg: 4326,
        out_w: 2,
        out_h: 2,
        poly_mask: None,
        max_scenes_per_tile: 10,
    };
    let err_q_ras = composite_windows_raster(
        &tiler,
        &windows_empty_q,
        &raster_params,
        |_, _| {},
        |_, _| false,
    )
    .await
    .expect_err("empty quality_high window without quality_expr must fail upfront in raster");
    assert!(matches!(err_q_ras, TilerError::BadRequest(_)));
}

#[tokio::test]
async fn temporal_point_requires_a_complete_multi_asset_scene() {
    let store = MemoryByteStore::new();
    let uri = "mem://point_complete.tif";
    let missing = "mem://point_missing.tif";
    store.insert(
        uri,
        make_cog(
            1,
            8,
            8,
            [10.0, 20.0, 12.0, 22.0],
            4326,
            SampleType::Float32,
            None,
            |_, _, _| 8.0,
        ),
    );
    let tiler = TilerContext::new(store, 4 * 1024 * 1024);
    let assets = [
        AssetSpec {
            name: "a".into(),
            indexes: Some(vec![1]),
            expression: None,
        },
        AssetSpec {
            name: "b".into(),
            indexes: None,
            expression: Some("b1 * 2".into()),
        },
    ];
    let names = ["a".to_owned(), "b".to_owned()];
    let mut window = TemporalWindowScenes {
        selection: Selection::First,
        scenes: vec![("partial".into(), vec![uri.into(), missing.into()])],
    };
    let sample = async |win: &TemporalWindowScenes| {
        composite_windows_point(
            &tiler,
            std::slice::from_ref(win),
            &assets,
            &names,
            false,
            "t1_b2 - t1_b1",
            None,
            None,
            false,
            11.0,
            21.0,
            EpochFootprintMode::Union,
            10,
        )
        .await
    };
    let err = sample(&window).await.unwrap_err();
    assert!(matches!(err, TilerError::Upstream(message) if message.contains(missing)));
    window
        .scenes
        .push(("complete".into(), vec![uri.into(), uri.into()]));
    let (values, _, _, used) = sample(&window).await.unwrap();
    assert_eq!(values[0].as_f64(), Some(8.0));
    assert_eq!(used, ["t1:complete"]);
}

#[tokio::test]
async fn temporal_point_propagates_sampling_error_after_open() {
    let store = MemoryByteStore::new();
    let good = "mem://point_good.tif";
    let bad = "mem://point_bad.tif";
    let cog = make_cog(
        1,
        8,
        8,
        [10.0, 20.0, 12.0, 22.0],
        4326,
        SampleType::Float32,
        None,
        |_, _, _| 4.0,
    );
    store.insert(good, cog.clone());
    store.insert(bad, cog);
    let tiler = TilerContext::new(store.clone(), 4 * 1024 * 1024);
    tiler.open_cog(bad).await.unwrap();
    store.insert(bad, Vec::<u8>::new());
    let assets = [AssetSpec {
        name: "a".into(),
        indexes: Some(vec![1]),
        expression: None,
    }];
    let names = ["a".to_owned()];
    let window = TemporalWindowScenes {
        selection: Selection::Mean,
        scenes: vec![
            ("good".into(), vec![good.into()]),
            ("bad".into(), vec![bad.into()]),
        ],
    };
    let err = composite_windows_point(
        &tiler,
        &[window],
        &assets,
        &names,
        false,
        "t1_b1",
        None,
        None,
        false,
        11.0,
        21.0,
        EpochFootprintMode::Union,
        10,
    )
    .await
    .expect_err("sampling error on second scene must propagate instead of returning partial mean");
    assert!(
        matches!(err, TilerError::Io(_) | TilerError::Upstream(_)),
        "unexpected err: {err}"
    );
}
