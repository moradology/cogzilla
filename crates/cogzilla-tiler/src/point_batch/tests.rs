use super::*;
use crate::test_support::open_mem_cog;

#[test]
fn cubic_falls_back_only_for_missing_contributing_taps() {
    let sample = |first| {
        eval_stencil_f64(2.0, 0.5, 4, 1, PointResample::Cubic, |x, _| {
            [first, 0.0, 16.0, 0.0][x as usize]
        })
    };
    assert_eq!(sample(0.0), 9.0);
    assert_eq!(sample(f64::NAN), 8.0);
}

#[test]
fn normalize_batch_coords_rejects_out_of_range_wgs84_with_explicit_epsg4326() {
    let wgs84 = CrsModel::WGS84;
    // Out-of-range latitude (lat=200) must be rejected with 400 BadRequest even when
    // coord_crs=EPSG:4326 is explicitly passed.
    for bad in [[0.0, 200.0], [0.0, -91.0], [400.0, 10.0], [-400.0, 10.0]] {
        assert!(
            matches!(
                normalize_batch_coords(&[bad], Some(&wgs84), 100),
                Err(TilerError::BadRequest(_))
            ),
            "expected BadRequest for {bad:?} with explicit EPSG:4326"
        );
        assert!(
            matches!(
                normalize_batch_coords(&[bad], None, 100),
                Err(TilerError::BadRequest(_))
            ),
            "expected BadRequest for {bad:?} with omitted coord_crs"
        );
    }

    // Valid geographic coordinates (including antimeridian wrap within [-360, 360]) succeed.
    let ok = normalize_batch_coords(&[[-122.4, 37.8], [181.5, -17.0]], Some(&wgs84), 100).unwrap();
    assert_eq!(ok.len(), 2);
    assert!((ok[0].0 - (-122.4)).abs() < 1e-12);
    assert!((ok[0].1 - 37.8).abs() < 1e-12);
    assert!((ok[1].0 - (-178.5)).abs() < 1e-12);
    assert!((ok[1].1 - (-17.0)).abs() < 1e-12);

    // Single-point coord_to_lonlat also rejects out-of-range latitudes.
    assert!(matches!(
        crate::geo::coord_to_lonlat(0.0, 200.0, Some(&wgs84)),
        Err(TilerError::OutOfBounds(_))
    ));
}

#[test]
fn touched_tiles_deduplicates_inline_and_promotes_past_eight_956() {
    let mut small = TouchedTiles::new();
    assert!(small.is_empty());
    for _ in 0..3 {
        small.insert((1, 2));
        small.insert((3, 4));
    }
    assert!(matches!(small, TouchedTiles::Small { len: 2, .. }));
    let mut v = small.into_vec();
    v.sort_unstable();
    assert_eq!(v, vec![(1, 2), (3, 4)]);

    let mut promoted = TouchedTiles::new();
    for i in 0..12u32 {
        promoted.insert((i, i + 1));
        promoted.insert((i, i + 1));
    }
    assert!(matches!(promoted, TouchedTiles::Large(_)));
    let mut v = promoted.into_vec();
    v.sort_unstable();
    assert_eq!(v.len(), 12);
    assert_eq!(v[0], (0, 1));
    assert_eq!(v[11], (11, 12));
}

#[cfg(feature = "zarr")]
#[test]
fn zarr_point_projection_rejects_out_of_bounds_axes() {
    use cogzilla_raster::{Affine2D, SampleType};
    use cogzilla_zarr::{ArrayMeta, ChunkKeyEncoding, Endianness, ZarrCrs, ZarrGrid, ZarrVersion};

    let mut meta = ArrayMeta {
        version: ZarrVersion::V3,
        shape: vec![64, 128],
        chunk_shape: vec![16, 32],
        dtype: SampleType::Float32,
        string_dtype: None,
        endianness: Endianness::Little,
        fill_value: Some(f64::NAN),
        fill_value_typed: None,
        codecs: vec![],
        chunk_key: ChunkKeyEncoding::Default { separator: '/' },
        dimension_names: Some(vec![Some("y".into()), Some("x".into())]),
        attributes: Default::default(),
        unreadable: None,
        cf_unsigned: false,
        stage_plan: None,
    };
    let geo = ZarrGeo {
        crs: ZarrCrs {
            model: CrsModel::WGS84,
            epsg: Some(4326),
            description: "EPSG:4326".into(),
        },
        grid: ZarrGrid::Regular(Affine2D::from_gdal([0.0, 1.0, 0.0, 0.0, 0.0, -1.0])),
        width: 128,
        height: 64,
        bounds: [0.0, -64.0, 128.0, 0.0],
        x_dim: "x".into(),
        y_dim: "y".into(),
        lon_0_360: false,
        lon_wrap_shift: 0,
    };

    // In-bounds axes succeed.
    let proj = ZarrPointProjection::new(&meta, 1, 0, &geo).unwrap();
    assert_eq!(
        (proj.ifd_w, proj.ifd_h, proj.tile_w, proj.tile_h),
        (128, 64, 32, 16)
    );

    // Out-of-bounds x_axis or y_axis against shape returns InvalidSelection.
    assert!(matches!(
        ZarrPointProjection::new(&meta, 2, 0, &geo),
        Err(ZarrError::InvalidSelection { .. })
    ));
    assert!(matches!(
        ZarrPointProjection::new(&meta, 1, 2, &geo),
        Err(ZarrError::InvalidSelection { .. })
    ));

    // Out-of-bounds axis against effective chunk_shape returns InvalidSelection.
    meta.chunk_shape = vec![16];
    assert!(matches!(
        ZarrPointProjection::new(&meta, 1, 0, &geo),
        Err(ZarrError::InvalidSelection { .. })
    ));
}

#[tokio::test]
async fn replacement_nodata_3142() {
    use crate::analytics::sample_cog_matrix;
    use crate::ortho::OrthoOptions;
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    use serde_json::json;
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert(
        "mem://plain",
        GeoTiffBuilder::new(3, 1)
            .nodata(Some(99.))
            .build_raw_ifd(1, 8, 1, &[99, 42, 17]),
    );
    store.insert(
        "mem://alpha",
        GeoTiffBuilder::new(3, 1)
            .nodata(Some(99.))
            .extra_samples(&[2])
            .build_raw_ifd(2, 8, 1, &[99, 255, 42, 255, 17, 0]),
    );
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    store.insert(
        "mem://mask",
        write_geotiff_typed_f64(
            &[99., 42., f64::NAN],
            1,
            crate::SampleType::Int32,
            GeoTiffGridSpec::uncompressed(3, 1, [0., 0., 3., 1.], 4326, true),
        ),
    );
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let pts = [(0.5, 0.5), (1.5, 0.5), (2.5, 0.5)];
    // Zero alpha hides the last pixel only while no nodata value replaces it, as in GDAL (#3330).
    for (uri, last, last_without_nodata) in [
        ("mem://plain", json!(17.), json!(17.)),
        ("mem://alpha", json!(17.), json!(null)),
        ("mem://mask", json!(null), json!(null)),
    ] {
        let cog = ctx.open_cog(uri).await.unwrap();
        let cog = if uri == "mem://mask" {
            assert!(cog.index.full_res().mask_ifd.is_some());
            ctx.with_nodata(&cog, Some(99.))
        } else {
            cog
        };
        for (nd, expected) in [
            (None, json!([[null], [42.], [last]])),
            (Some(42.), json!([[99.], [null], [last]])),
            (Some(f64::NAN), json!([[99.], [42.], [last_without_nodata]])),
        ] {
            let m = sample_cog_matrix(
                &ctx,
                vec![cog.clone()],
                &pts,
                &[],
                None,
                ResampleMode::Nearest,
                false,
                nd,
                0,
                &OrthoOptions::default(),
                None,
            )
            .await
            .unwrap();
            assert_eq!(json!(m.values_as_json_rows()), expected, "{uri} {nd:?}");
            #[cfg(feature = "stac")]
            {
                use crate::analytics::{StacSampleOpts, sample_stac_matrix};
                let opts = StacSampleOpts {
                    stac_prefix: "stac",
                    entry_opts: vec![(None, None)],
                    expr_raw: None,
                    bidx: &[],
                    asset_as_band: false,
                    unscale: false,
                    nodata: nd,
                    max_batch_blocks: 0,
                    ortho: OrthoOptions::default(),
                };
                let m = sample_stac_matrix(
                    &ctx,
                    opts,
                    vec!["red".into()],
                    vec![cog.clone()],
                    None,
                    &pts,
                    ResampleMode::Nearest,
                    None,
                )
                .await
                .unwrap();
                assert_eq!(
                    json!(m.values_as_json_rows()),
                    expected,
                    "stac {uri} {nd:?}"
                );
            }
        }
    }
}

#[tokio::test]
async fn exact_nodata_view_3142() {
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    let even = 1_u64 << 53;
    let odd = even + 1;
    let bytes = [even, odd]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    for format in [1, 2] {
        let (ctx, base) = open_mem_cog(
            "mem://wide",
            GeoTiffBuilder::new(2, 1).build_raw_ifd(1, 64, format, &bytes),
        )
        .await;
        let view = base
            .nodata_view(odd as f64, Some(odd as i64), Some(odd))
            .unwrap();
        for (nd, missing) in [(None, 1), (Some(even as f64), 0)] {
            let matrix = sample_cog_points_at_ifd(
                &ctx,
                &view,
                0,
                &[(0.5, 0.5), (1.5, 0.5)],
                None,
                ResampleMode::Nearest,
                false,
                nd,
                0,
            )
            .await
            .unwrap();
            assert!(matrix.rows[missing][0].is_nan());
            assert_eq!(matrix.rows[1 - missing][0], even as f64);
        }
    }
}

#[tokio::test]
async fn raw_point_integers_3179() {
    use cogzilla_tiff::fixture::GeoTiffBuilder;
    for (format, bits, expected) in [
        (
            2,
            9007199254740993_u64,
            serde_json::json!(9007199254740993_i64),
        ),
        (
            2,
            (-9007199254740993_i64) as u64,
            serde_json::json!(-9007199254740993_i64),
        ),
        (
            1,
            2758533039058025084,
            serde_json::json!(2758533039058025084_u64),
        ),
        (1, u64::MAX, serde_json::json!(u64::MAX)),
    ] {
        let (ctx, cog) = open_mem_cog(
            "mem://wide",
            GeoTiffBuilder::new(2, 1).build_raw_ifd(1, 64, format, &bits.to_le_bytes().repeat(2)),
        )
        .await;
        let point = sample_single_cog_point(
            &ctx,
            &cog,
            (0.5, 0.5),
            PointBands::Data,
            false,
            None,
            &Default::default(),
        )
        .await
        .unwrap();
        assert_eq!(point.values, [expected.as_f64()]);
        let doc = serde_json::to_value(&point).unwrap();
        assert_eq!(doc["values"][0], expected);
        assert!(doc.get("exact_values").is_none());
    }
}

#[tokio::test]
async fn sampled_matrix_reports_gdal_band_descriptions_3291() {
    let tif = cogzilla_tiff::fixture::GeoTiffBuilder::new(4, 4)
        .bounds([-10.0, -10.0, 10.0, 10.0])
        .gdal_metadata(
            r#"<GDALMetadata><Item name="DESCRIPTION" sample="0" role="description">red</Item><Item name="DESCRIPTION" sample="2" role="description">blue</Item></GDALMetadata>"#,
        )
        .build_raw_ifd(3, 8, 1, &[1, 2, 3].repeat(16));
    let (ctx, cog) = open_mem_cog("desc.tif", tif).await;

    // In-bounds, empty-batch, and all-out-of-bounds (`touched_tiles.is_empty()`) paths alike.
    for points in [&[(0.0, 0.0)][..], &[], &[(90.0, 45.0)]] {
        let mat = sample_cog_points_at_ifd(
            &ctx,
            &cog,
            0,
            points,
            Some(&[3, 2, 1]),
            ResampleMode::Nearest,
            false,
            None,
            0,
        )
        .await
        .unwrap();
        assert_eq!(mat.band_names, ["b3", "b2", "b1"]);
        assert_eq!(mat.band_descriptions, ["blue", "b2", "red"]);
    }
}
