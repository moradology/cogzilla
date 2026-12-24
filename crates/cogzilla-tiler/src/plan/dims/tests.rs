use super::*;
use crate::test_support::{band_style, rgb_style};

#[cfg(feature = "expr-vm")]
use crate::ExprProgram;
use cogzilla_io::{MemoryByteStore, OpenedCog};
use cogzilla_kernel::{ColormapName, SpectralExpr};
use cogzilla_proj::CrsModel;
use cogzilla_raster::{Affine2D, SampleType};
use cogzilla_tiff::GeoKeys;

#[derive(Clone)]
struct MockAsset {
    scales_offsets: Vec<(f32, f32)>,
}

impl StacAssetLike for MockAsset {
    fn asset_band_count(&self) -> u16 {
        self.scales_offsets.len().max(1) as u16
    }

    fn asset_sample_type(&self) -> SampleType {
        SampleType::Uint16
    }

    fn asset_scale_offset(&self, band_0based: usize) -> (f32, f32) {
        self.scales_offsets
            .get(band_0based)
            .copied()
            .unwrap_or((1.0, 0.0))
    }

    fn asset_nodata_f64(&self) -> Option<f64> {
        None
    }

    fn asset_as_cog(&self) -> Option<&OpenedCog> {
        None
    }
}

fn make_synthetic_cog(
    width: u32,
    height: u32,
    pixel_to_crs: Affine2D,
    geo_keys: GeoKeys,
) -> OpenedCog {
    let ifd = cogzilla_tiff::fixture::IfdMetaBuilder::new(width, height)
        .tile_size(256, 256)
        .bands(3)
        .pixel_to_crs(pixel_to_crs)
        .default_tile_byte_count(0)
        .build();
    let index = cogzilla_tiff::fixture::CogIndexBuilder::from_ifd(ifd)
        .geo_keys(geo_keys)
        .build();
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    OpenedCog::from_index(
        NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        "mem://dims_test.tif",
        index,
    )
}

#[test]
fn aspect_preserving_dims_covers_landscape_portrait_square_degenerate_and_clamping() {
    // Landscape, portrait, square
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 20.0, 10.0], 512),
        (512, 256)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 10.0, 20.0], 512),
        (256, 512)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 10.0, 10.0], 512),
        (512, 512)
    );

    // Reversed coordinates use .abs()
    assert_eq!(
        aspect_preserving_dims([20.0, 10.0, 0.0, 0.0], 200),
        (200, 100)
    );

    // Degenerate zero-width or zero-height bbox returns square (clamped, clamped)
    assert_eq!(
        aspect_preserving_dims([5.0, 0.0, 5.0, 10.0], 256),
        (256, 256)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 5.0, 10.0, 5.0], 256),
        (256, 256)
    );
    assert_eq!(
        aspect_preserving_dims([5.0, 5.0, 5.0, 5.0], 0),
        (4096, 4096)
    );
    assert_eq!(
        aspect_preserving_dims([5.0, 5.0, 5.0, 5.0], 99_999),
        (4096, 4096)
    );

    // Extreme aspect ratios clamp the short side to at least 1
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 100_000.0, 1.0], 256),
        (256, 1)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 1.0, 100_000.0], 256),
        (1, 256)
    );

    // max_size clamping at 0 and > 4096
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 4.0, 2.0], 0),
        (4096, 2048)
    );
    assert_eq!(
        aspect_preserving_dims([0.0, 0.0, 4.0, 2.0], u32::MAX),
        (4096, 2048)
    );
}

#[test]
fn apply_unscale_cogs_handles_empty_single_and_multi_cog_slots() {
    // Empty cogs slice is a no-op
    let mut style = band_style(1, (10.0, 20.0), ColormapName::Grayscale);
    let empty: Vec<MockAsset> = Vec::new();
    apply_unscale_cogs(&mut style, &empty, None);
    assert!(matches!(
        style,
        RenderStyle::SingleBand { rescale: (r0, r1), .. }
        if (r0 - 10.0).abs() < 1e-6 && (r1 - 20.0).abs() < 1e-6
    ));

    // Single COG: band 2 uses scales_offsets[1] = (2.0, 10.0) -> ((20-10)/2, (50-10)/2) = (5, 20)
    let single = vec![MockAsset {
        scales_offsets: vec![(0.5, 0.0), (2.0, 10.0), (4.0, -4.0)],
    }];
    let mut single_band = band_style(2, (20.0, 50.0), ColormapName::Viridis);
    apply_unscale_cogs(&mut single_band, &single, None);
    assert!(matches!(
        single_band,
        RenderStyle::SingleBand { rescale: (r0, r1), .. }
        if (r0 - 5.0).abs() < 1e-6 && (r1 - 20.0).abs() < 1e-6
    ));

    // Multi-COG without slot_bands: each band slot reads band 0 of its COG, clamping excess slots
    let multi = vec![
        MockAsset {
            scales_offsets: vec![(2.0, 0.0), (10.0, 0.0)],
        },
        MockAsset {
            scales_offsets: vec![(4.0, 4.0), (5.0, 5.0)],
        },
    ];
    let mut rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3], // slot 0 -> cog 0; slot 1 -> cog 1; slot 2 -> clamped to cog 1
        rescale_min: [2.0, 8.0, 12.0],
        rescale_max: [10.0, 24.0, 28.0],
    };
    apply_unscale_cogs(&mut rgb, &multi, None);
    match rgb {
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        } => {
            assert!((rescale_min[0] - 1.0).abs() < 1e-6);
            assert!((rescale_max[0] - 5.0).abs() < 1e-6);
            assert!((rescale_min[1] - 1.0).abs() < 1e-6);
            assert!((rescale_max[1] - 5.0).abs() < 1e-6);
            assert!((rescale_min[2] - 2.0).abs() < 1e-6);
            assert!((rescale_max[2] - 6.0).abs() < 1e-6);
        }
        _ => panic!("expected Rgb"),
    }

    // Multi-COG with explicit slot_bands: slot 0 -> band 2 of cog 0 (10.0, 0.0), slot 1 -> band 2 of cog 1 (5.0, 5.0)
    let mut rgb_slots = rgb_style([1, 2, 1], [10.0, 10.0, 20.0], [100.0, 55.0, 40.0]);
    apply_unscale_cogs(&mut rgb_slots, &multi, Some(&[2, 2]));
    match rgb_slots {
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        } => {
            assert!((rescale_min[0] - 1.0).abs() < 1e-6);
            assert!((rescale_max[0] - 10.0).abs() < 1e-6);
            assert!((rescale_min[1] - 1.0).abs() < 1e-6);
            assert!((rescale_max[1] - 10.0).abs() < 1e-6);
            assert!((rescale_min[2] - 2.0).abs() < 1e-6);
            assert!((rescale_max[2] - 4.0).abs() < 1e-6);
        }
        _ => panic!("expected Rgb"),
    }

    // Single-COG with explicit slot_bands (STAC `assets=data|bidx=2`, #1673)
    let mut single_slot2 = band_style(1, (10.0, 100.0), ColormapName::Grayscale);
    apply_unscale_cogs(&mut single_slot2, &single, Some(&[2]));
    match single_slot2 {
        RenderStyle::SingleBand { rescale, .. } => {
            // Band 2 of single has scale=2.0, offset=10.0 -> ((10-10)/2, (100-10)/2) = (0.0, 45.0)
            assert!((rescale.0 - 0.0).abs() < 1e-6, "got {:?}", rescale);
            assert!((rescale.1 - 45.0).abs() < 1e-6, "got {:?}", rescale);
        }
        _ => panic!("expected SingleBand"),
    }

    // Small nonzero scale (1e-13) with offset=100 must not be skipped (#1673)
    let mut small_sc = band_style(1, (0.0, 255.0), ColormapName::Grayscale);
    assert!(small_sc.fold_unscale(|_| (1e-13, 100.0)));
    match small_sc {
        RenderStyle::SingleBand { rescale, .. } => {
            assert!(rescale.0 < -1e14 && rescale.1 > 1e14, "got {:?}", rescale);
        }
        _ => panic!("expected SingleBand"),
    }

    // Zero scale with nonzero offset (#3109) is NOT algebraically foldable into rescale bounds;
    // fold_unscale must return false and leave ALL 3 RGB channels untouched so per-sample unscale runs.
    let mut rgb_zero_scale = rgb_style([1, 2, 3], [0.0, 0.0, 0.0], [255.0, 255.0, 255.0]);
    let scale_off = |b1: u16| match b1 {
        1 => (2.0, 1.0),
        2 => (0.0, 70.0),
        _ => (-1.0, 100.0),
    };
    assert!(!rgb_zero_scale.can_fold_unscale(cogzilla_kernel::OutputFormat::Png, scale_off));
    assert!(!rgb_zero_scale.fold_unscale(scale_off));
    match rgb_zero_scale {
        RenderStyle::Rgb {
            rescale_min,
            rescale_max,
            ..
        } => {
            assert_eq!(rescale_min, [0.0, 0.0, 0.0]);
            assert_eq!(rescale_max, [255.0, 255.0, 255.0]);
        }
        _ => panic!("expected Rgb"),
    }
}

#[test]
fn resolve_bbox_query_dims_with_ortho_handles_native_cap_overrides_and_crs_fallback() {
    let store = MemoryByteStore::new();
    let tiler = TilerContext::new(store, 1024 * 1024);
    let ortho = OrthoOptions::default();

    // Geographic 1000x500 COG at 0.01 deg/px covering [0, 0, 10, 5]
    let geo_keys = {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(2);
        gk.geographic_type = Some(4326);
        gk
    };
    let cog = make_synthetic_cog(
        1000,
        500,
        Affine2D {
            a: 0.01,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -0.01,
            f: 5.0,
        },
        geo_keys,
    );
    let bbox = [0.0, 0.0, 10.0, 5.0];

    // 5000 x 3 at max_size 2000 needs ceil(1.2) rows. Rounding to
    // 4096 x 2 first would lose the second row.
    let wide = [0., 0., 50., 0.03];
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            wide,
            wide,
            2000,
            None,
            None,
            &ortho,
        ),
        (2000, 2)
    );

    // Explicit (Some(w), Some(h)) clamps to [1, 4096]
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            512,
            Some(0),
            Some(9999),
            &ortho,
        ),
        (1, 4096)
    );

    // (None, None) within cap returns native resolution (1000, 500) without upsampling
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            2048,
            None,
            None,
            &ortho,
        ),
        (1000, 500)
    );

    // (None, None) exceeding cap (landscape) scales down with ceil
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            256,
            None,
            None,
            &ortho,
        ),
        (256, 128)
    );

    // (None, None) exceeding cap (portrait) scales down with ceil
    let tall_bbox = [0.0, 0.0, 2.0, 5.0]; // native 200x500
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            tall_bbox,
            tall_bbox,
            250,
            None,
            None,
            &ortho,
        ),
        (100, 250)
    );

    // Single-axis overrides preserve aspect ratio
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            512,
            Some(400),
            None,
            &ortho,
        ),
        (400, 200)
    );
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            512,
            None,
            Some(150),
            &ortho,
        ),
        (300, 150)
    );

    // Invalid CRS falls back to aspect_preserving_dims(dst_bbox, cap)
    let bad_crs_cog = make_synthetic_cog(
        1000,
        500,
        Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 500.0,
        },
        {
            let mut gk = GeoKeys::default();
            gk.model_type = Some(1);
            gk.projected_cs_type = Some(65534); // unknown EPSG
            gk
        },
    );
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &bad_crs_cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            200,
            None,
            None,
            &ortho,
        ),
        (200, 100)
    );
    assert_eq!(
        resolve_bbox_query_dims_with_ortho(
            &tiler,
            &bad_crs_cog,
            &CrsModel::WGS84,
            bbox,
            bbox,
            200,
            Some(300),
            None,
            &ortho,
        ),
        (300, 150)
    );
}

fn user_tm(central_meridian: f64) -> GeoKeys {
    let mut gk = GeoKeys::default();
    gk.model_type = Some(1);
    gk.geographic_type = Some(4326);
    gk.projected_cs_type = Some(32767);
    gk.proj_coord_trans = Some(1);
    gk.nat_origin_long = Some(central_meridian);
    gk.scale_at_nat_origin = Some(0.9996);
    gk.false_easting = Some(500_000.0);
    gk
}

#[test]
fn resolve_resample_distinguishes_same_crs_cross_crs_and_user_defined_epsg() {
    let store = MemoryByteStore::new();
    let tiler = TilerContext::new(store, 1024 * 1024);
    let aff = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 100.0,
    };

    let cog_3857 = make_synthetic_cog(256, 256, aff, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(3857);
        gk
    });

    let cog_4326 = make_synthetic_cog(256, 256, aff, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(2);
        gk.geographic_type = Some(4326);
        gk
    });

    let cog_utm = make_synthetic_cog(256, 256, aff, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.geographic_type = Some(4326);
        gk.projected_cs_type = Some(32610);
        gk
    });

    let cog_user_def = make_synthetic_cog(256, 256, aff, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(1);
        gk.projected_cs_type = Some(32767);
        gk
    });

    use ResampleMode::{Bilinear, Cubic, Nearest};
    let tiler = Some(&tiler);
    for (row, (tiler, reproject, cog, target_epsg, expected)) in [
        // No source COG keeps `resample`.
        (None, Bilinear, None, 3857, Nearest),
        // The COG's own CRS keeps `resample`; any other takes `reproject`.
        (tiler, Cubic, Some(&cog_3857), 3857, Nearest),
        (tiler, Cubic, Some(&cog_3857), 4326, Cubic),
        (None, Bilinear, Some(&cog_4326), 4326, Nearest),
        (None, Bilinear, Some(&cog_4326), 3857, Bilinear),
        // Projected UTM with geographic_type=4326 must NOT match 4326.
        (tiler, Bilinear, Some(&cog_utm), 4326, Bilinear),
        (tiler, Bilinear, Some(&cog_utm), 32610, Nearest),
        // User-defined EPSG 32767 must not falsely match target_epsg == 32767.
        (None, Bilinear, Some(&cog_user_def), 32767, Bilinear),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            resolve_resample(tiler, Nearest, reproject, cog, target_epsg),
            expected,
            "row {row}: EPSG:{target_epsg}"
        );
    }

    // A user-defined CRS that spells out UTM 10N is the same CRS as EPSG:32610.
    let cog_user_utm = make_synthetic_cog(256, 256, aff, user_tm(-123.0));
    for (target_epsg, expected) in [
        (32610, ResampleMode::Nearest),
        (32611, ResampleMode::Bilinear),
    ] {
        assert_eq!(
            resolve_resample(
                tiler,
                ResampleMode::Nearest,
                ResampleMode::Bilinear,
                Some(&cog_user_utm),
                target_epsg,
            ),
            expected,
            "EPSG:{target_epsg}"
        );
    }

    // Without codes on either side (32767 or omitted), the models decide.
    let cog_user = make_synthetic_cog(256, 256, aff, user_tm(-121.5));
    let mut gk_omitted = user_tm(-121.5);
    gk_omitted.projected_cs_type = None;
    let cog_user_omitted = make_synthetic_cog(256, 256, aff, gk_omitted);
    for cog in [&cog_user, &cog_user_omitted] {
        for (central_meridian, expected) in [
            (-121.5, ResampleMode::Nearest),
            (-120.0, ResampleMode::Bilinear),
        ] {
            let target = cogzilla_proj::CrsModel::from_geokeys(&user_tm(central_meridian)).unwrap();
            assert_eq!(
                resolve_resample_for_crs(
                    tiler,
                    ResampleMode::Nearest,
                    ResampleMode::Bilinear,
                    Some(cog),
                    Some(&target),
                    0,
                ),
                expected,
                "central meridian {central_meridian}"
            );
        }
    }

    // Sentinel target_epsg == 0 must not falsely match a GeoKey carrying code 0.
    let mut gk_zero = user_tm(-121.5);
    gk_zero.projected_cs_type = Some(0);
    let cog_zero = make_synthetic_cog(256, 256, aff, gk_zero);
    assert_eq!(
        resolve_resample_for_crs(
            tiler,
            ResampleMode::Nearest,
            ResampleMode::Bilinear,
            Some(&cog_zero),
            None,
            0,
        ),
        ResampleMode::Bilinear
    );
}

#[test]
fn resolve_input_bbox_validates_normalizes_and_handles_antimeridian_and_projected() {
    // Rejects non-finite coordinates
    assert!(resolve_input_bbox([f64::NAN, 0.0, 10.0, 10.0], None).is_err());
    assert!(resolve_input_bbox([0.0, f64::NEG_INFINITY, 10.0, 10.0], None).is_err());
    assert!(resolve_input_bbox([0.0, 0.0, f64::INFINITY, 10.0], None).is_err());

    // Rejects miny >= maxy and minx == maxx
    assert!(resolve_input_bbox([0.0, 10.0, 10.0, 10.0], None).is_err());
    assert!(resolve_input_bbox([0.0, 20.0, 10.0, 10.0], None).is_err());
    assert!(resolve_input_bbox([5.0, 0.0, 5.0, 10.0], None).is_err());

    // Normal geographic bbox passes through unchanged
    assert_eq!(
        resolve_input_bbox([-10.0, 20.0, 10.0, 40.0], None).unwrap(),
        [-10.0, 20.0, 10.0, 40.0]
    );

    // Geographic antimeridian crossing adds 360 to maxx
    assert_eq!(
        resolve_input_bbox([170.0, -10.0, -170.0, 10.0], Some(&CrsModel::WGS84)).unwrap(),
        [170.0, -10.0, 190.0, 10.0]
    );

    // Shifted 0..360 geographic bbox normalizes into [-180, 180]
    let shifted = resolve_input_bbox([190.0, -10.0, 210.0, 10.0], None).unwrap();
    assert!((shifted[0] - (-170.0)).abs() < 1e-9);
    assert!((shifted[2] - (-150.0)).abs() < 1e-9);

    // Shifted negative geographic bbox normalizes into [-180, 180]
    let shifted_neg = resolve_input_bbox([-350.0, 0.0, -340.0, 10.0], None).unwrap();
    assert!((shifted_neg[0] - 10.0).abs() < 1e-9);
    assert!((shifted_neg[2] - 20.0).abs() < 1e-9);

    // Geographic out-of-range inverted bbox (minx > 180, maxx in [-180, 180]) is rejected
    assert!(resolve_input_bbox([200.0, 0.0, 10.0, 10.0], None).is_err());

    // Projected CRS: large coordinates are NOT longitude-wrapped; inverted minx > maxx is rejected
    assert_eq!(
        resolve_input_bbox(
            [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0],
            Some(&CrsModel::WEB_MERCATOR),
        )
        .unwrap(),
        [500_000.0, 4_000_000.0, 501_000.0, 4_001_000.0]
    );
    assert!(
        resolve_input_bbox([170.0, -10.0, -170.0, 10.0], Some(&CrsModel::WEB_MERCATOR)).is_err()
    );
}

#[test]
fn reads_whole_numbers_checks_unscale_style_and_sample_type() {
    let single = band_style(1, (0.0, 255.0), ColormapName::Grayscale);
    let rgb = rgb_style([1, 2, 3], [0.0; 3], [255.0; 3]);
    let multi = RenderStyle::MultiBand {
        bands_1based: vec![1, 2],
    };
    let spectral = RenderStyle::Spectral {
        expr: SpectralExpr::SarRgb,
        bands_1based: [1, 2, 3, 4],
        rescale: (-1.0, 1.0),
        colormap: ColormapName::Viridis,
    };
    #[cfg(feature = "expr-vm")]
    let expr_vm = RenderStyle::ExprVm {
        prog: ExprProgram::compile("b1 + 1").expect("valid expr"),
        rescale: (0.0, 255.0),
        colormap: ColormapName::Grayscale,
    };

    for st in [
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Uint16,
        SampleType::Int16,
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Uint64,
        SampleType::Int64,
    ] {
        assert!(reads_whole_numbers(false, &single, st));
        assert!(reads_whole_numbers(false, &rgb, st));
        assert!(reads_whole_numbers(false, &multi, st));
        assert!(!reads_whole_numbers(true, &single, st));
        assert!(!reads_whole_numbers(false, &spectral, st));
        #[cfg(feature = "expr-vm")]
        assert!(!reads_whole_numbers(false, &expr_vm, st));
    }

    for st in [
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
        SampleType::CInt16,
        SampleType::CInt32,
        SampleType::CFloat32,
        SampleType::CFloat64,
    ] {
        assert!(!reads_whole_numbers(false, &single, st));
        assert!(!reads_whole_numbers(false, &rgb, st));
        assert!(!reads_whole_numbers(false, &multi, st));
    }
}

#[test]
fn resolve_query_dims_and_zoom_range_handle_overrides_and_edge_cases() {
    // Both axes specified: clamped to [1, 4096]
    assert_eq!(
        resolve_query_dims_f64(100.0, 50.0, Some(0), Some(5000)),
        (1, 4096)
    );
    assert_eq!(
        resolve_query_dims(100, 50, Some(300), Some(150)),
        (300, 150)
    );

    // Single axis preserves exact unrounded float aspect ratio
    assert_eq!(
        resolve_query_dims_f64(100.4, 50.2, Some(200), None),
        (200, 100)
    );
    assert_eq!(
        resolve_query_dims_f64(100.4, 50.2, None, Some(100)),
        (200, 100)
    );

    // Zero default axis does not divide by zero or panic; result clamps into [1, 4096]
    assert_eq!(
        resolve_query_dims_f64(0.0, 50.0, Some(100), None),
        (100, 4096)
    );
    assert_eq!(
        resolve_query_dims_f64(50.0, 0.0, None, Some(100)),
        (4096, 100)
    );
    assert_eq!(resolve_query_dims_f64(0.0, 0.0, None, None), (1, 1));
    assert_eq!(resolve_query_dims_f64(9000.6, 0.2, None, None), (4096, 1));

    // Zoom range combinations including inverted bounds
    assert_eq!(resolve_zoom_range(2, 12, None, None), (2, 12));
    assert_eq!(resolve_zoom_range(2, 12, Some(5), None), (5, 12));
    assert_eq!(resolve_zoom_range(2, 12, Some(15), None), (15, 15));
    assert_eq!(resolve_zoom_range(2, 12, None, Some(8)), (2, 8));
    assert_eq!(resolve_zoom_range(2, 12, None, Some(1)), (1, 1));
    assert_eq!(resolve_zoom_range(2, 12, Some(4), Some(10)), (4, 10));
    assert_eq!(resolve_zoom_range(2, 12, Some(10), Some(4)), (10, 10));
}

#[test]
fn non_finite_aspects_keep_both_dimensions_positive() {
    for bad in [f64::NAN, f64::INFINITY] {
        let (w, h) = fit_long_side(bad, 256);
        assert!(w > 0 && h > 0);
        for (dx, dy) in [(bad, bad), (bad, 1.0), (1.0, bad)] {
            let bbox = [0.0, 0.0, dx, dy];
            assert_eq!(bbox_aspect_dims(bbox, 256, None, None), (256, 256));
            assert_eq!(bbox_aspect_dims(bbox, 256, Some(64), None), (64, 64));
        }
    }
}

#[test]
fn aspect_sizing_snaps_reprojection_noise_before_ceil() {
    let dx = 1000.0;
    let dy = 1000.0 + 1e-7;
    assert_eq!(resolve_query_dims_f64(dx, dy, Some(256), None), (256, 256));
    assert_eq!(resolve_query_dims_f64(dy, dx, None, Some(256)), (256, 256));
    assert_eq!(
        bbox_aspect_dims([0.0, 0.0, dx, dy], 512, Some(256), None),
        (256, 256)
    );
    assert_eq!(
        resolve_query_dims_f64(dx, dx + 1e-5, Some(256), None),
        (256, 257)
    );
}

#[test]
fn aspect_sizing_uses_the_original_ratio_before_ceil_and_limits() {
    for (w, h, cap, width, height, expected) in [
        (5, 3, 1024, Some(2), None, (2, 2)),
        (5, 3, 1024, None, Some(2), (4, 2)),
        (5, 3, 2, None, None, (2, 2)),
        (3, 5, 2, None, None, (2, 2)),
        (1500, 2, 1024, None, Some(2), (1500, 2)),
        (2, 1500, 1, Some(2), None, (2, 1500)),
        (10000, 1, 1024, None, Some(2), (4096, 2)),
        (1, 10000, 1024, Some(2), None, (2, 4096)),
        (5, 3, 1, Some(8000), Some(9000), (4096, 4096)),
    ] {
        let bbox = [0., 0., f64::from(w), f64::from(h)];
        assert_eq!(bbox_aspect_dims(bbox, cap, width, height), expected);
        assert_eq!(preview_dims(w, h, cap, width, height), expected);
    }
    assert_eq!(preview_dims(5, 3, 1024, None, None), (5, 3));
}

#[test]
fn resolve_resample_for_tms_treats_crs84_apart_from_epsg_4326_3289() {
    use ResampleMode::{Bilinear, Nearest};
    let aff = Affine2D {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: -1.0,
        f: 4.0,
    };
    let cog = make_synthetic_cog(4, 4, aff, {
        let mut gk = GeoKeys::default();
        gk.model_type = Some(2);
        gk.geographic_type = Some(4326);
        gk
    });
    let store = MemoryByteStore::new();
    let ctx = TilerContext::new(store, 1024 * 1024);
    let tiler = Some(&ctx);
    for (tms, want) in [
        ("WorldCRS84Quad", Bilinear),
        ("WGS1984Quad", Nearest),
        ("CDB1GlobalGrid", Nearest),
        ("GNOSISGlobalGrid", Nearest),
        ("WebMercatorQuad", Bilinear),
    ] {
        assert_eq!(tms_is_crs84(tms), tms == "WorldCRS84Quad", "{tms}");
        assert_eq!(
            resolve_resample_for_tms(tiler, Nearest, Bilinear, Some(&cog), tms),
            want,
            "{tms}"
        );
        assert_eq!(
            resolve_resample_for_crs_and_tms(
                Nearest,
                Bilinear,
                &cogzilla_proj::CrsModel::WGS84,
                tms
            ),
            want,
            "crs {tms}"
        );
        // Without a source COG there is no CRS to compare.
        assert_eq!(
            resolve_resample_for_tms(tiler, Nearest, Bilinear, None, tms),
            Nearest,
            "{tms}"
        );
    }
    assert_eq!(
        resolve_resample_for_crs_and_tms(
            Nearest,
            Bilinear,
            &cogzilla_proj::CrsModel::WEB_MERCATOR,
            "WebMercatorQuad"
        ),
        Nearest
    );
    assert_eq!(
        resolve_resample_for_crs_and_tms(
            Nearest,
            Bilinear,
            &cogzilla_proj::CrsModel::WEB_MERCATOR,
            "WorldCRS84Quad"
        ),
        Bilinear
    );
}
