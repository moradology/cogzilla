use super::*;
use crate::algorithms::{ALGORITHMS, AlgorithmId};
use crate::auto_rescale::AutoRescaleCache;
#[cfg(any(feature = "stac", feature = "mosaic"))]
use crate::context::CatalogCaches;
#[cfg(feature = "mosaic")]
use crate::mosaic::MosaicQuery;
use crate::point_batch::PointResample;
use crate::profile::{DEFAULT_PROFILE_SAMPLES, ProfileParams, ProfileSampling};
#[cfg(feature = "stac")]
use crate::stac::{AssetFormat, EpochFootprintMode};
#[cfg(feature = "vector")]
use crate::vector::VectorTileFormat;
#[cfg(feature = "zarr")]
use crate::zarr::{ZarrCaches, ZarrOpenOpts};
#[cfg(feature = "zonal")]
use crate::zonal_grid::Bins;
use crate::{EngineStats, TilerContext};

#[test]
fn tiler_enums_display_and_from_str_roundtrip() {
    for def in ALGORITHMS {
        let id = def.id;
        assert_eq!(id.to_string(), def.name);
        assert_eq!(id.to_string().parse::<AlgorithmId>().unwrap(), id);
        for alias in def.aliases {
            assert_eq!(alias.parse::<AlgorithmId>().unwrap(), id);
        }
    }
    let err = "bogus_alg".parse::<AlgorithmId>().unwrap_err();
    assert!(err.to_string().contains("hillshade"));

    for fmt in [
        TilerOutputFormat::Auto,
        TilerOutputFormat::Raster(OutputFormat::Png),
        TilerOutputFormat::Raster(OutputFormat::RawF32),
        TilerOutputFormat::Raster(OutputFormat::RawF64),
        TilerOutputFormat::Raster(OutputFormat::Npy),
        TilerOutputFormat::Raster(OutputFormat::NpyF64),
        TilerOutputFormat::Raster(OutputFormat::RawRgba),
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        TilerOutputFormat::GeoJson,
        TilerOutputFormat::Mvt,
    ] {
        let s = fmt.to_string();
        let parsed: TilerOutputFormat = s.parse().unwrap();
        assert_eq!(parsed.to_string(), s);
    }
    assert_eq!(
        "tif".parse::<TilerOutputFormat>().unwrap().to_string(),
        "geotiff"
    );
    assert_eq!(
        "pbf".parse::<TilerOutputFormat>().unwrap().to_string(),
        "mvt"
    );
    let err = "bogus_fmt".parse::<TilerOutputFormat>().unwrap_err();
    let expected = err.to_string();
    assert!(expected.contains("geotiff"));
    for name in ["webp", "jpeg", "jpg", "avif", "jxl"] {
        let canonical = if name == "jpg" { "jpeg" } else { name };
        let parsed = name.parse::<TilerOutputFormat>();
        match name.parse::<OutputFormat>() {
            Ok(_) => {
                assert_eq!(parsed.unwrap().to_string(), canonical);
                assert!(expected.contains(canonical));
            }
            Err(error) => {
                assert!(error.to_string().contains("requires"));
                assert_eq!(parsed.unwrap_err().to_string(), error.to_string());
                assert!(!expected.contains(canonical));
            }
        }
    }

    for rp in [
        RenderPath::Passthrough,
        RenderPath::FusedCpu,
        RenderPath::Gpu,
        RenderPath::Generic,
    ] {
        assert_eq!(rp.to_string().parse::<RenderPath>().unwrap(), rp);
    }
    assert_eq!(
        "fused-cpu".parse::<RenderPath>().unwrap(),
        RenderPath::FusedCpu
    );
    assert!(
        "bogus"
            .parse::<RenderPath>()
            .unwrap_err()
            .to_string()
            .contains("passthrough")
    );

    for mode in [
        VectorExtractMode::Contours,
        VectorExtractMode::Isobands,
        VectorExtractMode::Polygonize,
    ] {
        assert_eq!(mode.to_string().parse::<VectorExtractMode>().unwrap(), mode);
    }
    assert!(
        "bogus"
            .parse::<VectorExtractMode>()
            .unwrap_err()
            .to_string()
            .contains("contours")
    );

    #[cfg(feature = "vector")]
    {
        for vfmt in [VectorTileFormat::GeoJson, VectorTileFormat::Mvt] {
            assert_eq!(vfmt.to_string().parse::<VectorTileFormat>().unwrap(), vfmt);
        }
        assert_eq!(
            "pbf".parse::<VectorTileFormat>().unwrap(),
            VectorTileFormat::Mvt
        );
        assert!(
            "bogus"
                .parse::<VectorTileFormat>()
                .unwrap_err()
                .to_string()
                .contains("geojson")
        );
    }

    for pr in [
        PointResample::Nearest,
        PointResample::Bilinear,
        PointResample::Cubic,
    ] {
        assert_eq!(pr.to_string().parse::<PointResample>().unwrap(), pr);
    }
    assert!(
        "bogus"
            .parse::<PointResample>()
            .unwrap_err()
            .to_string()
            .contains("nearest")
    );

    #[cfg(feature = "stac")]
    {
        for af in [AssetFormat::Cog, AssetFormat::Zarr] {
            assert_eq!(af.to_string().parse::<AssetFormat>().unwrap(), af);
        }
        assert!(
            "bogus"
                .parse::<AssetFormat>()
                .unwrap_err()
                .to_string()
                .contains("cog")
        );

        for fm in [EpochFootprintMode::Intersection, EpochFootprintMode::Union] {
            assert_eq!(fm.to_string().parse::<EpochFootprintMode>().unwrap(), fm);
        }
        assert!(
            "bogus"
                .parse::<EpochFootprintMode>()
                .unwrap_err()
                .to_string()
                .contains("intersection")
        );
    }
}

#[test]
fn tiler_option_defaults_and_debug() {
    let plan = RenderPlan::default();
    assert_eq!(plan.format.to_string(), "auto");
    assert_eq!(plan.resample, ResampleMode::Bilinear);
    assert!(plan.return_mask);
    assert!(format!("{plan:?}").contains("RenderPlan"));

    let read_opts = ReadOpts::default();
    assert_eq!(read_opts.resample, ResampleMode::Bilinear);
    let point_opts = PointOpts::default();
    assert!(!point_opts.unscale);
    #[cfg(feature = "zonal")]
    {
        assert_eq!(DatasetStatsOpts::default().max_size, 1024);
        assert_eq!(Bins::default(), Bins::Count(10));
    }
    #[cfg(feature = "zarr")]
    {
        let zarr_opts = ZarrOpenOpts::default();
        assert!(!zarr_opts.decode_times);
    }
    #[cfg(feature = "mosaic")]
    {
        let mq = MosaicQuery::default();
        assert_eq!(mq.max_scenes, 64);
    }
    let pp = ProfileParams::default();
    assert_eq!(
        pp.sampling,
        ProfileSampling::FixedSamples(DEFAULT_PROFILE_SAMPLES)
    );

    let ctx = TilerContext::new(cogzilla_io::MemoryByteStore::new(), 1024 * 1024);
    let ctx_dbg = format!("{ctx:?}");
    assert!(ctx_dbg.contains("TilerContext"));
    assert!(ctx_dbg.contains("opened_cogs: 0"));

    #[cfg(any(feature = "stac", feature = "mosaic"))]
    {
        let caches_dbg = format!("{:?}", CatalogCaches::new());
        assert!(caches_dbg.contains("CatalogCaches"));
    }
    #[cfg(feature = "zarr")]
    {
        let zarr_dbg = format!("{:?}", ZarrCaches::new());
        assert!(zarr_dbg.contains("ZarrCaches"));
    }
    let ar_dbg = format!("{:?}", AutoRescaleCache::new());
    assert!(ar_dbg.contains("AutoRescaleCache"));
    let es_dbg = format!("{:?}", EngineStats::default());
    assert!(es_dbg.contains("EngineStats"));
    let info = DatasetInfo::default();
    assert!(info.crs.is_none());
}

#[test]
fn target_resolves_to_geobox_and_plan_builder_sets_style() {
    let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
    let coord = TileCoord::new(2, 1, 1);
    let tile = Target::tile(tms, coord, 512)
        .geobox(|| unreachable!())
        .unwrap();
    assert_eq!(
        tile,
        GeoBox::from_tms_tile(tms, 2, 1, 1, Some(512)).unwrap()
    );

    let info = DatasetInfo {
        width: 4000,
        height: 1000,
        bounds_wgs84: [0.0, 0.0, 40.0, 10.0],
        ..Default::default()
    };
    let preview = Target::preview(1000).geobox(|| Ok(info.clone())).unwrap();
    assert_eq!((preview.width, preview.height), (1000, 250));
    let small = Target::preview(8000).geobox(|| Ok(info)).unwrap();
    assert_eq!((small.width, small.height), (4000, 1000));

    let plan = RenderPlan::single_band(3)
        .with_rescale(1.0, 9.0)
        .with_colormap(ColormapName::Viridis)
        .jpeg(80);
    assert!(matches!(
        plan.style,
        RenderStyle::SingleBand {
            band_1based: 3,
            rescale: (1.0, 9.0),
            colormap: ColormapName::Viridis
        }
    ));
    assert_eq!(plan.format.as_str(), "jpeg");
}

#[test]
fn preview_target_zero_keeps_native_grid_and_requires_native_dimensions() {
    assert!(
        Target::preview(0)
            .geobox(|| Ok(DatasetInfo::default()))
            .is_err()
    );

    // Rotated, non-square projected grid keeps its CRS and (scaled) affine.
    let affine = cogzilla_raster::Affine2D {
        a: 10.0,
        b: 2.0,
        c: 500_000.0,
        d: 3.0,
        e: -10.0,
        f: 4_000_000.0,
    };
    let info = DatasetInfo {
        width: 4000,
        height: 1000,
        bounds_wgs84: [0.0, 0.0, 1.0, 1.0],
        crs: Some(CrsModel::from_epsg(32633).unwrap()),
        native_affine: Some(affine),
        ..Default::default()
    };
    let native = Target::preview(0).geobox(|| Ok(info.clone())).unwrap();
    assert_eq!((native.width, native.height), (4000, 1000));
    assert_eq!(native.affine, affine);
    let g = Target::preview(1000).geobox(|| Ok(info.clone())).unwrap();
    assert_eq!((g.width, g.height), (1000, 250));
    assert_eq!(g.crs, CrsModel::from_epsg(32633).unwrap());
    assert_eq!(
        (g.affine.a, g.affine.b, g.affine.d, g.affine.e),
        (40.0, 8.0, 12.0, -40.0)
    );
    assert_eq!((g.affine.c, g.affine.f), (500_000.0, 4_000_000.0));
}

#[test]
fn preview_target_virtual_mosaic_uses_bounds_aspect() {
    let info = DatasetInfo {
        bounds_wgs84: [0.0, 0.0, 40.0, 10.0],
        ..Default::default()
    };
    let g = Target::preview(512).geobox(|| Ok(info)).unwrap();
    assert_eq!((g.width, g.height), (512, 128));
}

#[test]
fn multi_band_defaults_to_npy_and_with_colormap_clears_custom() {
    let plan = RenderPlan::multi_band(vec![1, 2]);
    assert_eq!(plan.format.as_str(), "npy");

    let lut = CustomColormapLookup::from_rgba_palette(&[[0, 0, 0, 255]; 4]);
    let plan = RenderPlan::single_band(1)
        .with_custom_colormap(lut)
        .with_colormap(ColormapName::Viridis);
    assert!(plan.custom_colormap.is_none());
}

#[cfg(not(feature = "expr-vm"))]
#[test]
fn expr_str_reports_missing_feature() {
    assert!(matches!(
        RenderPlan::expr_str("b1 + b2"),
        Err(TilerError::BadRequest(msg)) if msg.contains("expr-vm")
    ));
}

#[cfg(feature = "expr-vm")]
#[test]
fn expr_str_compiles_and_rejects_bad_expressions() {
    let plan = RenderPlan::expr_str("b1 + b2").unwrap();
    assert!(matches!(plan.style, RenderStyle::ExprVm { .. }));
    assert!(matches!(
        RenderPlan::expr_str("b1 +* (").unwrap_err(),
        TilerError::BadRequest(_)
    ));
}

#[test]
fn preview_target_wrapped_mosaic_uses_short_longitude_span() {
    let info = DatasetInfo {
        bounds_wgs84: [170.0, -10.0, -170.0, 10.0],
        ..Default::default()
    };
    let g = Target::preview(1024).geobox(|| Ok(info)).unwrap();
    assert_eq!((g.width, g.height), (1024, 1024));
}
