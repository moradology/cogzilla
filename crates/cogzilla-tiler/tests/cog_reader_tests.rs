//! End-to-end unit tests for `cogzilla-tiler`: `CogReader<MemoryByteStore>` (zero filesystem,
//! zero sockets), contiguous `(C, H, W)` storage pin (#858/#859), `render()` across PNG/JPEG/WebP/
//! GeoTIFF/MVT/GeoJSON/DEM/SAR, focal `ExprProgram` halo (#826), typed `DatasetStatistics`, and
//! canonical `algorithms` decision table parity (#848/#818).

use std::sync::Arc;

use cogzilla_io::MemoryByteStore;
use cogzilla_tiff::geotiff::{GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};
use cogzilla_kernel::{
    ColormapName, DemAlgorithm, ExprProgram, OpennessKind, OutputFormat, ResampleMode,
    SpeckleAlgorithm,
};
use cogzilla_proj::CrsModel;
use cogzilla_raster::SampleType;
use cogzilla_tms::GeoBox;
use cogzilla_tiler::{
    ALGORITHMS, AlgorithmId, AlgorithmKind, BandSelection, CogReader, ContourExtractSpec,
    DatasetReader, DatasetStatsOpts, DemParams, PointOpts, RasterPlanes, RasterStorage, ReadOpts,
    RenderPlan, RenderStyle, TilerContext, TilerOutputFormat, VectorExtractMode, resolve_dem_spec,
};

/// Synthesize a 3-band 32×32 Float32 GeoTIFF in WGS84 (`[-10, 40, -9, 41]`) in memory.
fn make_synthetic_3band_cog_bytes() -> Vec<u8> {
    let w = 32u32;
    let h = 32u32;
    let pixels = (w * h) as usize;
    let mut raw = Vec::with_capacity(3 * pixels * 4);
    for b in 0..3usize {
        for y in 0..h as usize {
            for x in 0..w as usize {
                // Smooth elevation / radiance ramp with distinct per-band offsets
                let v = (b as f32) * 100.0 + (x as f32) * 2.0 + (y as f32) * 3.0 + 10.0;
                raw.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    write_geotiff_typed_f32_chw_with_options(
        &raw,
        SampleType::Float32,
        None,
        None,
        |v| v,
        cogzilla_tiff::geotiff::GeoTiffGridSpec {
            width: w,
            height: h,
            bbox: [-10.0, 40.0, -9.0, 41.0],
            epsg: 4326,
            return_mask: false,
            options: GeoTiffWriteOptions::default(),
        },
    )
    .to_vec()
}

#[tokio::test]
async fn cog_reader_memory_store_contiguous_chw_pin_and_arc_reader() {
    let store = MemoryByteStore::new();
    store.insert("mem://dem3.tif", make_synthetic_3band_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = Arc::new(CogReader::open(ctx, "mem://dem3.tif").await.unwrap());

    // Exercise `impl<R: DatasetReader> DatasetReader for Arc<R>`
    let info = reader.info();
    assert_eq!(info.width, 32);
    assert_eq!(info.height, 32);
    assert_eq!(info.band_count, 3);
    assert_eq!(info.sample_type, SampleType::Float32);
    assert_eq!(info.crs, Some(CrsModel::Geographic));

    let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::Geographic, 16, 16).unwrap();
    let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
    assert_eq!(buf.width(), 16);
    assert_eq!(buf.height(), 16);
    assert_eq!(buf.bands(), 3);

    // Pin zero-copy contiguous `(C, H, W)` storage invariant (#858/#859)
    assert!(buf.is_contiguous_chw());
    match &buf.storage {
        RasterStorage::ContiguousChw {
            bands,
            data: RasterPlanes::F32(slab),
        } => {
            assert_eq!(*bands, 3);
            assert_eq!(slab.len(), 3 * 16 * 16);
            let b0 = buf.band_f32_slice(0).unwrap();
            let b1 = buf.band_f32_slice(1).unwrap();
            let b2 = buf.band_f32_slice(2).unwrap();
            // Verify zero-copy pointer contiguity across planes
            assert_eq!(b0.as_ptr(), slab.as_slice().as_ptr());
            assert_eq!(b1.as_ptr(), unsafe { b0.as_ptr().add(16 * 16) });
            assert_eq!(b2.as_ptr(), unsafe { b1.as_ptr().add(16 * 16) });
            // Band 1 is band 0 + 100.0, band 2 is band 0 + 200.0
            assert!((b1[0] - b0[0] - 100.0).abs() < 1e-3);
            assert!((b2[0] - b0[0] - 200.0).abs() < 1e-3);
        }
        other => panic!("expected ContiguousChw F32, got {other:?}"),
    }
}

#[test]
fn raster_planes_zero_copy_f16_and_complex_contracts() {
    let f16_planes = RasterPlanes::F16(vec![half::f16::from_f32(1.5); 2 * 4 * 4]);
    assert_eq!(f16_planes.sample_type(), SampleType::Float16);
    assert_eq!(f16_planes.len(), 32);
    assert!((f16_planes.band_to_f32(1, 16).unwrap()[0] - 1.5).abs() < 1e-3);

    let c32_planes = RasterPlanes::ComplexF32(vec![[3.0, 4.0]; 16]);
    assert_eq!(c32_planes.sample_type(), SampleType::CFloat32);
    assert!((c32_planes.band_to_f32(0, 16).unwrap()[0] - 5.0).abs() < 1e-5);

    let c64_planes = RasterPlanes::ComplexF64(vec![[5.0, 12.0]; 16]);
    assert_eq!(c64_planes.sample_type(), SampleType::CFloat64);
    assert!((c64_planes.band_to_f32(0, 16).unwrap()[0] - 13.0).abs() < 1e-5);
}

#[tokio::test]
async fn cog_reader_focal_expr_halo_read() {
    let store = MemoryByteStore::new();
    store.insert("mem://focal.tif", make_synthetic_3band_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://focal.tif").await.unwrap();

    let prog = ExprProgram::compile("focal_mean(b1, 3)").unwrap();
    assert!(prog.halo_pixels() >= 1);
    let geobox = GeoBox::from_bbox([-9.9, 40.1, -9.1, 40.9], CrsModel::Geographic, 16, 16).unwrap();
    let opts = ReadOpts {
        bands: BandSelection::Expr(prog),
        resample: ResampleMode::Bilinear,
        ..ReadOpts::default()
    };
    let buf = reader.read(&geobox, &opts).await.unwrap();
    assert_eq!(buf.width(), 16);
    assert_eq!(buf.height(), 16);
    assert_eq!(buf.bands(), 1);
    let slice = buf.band_f32_slice(0).unwrap();
    assert!(slice.iter().all(|v| v.is_finite()));
}

#[tokio::test]
async fn cog_reader_render_formats_dem_sar_vector_point_and_typed_stats() {
    let store = MemoryByteStore::new();
    store.insert("mem://scene.tif", make_synthetic_3band_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://scene.tif").await.unwrap();

    let geobox = GeoBox::from_bbox([-10.0, 40.0, -9.0, 41.0], CrsModel::Geographic, 32, 32).unwrap();

    // 1. PNG
    let png = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::SingleBand {
                    band_1based: 1,
                    rescale: (0.0, 200.0),
                    colormap: ColormapName::Viridis,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await
        .unwrap();
    assert_eq!(png.content_type, "image/png");
    assert_eq!(&png.bytes[..4], b"\x89PNG");

    // 2. JPEG
    #[cfg(any(
        feature = "full-codecs",
        all(feature = "mozjpeg", not(target_arch = "wasm32"))
    ))]
    {
        let jpg = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::Rgb {
                        bands_1based: [1, 2, 3],
                        rescale_min: [0.0, 100.0, 200.0],
                        rescale_max: [200.0, 300.0, 400.0],
                    },
                    TilerOutputFormat::Raster(OutputFormat::Jpeg { quality: 85 }),
                ),
            )
            .await
            .unwrap();
        assert_eq!(jpg.content_type, "image/jpeg");
        assert_eq!(&jpg.bytes[..2], &[0xFF, 0xD8]);
    }

    // 3. WebP
    #[cfg(any(
        feature = "full-codecs",
        all(feature = "c-codecs", not(target_arch = "wasm32"))
    ))]
    {
        let webp = reader
            .render(
                &geobox,
                &RenderPlan::new(
                    RenderStyle::SingleBand {
                        band_1based: 1,
                        rescale: (0.0, 200.0),
                        colormap: ColormapName::Grayscale,
                    },
                    TilerOutputFormat::Raster(OutputFormat::Webp {
                        quality: Some(80.0),
                    }),
                ),
            )
            .await
            .unwrap();
        assert_eq!(webp.content_type, "image/webp");
        assert_eq!(&webp.bytes[..4], b"RIFF");
        assert_eq!(&webp.bytes[8..12], b"WEBP");
    }

    // 4. GeoTIFF / COG
    let tif = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::MultiBand {
                    bands_1based: vec![1, 2, 3],
                },
                TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
            ),
        )
        .await
        .unwrap();
    assert_eq!(tif.content_type, "image/tiff; application=geotiff");
    assert_eq!(&tif.bytes[..2], b"II");

    // 5. Vector MVT 2.1 with (N+1)x(N+1) corner lattice (#813)
    let mvt = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::Vector {
                    band_1based: 1,
                    math: None,
                    mode: VectorExtractMode::Contours,
                    spec: ContourExtractSpec {
                        increment: 20.0,
                        minz: None,
                        maxz: None,
                        max_levels: 256,
                    },
                    mvt_extent: 4096,
                    mvt_buffer: 64,
                    corner_lattice: true,
                },
                TilerOutputFormat::Mvt,
            ),
        )
        .await
        .unwrap();
    assert_eq!(mvt.content_type, "application/vnd.mapbox-vector-tile");
    assert!(!mvt.bytes.is_empty());

    // 6. DEM SVF (#821)
    let svf = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::Dem {
                    band_1based: 1,
                    algorithm: DemAlgorithm::Svf {
                        radius: 8,
                        directions: 8,
                        z_factor: 1.0,
                    },
                    rescale: (0.0, 1.0),
                    colormap: ColormapName::Grayscale,
                    math: None,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await
        .unwrap();
    assert_eq!(&svf.bytes[..4], b"\x89PNG");

    // 7. SAR RefinedLee speckle (#829)
    let sar = reader
        .render(
            &geobox,
            &RenderPlan::new(
                RenderStyle::Speckle {
                    bands_1based: vec![1],
                    algorithm: SpeckleAlgorithm::RefinedLee {
                        window: 5,
                        looks: 1.0,
                        to_db: false,
                    },
                    post: None,
                    rescale_min: [0.0; 3],
                    rescale_max: [200.0; 3],
                    colormap: ColormapName::Grayscale,
                },
                TilerOutputFormat::Raster(OutputFormat::Png),
            ),
        )
        .await
        .unwrap();
    assert_eq!(&sar.bytes[..4], b"\x89PNG");

    // 8. Point query
    let pt = reader.point(-9.5, 40.5, &PointOpts::default()).await.unwrap();
    assert_eq!(pt.values.len(), 3);
    assert!(pt.values[0].is_some());

    // 9. Typed DatasetStatistics
    let stats = reader.statistics(&DatasetStatsOpts::default()).await.unwrap();
    assert_eq!(stats.bands.len(), 3);
    assert!(stats.bands.contains_key("b1"));
    let json = stats.to_json();
    assert!(json["b1"]["mean"].as_f64().is_some());
}

#[test]
fn canonical_dem_decision_table_matches_all_algorithms_848() {
    let default_p = DemParams::default();
    assert_eq!(default_p.penumbra_deg, 0.53);
    assert_eq!(default_p.shadow_radius, 32);

    let mut dem_count = 0usize;
    for def in ALGORITHMS {
        let resolved = resolve_dem_spec(def.id, &default_p);
        if def.kind == AlgorithmKind::Dem {
            let (alg, defs) = resolved.unwrap_or_else(|| {
                panic!("DEM algorithm {:?} ({}) missing from resolve_dem_spec", def.id, def.name)
            });
            dem_count += 1;
            match def.id {
                AlgorithmId::Hillshade => {
                    assert_eq!(defs.rescale, (0.0, 255.0));
                    assert!(defs.colormap.is_some());
                    assert!(!defs.is_direct_terrain);
                }
                AlgorithmId::MultidirectionalHillshade => {
                    assert_eq!(defs.rescale, (0.0, 255.0));
                    assert!(matches!(
                        alg,
                        DemAlgorithm::MultidirectionalHillshade {
                            altitude_deg,
                            ..
                        } if (altitude_deg - 30.0).abs() < 1e-6
                    ));
                }
                AlgorithmId::ShadedRelief => {
                    assert_eq!(defs.rescale, (0.0, 4000.0));
                    assert!(defs.colormap.is_some());
                    assert!(matches!(
                        alg,
                        DemAlgorithm::ShadedRelief {
                            shadow_radius: 32,
                            penumbra_deg,
                            ..
                        } if (penumbra_deg - 0.53).abs() < 1e-6
                    ));
                }
                AlgorithmId::Slope => assert_eq!(defs.rescale, (0.0, 90.0)),
                AlgorithmId::Aspect => assert_eq!(defs.rescale, (0.0, 360.0)),
                AlgorithmId::Curvature => {
                    assert_eq!(defs.rescale, (-0.05, 0.05));
                    assert!(defs.colormap.is_some());
                }
                AlgorithmId::Tri | AlgorithmId::Roughness => {
                    assert_eq!(defs.rescale, (0.0, 50.0));
                    let norm_p = DemParams {
                        dem_normalize: true,
                        ..default_p
                    };
                    let (_, norm_defs) = resolve_dem_spec(def.id, &norm_p).unwrap();
                    assert_eq!(norm_defs.rescale, (0.0, 2.5));
                }
                AlgorithmId::Tpi => {
                    assert_eq!(defs.rescale, (-20.0, 20.0));
                    let norm_p = DemParams {
                        dem_normalize: true,
                        ..default_p
                    };
                    let (_, norm_defs) = resolve_dem_spec(def.id, &norm_p).unwrap();
                    assert_eq!(norm_defs.rescale, (-0.2, 0.2));
                }
                AlgorithmId::Svf => assert_eq!(defs.rescale, (0.0, 1.0)),
                AlgorithmId::Openness => {
                    assert_eq!(defs.rescale, (45.0, 135.0));
                    assert!(matches!(
                        alg,
                        DemAlgorithm::Openness {
                            kind: OpennessKind::Positive,
                            radius: 32,
                            directions: 8,
                            ..
                        }
                    ));
                }
                AlgorithmId::Shadows => {
                    assert_eq!(defs.rescale, (0.0, 1.0));
                    assert!(matches!(
                        alg,
                        DemAlgorithm::Shadows {
                            radius: 32,
                            penumbra_deg,
                            ..
                        } if (penumbra_deg - 0.53).abs() < 1e-6
                    ));
                }
                AlgorithmId::Terrarium | AlgorithmId::TerrainRgb | AlgorithmId::Contours => {
                    assert!(defs.is_direct_terrain);
                }
                _ => {}
            }
        } else {
            assert!(
                resolved.is_none(),
                "non-DEM algorithm {:?} should not resolve via resolve_dem_spec",
                def.id
            );
        }
    }
    assert_eq!(dem_count, 15);
}
