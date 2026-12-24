use super::*;
use crate::test_support::band_style;
use cogzilla_codec::AlignedF32Slab;
use cogzilla_io::MemoryByteStore;
use cogzilla_kernel::{ColormapName, ResampleMode};
use cogzilla_proj::CrsModel;
#[cfg(feature = "writer")]
use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

use crate::buffer::{BandBuffer, BandMeta, RasterMask, RasterPlanes, RasterStorage};
use crate::cog::TilerContext;
use crate::cog_reader::CogReader;
use crate::ortho::OrthoOptions;
use crate::plan::TilerOutputFormat;
use cogzilla_tiff::fixture::GeoTiffBuilder;

fn make_sf_wgs84_cog_bytes() -> Vec<u8> {
    GeoTiffBuilder::new(32, 32)
        .bounds([-123.0, 37.0, -122.0, 38.0])
        .build_f32_fn(1, |_, x, y| (x as f32) * 1.5 + (y as f32) * 2.0 + 10.0)
}

#[cfg(feature = "writer")]
fn geotiff_single_band_plan() -> RenderPlan {
    RenderPlan {
        style: band_style(1, (0.0, 255.0), ColormapName::Grayscale),
        format: TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
        resample: ResampleMode::Nearest,
        unscale: false,
        nodata_override: None,
        return_mask: false,
        buffer_px: 0,
        custom_colormap: None,
        custom_algorithm: None,
        color_formula: None,
        ortho: OrthoOptions::default(),
    }
}

#[cfg(feature = "writer")]
#[test]
fn encode_raster_buffer_writes_masks_that_gdal_reads() {
    let geobox = GeoBox::from_bbox([0., 0., 2., 1.], CrsModel::WGS84, 2, 1).unwrap();
    let mut floats = AlignedF32Slab::new_uninit(2);
    floats.as_mut_slice().copy_from_slice(&[1., 2.]);
    // GDAL takes alpha as validity in `UInt8` and `UInt16`, where full opacity is the maximum.
    let alpha_u16 = [65_535_u16.to_le_bytes(), 0_u16.to_le_bytes()].concat();
    for (bands, data, expected_alpha) in [
        (1, RasterPlanes::U8(vec![1, 2]), Some(vec![255, 0])),
        (1, RasterPlanes::U16(vec![1, 2]), Some(alpha_u16)),
        (2, RasterPlanes::U8(vec![1, 2, 3, 4]), None),
        (1, RasterPlanes::I16(vec![1, 2]), None),
        (1, RasterPlanes::I32(vec![1, 2]), None),
        (1, RasterPlanes::F32(floats), None),
        (1, RasterPlanes::F64(vec![1., 2.]), None),
    ] {
        let sample = data.sample_type();
        let buf = RasterBuffer::try_new(
            geobox.clone(),
            RasterStorage::ContiguousChw { bands, data },
            RasterMask::AlphaU8(vec![255, 0]),
            vec![
                BandMeta {
                    nodata: Some(9.),
                    ..BandMeta::default()
                };
                bands
            ],
        )
        .unwrap();
        for return_mask in [true, false] {
            let plan = geotiff_single_band_plan().with_return_mask(return_mask);
            let out = encode_raster_buffer(&buf, &plan).unwrap();
            let index = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
            let image = index.full_res();
            assert_eq!(image.sample_type, sample);
            // GDAL would read validity from nodata and ignore the alpha band.
            assert_eq!(index.nodata_f64, (!return_mask).then_some(9.));
            let alpha = expected_alpha.as_ref().filter(|_| return_mask);
            assert_eq!(
                usize::from(image.samples_per_pixel),
                bands + usize::from(alpha.is_some())
            );
            assert_eq!(image.extra_samples.contains(&2), alpha.is_some());
            if let Some(expected) = alpha {
                let (start, len) = image.tile_byte_range(0, 0, 1).unwrap();
                assert_eq!(&out.bytes[start as usize..][..len as usize], expected);
            }
            let internal = return_mask && expected_alpha.is_none();
            assert_eq!(image.mask_ifd.is_some(), internal, "{sample:?}x{bands}");
            if let Some(mask) = &image.mask_ifd {
                let (start, _) = mask.tile_byte_range(0).unwrap();
                assert_eq!(out.bytes[start as usize], 0b1000_0000);
            }
        }
    }
}

#[cfg(feature = "writer")]
#[tokio::test]
async fn geotiff_buffer_mask_uses_effective_nodata_and_alpha_without_one() {
    let store = MemoryByteStore::new();
    let bytes = GeoTiffBuilder::new(3, 1)
        .nodata(Some(0.0))
        .extra_samples(&[2])
        .build_raw(2, GeoTiffSample::U8, GeoTiffLayout::Chunky, |out| {
            out.extend_from_slice(&[0, 255, 1, 255, 2, 0]);
        });
    store.insert("mem://gray-alpha.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx, "mem://gray-alpha.tif").await.unwrap();
    let grid = Target::preview(0).geobox(|| reader.try_info()).unwrap();
    // As in GDAL, alpha is the mask only without a nodata value of the type (#3330).
    for (nodata_override, expected) in [
        (None, [0, 255, 255]),
        (Some(1.), [255, 0, 255]),
        (Some(f64::NAN), [255, 255, 0]),
    ] {
        let opts = ReadOpts {
            resample: ResampleMode::Nearest,
            nodata_override,
            ..Default::default()
        };
        let buf = reader.read(&grid, &opts).await.unwrap();
        assert_eq!(buf.mask().to_alpha_vec(3), expected);
        let out = encode_geotiff_from_buffer(
            &buf,
            GeoTiffWriteOptions::default(),
            GeoTiffBufferMask::Internal,
        )
        .unwrap();
        let index = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
        assert_eq!(index.nodata_f64, None);
        assert_eq!(index.full_res().samples_per_pixel, 1);
        let mask = index.full_res().mask_ifd.as_ref().unwrap();
        let (start, len) = mask.tile_byte_range(0).unwrap();
        let bytes = &out.bytes[start as usize..][..len as usize];
        let decoded = cogzilla_codec::decode_mask_tile_rows(bytes, &mask.layout, 1).unwrap();
        assert_eq!(decoded, expected);
    }
}

#[cfg(feature = "writer")]
#[tokio::test]
async fn geotiff_utm_crs_tagging_via_cog_reader_and_encode_raster_buffer() {
    let store = MemoryByteStore::new();
    store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();

    let utm_geobox = GeoBox::centered_utm(-122.4194, 37.7749, 16, 16, 100.0).unwrap();
    assert_eq!(utm_geobox.epsg(), Some(32610));
    let plan = geotiff_single_band_plan();

    // 1. Direct CogReader::render -> GeoTIFF must carry EPSG:32610 (not 4326)
    let rendered = reader.render(&utm_geobox, &plan).await.unwrap();
    let parsed_render = cogzilla_tiff::parse_cog(&rendered.bytes).unwrap();
    assert_eq!(parsed_render.geo_keys.projected_cs_type, Some(32610));
    assert_eq!(parsed_render.geo_keys.geographic_type, None);

    // 2. Generic encode_raster_buffer -> GeoTIFF must also carry EPSG:32610
    let buf = reader
        .read(&utm_geobox, &ReadOpts::default())
        .await
        .unwrap();
    let encoded = encode_raster_buffer(&buf, &plan).unwrap();
    let parsed_generic = cogzilla_tiff::parse_cog(&encoded.bytes).unwrap();
    assert_eq!(parsed_generic.geo_keys.projected_cs_type, Some(32610));
    assert_eq!(parsed_generic.geo_keys.geographic_type, None);

    // 3. Explicit non-UTM projected EPSG via GeoBox::from_bbox_epsg (Albers EPSG:5070)
    let albers_geobox = GeoBox::from_bbox_epsg(
        [-2_000_000.0, 1_500_000.0, -1_990_000.0, 1_510_000.0],
        5070,
        8,
        8,
    )
    .unwrap();
    let mut slab = AlignedF32Slab::new_uninit(64);
    slab.as_mut_slice().fill(42.0);
    let albers_buf = RasterBuffer::try_new(
        albers_geobox,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F32(slab),
        },
        RasterMask::AllValid,
        vec![BandMeta::default()],
    )
    .unwrap();
    let albers_out = encode_raster_buffer(&albers_buf, &plan).unwrap();
    let parsed_albers = cogzilla_tiff::parse_cog(&albers_out.bytes).unwrap();
    assert_eq!(parsed_albers.geo_keys.projected_cs_type, Some(5070));
    assert_eq!(parsed_albers.geo_keys.geographic_type, None);
}

#[cfg(feature = "writer")]
#[tokio::test]
async fn geotiff_untaggable_crs_returns_error_instead_of_4326() {
    let store = MemoryByteStore::new();
    store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();

    // Construct a custom Transverse Mercator GeoBox with no registered EPSG code.
    let custom_tm = cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::TransverseMercator(
        cogzilla_proj::TransverseMercator::new(
            cogzilla_proj::Ellipsoid::WGS84,
            12.345,
            1.234,
            0.9997,
            123_456.0,
            654_321.0,
        ),
    ));
    let untagged = GeoBox::from_bbox(
        [-2_000_000.0, 1_500_000.0, -1_990_000.0, 1_510_000.0],
        custom_tm,
        8,
        8,
    )
    .unwrap();
    assert_eq!(untagged.epsg(), None);
    assert!(matches!(
        geobox_geotiff_epsg(&untagged),
        Err(TilerError::BadRequest(_))
    ));

    let plan = geotiff_single_band_plan();

    // CogReader::render must fail instead of silently tagging EPSG:4326
    let render_err = reader.render(&untagged, &plan).await;
    assert!(
        matches!(render_err, Err(TilerError::BadRequest(_))),
        "expected BadRequest for untaggable CRS, got {render_err:?}"
    );

    // encode_raster_buffer must also fail instead of silently tagging EPSG:4326
    let mut slab = AlignedF32Slab::new_uninit(64);
    slab.as_mut_slice().fill(1.0);
    let buf = RasterBuffer::try_new(
        untagged,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F32(slab),
        },
        RasterMask::AllValid,
        vec![BandMeta::default()],
    )
    .unwrap();
    let encode_err = encode_raster_buffer(&buf, &plan);
    assert!(
        matches!(encode_err, Err(TilerError::BadRequest(_))),
        "expected BadRequest for untaggable CRS, got {encode_err:?}"
    );
}

#[cfg(feature = "writer")]
#[tokio::test]
async fn geotiff_roundtrip_preserves_coordinates_and_epsg_and_rejects_mismatch() {
    let store = MemoryByteStore::new();
    store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();
    let plan = geotiff_single_band_plan();

    // 1. Valid projected UTM grid round-trips with matching EPSG tag and affine coordinates
    let utm_geobox = GeoBox::centered_utm(-122.4194, 37.7749, 16, 16, 100.0).unwrap();
    assert_eq!(utm_geobox.epsg(), Some(32610));
    let rendered = reader.render(&utm_geobox, &plan).await.unwrap();
    let parsed = cogzilla_tiff::parse_cog(&rendered.bytes).unwrap();
    assert_eq!(parsed.epsg(), Some(32610));
    assert_eq!(parsed.full_res().pixel_to_crs, utm_geobox.affine);
    assert_eq!(
        (parsed.full_res().width, parsed.full_res().height),
        (16, 16)
    );

    // 2. Conflicting tag rejected at tagging boundary AND at GeoTIFF encode boundary
    assert!(matches!(
        utm_geobox.clone().try_with_epsg(4326),
        Err(cogzilla_tms::TmsError::CrsMismatch {
            expected: Some(32610),
            actual: 4326,
        })
    ));
    let mut tampered = utm_geobox.clone();
    tampered.epsg = Some(4326);
    assert!(matches!(
        reader.render(&tampered, &plan).await,
        Err(TilerError::BadRequest(_))
    ));

    // 3. EPSG:3035 constructed from CrsModel::from_epsg(3035) preserves EPSG:3035 and affine
    let laea_geobox = GeoBox::from_bbox(
        [2_500_000.0, 1_500_000.0, 2_500_800.0, 1_500_800.0],
        CrsModel::from_epsg(3035).unwrap(),
        8,
        8,
    )
    .unwrap();
    assert_eq!(laea_geobox.epsg(), Some(3035));
    let mut slab = AlignedF32Slab::new_uninit(64);
    slab.as_mut_slice().fill(7.0);
    let laea_buf = RasterBuffer::try_new(
        laea_geobox.clone(),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F32(slab),
        },
        RasterMask::AllValid,
        vec![BandMeta::default()],
    )
    .unwrap();
    let laea_out = encode_raster_buffer(&laea_buf, &plan).unwrap();
    let parsed_laea = cogzilla_tiff::parse_cog(&laea_out.bytes).unwrap();
    assert_eq!(parsed_laea.epsg(), Some(3035));
    assert_eq!(parsed_laea.full_res().pixel_to_crs, laea_geobox.affine);
}

#[tokio::test]
async fn render_via_read_and_encode_reject_unsupported_styles_instead_of_grey() {
    let store = MemoryByteStore::new();
    store.insert("mem://sf.tif", make_sf_wgs84_cog_bytes());
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://sf.tif").await.unwrap();
    let geobox = GeoBox::from_bbox([-123.0, 37.0, -122.0, 38.0], CrsModel::WGS84, 8, 8).unwrap();

    let dem_plan = RenderPlan::new(
        RenderStyle::Dem {
            band_1based: 1,
            algorithm: cogzilla_kernel::DemAlgorithm::Hillshade {
                azimuth_deg: 315.0,
                altitude_deg: 45.0,
                z_factor: 1.0,
            },
            rescale: (0.0, 255.0),
            colormap: ColormapName::Grayscale,
            math: None,
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    );

    let err = render_via_read(&reader, &geobox, &dem_plan).await;
    assert!(
        matches!(err, Err(TilerError::NotImplemented(_))),
        "expected NotImplemented from render_via_read for Dem style, got {err:?}"
    );

    let buf = reader.read(&geobox, &ReadOpts::default()).await.unwrap();
    let encode_err = encode_raster_buffer(&buf, &dem_plan);
    assert!(
        matches!(encode_err, Err(TilerError::NotImplemented(_))),
        "expected NotImplemented from encode_raster_buffer for Dem style, got {encode_err:?}"
    );

    let mut bad_cases = vec![(
        RenderStyle::MultiBand {
            bands_1based: vec![1],
        },
        TilerOutputFormat::Raster(OutputFormat::Png),
    )];
    #[cfg(feature = "expr-vm")]
    bad_cases.push((
        RenderStyle::ExprMulti {
            progs: vec![crate::ExprProgram::compile("b1").unwrap()],
        },
        TilerOutputFormat::Auto,
    ));
    for (style, fmt) in bad_cases {
        let bad = RenderPlan::new(style, fmt);
        assert!(matches!(
            render_via_read(&reader, &geobox, &bad).await,
            Err(TilerError::BadRequest(_))
        ));
        assert!(matches!(
            encode_raster_buffer(&buf, &bad),
            Err(TilerError::BadRequest(_))
        ));
    }

    let two_band_buf = RasterBuffer::try_new(
        geobox.clone(),
        RasterStorage::ContiguousChw {
            bands: 2,
            data: RasterPlanes::from_f32_planes(&[&vec![1.5_f32; 64], &vec![42.25_f32; 64]]),
        },
        RasterMask::AllValid,
        vec![BandMeta::default(); 2],
    )
    .unwrap();
    let mut npy_plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1, 2],
        },
        TilerOutputFormat::Raster(OutputFormat::Npy),
    );
    npy_plan.return_mask = false;
    let npy = encode_raster_buffer(&two_band_buf, &npy_plan).unwrap();
    assert_eq!(npy.content_type, raster_content_type(OutputFormat::Npy));
    assert!(npy.bytes.starts_with(b"\x93NUMPY"));
    let hdr_len = u16::from_le_bytes([npy.bytes[8], npy.bytes[9]]) as usize;
    assert!(
        std::str::from_utf8(&npy.bytes[10..10 + hdr_len])
            .unwrap()
            .contains("(2, 8, 8)")
    );
    let vals: Vec<f32> = npy.bytes[10 + hdr_len..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals.len(), 128);
    assert!(vals[..64].iter().all(|&v| v == 1.5) && vals[64..].iter().all(|&v| v == 42.25));

    // With return_mask=true, AllValid also emits (C+1, H, W) consistently with AlphaU8.
    npy_plan.return_mask = true;
    let npy_masked = encode_raster_buffer(&two_band_buf, &npy_plan).unwrap();
    let hdr_len = u16::from_le_bytes([npy_masked.bytes[8], npy_masked.bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&npy_masked.bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("(3, 8, 8)"), "expected mask plane: {hdr}");
    let vals_m: Vec<f32> = npy_masked.bytes[10 + hdr_len..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals_m.len(), 192);
    assert!(vals_m[128..].iter().all(|&v| v == 255.0));

    // #3353: explicit AlphaU8 mask must be honored on Npy and NpyF64 when return_mask=true,
    // and AutoVisual must pick PNG when a palette entry has alpha < 255 on an opaque input.
    let small_gb = GeoBox::from_bbox([0.0, 0.0, 2.0, 1.0], CrsModel::WGS84, 2, 1).unwrap();
    let masked_buf = RasterBuffer::try_new(
        small_gb.clone(),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F64(vec![1.0, 2.0]),
        },
        RasterMask::AlphaU8(vec![255, 0]),
        vec![BandMeta::default()],
    )
    .unwrap();
    let mut npy_f64_plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1],
        },
        TilerOutputFormat::Raster(OutputFormat::NpyF64),
    );
    npy_f64_plan.return_mask = true;
    let out_f64 = encode_raster_buffer(&masked_buf, &npy_f64_plan).unwrap();
    let hdr_len = u16::from_le_bytes([out_f64.bytes[8], out_f64.bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&out_f64.bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("(2, 1, 2)"), "expected mask plane: {hdr}");
    let body_f64: Vec<f64> = out_f64.bytes[10 + hdr_len..]
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(body_f64[2], 255.0);
    assert_eq!(body_f64[3], 0.0);

    let mut npy_f32_plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1],
        },
        TilerOutputFormat::Raster(OutputFormat::Npy),
    );
    npy_f32_plan.return_mask = true;
    let out_f32 = encode_raster_buffer(&masked_buf, &npy_f32_plan).unwrap();
    let hdr_len = u16::from_le_bytes([out_f32.bytes[8], out_f32.bytes[9]]) as usize;
    let hdr = std::str::from_utf8(&out_f32.bytes[10..10 + hdr_len]).unwrap();
    assert!(hdr.contains("(2, 1, 2)"), "expected f32 mask plane: {hdr}");
    let body_f32: Vec<f32> = out_f32.bytes[10 + hdr_len..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(body_f32[2], 255.0);
    assert_eq!(body_f32[3], 0.0);

    let opaque_buf = RasterBuffer::try_new(
        small_gb,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::from_f32_planes(&[&[0.0_f32, 1.0_f32]]),
        },
        RasterMask::AllValid,
        vec![BandMeta::default()],
    )
    .unwrap();
    let mut auto_plan = RenderPlan::new(
        band_style(1, (0.0, 1.0), ColormapName::Grayscale),
        TilerOutputFormat::Auto,
    );
    auto_plan.return_mask = true;
    auto_plan.custom_colormap = Some(cogzilla_kernel::CustomColormapLookup::from_rgba_palette(&[
        [255, 0, 0, 0],
        [0, 255, 0, 255],
    ]));
    let out_auto = encode_raster_buffer(&opaque_buf, &auto_plan).unwrap();
    assert_eq!(
        out_auto.content_type, "image/png",
        "transparent palette entry on opaque input must choose PNG under Auto"
    );
}

#[cfg(feature = "writer")]
#[test]
fn encode_raster_buffer_preserves_native_dtypes_and_rejects_unsupported() {
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
    use cogzilla_tiff::{Compression, Predictor};

    let geobox = GeoBox::from_bbox([-123.0, 37.0, -122.0, 38.0], CrsModel::WGS84, 3, 2).unwrap();
    let plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1],
        },
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions {
            compression: Compression::Deflate,
            predictor: Some(Predictor::HorizontalInt),
            tile_size: Some(16),
            overviews: false,
            ..GeoTiffWriteOptions::default()
        }),
    );

    let check_dtype = |planes: RasterPlanes, expected_type: SampleType| {
        let buf = RasterBuffer::try_new(
            geobox.clone(),
            RasterStorage::ContiguousChw {
                bands: 1,
                data: planes,
            },
            RasterMask::AllValid,
            vec![BandMeta::default()],
        )
        .unwrap();
        let out = encode_raster_buffer(&buf, &plan).unwrap();
        let parsed = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
        assert_eq!(parsed.full_res().layout.sample_type, expected_type);
    };

    check_dtype(RasterPlanes::U16(vec![300; 6]), SampleType::Uint16);
    check_dtype(RasterPlanes::U32(vec![16_777_217; 6]), SampleType::Uint32);
    check_dtype(RasterPlanes::I32(vec![-16_777_217; 6]), SampleType::Int32);
    check_dtype(
        RasterPlanes::F64(vec![1.0 + 2.0f64.powi(-40); 6]),
        SampleType::Float64,
    );
    check_dtype(RasterPlanes::U64(vec![1u64 << 50; 6]), SampleType::Uint64);
    check_dtype(RasterPlanes::I64(vec![-(1i64 << 50); 6]), SampleType::Int64);

    // Unsupported sample types must return an explicit BadRequest error.
    for unsupported in [
        RasterPlanes::F16(vec![half::f16::from_f32(1.0); 6]),
        RasterPlanes::ComplexF32(vec![[1.0, 2.0]; 6]),
        RasterPlanes::ComplexF64(vec![[1.0, 2.0]; 6]),
    ] {
        let sample_ty = unsupported.sample_type();
        let buf = RasterBuffer::try_new(
            geobox.clone(),
            RasterStorage::ContiguousChw {
                bands: 1,
                data: unsupported,
            },
            RasterMask::AllValid,
            vec![BandMeta::default()],
        )
        .unwrap();
        let err = encode_raster_buffer(&buf, &plan);
        assert!(
            matches!(err, Err(TilerError::BadRequest(_))),
            "expected BadRequest for unsupported {sample_ty:?}, got {err:?}"
        );
    }
    let _ = SampleType::Float32;
}

#[cfg(feature = "writer")]
#[test]
fn encode_raster_buffer_preserves_rotated_sheared_affine() {
    use cogzilla_tiff::geotiff::GeoTiffWriteOptions;
    use cogzilla_tms::Affine2D;

    let affine = Affine2D {
        a: 2.0,
        b: 0.5,
        c: 10.0,
        d: 0.25,
        e: -3.0,
        f: 20.0,
    };
    let geobox = GeoBox::new(CrsModel::WEB_MERCATOR, affine, 3, 2).unwrap();
    let buf = RasterBuffer::try_new(
        geobox,
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::U16(vec![10, 20, 30, 40, 50, 60]),
        },
        RasterMask::AllValid,
        vec![BandMeta::default()],
    )
    .unwrap();
    let plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1],
        },
        TilerOutputFormat::GeoTiff(GeoTiffWriteOptions::default()),
    );
    let out = encode_raster_buffer(&buf, &plan).unwrap();
    let parsed = cogzilla_tiff::parse_cog(&out.bytes).unwrap();
    assert_eq!(parsed.geo_keys.projected_cs_type, Some(3857));
    let p = parsed.full_res().pixel_to_crs;
    assert_eq!(
        (p.a, p.b, p.c, p.d, p.e, p.f),
        (2.0, 0.5, 10.0, 0.25, -3.0, 20.0)
    );
}

#[tokio::test]
async fn raw_f64_and_npy_f64_preserve_f64_precision_through_cog_reader_and_encode_raster_buffer() {
    use crate::cog::TilerContext;
    use crate::cog_reader::CogReader;
    use cogzilla_io::MemoryByteStore;
    use std::sync::Arc;

    let precise = 1.0_f64 + 2.0_f64.powi(-40);
    assert_ne!(f64::from(precise as f32).to_bits(), precise.to_bits());

    let vals = vec![precise, precise + 1.0, precise + 2.0, precise + 3.0];
    let cog_bytes = GeoTiffBuilder::new(2, 2).build_f64_planes(std::slice::from_ref(&vals));

    let store = MemoryByteStore::new();
    store.insert("mem://precise_f64.tif", cog_bytes);
    let ctx = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
    let reader = CogReader::open(ctx, "mem://precise_f64.tif").await.unwrap();
    let geobox = GeoBox::from_bbox([0.0, 0.0, 2.0, 2.0], CrsModel::WGS84, 2, 2).unwrap();

    let raw_plan = RenderPlan::new(
        band_style(1, (0.0, 1.0), cogzilla_kernel::ColormapName::Grayscale),
        TilerOutputFormat::Raster(OutputFormat::RawF64),
    );
    let rendered = reader.render(&geobox, &raw_plan).await.unwrap();
    assert_eq!(rendered.bytes.len(), 4 * 8);
    let rendered_vals: Vec<u64> = rendered
        .bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c).to_bits())
        .collect();
    let expected_bits: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
    assert_eq!(rendered_vals, expected_bits);

    let npy_plan = RenderPlan::new(
        RenderStyle::MultiBand {
            bands_1based: vec![1],
        },
        TilerOutputFormat::Raster(OutputFormat::NpyF64),
    );

    // Both ContiguousChw and Heterogeneous RasterPlanes::F64 must preserve 1 + 2^-40 bit-exact.
    for storage in [
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F64(vals.clone()),
        },
        RasterStorage::Heterogeneous(vec![BandBuffer::Scalar(RasterPlanes::F64(vals.clone()))]),
    ] {
        let buf = RasterBuffer::try_new(
            geobox.clone(),
            storage,
            RasterMask::AllValid,
            vec![BandMeta::default()],
        )
        .unwrap();

        let raw_out = encode_raster_buffer(&buf, &raw_plan).unwrap();
        assert_eq!(raw_out.bytes.len(), 4 * 8);
        let raw_bits: Vec<u64> = raw_out
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c).to_bits())
            .collect();
        assert_eq!(raw_bits, expected_bits);

        let npy_out = encode_raster_buffer(&buf, &npy_plan).unwrap();
        assert!(npy_out.bytes.starts_with(b"\x93NUMPY"));
        let hdr_len = u16::from_le_bytes([npy_out.bytes[8], npy_out.bytes[9]]) as usize;
        let hdr = std::str::from_utf8(&npy_out.bytes[10..10 + hdr_len]).unwrap();
        assert!(hdr.contains("<f8"), "expected <f8 header, got: {hdr}");
        let body = &npy_out.bytes[10 + hdr_len..];
        assert_eq!(body.len(), 2 * 4 * 8);
        let npy_bits: Vec<u64> = body[..4 * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c).to_bits())
            .collect();
        assert_eq!(npy_bits, expected_bits);
    }
}

#[test]
#[cfg(feature = "zonal")]
fn json_to_band_stats_preserves_fractional_and_integer_histograms() {
    let weighted_json = serde_json::json!({
        "min": 10.0,
        "max": 30.0,
        "mean": 17.5,
        "count": 2.0,
        "sum": 35.0,
        "histogram": [[0.5, 1.5], [10.0, 20.0, 30.0]]
    });
    let weighted = json_to_band_stats(&weighted_json);
    match weighted.histogram {
        cogzilla_zonal::BandHistogram::NumericFloat(counts, edges) => {
            assert_eq!(counts, vec![0.5, 1.5]);
            assert_eq!(edges, vec![10.0, 20.0, 30.0]);
        }
        other => panic!("expected NumericFloat histogram, got {other:?}"),
    }

    let int_json = serde_json::json!({
        "min": 10.0,
        "max": 30.0,
        "mean": 20.0,
        "count": 3,
        "sum": 60.0,
        "histogram": [[1, 2], [10.0, 20.0, 30.0]]
    });
    let int_stats = json_to_band_stats(&int_json);
    match int_stats.histogram {
        cogzilla_zonal::BandHistogram::NumericInt(counts, edges) => {
            assert_eq!(counts, vec![1, 2]);
            assert_eq!(edges, vec![10.0, 20.0, 30.0]);
        }
        other => panic!("expected NumericInt histogram, got {other:?}"),
    }
}

#[test]
#[cfg(feature = "zonal")]
fn json_to_band_stats_preserves_wide_integer_scalars() {
    let lo = i64::MIN + 1;
    let hi = u64::MAX;
    let input = serde_json::json!({
        "min": lo,
        "max": hi,
        "majority": hi,
        "percentile_2": lo,
        "categories": {lo.to_string(): 1, hi.to_string(): 2},
        "histogram": [[1, 2], [lo, hi]]
    });
    let output = json_to_band_stats(&input).to_json();
    for (key, value) in input.as_object().unwrap() {
        assert_eq!(&output[key], value, "{key}");
    }
}

#[test]
#[cfg(feature = "zonal")]
fn json_to_band_stats_rejects_invalid_histogram_counts_and_edges() {
    for histogram in [
        serde_json::json!([[1, null], [0.0, 1.0, 2.0]]),
        serde_json::json!([[1, -2], [0.0, 1.0, 2.0]]),
        serde_json::json!([[1, "x"], [0.0, 1.0, 2.0]]),
        serde_json::json!([[1, 2], [0.0, null, 2.0]]),
        serde_json::json!([[1, 2], [0.0, 1.0]]),
    ] {
        let stats = json_to_band_stats(&serde_json::json!({ "histogram": histogram }));
        assert!(
            matches!(stats.histogram, cogzilla_zonal::BandHistogram::Error(_)),
            "expected Error for {histogram}, got {:?}",
            stats.histogram
        );
    }
}

/// Z=0 WebMercatorQuad tile fully covering a world-spanning dataset.
async fn world_reader(bands: usize) -> CogReader<MemoryByteStore> {
    let store = MemoryByteStore::new();
    let bytes = GeoTiffBuilder::new(32, 32)
        .bounds([-170.0, -80.0, 170.0, 80.0])
        .build_f32_fn(bands, |b, x, y| (b as f32 + 1.0) * 10.0 + (x + y) as f32);
    store.insert("mem://world.tif", bytes);
    let ctx = Arc::new(TilerContext::new(store, 16 * 1024 * 1024));
    CogReader::open(ctx, "mem://world.tif").await.unwrap()
}

#[tokio::test]
async fn tile_auto_selects_rgb_for_three_bands_and_gray_for_one() {
    const PNG_MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";
    for bands in [1usize, 3] {
        let reader = world_reader(bands).await;
        let auto = reader.tile(0, 0, 0).await.unwrap();
        assert!(auto.bytes.starts_with(PNG_MAGIC));
        assert_eq!(auto.content_type, "image/png");
        let expected = if bands >= 3 {
            RenderPlan::rgb([1, 2, 3])
        } else {
            RenderPlan::single_band(1)
        };
        let explicit = reader.tile_with(0, 0, 0, &expected).await.unwrap();
        assert_eq!(auto.bytes, explicit.bytes, "bands={bands}");
    }
}

#[tokio::test]
async fn tile_with_delegates_to_custom_plan() {
    let reader = world_reader(3).await;
    let rgb = reader.tile(0, 0, 0).await.unwrap();
    let plan = RenderPlan::single_band(2).with_rescale(0.0, 100.0);
    let custom = reader.tile_with(0, 0, 0, &plan).await.unwrap();
    assert_ne!(rgb.bytes, custom.bytes);
    let target = Target::tile(
        cogzilla_tms::TmsDef::by_id("WebMercatorQuad").unwrap(),
        cogzilla_proj::TileCoord { z: 0, x: 0, y: 0 },
        256,
    );
    let direct = reader.render_target(&target, &plan).await.unwrap();
    assert_eq!(custom.bytes, direct.bytes);
}

#[test]
fn normalize_rescale_keeps_narrow_valid_intervals() {
    // rescale=0,1e-13: the upper bound must map to full scale, not collapse to black.
    let hi = 1e-13_f32;
    assert_eq!((normalize_rescale(hi, 0.0, hi) * 255.0).round() as u8, 255);
    assert_eq!(
        (normalize_rescale(hi / 2.0, 0.0, hi) * 255.0).round() as u8,
        128
    );
    assert_eq!(normalize_rescale(0.0, 0.0, hi), 0.0);
    // Truly degenerate / non-finite spans still map to 0.
    assert_eq!(normalize_rescale(5.0, 5.0, 5.0), 0.0);
    assert_eq!(normalize_rescale(1.0, 0.0, f32::INFINITY), 0.0);
    assert_eq!(normalize_rescale(1.0, f32::NAN, 1.0), 0.0);
}

/// The mask view of a file on disk needs a block index of its own.
#[cfg(all(feature = "writer", feature = "native-io"))]
#[tokio::test]
async fn native_crop_of_a_file_keeps_nan_that_its_mask_shows_3340() {
    let geobox = GeoBox::from_bbox([0., 0., 64., 64.], CrsModel::WGS84, 64, 64).unwrap();
    let pixels = 64 * 64;
    let values = (0..pixels).map(|i| if i % 2 == 0 { f64::NAN } else { 42. });
    let shown = |i: usize| !i.is_multiple_of(3);
    let meta = BandMeta {
        nodata: Some(-9999.),
        ..BandMeta::default()
    };
    let buf = RasterBuffer::try_new(
        geobox.clone(),
        RasterStorage::ContiguousChw {
            bands: 1,
            data: RasterPlanes::F64(values.collect()),
        },
        RasterMask::AlphaU8((0..pixels).map(|i| u8::from(shown(i)) * 255).collect()),
        vec![meta],
    )
    .unwrap();
    let opts = GeoTiffWriteOptions {
        tile_size: Some(16),
        ..GeoTiffWriteOptions::default()
    };
    let source =
        encode_geotiff_from_buffer(&buf, opts, GeoTiffBufferMask::InternalWithNodata).unwrap();
    let path = std::env::temp_dir().join(format!("cogzilla-mask-nan-{}.tif", std::process::id()));
    std::fs::write(&path, &source.bytes).unwrap();
    let ctx = Arc::new(TilerContext::new(
        cogzilla_io::CogStore::new(1 << 20),
        1 << 20,
    ));
    let reader = CogReader::open(ctx, path.to_str().unwrap()).await;
    let crop = reader
        .unwrap()
        .read_native_crop(&geobox, None, None, &ReadOpts::default())
        .await;
    std::fs::remove_file(&path).unwrap();
    let mut crop = crop.unwrap();
    let mask = crop.buffer_mut().mask.to_alpha_vec(pixels);
    for (i, valid) in mask.into_iter().enumerate() {
        assert_eq!(valid != 0, shown(i), "pixel {i}");
    }
}

#[tokio::test]
async fn dataset_reader_tile_skips_non_trailing_alpha_band_3332() {
    // 4-band MinIsBlack with ExtraSamples=[2, 0, 0] -> [Gray=10, Alpha=255, Extra1=20, Extra2=30].
    // Default RGB bands must be [1, 3, 4], not [1, 2, 3].
    let tif = cogzilla_tiff::fixture::RawTiffBuilder::new(8, 8)
        .bands(4)
        .photometric(1)
        .extra_tag(
            338,
            3,
            3,
            [2u16, 0, 0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        )
        .geo_4326_bbox([-10.0, -10.0, 10.0, 10.0])
        .pixels_u8(&[10, 255, 20, 30].repeat(64))
        .build();
    let store = cogzilla_io::MemoryByteStore::new();
    store.insert("mem://gray_alpha_extra2.tif", tif);
    let ctx = Arc::new(TilerContext::new(store, 1 << 20));
    let reader = CogReader::open(ctx, "mem://gray_alpha_extra2.tif")
        .await
        .unwrap();
    let auto = reader.tile(31, 31, 6).await.unwrap();
    let expected = reader
        .tile_with(31, 31, 6, &RenderPlan::rgb([1, 3, 4]))
        .await
        .unwrap();
    let wrong = reader
        .tile_with(31, 31, 6, &RenderPlan::rgb([1, 2, 3]))
        .await
        .unwrap();
    assert_eq!(auto.bytes, expected.bytes);
    assert_ne!(auto.bytes, wrong.bytes);
}
