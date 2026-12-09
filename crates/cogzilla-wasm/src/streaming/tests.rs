#![cfg(feature = "export-cog")]
use super::session::{Session, Tile};
use super::*;
use crate::cancel_registry::ActiveRenderRegistry;
use bytes::Bytes;
use cogzilla_tiler::Predictor;
use cogzilla_tiler::geotiff::*;

fn spec() -> GeoTiffSpec<'static> {
    GeoTiffSpec {
        width: 4,
        height: 4,
        bands: 1,
        sample: GeoTiffSample::U8,
        sample_format_tag: true,
        layout: GeoTiffLayout::Chunky,
        photometric: GeoTiffPhotometric::MinIsBlack,
        extra_samples: &[],
        bbox: [0., 0., 4., 4.],
        epsg: 3857,
        nodata: None,
    }
}
fn fixture(s: &GeoTiffSpec, codec: Compression, pixels: &[u8]) -> Bytes {
    try_write_geotiff_with_options(
        s,
        GeoTiffWriteOptions {
            compression: codec,
            predictor: Some(Predictor::None),
            ..Default::default()
        },
        |b| b.extend_from_slice(pixels),
    )
    .unwrap()
}
async fn opened(bytes: Bytes, options: &str) -> Sources {
    let engine = WasmEngine::default();
    engine.register_local_cog("local://s".into(), bytes);
    Sources::open(&engine, "local://s", options).await.unwrap()
}
fn block(bytes: &Bytes, src: &Sources, plane: u16) -> Bytes {
    let i = src.cogs[0].index.full_res();
    let r = i.tile_byte_range_checked(0, 0, plane).unwrap();
    bytes.slice(r.start as usize..r.end as usize)
}

#[tokio::test]
async fn probe_classification() {
    let bytes = fixture(&spec(), Compression::None, &[4; 16]);
    for alg in [
        "hillshade",
        "shaded_relief",
        "slope",
        "aspect",
        "tri",
        "roughness",
        "contours",
        "terrarium",
        "lee",
        "gamma_map",
    ] {
        let src = opened(bytes.clone(), &json!({"algorithm":alg}).to_string()).await;
        let plan = src.plan();
        assert_eq!(plan["tier"], "tier2", "{alg}: {plan}");
    }
    for (opts, tier) in [
        (json!({}), "tier1"),
        (json!({"expression":"b1*2"}), "tier1"),
        (json!({"algorithm":"svf"}), "fallback"),
        (json!({"auto_stretch":true}), "fallback"),
        (json!({"auto_stretch":true,"rescale":[0,10]}), "tier1"),
    ] {
        let plan = opened(bytes.clone(), &opts.to_string()).await.plan();
        assert_eq!(plan["tier"], tier, "{plan}");
        assert_eq!(plan["streamable"], tier != "fallback");
        assert_eq!(plan["fallback_reason"].is_string(), tier == "fallback");
    }
    for codec in [
        Compression::Jpeg,
        Compression::Jxl,
        Compression::Webp,
        Compression::Lerc,
    ] {
        let mut buf = bytes.to_vec();
        set_tag(&mut buf, 259, u32::from(codec.tiff_code()));
        assert_eq!(opened(buf.into(), "{}").await.plan()["tier"], "fallback");
    }
}

// Edit inline SHORT/LONG entries of our single-strip classic little-endian fixture.
fn set_tag(buf: &mut [u8], tag: u16, value: u32) {
    let off = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let n = u16::from_le_bytes(buf[off..off + 2].try_into().unwrap()) as usize;
    for e in buf[off + 2..off + 2 + n * 12].chunks_exact_mut(12) {
        if u16::from_le_bytes(e[..2].try_into().unwrap()) == tag {
            e[8..12].copy_from_slice(&value.to_le_bytes());
            return;
        }
    }
    panic!("missing tag {tag}");
}

#[tokio::test]
async fn projected_mesh_corners_and_continuity() {
    let half = 20_037_508.342789244;
    for (epsg, bbox, first, last) in [
        (3857, [0., 0., half, half], [0.5, 0.], [1., 0.5]),
        // UTM zone 31N central meridian at the equator is 3 degrees east.
        (
            32631,
            [500_000., 0., 501_000., 1000.],
            [(183. / 360.), 0.499975],
            [(183.008_99 / 360.), 0.5],
        ),
        (
            4326,
            [179., -1., 181., 1.],
            [359. / 360., 0.497222],
            [361. / 360., 0.502778],
        ),
    ] {
        let s = GeoTiffSpec {
            epsg,
            bbox,
            ..spec()
        };
        let src = opened(fixture(&s, Compression::None, &[0; 16]), "{}").await;
        let crs = CrsModel::from_geo_keys(&src.cogs[0].index.geo_keys).unwrap();
        let i = src.cogs[0].index.full_res();
        let v = mesh(&crs, i, 0, 0, None).unwrap();
        assert_eq!(v.len(), 9 * 9 * 4);
        for (p, exp) in [(&v[..4], first), (&v[v.len() - 4..], last)] {
            assert!(
                (p[0] - exp[0]).abs() < 2e-6 && (p[1] - exp[1]).abs() < 2e-6,
                "{epsg}: {p:?} {exp:?}"
            );
        }
        for row in v.chunks_exact(9 * 4) {
            for col in 1..9 {
                let dx = row[col * 4] - row[(col - 1) * 4];
                assert!((0.0..0.07).contains(&dx));
            }
        }
        assert_eq!(&v[2..4], &[0., 0.]);
        assert_eq!(&v[v.len() - 2..], &[1., 1.]);
        assert_eq!(mesh(&crs, i, 0, 0, Some(0)).unwrap().len(), 16);
        assert!(mesh(&crs, i, 1, 0, None).is_err());
    }
}

#[tokio::test]
async fn wide_nodata_chunked_codecs_and_bypass() {
    let s = GeoTiffSpec {
        sample: GeoTiffSample::I32,
        nodata: Some("16777217"),
        ..spec()
    };
    let raw: Vec<_> = [16_777_216i32, 16_777_217, -3, 8]
        .repeat(4)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let expected = [[255; 4], [0; 4], [0, 0, 0, 255], [8, 8, 8, 255]]
        .concat()
        .repeat(4);
    for (codec, bypass) in [
        (Compression::None, false),
        (Compression::Deflate, false),
        (Compression::Zstd, false),
        (Compression::Deflate, true),
    ] {
        let bytes = if codec == Compression::Zstd {
            // Single-segment Zstandard frame, one final raw block (RFC 8878).
            let mut buf = fixture(&s, Compression::None, &raw).to_vec();
            let off = buf.len() as u32;
            let header = ((raw.len() as u32) << 3) | 1;
            buf.extend([0x28, 0xb5, 0x2f, 0xfd, 0x20, raw.len() as u8]);
            buf.extend(&header.to_le_bytes()[..3]);
            buf.extend(&raw);
            set_tag(&mut buf, 259, 50000);
            set_tag(&mut buf, 273, off);
            set_tag(&mut buf, 279, (9 + raw.len()) as u32);
            Bytes::from(buf)
        } else {
            fixture(&s, codec, &raw)
        };
        let src = opened(bytes.clone(), r#"{"colormap":"gray","rescale":[0,255]}"#).await;
        assert_eq!(src.plan()["ifds"][0]["nodata"], 16_777_217.);
        let payload = if bypass {
            Bytes::copy_from_slice(&raw)
        } else {
            block(&bytes, &src, 0)
        };
        let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
        let mut rgba = Vec::new();
        for chunk in payload.chunks(3) {
            let b = session.advance(Some((0, chunk, bypass))).unwrap();
            assert_eq!(b.start_row, rgba.len() / (session.width * 4));
            rgba.extend(b.rgba);
        }
        rgba.extend(session.advance(None).unwrap().rgba);
        assert_eq!(rgba, expected, "{codec:?} {bypass}");
    }
}

#[tokio::test]
async fn dem_delays_one_row_and_flushes_flat_hillshade() {
    let bytes = fixture(&spec(), Compression::None, &[20; 16]);
    let src = opened(
        bytes.clone(),
        r#"{"algorithm":"hillshade","altitude":90,"rescale":[0,255],"colormap":"gray"}"#,
    )
    .await;
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    let mut rgba = Vec::new();
    for (row, chunk) in block(&bytes, &src, 0).chunks(4).enumerate() {
        let b = session.advance(Some((0, chunk, false))).unwrap();
        assert_eq!(b.rows, usize::from(row > 0));
        rgba.extend(b.rgba);
    }
    let tail = session.advance(None).unwrap();
    assert_eq!((tail.start_row, tail.rows), (3, 1));
    rgba.extend(tail.rgba);
    assert_eq!(rgba, vec![255; 64]);
}

#[tokio::test]
async fn session_cancel_and_same_tick_reuse() {
    let src = opened(fixture(&spec(), Compression::None, &[0; 16]), "{}").await;
    let registry = ActiveRenderRegistry::new();
    for op in [
        Some((0, &[1u8][..], false)),
        Some((0, &[1u8][..], true)),
        None,
    ] {
        let mut session = Session::new(
            Tile::new(&src, 0, 0, 0).unwrap(),
            Some(registry.register(7).unwrap()),
        );
        assert!(registry.cancel(7));
        let next = registry.register(7).unwrap();
        assert!(session.advance(op).is_err());
        assert!(session.tile.is_none());
        drop(session);
        assert_eq!(registry.active_len(), 1);
        drop(next);
    }
    drop(Session::new(
        Tile::new(&src, 0, 0, 0).unwrap(),
        Some(registry.register(7).unwrap()),
    ));
    assert_eq!(registry.active_len(), 0);
}

#[tokio::test]
async fn planar_rgba_ranges_and_out_of_order_streams() {
    let s = GeoTiffSpec {
        bands: 4,
        photometric: GeoTiffPhotometric::Rgb,
        extra_samples: &[2],
        layout: GeoTiffLayout::Planar,
        ..spec()
    };
    let raw = [vec![20; 16], vec![40; 16], vec![60; 16], vec![128; 16]].concat();
    let bytes = fixture(&s, Compression::None, &raw);
    let src = opened(bytes.clone(), "{}").await;
    let i = src.cogs[0].index.full_res();
    let lookup = ranges(i, 0, 0).unwrap();
    let spans = lookup["data"].as_array().unwrap();
    assert_eq!(spans.len(), 4);
    assert_eq!(src.plan()["tier"], "tier1");
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    for n in (0..4).rev() {
        let start = spans[n]["offset"]
            .as_str()
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert_eq!(spans[n]["byte_count"], 16);
        let batch = session
            .advance(Some((n, &bytes[start..start + 16], false)))
            .unwrap();
        if n == 0 {
            assert_eq!(batch.rgba, [20, 40, 60, 128].repeat(16))
        } else {
            assert_eq!(batch.rows, 0)
        }
    }
    assert_eq!(session.advance(None).unwrap().rows, 0);
}

#[tokio::test]
async fn mask_range_filters_packed_rows_and_wide_samples() {
    let values = [16_777_217., 16_777_216., f64::NAN, -2.].repeat(4);
    let bytes = write_geotiff_typed_f64_with_nodata_and_options(
        &values,
        1,
        SampleType::Float64,
        Some(9.),
        GeoTiffGridSpec {
            width: 4,
            height: 4,
            bbox: spec().bbox,
            epsg: 3857,
            return_mask: true,
            options: Default::default(),
        },
    );
    let src = opened(
        bytes.clone(),
        r#"{"nodata":16777216,"rescale":[0,255],"colormap":"gray"}"#,
    )
    .await;
    let i = src.cogs[0].index.full_res();
    assert_eq!(src.plan()["ifds"][0]["mask_ifd"]["bits_per_sample"], 1);
    let lookup = ranges(i, 0, 0).unwrap();
    let range = &lookup["mask"];
    let off = range["offset"].as_str().unwrap().parse::<usize>().unwrap();
    let count = range["byte_count"].as_u64().unwrap() as usize;
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    assert_eq!(
        session
            .advance(Some((1, &bytes[off..off + count], false)))
            .unwrap()
            .rows,
        0
    );
    let b = session
        .advance(Some((0, &block(&bytes, &src, 0), false)))
        .unwrap();
    assert_eq!(
        b.rgba,
        [[255; 4], [0; 4], [0; 4], [0, 0, 0, 255]]
            .concat()
            .repeat(4)
    );
    session.advance(None).unwrap();
}

#[tokio::test]
async fn expression_zips_half_height_source_before_coloring() {
    let engine = WasmEngine::default();
    let full = fixture(&spec(), Compression::None, &[10; 16]);
    let half = fixture(
        &GeoTiffSpec {
            height: 2,
            ..spec()
        },
        Compression::None,
        &[0, 0, 0, 0, 40, 40, 40, 40],
    );
    engine.register_local_cog("a".into(), full.clone());
    engine.register_local_cog("b".into(), half.clone());
    let src = Sources::open(
        &engine,
        "a",
        r#"{"extra_urls":["b"],"expression":"b1+b2","rescale":[0,255],"colormap":"gray"}"#,
    )
    .await
    .unwrap();
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    assert_eq!(
        session
            .advance(Some((0, &block(&full, &src, 0), false)))
            .unwrap()
            .rows,
        0
    );
    let r = src.cogs[1]
        .index
        .full_res()
        .tile_byte_range_checked(0, 0, 0)
        .unwrap();
    let b = session
        .advance(Some((1, &half[r.start as usize..r.end as usize], false)))
        .unwrap();
    let expected: Vec<_> = [10, 20, 40, 50]
        .iter()
        .flat_map(|&v| [v, v, v, 255].repeat(4))
        .collect();
    assert_eq!(b.rgba, expected);
    assert_eq!(session.advance(None).unwrap().rows, 0);
}

#[tokio::test]
async fn uint32_scale_offset_preserves_neighbor_of_nodata() {
    let s = GeoTiffSpec {
        sample: GeoTiffSample::U32,
        nodata: Some("4000000000"),
        ..spec()
    };
    let raw = [4000000000u32, 4000000001, 4000000002, 4000000003]
        .repeat(4)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let bytes = fixture(&s, Compression::None, &raw);
    let mut src = opened(
        bytes.clone(),
        r#"{"unscale":true,"rescale":[0,255],"colormap":"gray"}"#,
    )
    .await;
    let mut index = (*src.cogs[0].index).clone();
    index.scales_f64 = vec![3.];
    index.offsets_f64 = vec![-12_000_000_000.];
    src.cogs[0] = Arc::new(OpenedCog::from_index(1, "a", index));
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    let b = session
        .advance(Some((0, &block(&bytes, &src, 0), false)))
        .unwrap();
    assert_eq!(
        b.rgba,
        [[0; 4], [3, 3, 3, 255], [6, 6, 6, 255], [9, 9, 9, 255]]
            .concat()
            .repeat(4)
    );
    session.advance(None).unwrap();
}

#[tokio::test]
async fn projected_antimeridian_mesh_spans_only_the_tile() {
    // Zone 60 crosses +180 near easting 833979 m on the equator.
    let s = GeoTiffSpec {
        epsg: 32660,
        bbox: [833_000., 0., 835_000., 1_000.],
        ..spec()
    };
    let src = opened(fixture(&s, Compression::None, &[0; 16]), "{}").await;
    let crs = CrsModel::from_geo_keys(&src.cogs[0].index.geo_keys).unwrap();
    let v = mesh(&crs, src.cogs[0].index.full_res(), 0, 0, Some(8)).unwrap();
    for row in v.chunks_exact(36) {
        let span = row[32] - row[0];
        assert!((0.000049..0.000051).contains(&span), "{span}");
        for col in 1..=8 {
            assert!(row[4 * col] > row[4 * (col - 1)]);
        }
    }
}

#[tokio::test]
async fn global_geographic_mesh_preserves_the_source_world_copy() {
    for west in [0., -180.125] {
        let s = GeoTiffSpec {
            epsg: 4326,
            bbox: [west, -90., west + 360., 90.],
            ..spec()
        };
        let src = opened(fixture(&s, Compression::None, &[0; 16]), "{}").await;
        let i = src.cogs[0].index.full_res();
        for n in [2, 8] {
            let vertices = mesh(&CrsModel::Geographic, i, 0, 0, Some(n)).unwrap();
            for row in vertices.chunks_exact((n as usize + 1) * 4) {
                for (col, p) in row.chunks_exact(4).enumerate() {
                    let x = (west + 180.) / 360. + col as f64 / f64::from(n);
                    assert!((f64::from(p[0]) - x).abs() < 1e-6);
                }
            }
        }
        assert!(mesh(&CrsModel::Geographic, i, 0, 0, Some(1)).is_err());
    }
}

#[tokio::test]
async fn polar_mesh_rejects_a_longitude_discontinuity() {
    let s = GeoTiffSpec {
        epsg: 3413,
        bbox: [-10000., -10000., 10000., 10000.],
        ..spec()
    };
    let src = opened(fixture(&s, Compression::None, &[0; 16]), "{}").await;
    let crs = CrsModel::from_geo_keys(&src.cogs[0].index.geo_keys).unwrap();
    assert!(
        mesh(&crs, src.cogs[0].index.full_res(), 0, 0, Some(7))
            .unwrap_err()
            .contains("longitude discontinuity")
    );
}

#[tokio::test]
async fn geographic_slope_and_metric_tpi_use_tile_center_spacing() {
    let s = GeoTiffSpec {
        epsg: 4269,
        bbox: [-100.002, 39.998, -99.998, 40.002],
        ..spec()
    };
    let pixels: Vec<_> = [0, 60, 120, 180].into_iter().flat_map(|v| [v; 4]).collect();
    let bytes = fixture(&s, Compression::None, &pixels);
    let src = opened(
        bytes.clone(),
        r#"{"algorithm":"slope","rescale":[0,255],"colormap":"gray"}"#,
    )
    .await;
    let dx = geodesic_inverse(-100., 40., -99.999, 40.).distance_m;
    let dy = geodesic_inverse(-100., 40., -100., 39.999).distance_m;
    assert!((dx - dy).abs() > 25.);
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    let rgba = session.advance(Some((0, &pixels, true))).unwrap().rgba;
    let expected = (60. / dy).atan().to_degrees() as u8;
    assert_eq!(&rgba[20..24], &[expected, expected, expected, 255]);
    for (radius, supported) in [(100., true), (200., false)] {
        let opts = json!({"algorithm":"tpi","radius_m":radius});
        let src = opened(bytes.clone(), &opts.to_string()).await;
        assert_eq!(src.plan()["streamable"], supported);
        assert_eq!(Tile::new(&src, 0, 0, 0).is_ok(), supported);
    }
}

#[tokio::test]
async fn masked_half_height_rows_never_mix_into_valid_pixels() {
    let full = fixture(&spec(), Compression::None, &[0; 16]);
    let half = write_geotiff_typed_f64_with_nodata_and_options(
        &[f64::NAN, f64::NAN, f64::NAN, f64::NAN, 0., 0., 0., 0.],
        1,
        SampleType::Float64,
        Some(100.),
        GeoTiffGridSpec {
            width: 4,
            height: 2,
            bbox: spec().bbox,
            epsg: 3857,
            return_mask: true,
            options: Default::default(),
        },
    );
    let engine = WasmEngine::default();
    engine.register_local_cog("a".into(), full);
    engine.register_local_cog("b".into(), half);
    let src = Sources::open(
        &engine,
        "a",
        r#"{"extra_urls":["b"],"expression":"b1+b2","rescale":[0,255],"colormap":"gray"}"#,
    )
    .await
    .unwrap();
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    session.advance(Some((0, &[0; 16], true))).unwrap();
    let data: Vec<_> = [100f64, 0.]
        .into_iter()
        .flat_map(|v| v.to_le_bytes().repeat(4))
        .collect();
    session.advance(Some((1, &data, true))).unwrap();
    let rgba = session.advance(Some((2, &[0, 0xf0], true))).unwrap().rgba;
    assert_eq!(rgba, [vec![0; 32], [0, 0, 0, 255].repeat(8)].concat());
    session.advance(None).unwrap();
}

#[tokio::test]
async fn selected_planar_band_keeps_its_physical_stream_index() {
    let s = GeoTiffSpec {
        bands: 4,
        layout: GeoTiffLayout::Planar,
        ..spec()
    };
    let src = opened(
        fixture(&s, Compression::None, &[0; 64]),
        r#"{"bidx":[4],"colormap":"gray","rescale":[0,255]}"#,
    )
    .await;
    let mut session = Session::new(Tile::new(&src, 0, 0, 0).unwrap(), None);
    assert_eq!(
        session.advance(Some((3, &[42; 16], true))).unwrap().rgba,
        [42, 42, 42, 255].repeat(16)
    );
    session.advance(None).unwrap();
}

#[tokio::test]
async fn probe_rejects_oversize_unpacked_tile() {
    let mut src = opened(fixture(&spec(), Compression::None, &[0; 16]), "{}").await;
    let mut index = (*src.cogs[0].index).clone();
    let i = &mut Arc::make_mut(&mut index.ifds)[0];
    i.sample_type = SampleType::Uint1;
    i.tile_width = 32768;
    i.layout.tile_height = 4097;
    i.layout.is_stripped = false;
    src.cogs[0] = Arc::new(OpenedCog::from_index(1, "a", index));
    assert_eq!(src.plan()["streamable"], false);
    assert!(Tile::new(&src, 0, 0, 0).is_err());
}

#[tokio::test]
async fn sources_preserve_reader_errors_and_classify_invalid_options() {
    let engine = WasmEngine::default();
    let uri = "local://missing";
    let reader_error = engine.open_reader(uri).await.err().unwrap();
    let src_error = Sources::open(&engine, uri, "{}").await.err().unwrap();
    assert_eq!(src_error, reader_error);
    assert_eq!(
        Sources::open(&engine, uri, "{").await.err().unwrap().code,
        WasmError::BAD_REQUEST
    );
}
