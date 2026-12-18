use super::*;
use crate::ortho::OrthoOptions;
use cogzilla_io::MemoryByteStore;
use cogzilla_proj::CrsModel;
use cogzilla_proj::LonDomain;
use cogzilla_raster::SampleType;
use cogzilla_tiff::fixture::{GeoTiffBuilder, RawTiffBuilder};
use cogzilla_tiff::geotiff::{
    GeoTiffLayout, GeoTiffPhotometric, GeoTiffSample, GeoTiffWriteOptions,
};

fn parse_npy(bytes: &[u8]) -> (&str, &[u8]) {
    assert!(bytes.len() >= 10);
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + hlen]).expect("utf8 npy header");
    (header, &bytes[10 + hlen..])
}

fn decode_raw_f64(bytes: &[u8]) -> Vec<f64> {
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn make_tif(
    width: u32,
    height: u32,
    bands: u16,
    sample: GeoTiffSample,
    layout: GeoTiffLayout,
    extra_samples: &[u16],
    nodata: Option<&str>,
    bbox: [f64; 4],
    raw: &[u8],
) -> Bytes {
    let mut b = GeoTiffBuilder::new(width, height)
        .bounds(bbox)
        .photometric(GeoTiffPhotometric::MinIsBlack)
        .extra_samples(extra_samples)
        .options(GeoTiffWriteOptions {
            tile_size: Some(16),
            ..GeoTiffWriteOptions::default()
        });
    if let Some(nd) = nodata {
        b = b.nodata_str(nd);
    }
    Bytes::from(b.build_raw(bands, sample, layout, |buf| buf.extend_from_slice(raw)))
}

#[tokio::test]
async fn f64_exact_raw_and_npy_preserve_precision_nodata_override_and_unscale() {
    let store = MemoryByteStore::new();
    // 4x4 Float64 COG over [0, 0, 4, 4] (1 deg/pixel).
    let base = 1_000_000_000.125_f64; // loses precision in f32
    let mut vals = [base; 16];
    vals[0] = -9999.0; // file nodata
    vals[1] = 42.0; // will be overridden as nodata in second check
    vals[5] = -9_007_199_254_740_991.0; // exact 53-bit integer
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://f64.tif",
        make_tif(
            4,
            4,
            1,
            GeoTiffSample::F64,
            GeoTiffLayout::Chunky,
            &[],
            Some("-9999"),
            [0.0, 0.0, 4.0, 4.0],
            &raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://f64.tif").await.unwrap();
    let ortho = OrthoOptions::default();

    // 1. Raw f64 preserves bit-exact values and maps file nodata (-9999) to NaN.
    let req = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Float64,
        return_mask: true,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &ortho,
    };
    let out_raw = render_exact_f64_array_with_ortho(&ctx, &cog, &req)
        .await
        .unwrap();
    let decoded = decode_raw_f64(&out_raw);
    assert_eq!(decoded.len(), 16);
    assert!(decoded[0].is_nan());
    assert_eq!(decoded[1], 42.0);
    assert_eq!(decoded[2], base);
    assert_eq!(decoded[5], -9_007_199_254_740_991.0);

    // 2. nodata_override masks value 42.0 to NaN.
    let req_nd = ExactF64RenderRequest {
        nodata_override: Some(42.0),
        ..req
    };
    let decoded_nd = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog, &req_nd)
            .await
            .unwrap(),
    );
    assert!(decoded_nd[1].is_nan());
    assert_eq!(decoded_nd[2], base);

    // 3. Unscale applies scale and offset from cog.index.
    let mut scaled_index = (*cog.index).clone();
    scaled_index.scales = vec![2.0];
    scaled_index.offsets = vec![10.0];
    scaled_index.scales_f64 = vec![2.0];
    scaled_index.offsets_f64 = vec![10.0];
    let scaled_cog = OpenedCog::from_index(501, cog.uri.clone(), scaled_index);
    let req_unscale = ExactF64RenderRequest {
        unscale: true,
        ..req
    };
    let decoded_scaled = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &scaled_cog, &req_unscale)
            .await
            .unwrap(),
    );
    assert!(decoded_scaled[0].is_nan());
    assert_eq!(decoded_scaled[1], 42.0 * 2.0 + 10.0);

    // 4. NPY encoding emits valid Float64 .npy payload.
    let req_npy = ExactF64RenderRequest {
        as_raw_f64: false,
        return_mask: false,
        ..req
    };
    let npy_bytes = render_exact_f64_array_with_ortho(&ctx, &cog, &req_npy)
        .await
        .unwrap();
    let (header, payload) = parse_npy(&npy_bytes);
    assert!(header.contains("<f8"), "unexpected header: {header}");
    assert_eq!(payload.len(), 16 * 8);
    let npy_vals = decode_raw_f64(payload);
    assert_eq!(npy_vals[2], base);
    assert_eq!(npy_vals[5], -9_007_199_254_740_991.0);
}

#[tokio::test]
async fn exact_int64_and_uint64_npy_fast_paths_preserve_64bit_values_chunky_and_planar() {
    let store = MemoryByteStore::new();
    // 2x2, 2-band Int64 Chunky with values beyond f64 53-bit exact range.
    let i64_b1 = [i64::MAX - 5, i64::MIN + 7, 0, -1];
    let i64_b2 = [
        1_000_000_000_000_000_123_i64,
        -1_000_000_000_000_000_456_i64,
        42,
        99,
    ];
    let mut i64_chunky = Vec::with_capacity(4 * 2 * 8);
    for i in 0..4 {
        i64_chunky.extend_from_slice(&i64_b1[i].to_le_bytes());
        i64_chunky.extend_from_slice(&i64_b2[i].to_le_bytes());
    }
    store.insert(
        "mem://i64_chunky.tif",
        make_tif(
            2,
            2,
            2,
            GeoTiffSample::I64,
            GeoTiffLayout::Chunky,
            &[0],
            None,
            [0.0, 0.0, 2.0, 2.0],
            &i64_chunky,
        ),
    );

    // 2x2, 2-band Uint64 Planar with values beyond f64 53-bit exact range.
    let u64_b1 = [u64::MAX - 3, 1u64 << 60, 0, 7];
    let u64_b2 = [u64::MAX - 11, (1u64 << 61) + 9, 123, 456];
    let mut u64_planar = Vec::with_capacity(4 * 2 * 8);
    for &v in &u64_b1 {
        u64_planar.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &u64_b2 {
        u64_planar.extend_from_slice(&v.to_le_bytes());
    }
    store.insert(
        "mem://u64_planar.tif",
        make_tif(
            2,
            2,
            2,
            GeoTiffSample::U64,
            GeoTiffLayout::Planar,
            &[0],
            None,
            [0.0, 0.0, 2.0, 2.0],
            &u64_planar,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let ortho = OrthoOptions::default();

    // Int64 chunky exact .npy
    let cog_i64 = ctx.open_cog("mem://i64_chunky.tif").await.unwrap();
    let req_i64 = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 2.0, 2.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 2,
        height: 2,
        poly_mask: None,
        bands_1based: &[1, 2],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Int64,
        return_mask: false,
        as_raw_f64: false,
        allow_empty: false,
        ortho: &ortho,
    };
    let npy_i64 = render_exact_f64_array_with_ortho(&ctx, &cog_i64, &req_i64)
        .await
        .unwrap();
    let (hdr_i64, pay_i64) = parse_npy(&npy_i64);
    assert!(hdr_i64.contains("<i8"), "unexpected header: {hdr_i64}");
    let got_i64: Vec<i64> = pay_i64
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(&got_i64[0..4], &i64_b1);
    assert_eq!(&got_i64[4..8], &i64_b2);

    // Uint64 planar exact .npy
    let cog_u64 = ctx.open_cog("mem://u64_planar.tif").await.unwrap();
    let req_u64 = ExactF64RenderRequest {
        out_kind: SampleType::Uint64,
        ..req_i64
    };
    let npy_u64 = render_exact_f64_array_with_ortho(&ctx, &cog_u64, &req_u64)
        .await
        .unwrap();
    let (hdr_u64, pay_u64) = parse_npy(&npy_u64);
    assert!(hdr_u64.contains("<u8"), "unexpected header: {hdr_u64}");
    let got_u64: Vec<u64> = pay_u64
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(&got_u64[0..4], &u64_b1);
    assert_eq!(&got_u64[4..8], &u64_b2);
}

#[tokio::test]
async fn int64_and_uint64_nodata_override_fill_and_unrepresentable_fallback() {
    let store = MemoryByteStore::new();
    // 2x2 Int64 with file GDAL_NODATA = -9999; pixel 0 is file nodata, pixel 1 is 42,
    // pixels 2..4 are > 2^53.
    let i64_vals = [-9999_i64, 42, (1_i64 << 53) + 5, (1_i64 << 53) + 7];
    let i64_raw: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://i64_nd.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::I64,
            GeoTiffLayout::Chunky,
            &[],
            Some("-9999"),
            [0.0, 0.0, 2.0, 2.0],
            &i64_raw,
        ),
    );

    // 2x2 Uint64 with file GDAL_NODATA = 9999; pixel 0 is file nodata, pixel 1 is 42,
    // pixels 2..4 are > 2^53.
    let u64_vals = [9999_u64, 42, (1_u64 << 53) + 5, (1_u64 << 53) + 7];
    let u64_raw: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://u64_nd.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::U64,
            GeoTiffLayout::Chunky,
            &[],
            Some("9999"),
            [0.0, 0.0, 2.0, 2.0],
            &u64_raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let ortho = OrthoOptions::default();
    let cog_i64 = ctx.open_cog("mem://i64_nd.tif").await.unwrap();
    let cog_u64 = ctx.open_cog("mem://u64_nd.tif").await.unwrap();

    let base_i64 = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 2.0, 2.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 2,
        height: 2,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Int64,
        return_mask: false,
        as_raw_f64: false,
        allow_empty: false,
        ortho: &ortho,
    };

    // 1. Int64 with nodata_override=42 (differs from file's -9999):
    //    both masked pixels (file nodata and override=42) must fill with 42, not -9999.
    let npy_i64_ovr = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            nodata_override: Some(42.0),
            ..base_i64
        },
    )
    .await
    .unwrap();
    let (_, pay) = parse_npy(&npy_i64_ovr);
    let got_i64_ovr: Vec<i64> = pay
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        got_i64_ovr,
        vec![42, 42, (1_i64 << 53) + 5, (1_i64 << 53) + 7]
    );

    // 2. Int64 with unrepresentable nodata_override=1e30:
    //    must NOT saturate to i64::MAX and must NOT fall back to file's -9999; fills with 0.
    let npy_i64_big = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            nodata_override: Some(1e30),
            ..base_i64
        },
    )
    .await
    .unwrap();
    let (_, pay) = parse_npy(&npy_i64_big);
    let got_i64_big: Vec<i64> = pay
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        got_i64_big,
        vec![0, 42, (1_i64 << 53) + 5, (1_i64 << 53) + 7]
    );

    let base_u64 = ExactF64RenderRequest {
        out_kind: SampleType::Uint64,
        ..base_i64
    };

    // 3. Uint64 with nodata_override=42 (differs from file's 9999): fills with 42.
    let npy_u64_ovr = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_u64,
        &ExactF64RenderRequest {
            nodata_override: Some(42.0),
            ..base_u64
        },
    )
    .await
    .unwrap();
    let (_, pay) = parse_npy(&npy_u64_ovr);
    let got_u64_ovr: Vec<u64> = pay
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(
        got_u64_ovr,
        vec![42, 42, (1_u64 << 53) + 5, (1_u64 << 53) + 7]
    );

    // 4. Uint64 with unrepresentable nodata_override=1e30 (and negative -1.0):
    //    must NOT saturate to u64::MAX and must NOT fall back to 9999; fills with 0.
    for bad_nd in [1e30_f64, -1.0_f64] {
        let npy_u64_bad = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u64,
            &ExactF64RenderRequest {
                nodata_override: Some(bad_nd),
                ..base_u64
            },
        )
        .await
        .unwrap();
        let (_, pay) = parse_npy(&npy_u64_bad);
        let got_u64_bad: Vec<u64> = pay
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            got_u64_bad,
            vec![0, 42, (1_u64 << 53) + 5, (1_u64 << 53) + 7],
            "failed for bad_nd={bad_nd}"
        );
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn resampling_modes_native_preview_bounds_errors_and_polygon_mask() {
    let store = MemoryByteStore::new();
    // 4x4 Float64 ramp: values 1.0..=16.0
    let vals: Vec<f64> = (1..=16).map(|v| v as f64).collect();
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://ramp.tif",
        make_tif(
            4,
            4,
            1,
            GeoTiffSample::F64,
            GeoTiffLayout::Chunky,
            &[],
            None,
            [0.0, 0.0, 4.0, 4.0],
            &raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://ramp.tif").await.unwrap();
    let ortho = OrthoOptions::default();

    // 1. Invalid band indices -> BadRequest.
    let bad_band = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 2,
        height: 2,
        poly_mask: None,
        bands_1based: &[0],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Float64,
        return_mask: true,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &ortho,
    };
    assert!(matches!(
        render_exact_f64_array_with_ortho(&ctx, &cog, &bad_band).await,
        Err(TilerError::BadRequest(_))
    ));
    let bad_band_hi = ExactF64RenderRequest {
        bands_1based: &[2],
        ..bad_band
    };
    assert!(matches!(
        render_exact_f64_array_with_ortho(&ctx, &cog, &bad_band_hi).await,
        Err(TilerError::BadRequest(_))
    ));

    // 2. Outside dataset bounds -> NotFound when allow_empty=false, all-NaN when allow_empty=true.
    let outside_req = ExactF64RenderRequest {
        bbox: [50.0, 50.0, 54.0, 54.0],
        bands_1based: &[1],
        ..bad_band
    };
    assert!(matches!(
        render_exact_f64_array_with_ortho(&ctx, &cog, &outside_req).await,
        Err(TilerError::OutOfBounds(_))
    ));
    let allow_empty_req = ExactF64RenderRequest {
        allow_empty: true,
        ..outside_req
    };
    let empty_vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog, &allow_empty_req)
            .await
            .unwrap(),
    );
    assert_eq!(empty_vals.len(), 4);
    assert!(empty_vals.iter().all(|v| v.is_nan()));

    // 3. Footprint resampling (Average) downsampling 4x4 -> 1x1 yields mean of 1..=16 = 8.5.
    let avg_req = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        width: 1,
        height: 1,
        bands_1based: &[1],
        resample: ResampleMode::Average,
        ..bad_band
    };
    let avg_vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog, &avg_req)
            .await
            .unwrap(),
    );
    assert_eq!(avg_vals.len(), 1);
    assert!((avg_vals[0] - 8.5).abs() < 1e-9, "got {}", avg_vals[0]);

    // 4. Widened Bilinear downsampling 4x4 -> 1x1 on symmetric linear ramp 1..=16
    // centered at (u=1.5, v=1.5) yields exact analytical value 8.5.
    let bilin_req = ExactF64RenderRequest {
        resample: ResampleMode::Bilinear,
        ..avg_req
    };
    let bilin_vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog, &bilin_req)
            .await
            .unwrap(),
    );
    assert_eq!(bilin_vals.len(), 1);
    assert!((bilin_vals[0] - 8.5).abs() < 1e-9, "got {}", bilin_vals[0]);

    // 5. Native preview works on a non-georeferenced COG.
    let mut ungeo_index = (*cog.index).clone();
    ungeo_index.georef = cogzilla_tiff::Georef::None {
        rpc_unusable: false,
    };
    let ungeo_cog = OpenedCog::from_index(502, cog.uri.clone(), ungeo_index);
    let native_req = ExactF64RenderRequest {
        native_preview: true,
        width: 4,
        height: 4,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        ..bad_band
    };
    let native_vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &ungeo_cog, &native_req)
            .await
            .unwrap(),
    );
    assert_eq!(native_vals, vals);

    // 6. PolygonMask restricts sampling to pixels intersecting the polygon (left half [0..2, 0..4]).
    let gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]
    });
    let (poly_mask, _) = PolygonMask::from_geojson(&gj).expect("polygon mask");
    let masked_req = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        width: 4,
        height: 4,
        poly_mask: Some(&poly_mask),
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        ..bad_band
    };
    let masked_vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog, &masked_req)
            .await
            .unwrap(),
    );
    // Col 0 is inside polygon; col 3 is strictly outside.
    assert!(masked_vals[0].is_finite());
    assert!(masked_vals[3].is_nan());
}

#[tokio::test]
async fn fetch_blocks_for_mask_mode_respects_return_mask_on_alpha_cog() {
    let store = MemoryByteStore::new();
    let mut pixels = vec![0u8; 16 * 16 * 2];
    for i in 0..(16 * 16) {
        pixels[i * 2] = 77;
        pixels[i * 2 + 1] = if i == 0 { 0 } else { 255 };
    }
    store.insert(
        "mem://alpha_f64.tif",
        make_tif(
            16,
            16,
            2,
            GeoTiffSample::U8,
            GeoTiffLayout::Chunky,
            &[2],
            None,
            [0.0, 0.0, 16.0, 16.0],
            &pixels,
        ),
    );
    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://alpha_f64.tif").await.unwrap();

    let masked = fetch_blocks_for_mask_mode(&ctx, &cog, 0, &[Some(0)], true)
        .await
        .unwrap();
    assert!(
        masked[0].as_ref().unwrap().bands[0]
            .data
            .get_f64(0)
            .is_nan()
    );

    let unmasked = fetch_blocks_for_mask_mode(&ctx, &cog, 0, &[Some(0)], false)
        .await
        .unwrap();
    assert_eq!(unmasked[0].as_ref().unwrap().bands[0].data.get_f64(0), 77.0);

    // #3286: raw f64 analytical reads (e.g. wide-dtype contours) pass return_mask=false
    // because they do not emit a separate mask plane, yet MUST still honor TIFF validity masks.
    let raw = render_exact_f64_array_with_ortho(
        &ctx,
        &cog,
        &ExactF64RenderRequest {
            bbox: [0.0, 0.0, 16.0, 16.0],
            dst_crs: &cogzilla_proj::CrsModel::WGS84,
            native_preview: true,
            width: 16,
            height: 16,
            poly_mask: None,
            bands_1based: &[1],
            resample: ResampleMode::Nearest,
            nodata_override: None,
            unscale: false,
            out_kind: SampleType::Float64,
            return_mask: false,
            as_raw_f64: true,
            allow_empty: true,
            ortho: &crate::ortho::OrthoOptions::default(),
        },
    )
    .await
    .unwrap();
    let v0 = f64::from_le_bytes(raw[0..8].try_into().unwrap());
    let v1 = f64::from_le_bytes(raw[8..16].try_into().unwrap());
    assert_eq!(
        v0, 77.0,
        "return_mask=false must preserve raw unmasked sample on alpha COG, got {v0}"
    );
    assert_eq!(v1, 77.0);
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn parsed_tiff_f64_scale_precision_preserved_in_exact_f64_and_pgstac_warp_1698() {
    // >24 bits of mantissa precision so f32 rounding diverges from f64.
    let scale_f64 = 1.000_000_123_456_789_f64;
    let offset_f64 = 0.000_000_012_345_678_9_f64;
    assert_ne!(f64::from(scale_f64 as f32), scale_f64);
    let raw_val = 1000.0_f64;
    let expected = raw_val * scale_f64 + offset_f64;
    let lossy_f32_result = raw_val * f64::from(scale_f64 as f32) + f64::from(offset_f64 as f32);
    assert!((expected - lossy_f32_result).abs() > 1e-6);

    let xml = format!(
        "<GDALMetadata>\
             <Item name=\"SCALE\" role=\"scale\" sample=\"0\">{scale_f64:.17}</Item>\
             <Item name=\"OFFSET\" role=\"offset\" sample=\"0\">{offset_f64:.17}</Item>\
             </GDALMetadata>"
    );
    let raw_bytes: Vec<u8> = vec![raw_val; 4 * 4]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let tiff = GeoTiffBuilder::new(4, 4)
        .gdal_metadata(xml)
        .build_raw_ifd(1, 64, 3, &raw_bytes);

    let store = MemoryByteStore::new();
    store.insert("mem://f64_scale_1698.tif", tiff);
    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://f64_scale_1698.tif").await.unwrap();
    assert_eq!(cog.index.scales_f64[0], scale_f64);
    assert_eq!(cog.index.offsets_f64[0], offset_f64);

    // 1. exact_f64 path preserves full f64 scale/offset precision.
    let ortho = crate::ortho::OrthoOptions::default();
    let req = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: true,
        out_kind: SampleType::Float64,
        return_mask: true,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &ortho,
    };
    let out_raw = render_exact_f64_array_with_ortho(&ctx, &cog, &req)
        .await
        .unwrap();
    let vals = decode_raw_f64(&out_raw);
    assert_eq!(vals[0], expected);

    // 2. pgstac_ops::warp_io::warp_nearest_f64 preserves full f64 scale/offset precision
    //    both without post_nodata and with post_nodata.
    #[cfg(all(feature = "mosaic", feature = "native-io"))]
    {
        let p_no_nd = crate::pgstac_ops::warp_io::WarpNearestParams {
            cog: &cog,
            crs: &CrsModel::WGS84,
            bounds: [0.0, 0.0, 4.0, 4.0],
            mercator: false,
            size: (4, 4),
            native: (4, 4),
            path: crate::pgstac_ops::WarpPath::Direct,
            unscale: true,
            pool: false,
            only: &[1],
            every_pixel: true,
            nodata: None,
        };
        let planes1 = crate::pgstac_ops::warp_io::warp_nearest_f64(&ctx, &p_no_nd)
            .await
            .unwrap();
        assert_eq!(planes1[0][0], expected);

        let p_with_nd = crate::pgstac_ops::warp_io::WarpNearestParams {
            nodata: Some(-9999.0),
            ..p_no_nd
        };
        let planes2 = crate::pgstac_ops::warp_io::warp_nearest_f64(&ctx, &p_with_nd)
            .await
            .unwrap();
        assert_eq!(planes2[0][0], expected);
    }
}

fn decode_i64_le(bytes: &[u8]) -> Vec<i64> {
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn decode_u64_le(bytes: &[u8]) -> Vec<u64> {
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn decode_i32_le(bytes: &[u8]) -> Vec<i32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn decode_u32_le(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[tokio::test]
async fn int64_and_uint64_nodata_gt_2_pow_53_return_mask_and_boundary_conversions() {
    let store = MemoryByteStore::new();
    // 2^53 + 1 cannot be distinguished from 2^53 in f64.
    let nd_i64: i64 = (1_i64 << 53) + 1;
    let neighbor_i64: i64 = 1_i64 << 53;
    let i64_vals = [nd_i64, neighbor_i64, (1_i64 << 53) + 2, i64::MIN];
    let i64_raw: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nd_i64_str = nd_i64.to_string();
    store.insert(
        "mem://i64_gt53.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::I64,
            GeoTiffLayout::Chunky,
            &[],
            Some(&nd_i64_str),
            [0.0, 0.0, 2.0, 2.0],
            &i64_raw,
        ),
    );

    let nd_u64: u64 = (1_u64 << 53) + 1;
    let neighbor_u64: u64 = 1_u64 << 53;
    let u64_vals = [nd_u64, neighbor_u64, (1_u64 << 53) + 2, u64::MAX];
    let u64_raw: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nd_u64_str = nd_u64.to_string();
    store.insert(
        "mem://u64_gt53.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::U64,
            GeoTiffLayout::Chunky,
            &[],
            Some(&nd_u64_str),
            [0.0, 0.0, 2.0, 2.0],
            &u64_raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let ortho = OrthoOptions::default();
    let cog_i64 = ctx.open_cog("mem://i64_gt53.tif").await.unwrap();
    let cog_u64 = ctx.open_cog("mem://u64_gt53.tif").await.unwrap();
    assert_eq!(cog_i64.index.nodata_i64, Some(nd_i64));
    assert_eq!(cog_u64.index.nodata_u64, Some(nd_u64));

    let base_i64 = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 2.0, 2.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 2,
        height: 2,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Int64,
        return_mask: true,
        as_raw_f64: false,
        allow_empty: false,
        ortho: &ortho,
    };

    // 1. Int64 with return_mask=true: pixel 0 (== 2^53+1) is masked; neighbor 2^53 is valid.
    let npy = render_exact_f64_array_with_ortho(&ctx, &cog_i64, &base_i64)
        .await
        .unwrap();
    let (hdr, pay) = parse_npy(&npy);
    assert!(
        hdr.contains("<i8") && hdr.contains("(2, 2, 2)"),
        "hdr={hdr}"
    );
    let vals = decode_i64_le(pay);
    assert_eq!(&vals[0..4], &[0, neighbor_i64, (1_i64 << 53) + 2, i64::MIN]);
    assert_eq!(&vals[4..8], &[i64::MIN, i64::MAX, i64::MAX, i64::MAX]);

    // 2. Int64 with return_mask=false preserves exact >2^53 nodata sentinel in absent pixels.
    let npy_nomask = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            return_mask: false,
            ..base_i64
        },
    )
    .await
    .unwrap();
    let (hdr, pay) = parse_npy(&npy_nomask);
    assert!(hdr.contains("(1, 2, 2)"), "hdr={hdr}");
    assert_eq!(decode_i64_le(pay), i64_vals);

    // 3. Uint64 with return_mask=true: pixel 0 (== 2^53+1) is masked; neighbor 2^53 and u64::MAX are valid.
    let base_u64 = ExactF64RenderRequest {
        out_kind: SampleType::Uint64,
        ..base_i64
    };
    let npy_u = render_exact_f64_array_with_ortho(&ctx, &cog_u64, &base_u64)
        .await
        .unwrap();
    let (hdr_u, pay_u) = parse_npy(&npy_u);
    assert!(
        hdr_u.contains("<u8") && hdr_u.contains("(2, 2, 2)"),
        "hdr={hdr_u}"
    );
    let vals_u = decode_u64_le(pay_u);
    assert_eq!(
        &vals_u[0..4],
        &[0, neighbor_u64, (1_u64 << 53) + 2, u64::MAX]
    );
    assert_eq!(&vals_u[4..8], &[u64::MIN, u64::MAX, u64::MAX, u64::MAX]);

    // 4. Fallback to nodata_f64 via exact_i64_from_f64 / exact_u64_from_f64 when nodata_i64/u64 is None,
    //    plus boundary rejections (2^63 for i64, 2^64 for u64, fractional, NaN, ±Inf).
    let mut i64_f64_only_idx = (*cog_i64.index).clone();
    i64_f64_only_idx.nodata_i64 = None;
    i64_f64_only_idx.nodata_f64 = Some(i64::MIN as f64); // exact representable lower bound
    let cog_i64_f64_only = OpenedCog::from_index(601, cog_i64.uri.clone(), i64_f64_only_idx);
    let npy_min = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64_f64_only,
        &ExactF64RenderRequest {
            bbox: [50.0, 50.0, 52.0, 52.0],
            allow_empty: true,
            return_mask: false,
            ..base_i64
        },
    )
    .await
    .unwrap();
    assert_eq!(decode_i64_le(parse_npy(&npy_min).1), vec![i64::MIN; 4]);

    for bad_i64_nd in [
        i64::MAX as f64, // rounds to 2^63, out of i64 range
        42.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let npy_bad = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                bbox: [50.0, 50.0, 52.0, 52.0],
                allow_empty: true,
                return_mask: false,
                nodata_override: Some(bad_i64_nd),
                ..base_i64
            },
        )
        .await
        .unwrap();
        assert_eq!(
            decode_i64_le(parse_npy(&npy_bad).1),
            vec![0; 4],
            "expected 0 fill for unrepresentable i64 nodata {bad_i64_nd}"
        );
    }

    let mut u64_f64_only_idx = (*cog_u64.index).clone();
    u64_f64_only_idx.nodata_u64 = None;
    u64_f64_only_idx.nodata_f64 = Some(neighbor_u64 as f64);
    let cog_u64_f64_only = OpenedCog::from_index(602, cog_u64.uri.clone(), u64_f64_only_idx);
    let npy_u_fb = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_u64_f64_only,
        &ExactF64RenderRequest {
            bbox: [50.0, 50.0, 52.0, 52.0],
            allow_empty: true,
            return_mask: false,
            ..base_u64
        },
    )
    .await
    .unwrap();
    assert_eq!(decode_u64_le(parse_npy(&npy_u_fb).1), vec![neighbor_u64; 4]);

    for bad_u64_nd in [
        u64::MAX as f64, // rounds to 2^64, out of u64 range
        -0.5,
        1.5,
        f64::NAN,
        f64::INFINITY,
    ] {
        let npy_bad = render_exact_f64_array_with_ortho(
            &ctx,
            &cog_u64,
            &ExactF64RenderRequest {
                bbox: [50.0, 50.0, 52.0, 52.0],
                allow_empty: true,
                return_mask: false,
                nodata_override: Some(bad_u64_nd),
                ..base_u64
            },
        )
        .await
        .unwrap();
        assert_eq!(
            decode_u64_le(parse_npy(&npy_bad).1),
            vec![0; 4],
            "expected 0 fill for unrepresentable u64 nodata {bad_u64_nd}"
        );
    }
}

#[cfg(feature = "zonal")]
#[tokio::test]
async fn int64_and_uint64_allow_empty_polygon_mask_native_preview_and_f64_fallthrough() {
    let store = MemoryByteStore::new();
    let i64_vals = [(1_i64 << 54) + 3, (1_i64 << 54) + 7, 10, 20];
    let i64_raw: Vec<u8> = i64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://i64_misc.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::I64,
            GeoTiffLayout::Chunky,
            &[],
            Some("-77"),
            [0.0, 0.0, 2.0, 2.0],
            &i64_raw,
        ),
    );

    let u64_vals = [(1_u64 << 55) + 9, 100, 200, 300];
    let u64_raw: Vec<u8> = u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://u64_misc.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::U64,
            GeoTiffLayout::Chunky,
            &[],
            Some("88"),
            [0.0, 0.0, 2.0, 2.0],
            &u64_raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let ortho = OrthoOptions::default();
    let cog_i64 = ctx.open_cog("mem://i64_misc.tif").await.unwrap();
    let cog_u64 = ctx.open_cog("mem://u64_misc.tif").await.unwrap();

    let base_i64 = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 2.0, 2.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 2,
        height: 2,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Int64,
        return_mask: false,
        as_raw_f64: false,
        allow_empty: false,
        ortho: &ortho,
    };

    // 1. allow_empty on exact Int64 fast path (return_mask=false fills -77; return_mask=true fills 0 + mask i64::MIN).
    let empty_nomask = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            bbox: [20.0, 20.0, 22.0, 22.0],
            allow_empty: true,
            return_mask: false,
            ..base_i64
        },
    )
    .await
    .unwrap();
    assert_eq!(decode_i64_le(parse_npy(&empty_nomask).1), vec![-77; 4]);

    let empty_mask = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            bbox: [20.0, 20.0, 22.0, 22.0],
            allow_empty: true,
            return_mask: true,
            ..base_i64
        },
    )
    .await
    .unwrap();
    let em_vals = decode_i64_le(parse_npy(&empty_mask).1);
    assert_eq!(&em_vals[0..4], &[0; 4]);
    assert_eq!(&em_vals[4..8], &[i64::MIN; 4]);

    // 2. PolygonMask on exact Int64 fast path: left column [0..1, 0..2] kept, right column masked.
    let gj = serde_json::json!({
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [0.9, 0.0], [0.9, 2.0], [0.0, 2.0], [0.0, 0.0]]]
    });
    let (pm, _) = PolygonMask::from_geojson(&gj).unwrap();
    let masked_i64 = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            poly_mask: Some(&pm),
            return_mask: true,
            ..base_i64
        },
    )
    .await
    .unwrap();
    let pm_vals = decode_i64_le(parse_npy(&masked_i64).1);
    assert_eq!(pm_vals[0], i64_vals[0]);
    assert_eq!(pm_vals[1], 0);
    assert_eq!(pm_vals[2], i64_vals[2]);
    assert_eq!(pm_vals[3], 0);
    assert_eq!(&pm_vals[4..8], &[i64::MAX, i64::MIN, i64::MAX, i64::MIN]);

    // 3. native_preview on exact Uint64 fast path preserves >2^53 values.
    let native_u64 = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_u64,
        &ExactF64RenderRequest {
            native_preview: true,
            out_kind: SampleType::Uint64,
            ..base_i64
        },
    )
    .await
    .unwrap();
    assert_eq!(decode_u64_le(parse_npy(&native_u64).1), u64_vals);

    // 4. Fallthrough to f64 path when as_raw_f64=true, unscale=true, resample!=Nearest, or out_kind!=ifd.sample_type.
    let raw_i64 = decode_raw_f64(
        &render_exact_f64_array_with_ortho(
            &ctx,
            &cog_i64,
            &ExactF64RenderRequest {
                as_raw_f64: true,
                ..base_i64
            },
        )
        .await
        .unwrap(),
    );
    assert_eq!(raw_i64[2], 10.0);
    assert_eq!(raw_i64[3], 20.0);

    let avg_u64 = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_u64,
        &ExactF64RenderRequest {
            width: 1,
            height: 1,
            resample: ResampleMode::Average,
            out_kind: SampleType::Float64,
            as_raw_f64: true,
            ..base_i64
        },
    )
    .await
    .unwrap();
    let avg_v = decode_raw_f64(&avg_u64)[0];
    let expected_avg = (u64_vals[0] as f64 + 100.0 + 200.0 + 300.0) / 4.0;
    assert!((avg_v - expected_avg).abs() <= 1.0, "avg_v={avg_v}");

    let npy_f64_from_i64 = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i64,
        &ExactF64RenderRequest {
            out_kind: SampleType::Float64,
            ..base_i64
        },
    )
    .await
    .unwrap();
    let (hdr, pay) = parse_npy(&npy_f64_from_i64);
    assert!(hdr.contains("<f8"), "hdr={hdr}");
    let f64_out = decode_raw_f64(pay);
    assert_eq!(f64_out[2], 10.0);
    assert_eq!(f64_out[3], 20.0);
}

#[tokio::test]
async fn planar_f64_path_multiband_unscale_reordered_bands_and_resampling() {
    let store = MemoryByteStore::new();
    // 4x4, 2-band Planar Float64 with file nodata = -9999.
    let mut b1: Vec<f64> = (1..=16).map(|v| v as f64).collect();
    let mut b2: Vec<f64> = (101..=116).map(|v| v as f64).collect();
    b1[0] = -9999.0;
    b2[0] = -9999.0;
    let mut raw = Vec::with_capacity(32 * 8);
    for v in b1.iter().chain(b2.iter()) {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    store.insert(
        "mem://planar_f64.tif",
        make_tif(
            4,
            4,
            2,
            GeoTiffSample::F64,
            GeoTiffLayout::Planar,
            &[0],
            Some("-9999"),
            [0.0, 0.0, 4.0, 4.0],
            &raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://planar_f64.tif").await.unwrap();
    let mut idx = (*cog.index).clone();
    idx.scales = vec![2.0, 0.5];
    idx.offsets = vec![10.0, -3.0];
    idx.scales_f64 = vec![2.0, 0.5];
    idx.offsets_f64 = vec![10.0, -3.0];
    let scaled_cog = OpenedCog::from_index(603, cog.uri.clone(), idx);
    let ortho = OrthoOptions::default();

    // 1. Reordered bands [2, 1] with per-band f64 unscale in Planar layout.
    let req = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        bands_1based: &[2, 1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: true,
        out_kind: SampleType::Float64,
        return_mask: false,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &ortho,
    };
    let vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &scaled_cog, &req)
            .await
            .unwrap(),
    );
    assert_eq!(vals.len(), 32);
    // Plane 0 is band 2: pixel 0 is NaN, pixel 1 is 102 * 0.5 - 3.0 = 48.0.
    assert!(vals[0].is_nan());
    assert_eq!(vals[1], 102.0 * 0.5 - 3.0);
    // Plane 1 is band 1: pixel 0 is NaN, pixel 1 is 2 * 2.0 + 10.0 = 14.0.
    assert!(vals[16].is_nan());
    assert_eq!(vals[17], 2.0 * 2.0 + 10.0);

    // 2. Unscaled .npy with return_mask=false must NOT write raw nodata (-9999) into absent float pixels.
    let npy_unscaled = render_exact_f64_array_with_ortho(
        &ctx,
        &scaled_cog,
        &ExactF64RenderRequest {
            as_raw_f64: false,
            ..req
        },
    )
    .await
    .unwrap();
    let (hdr, pay) = parse_npy(&npy_unscaled);
    assert!(
        hdr.contains("<f8") && hdr.contains("(2, 4, 4)"),
        "hdr={hdr}"
    );
    let npy_vals = decode_raw_f64(pay);
    assert!(npy_vals[0].is_nan());
    assert!(npy_vals[16].is_nan());
    assert_eq!(npy_vals[1], 102.0 * 0.5 - 3.0);
    assert_eq!(npy_vals[17], 2.0 * 2.0 + 10.0);

    // 3. Planar widened Bilinear and footprint Average downsampling (4x4 -> 1x1).
    for mode in [ResampleMode::Bilinear, ResampleMode::Average] {
        let ds = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &scaled_cog,
                &ExactF64RenderRequest {
                    width: 1,
                    height: 1,
                    bands_1based: &[1, 2],
                    resample: mode,
                    unscale: false,
                    ..req
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(ds.len(), 2);
        match mode {
            ResampleMode::Average => {
                // Mean of 2..=16 is 9.0; mean of 102..=116 is 109.0.
                assert!((ds[0] - 9.0).abs() < 1e-9, "got {}", ds[0]);
                assert!((ds[1] - 109.0).abs() < 1e-9, "got {}", ds[1]);
            }
            ResampleMode::Bilinear => {
                // Widened bilinear at (u=1.5, v=1.5), scale=4: 1D weights [0.625, 0.875, 0.875, 0.625]
                // (total weight 9.0, weighted sum 76.5); removing nodata pixel (0,0) with weight
                // 0.625^2 = 0.390625 and value 1.0 leaves (76.5 - 0.390625) / (9.0 - 0.390625) = 4871/551.
                let expected_b1 = 4871.0 / 551.0;
                let expected_b2 = 100.0 + expected_b1;
                assert!((ds[0] - expected_b1).abs() < 1e-9, "got {}", ds[0]);
                assert!((ds[1] - expected_b2).abs() < 1e-9, "got {}", ds[1]);
            }
            _ => unreachable!(),
        }
    }
}

#[tokio::test]
async fn f64_resampling_kernels_and_int32_uint32_npy_rounding_and_masks() {
    let store = MemoryByteStore::new();
    // 4x4 Float64 ramp 1..=16.
    let vals: Vec<f64> = (1..=16).map(|v| v as f64).collect();
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://kernels.tif",
        make_tif(
            4,
            4,
            1,
            GeoTiffSample::F64,
            GeoTiffLayout::Chunky,
            &[],
            None,
            [0.0, 0.0, 4.0, 4.0],
            &raw,
        ),
    );

    // 2x2 Int32 with >24-bit values that f32 cannot represent exactly.
    let i32_vals = [
        -9999_i32,
        1_000_000_001_i32,
        1_000_000_002_i32,
        1_000_000_004_i32,
    ];
    let i32_raw: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://i32_exact.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::I32,
            GeoTiffLayout::Chunky,
            &[],
            Some("-9999"),
            [0.0, 0.0, 2.0, 2.0],
            &i32_raw,
        ),
    );

    // 2x2 Uint32 with >24-bit values.
    let u32_vals = [
        0_u32,
        3_000_000_001_u32,
        3_000_000_002_u32,
        3_000_000_003_u32,
    ];
    let u32_raw: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    store.insert(
        "mem://u32_exact.tif",
        make_tif(
            2,
            2,
            1,
            GeoTiffSample::U32,
            GeoTiffLayout::Chunky,
            &[],
            Some("0"),
            [0.0, 0.0, 2.0, 2.0],
            &u32_raw,
        ),
    );

    let ctx = TilerContext::new(store, 1024 * 1024);
    let ortho = OrthoOptions::default();
    let cog_f64 = ctx.open_cog("mem://kernels.tif").await.unwrap();
    let cog_i32 = ctx.open_cog("mem://i32_exact.tif").await.unwrap();
    let cog_u32 = ctx.open_cog("mem://u32_exact.tif").await.unwrap();

    let base = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 1,
        height: 1,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Min,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Float64,
        return_mask: false,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &ortho,
    };

    // 1. Footprint modes on 4x4 -> 1x1.
    let rms_expected = ((1..=16).map(|v| (v * v) as f64).sum::<f64>() / 16.0).sqrt();
    for (mode, expected) in [
        (ResampleMode::Min, 1.0),
        (ResampleMode::Max, 16.0),
        (ResampleMode::Sum, 136.0),
        (ResampleMode::Q1, 4.0),
        (ResampleMode::Med, 8.0),
        (ResampleMode::Q3, 12.0),
        (ResampleMode::Mode, 1.0),
        (ResampleMode::Rms, rms_expected),
    ] {
        let got = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_f64,
                &ExactF64RenderRequest {
                    resample: mode,
                    ..base
                },
            )
            .await
            .unwrap(),
        )[0];
        assert!(
            (got - expected).abs() < 1e-6,
            "mode={mode:?}: expected {expected}, got {got}"
        );
    }

    // 2. Non-widened upsampling (4x4 -> 8x8) exercises pad=1 (Bilinear), pad=2 (Cubic/CubicSpline/Gauss), pad=3 (Lanczos).
    for mode in [
        ResampleMode::Bilinear,
        ResampleMode::Cubic,
        ResampleMode::CubicSpline,
        ResampleMode::Gauss,
        ResampleMode::Lanczos,
    ] {
        let up = decode_raw_f64(
            &render_exact_f64_array_with_ortho(
                &ctx,
                &cog_f64,
                &ExactF64RenderRequest {
                    width: 8,
                    height: 8,
                    resample: mode,
                    ..base
                },
            )
            .await
            .unwrap(),
        );
        assert_eq!(up.len(), 64);
        assert!(up.iter().all(|v| v.is_finite()), "mode={mode:?}");
        // Source is the linear ramp f(c, r) = 4*r + c + 1 over 4x4 -> 8x8.
        // All kernels must preserve the ramp orientation (SE > NW) and exact symmetry around 8.5.
        assert!(
            up[63] > up[0] + 10.0,
            "mode={mode:?}: expected SE ({}) >> NW ({})",
            up[63],
            up[0]
        );
        let mean = up.iter().sum::<f64>() / up.len() as f64;
        assert!(
            (mean - 8.5).abs() < 1e-6,
            "mode={mode:?}: expected symmetric ramp mean 8.5, got {mean}"
        );
        if mode == ResampleMode::Bilinear {
            // For 4x4 -> 8x8 pixel-center mapping u = (x + 0.5) * 0.5 - 0.5 = 0.5*x - 0.25,
            // interior pixel (row=3, col=3) maps to (u=1.25, v=1.25):
            // f(1.25, 1.25) = 4*1.25 + 1.25 + 1 = 7.25; (row=4, col=4) -> (1.75, 1.75) -> 9.75.
            // Off-diagonal checks (row=3, col=4) -> 7.75 and (row=4, col=3) -> 9.25 fail on transpose.
            assert!(
                (up[3 * 8 + 3] - 7.25).abs() < 1e-9,
                "bilinear interior (3,3) expected 7.25, got {}",
                up[3 * 8 + 3]
            );
            assert!(
                (up[4 * 8 + 4] - 9.75).abs() < 1e-9,
                "bilinear interior (4,4) expected 9.75, got {}",
                up[4 * 8 + 4]
            );
            assert!(
                (up[3 * 8 + 4] - 7.75).abs() < 1e-9,
                "bilinear off-diagonal (3,4) expected 7.75, got {}",
                up[3 * 8 + 4]
            );
            assert!(
                (up[4 * 8 + 3] - 9.25).abs() < 1e-9,
                "bilinear off-diagonal (4,3) expected 9.25, got {}",
                up[4 * 8 + 3]
            );
        }
    }

    // 3. Int32 & Uint32 exact precision + mask plane + resampled rounding + nodata_f64=None fallback.
    let i32_req = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 2.0, 2.0],
        width: 2,
        height: 2,
        resample: ResampleMode::Nearest,
        out_kind: SampleType::Int32,
        return_mask: true,
        as_raw_f64: false,
        ..base
    };
    let i32_npy = render_exact_f64_array_with_ortho(&ctx, &cog_i32, &i32_req)
        .await
        .unwrap();
    let (hdr, pay) = parse_npy(&i32_npy);
    assert!(
        hdr.contains("<i4") && hdr.contains("(2, 2, 2)"),
        "hdr={hdr}"
    );
    let got_i32 = decode_i32_le(pay);
    assert_eq!(
        &got_i32[0..4],
        &[0, 1_000_000_001, 1_000_000_002, 1_000_000_004]
    );
    assert_eq!(&got_i32[4..8], &[i32::MIN, i32::MAX, i32::MAX, i32::MAX]);

    // Average of valid Int32 pixels (1_000_000_001, 1_000_000_002, 1_000_000_004) = 1_000_000_002.333... -> rounds to 1_000_000_002.
    // Using 1x1 Average on ramp (mean=8.5) into Int32 rounds to 9 (not truncated to 8).
    let i32_rounded = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_f64,
        &ExactF64RenderRequest {
            width: 1,
            height: 1,
            resample: ResampleMode::Average,
            out_kind: SampleType::Int32,
            return_mask: false,
            as_raw_f64: false,
            ..base
        },
    )
    .await
    .unwrap();
    assert_eq!(decode_i32_le(parse_npy(&i32_rounded).1), vec![9]);

    // Fallback to cog.index.nodata (f32) when nodata_f64 is None.
    let mut i32_legacy_nd_idx = (*cog_i32.index).clone();
    i32_legacy_nd_idx.nodata_f64 = None;
    i32_legacy_nd_idx.nodata = Some(-9999.0_f32);
    let cog_i32_legacy = OpenedCog::from_index(604, cog_i32.uri.clone(), i32_legacy_nd_idx);
    let i32_empty = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_i32_legacy,
        &ExactF64RenderRequest {
            bbox: [30.0, 30.0, 32.0, 32.0],
            allow_empty: true,
            return_mask: false,
            ..i32_req
        },
    )
    .await
    .unwrap();
    assert_eq!(decode_i32_le(parse_npy(&i32_empty).1), vec![-9999; 4]);

    // Uint32 preserves values > 2^31 and > 2^24 without f32 corruption.
    let u32_npy = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_u32,
        &ExactF64RenderRequest {
            out_kind: SampleType::Uint32,
            return_mask: false,
            ..i32_req
        },
    )
    .await
    .unwrap();
    let (hdr_u32, pay_u32) = parse_npy(&u32_npy);
    assert!(hdr_u32.contains("<u4"), "hdr={hdr_u32}");
    assert_eq!(decode_u32_le(pay_u32), u32_vals);
}

#[tokio::test]
async fn alpha_mask_propagation_web_mercator_multitile_and_edge_errors() {
    let store = MemoryByteStore::new();

    // 1. 4x4 2-band Float64 + unassociated alpha (extra_samples=[2]): pixel 0 has alpha=0.
    let mut alpha_raw = Vec::with_capacity(16 * 2 * 8);
    for i in 0..16 {
        let val = 77.25_f64 + i as f64;
        let alpha = if i == 0 { 0.0_f64 } else { 1.0_f64 };
        alpha_raw.extend_from_slice(&val.to_le_bytes());
        alpha_raw.extend_from_slice(&alpha.to_le_bytes());
    }
    store.insert(
        "mem://f64_alpha.tif",
        make_tif(
            4,
            4,
            2,
            GeoTiffSample::F64,
            GeoTiffLayout::Chunky,
            &[2],
            None,
            [0.0, 0.0, 4.0, 4.0],
            &alpha_raw,
        ),
    );

    // 2. Multi-tile 32x32 Float64 & Int64 COGs (tile_size=16 -> 2x2 tiles).
    let mut mt_f64 = Vec::with_capacity(32 * 32 * 8);
    let mut mt_i64 = Vec::with_capacity(32 * 32 * 8);
    for r in 0..32_u32 {
        for c in 0..32_u32 {
            let v = (r * 100 + c) as f64 + 0.125;
            mt_f64.extend_from_slice(&v.to_le_bytes());
            let vi = (1_i64 << 54) + (r as i64) * 100 + (c as i64);
            mt_i64.extend_from_slice(&vi.to_le_bytes());
        }
    }
    store.insert(
        "mem://mt_f64.tif",
        make_tif(
            32,
            32,
            1,
            GeoTiffSample::F64,
            GeoTiffLayout::Chunky,
            &[],
            None,
            [0.0, 0.0, 32.0, 32.0],
            &mt_f64,
        ),
    );
    store.insert(
        "mem://mt_i64.tif",
        make_tif(
            32,
            32,
            1,
            GeoTiffSample::I64,
            GeoTiffLayout::Chunky,
            &[],
            None,
            [0.0, 0.0, 32.0, 32.0],
            &mt_i64,
        ),
    );

    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let ortho = OrthoOptions::default();
    let cog_alpha = ctx.open_cog("mem://f64_alpha.tif").await.unwrap();
    let cog_mt_f64 = ctx.open_cog("mem://mt_f64.tif").await.unwrap();
    let cog_mt_i64 = ctx.open_cog("mem://mt_i64.tif").await.unwrap();

    let base = ExactF64RenderRequest {
        bbox: [0.0, 0.0, 4.0, 4.0],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 4,
        height: 4,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Float64,
        return_mask: true,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &ortho,
    };

    // Alpha propagation: return_mask=true masks pixel 0 to NaN; return_mask=false keeps 77.25.
    let masked = decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog_alpha, &base)
            .await
            .unwrap(),
    );
    assert!(masked[0].is_nan());
    assert_eq!(masked[1], 78.25);

    let unmasked = decode_raw_f64(
        &render_exact_f64_array_with_ortho(
            &ctx,
            &cog_alpha,
            &ExactF64RenderRequest {
                return_mask: false,
                ..base
            },
        )
        .await
        .unwrap(),
    );
    assert_eq!(unmasked[0], 77.25);
    assert_eq!(unmasked[1], 78.25);

    // WebMercator reprojection over [0.5..3.5 deg, 0.5..3.5 deg] in EPSG:3857 meters.
    let wm = CrsModel::from_epsg(3857).unwrap();
    let (x0, y0) =
        crate::geo::dst_to_src_crs(&CrsModel::WGS84, &wm, LonDomain::Unwrapped, 0.5, 0.5);
    let (x1, y1) =
        crate::geo::dst_to_src_crs(&CrsModel::WGS84, &wm, LonDomain::Unwrapped, 3.5, 3.5);
    let wm_vals = decode_raw_f64(
        &render_exact_f64_array_with_ortho(
            &ctx,
            &cog_mt_f64,
            &ExactF64RenderRequest {
                bbox: [x0, y0, x1, y1],
                dst_crs: &wm,
                width: 4,
                height: 4,
                ..base
            },
        )
        .await
        .unwrap(),
    );
    assert_eq!(wm_vals.len(), 16);
    assert!(wm_vals.iter().all(|v| v.is_finite()));

    // Multi-tile sampling across all 4 tiles (2x2 tiles of 16x16) for both Float64 and exact Int64.
    let mt_f64_out = decode_raw_f64(
        &render_exact_f64_array_with_ortho(
            &ctx,
            &cog_mt_f64,
            &ExactF64RenderRequest {
                bbox: [0.0, 0.0, 32.0, 32.0],
                width: 32,
                height: 32,
                ..base
            },
        )
        .await
        .unwrap(),
    );
    assert_eq!(mt_f64_out[0], 0.125); // tile (0,0)
    assert_eq!(mt_f64_out[20], 20.125); // tile (1,0)
    assert_eq!(mt_f64_out[20 * 32 + 5], 2005.125); // tile (0,1)
    assert_eq!(mt_f64_out[31 * 32 + 31], 3131.125); // tile (1,1)

    let mt_i64_npy = render_exact_f64_array_with_ortho(
        &ctx,
        &cog_mt_i64,
        &ExactF64RenderRequest {
            bbox: [0.0, 0.0, 32.0, 32.0],
            width: 32,
            height: 32,
            out_kind: SampleType::Int64,
            return_mask: false,
            as_raw_f64: false,
            ..base
        },
    )
    .await
    .unwrap();
    let mt_i64_out = decode_i64_le(parse_npy(&mt_i64_npy).1);
    assert_eq!(mt_i64_out[0], 1_i64 << 54);
    assert_eq!(mt_i64_out[20], (1_i64 << 54) + 20);
    assert_eq!(mt_i64_out[20 * 32 + 5], (1_i64 << 54) + 2005);
    assert_eq!(mt_i64_out[31 * 32 + 31], (1_i64 << 54) + 3131);

    // Edge & error cases: invalid bboxes -> BadRequest; width=0/height=0 clamps to 1x1; non-georeferenced with native_preview=false -> error.
    for (bad_bbox, crs) in [
        ([2.0, 0.0, 2.0, 4.0], &CrsModel::WGS84),
        ([0.0, 4.0, 4.0, 0.0], &CrsModel::WGS84),
        ([f64::NAN, 0.0, 4.0, 4.0], &CrsModel::WGS84),
        ([x1, y0, x0, y1], &wm),
    ] {
        assert!(
            matches!(
                render_exact_f64_array_with_ortho(
                    &ctx,
                    &cog_mt_f64,
                    &ExactF64RenderRequest {
                        bbox: bad_bbox,
                        dst_crs: crs,
                        ..base
                    },
                )
                .await,
                Err(TilerError::BadRequest(_))
            ),
            "expected BadRequest for bbox={bad_bbox:?}"
        );
    }

    let zero_dim = decode_raw_f64(
        &render_exact_f64_array_with_ortho(
            &ctx,
            &cog_mt_f64,
            &ExactF64RenderRequest {
                width: 0,
                height: 0,
                ..base
            },
        )
        .await
        .unwrap(),
    );
    assert_eq!(zero_dim.len(), 1);
    assert!(zero_dim[0].is_finite());

    let mut ungeo_idx = (*cog_mt_f64.index).clone();
    ungeo_idx.georef = cogzilla_tiff::Georef::None {
        rpc_unusable: false,
    };
    let ungeo_cog = OpenedCog::from_index(605, cog_mt_f64.uri.clone(), ungeo_idx);
    assert!(matches!(
        render_exact_f64_array_with_ortho(&ctx, &ungeo_cog, &base).await,
        Err(TilerError::BadRequest(_))
    ));
}

async fn render_row(
    tiff: Vec<u8>,
    bbox: [f64; 4],
    width: u32,
    native_preview: bool,
    resample: ResampleMode,
) -> Vec<f64> {
    render_row_in(
        tiff,
        bbox,
        width,
        native_preview,
        resample,
        &CrsModel::WGS84,
    )
    .await
}

async fn render_row_in(
    tiff: Vec<u8>,
    bbox: [f64; 4],
    width: u32,
    native_preview: bool,
    resample: ResampleMode,
    dst_crs: &CrsModel,
) -> Vec<f64> {
    let store = MemoryByteStore::new();
    store.insert("mem://row.tif", Bytes::from(tiff));
    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://row.tif").await.unwrap();
    let req = ExactF64RenderRequest {
        bbox,
        dst_crs,
        native_preview,
        width,
        height: 1,
        poly_mask: None,
        bands_1based: &[1],
        resample,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Float64,
        return_mask: true,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &OrthoOptions::default(),
    };
    decode_raw_f64(
        &render_exact_f64_array_with_ortho(&ctx, &cog, &req)
            .await
            .unwrap(),
    )
}

#[tokio::test]
async fn average_across_antimeridian_keeps_one_pixel_footprint() {
    let tif = RawTiffBuilder::new(4, 1)
        .geo_4326_bbox([177.75, 0., 181.75, 1.])
        .pixels_f64(&[0., 10., 20., 30.])
        .build();
    let row = render_row(
        tif,
        [178.75, 0., 180.75, 1.],
        2,
        false,
        ResampleMode::Average,
    )
    .await;
    assert_eq!(row, [10., 20.]);
}

#[tokio::test]
async fn complex_average_cancels_opposite_phases() {
    let bbox = [0., 0., 2., 1.];
    let tif = RawTiffBuilder::new(2, 1)
        .geo_4326_bbox(bbox)
        .pixels_f64(&[1., 0., -1., 0.])
        .bps(128)
        .sample_format(6)
        .build();
    assert_eq!(
        render_row(tif, bbox, 1, false, ResampleMode::Average).await,
        [0.]
    );
}

#[tokio::test]
async fn native_max_excludes_cell_on_right_edge() {
    let mut values = [0.; 14];
    values[7] = 1000.;
    let tif = RawTiffBuilder::new(14, 1).pixels_f64(&values).build();
    let row = render_row(tif, [0.; 4], 6, true, ResampleMode::Max).await;
    assert_eq!(&row[2..4], &[0., 1000.]);
}

#[tokio::test]
async fn complex_nearest_preserves_f64_coordinate() {
    let tif = RawTiffBuilder::new(2, 1)
        .geo_4326_bbox([0., 0., 2., 1.])
        .pixels_f64(&[3., 4., 0., 9.])
        .bps(128)
        .sample_format(6)
        .build();
    // u = 0.49999999 rounds up to 0.5 in f32.
    assert_eq!(
        render_row(
            tif,
            [0.49999999, 0., 1.49999999, 1.],
            1,
            false,
            ResampleMode::Nearest
        )
        .await,
        [5.]
    );
}

#[tokio::test]
async fn complex_native_average_excludes_column_five_at_exact_edge() {
    let mut values = [0.; 20];
    values[11] = 10.;
    let tif = RawTiffBuilder::new(10, 1)
        .pixels_f64(&values)
        .bps(128)
        .sample_format(6)
        .build();
    let row = render_row(tif, [0.; 4], 6, true, ResampleMode::Average).await;
    assert_eq!(row[2], 0.);
    assert!((row[3] - 6.).abs() < 1e-12);
}

#[tokio::test]
async fn rotated_complex_average_weights_cartesian_components() {
    // x = col + row - 3, y = col - row. The square maps to a diamond
    // covering the center and 1/4 of each side cell, with no corner area.
    let matrix = [
        1_f64, 1., 0., -3., 1., -1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    let corner = [100., 100.];
    let side = [-2., 4.];
    let values = [
        corner,
        side,
        corner,
        side,
        [8., 4.],
        side,
        corner,
        side,
        corner,
    ];
    let tif = RawTiffBuilder::new(3, 3)
        .gcps_4326(&[]) // CRS only. The transformation tag supplies the affine.
        .extra_tag(
            34264,
            12,
            16,
            matrix.into_iter().flat_map(f64::to_le_bytes).collect(),
        )
        .pixels_f64(values.as_flattened())
        .bps(128)
        .sample_format(6)
        .build();
    // ((8,4) + (-2,4)) / 2 = (3,4).
    assert_eq!(
        render_row(tif, [-1., -1., 1., 1.], 1, false, ResampleMode::Average).await,
        [5.]
    );
}

#[tokio::test]
async fn vertical_polar_step_across_antimeridian_keeps_local_footprint() {
    let polar = CrsModel::from_epsg(3413).unwrap();
    let (x, y) = polar.from_lonlat_deg_raw(-179.9, 80.);
    let (lon, _) = polar.to_lonlat_deg_raw(x, y + 10_000.);
    assert!(lon > 179. && lon <= 180., "{lon}");
    let tif = RawTiffBuilder::new(1, 3)
        .geo_4326_bbox([-180.9, 77., -178.9, 83.])
        .pixels_f64(&[0., 10., 0.])
        .build();
    let bbox = [x - 500., y - 5000., x + 500., y + 5000.];
    let row = render_row_in(tif, bbox, 1, false, ResampleMode::Average, &polar).await;
    assert!((row[0] - 10.).abs() < 1e-12, "{row:?}");
}

#[tokio::test]
async fn native_nearest_exact_half_pixel_tie() {
    let store = MemoryByteStore::new();
    let raw: Vec<_> = (0..30).flat_map(|x| f64::from(x).to_le_bytes()).collect();
    let bbox = [0.0, 0.0, 30.0, 1.0];
    store.insert(
        "mem://tie.tif",
        make_tif(
            30,
            1,
            1,
            GeoTiffSample::F64,
            GeoTiffLayout::Chunky,
            &[],
            None,
            bbox,
            &raw,
        ),
    );
    let ctx = TilerContext::new(store, 1024 * 1024);
    let cog = ctx.open_cog("mem://tie.tif").await.unwrap();
    let req = ExactF64RenderRequest {
        bbox,
        dst_crs: &CrsModel::WGS84,
        native_preview: true,
        width: 11,
        height: 1,
        poly_mask: None,
        bands_1based: &[1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Float64,
        return_mask: false,
        as_raw_f64: true,
        allow_empty: false,
        ortho: &OrthoOptions::default(),
    };
    let bytes = render_exact_f64_array_with_ortho(&ctx, &cog, &req)
        .await
        .unwrap();
    assert_eq!(decode_raw_f64(&bytes)[5], 15.0);
}

#[tokio::test]
async fn exact_stack_restores_each_native_sentinel_in_slot_order() {
    let store = MemoryByteStore::new();
    let first = (1_i64 << 53) + 1;
    let second = first + 2;
    for (url, nd) in [("mem://a.tif", first), ("mem://b.tif", second)] {
        let raw: Vec<_> = [nd, first - 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        store.insert(
            url,
            make_tif(
                2,
                1,
                1,
                GeoTiffSample::I64,
                GeoTiffLayout::Chunky,
                &[],
                Some(&nd.to_string()),
                [0., 0., 2., 1.],
                &raw,
            ),
        );
    }
    let ctx = TilerContext::new(store, 1024 * 1024);
    let cogs = [
        ctx.open_cog("mem://a.tif").await.unwrap(),
        ctx.open_cog("mem://b.tif").await.unwrap(),
    ];
    let req = ExactF64RenderRequest {
        bbox: [0., 0., 2., 1.],
        dst_crs: &CrsModel::WGS84,
        native_preview: false,
        width: 2,
        height: 1,
        poly_mask: None,
        bands_1based: &[2, 1],
        resample: ResampleMode::Nearest,
        nodata_override: None,
        unscale: false,
        out_kind: SampleType::Int64,
        return_mask: false,
        as_raw_f64: false,
        allow_empty: false,
        ortho: &OrthoOptions::default(),
    };
    let style = crate::RenderStyle::MultiBand {
        bands_1based: vec![2, 1],
    };
    let npy = render_exact_stack(&ctx, &cogs, &[(1, 1), (0, 1)], req, false, &style)
        .await
        .unwrap();
    assert_eq!(
        decode_i64_le(parse_npy(&npy).1),
        [second, first - 1, first, first - 1]
    );
}

#[cfg(feature = "expr-vm")]
#[tokio::test]
async fn wide_expression_tile_uses_vm_band_order_and_one_output_plane_3232() {
    use crate::{ExprProgram, RenderStyle, TileRequest};
    use cogzilla_kernel::{ColormapName, OutputFormat};
    let tile = cogzilla_proj::TileCoord::new(8, 41, 90);
    let store = MemoryByteStore::new();
    let base = 1e12 + 0.25;
    store.insert(
        "mem://expr.tif",
        RawTiffBuilder::new(2, 2)
            .geo_bbox(3857, cogzilla_proj::tile_bounds_3857(tile).to_array())
            .bands(2)
            .nodata("-9999")
            .pixels_f64(&[
                base,
                base + 1.,
                base,
                base + 2.,
                base,
                base + 3.,
                base,
                -9999.,
            ])
            .build(),
    );
    let ctx = TilerContext::new(store, 4 * 1024 * 1024);
    let cog = ctx.open_cog("mem://expr.tif").await.unwrap();
    for format in [OutputFormat::RawF64, OutputFormat::NpyF64] {
        let req = TileRequest {
            tile,
            tile_size: 256,
            bands: RenderStyle::ExprVm {
                prog: ExprProgram::compile("b2 - b1").unwrap(),
                rescale: (0., 1.),
                colormap: ColormapName::Grayscale,
            },
            resample: ResampleMode::Nearest,
            format,
            unscale: false,
        };
        let bytes = ctx
            .render_tile_with_ortho(&cog, &req, &OrthoOptions::default())
            .await
            .unwrap();
        let pixels = 256 * 256;
        let raw = if format == OutputFormat::NpyF64 {
            let (header, raw) = parse_npy(&bytes);
            assert!(
                header.contains("<f8") && header.contains("(2, 256, 256)"),
                "{header}"
            );
            let (data, mask) = raw.split_at(pixels * 8);
            let mask = decode_raw_f64(mask);
            assert_eq!(mask.len(), pixels);
            assert_eq!(mask[0], f64::MAX);
            assert_eq!(mask[pixels - 1], f64::MIN);
            data
        } else {
            bytes.as_ref()
        };
        let values = decode_raw_f64(raw);
        assert_eq!(values.len(), pixels);
        assert_eq!([values[0], values[255], values[pixels - 256]], [1., 2., 3.]);
        assert!(values[pixels - 1].is_nan());
    }
}
