//! End-to-end HTTP specification tests for #786:
//! compressed (DEFLATE/ZSTD + Predictor 2/3) & tiled COG writer, native dtypes across routes,
//! HTTP gzip/brotli skip for already-compressed TIFFs, and query validation.

use crate::common;
use std::path::Path;

use common::{
    StrippedGeoTiffSpec, TempDir, get, get_hdrs, post_json_raw, test_engine, write_stripped_geotiff,
};

use cogzilla_raster::SampleType;
use cogzilla_tiff::{Compression, Predictor, parse_cog};
use hyper::StatusCode;
use serde_json::json;

/// Write a tiny Zarr v2 geographic store (`lat` / `lon` 1D coords + 2D `val` array).
fn write_zarr_v2_geo_store(
    dir: &Path,
    dtype_str: &str,
    width: usize,
    height: usize,
    bbox: [f64; 4],
    raw: &[u8],
) {
    let write_arr = |name: &str,
                     shape: serde_json::Value,
                     dtype: &str,
                     dims: serde_json::Value,
                     chunk: &str,
                     data: &[u8]| {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join(".zarray"),
            json!({
                "zarr_format": 2, "shape": shape, "chunks": shape, "dtype": dtype,
                "compressor": null, "fill_value": null, "order": "C", "filters": null
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            d.join(".zattrs"),
            json!({ "_ARRAY_DIMENSIONS": dims }).to_string(),
        )
        .unwrap();
        std::fs::write(d.join(chunk), data).unwrap();
    };
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    std::fs::write(dir.join(".zattrs"), "{}").unwrap();
    let (sx, sy) = (
        (bbox[2] - bbox[0]) / width as f64,
        (bbox[3] - bbox[1]) / height as f64,
    );
    let lats: Vec<u8> = (0..height)
        .flat_map(|r| (bbox[3] - (r as f64 + 0.5) * sy).to_le_bytes())
        .collect();
    let lons: Vec<u8> = (0..width)
        .flat_map(|c| (bbox[0] + (c as f64 + 0.5) * sx).to_le_bytes())
        .collect();
    write_arr("lat", json!([height]), "<f8", json!(["lat"]), "0", &lats);
    write_arr("lon", json!([width]), "<f8", json!(["lon"]), "0", &lons);
    write_arr(
        "val",
        json!([height, width]),
        dtype_str,
        json!(["lat", "lon"]),
        "0.0",
        raw,
    );
}

/// Assert strictly ascending IFD tag order for Classic (`42`) or BigTIFF (`43`) bytes.
fn assert_ifd_tags_strictly_ascending(bytes: &[u8]) {
    assert!(bytes.len() >= 16);
    assert_eq!(&bytes[0..2], b"II");
    let ver = u16::from_le_bytes([bytes[2], bytes[3]]);
    let mut ifd_off = if ver == 43 {
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize
    } else {
        assert_eq!(ver, 42);
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize
    };
    let mut guard = 0;
    while ifd_off != 0 && guard < 32 {
        guard += 1;
        let (cnt, start, stride) = if ver == 43 {
            let c = u64::from_le_bytes(bytes[ifd_off..ifd_off + 8].try_into().unwrap()) as usize;
            (c, ifd_off + 8, 20usize)
        } else {
            let c = u16::from_le_bytes([bytes[ifd_off], bytes[ifd_off + 1]]) as usize;
            (c, ifd_off + 2, 12usize)
        };
        let mut prev_tag: Option<u16> = None;
        for i in 0..cnt {
            let at = start + i * stride;
            let tag = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            if let Some(p) = prev_tag {
                assert!(tag > p, "IFD tags not strictly ascending: {p} -> {tag}");
            }
            prev_tag = Some(tag);
        }
        let next_pos = start + cnt * stride;
        ifd_off = if ver == 43 {
            u64::from_le_bytes(bytes[next_pos..next_pos + 8].try_into().unwrap()) as usize
        } else {
            u32::from_le_bytes(bytes[next_pos..next_pos + 4].try_into().unwrap()) as usize
        };
    }
}

/// Decode tile `(0, 0)` of band 0 of a GeoTIFF response back via `cogzilla-codec`.
fn decode_first_block_values(bytes: &[u8]) -> (cogzilla_tiff::CogIndex, Vec<f64>) {
    let idx = parse_cog(bytes).expect("parse emitted GeoTIFF");
    let ifd = idx.full_res();
    let (off, cnt) = ifd
        .tile_byte_range(0, 0, 0)
        .expect("first block byte range");
    let start = off as usize;
    let slice = &bytes[start..start + cnt as usize];
    let tile_h = ifd.block_height(0);
    let decoded = cogzilla_codec::decode_tile_rows_exact_unmasked(slice, &ifd.layout, None, tile_h)
        .expect("decode block via cogzilla-codec");
    let n = (ifd.tile_width as usize) * (tile_h as usize);
    let vals: Vec<f64> = (0..n).map(|i| decoded.bands[0].data.get_f64(i)).collect();
    (idx, vals)
}

#[tokio::test]
async fn cog_stac_mosaicjson_preserve_default_and_support_compressed_tiled_overviews() {
    let tmp = TempDir::new("786_cog_stac_mosaic");
    let bbox = [-122.5, 37.5, -122.0, 38.0];
    let (w, h) = (256u32, 256u32);

    // Int16 smooth ramp dataset -> great Predictor 2 + DEFLATE/ZSTD ratio.
    let ramp = |offset: i16| -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).flat_map(move |x| (((x + y * 2) as i16) - offset).to_le_bytes()))
            .collect()
    };
    let (cog_i16, cog_i16_b) = (tmp.join("ramp_i16.tif"), tmp.join("ramp_i16_b.tif"));
    let i16_spec = StrippedGeoTiffSpec {
        width: w,
        height: h,
        bbox,
        epsg: 4326,
        bits_per_sample: 16,
        sample_format: 2,
    };
    write_stripped_geotiff(&cog_i16, &i16_spec, &ramp(100));
    write_stripped_geotiff(&cog_i16_b, &i16_spec, &ramp(90));

    let stac_path = tmp.join("item.json");
    std::fs::write(&stac_path, json!({
        "type": "Feature", "stac_version": "1.0.0", "id": "test-item", "bbox": bbox,
        "geometry": { "type": "Polygon", "coordinates": [[[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]], [bbox[0], bbox[1]]]] },
        "properties": { "datetime": "2024-01-01T00:00:00Z" },
        "assets": { "band1": { "href": cog_i16.display().to_string(), "type": "image/tiff; application=geotiff" } }
    }).to_string()).unwrap();

    let quadkey = cogzilla_catalog::catalog::tile_to_quadkey(10, 163, 395);
    let mj_path = tmp.join("mosaic.json");
    std::fs::write(
        &mj_path,
        json!({
            "mosaicjson": "0.0.3", "minzoom": 8, "maxzoom": 12, "bounds": bbox,
            "tiles": { quadkey: [cog_i16.display().to_string(), cog_i16_b.display().to_string()] },
            "quadkey_zoom": 10
        })
        .to_string(),
    )
    .unwrap();

    let engine = test_engine();
    let (u_i16, u_stac, u_mj) = (
        cog_i16.display().to_string(),
        stac_path.display().to_string(),
        mj_path.display().to_string(),
    );

    // 1. Default unparameterized /cog/preview.tif emits Classic uncompressed single-strip Int16.
    let r = get(&engine, &format!("/cog/preview/128x128.tif?url={u_i16}")).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.content_type().unwrap().contains("image/tiff"));
    assert_eq!(&r.body[..4], b"II*\0");
    assert_ifd_tags_strictly_ascending(&r.body);
    let idx_def = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_def.full_res().compression,
            idx_def.full_res().is_stripped,
            idx_def.full_res().sample_type
        ),
        (Compression::None, true, SampleType::Int16)
    );

    // 2. DEFLATE + smart Predictor 2 + tiled + overviews on /cog/preview, plus HTTP gzip skip.
    let r = get_hdrs(&engine, &format!("/cog/preview/256x256.tif?url={u_i16}&tiff_compression=deflate&tiff_tiled=true&tiff_tile_size=128&tiff_overviews=true"), &[("accept-encoding", "gzip, br")]).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(
        r.header("content-encoding").is_none(),
        "already-compressed TIFF must skip HTTP gzip/br middleware"
    );
    assert_ifd_tags_strictly_ascending(&r.body);
    let (idx_comp, vals_comp) = decode_first_block_values(&r.body);
    assert_eq!(
        (
            idx_comp.full_res().compression,
            idx_comp.full_res().predictor,
            idx_comp.full_res().is_stripped,
            idx_comp.full_res().tile_width,
            idx_comp.full_res().sample_type
        ),
        (
            Compression::Deflate,
            Predictor::HorizontalInt,
            false,
            128,
            SampleType::Int16
        )
    );
    assert!(
        idx_comp.ifds.len() >= 2,
        "expected overviews when 256x256 > 128"
    );
    assert_eq!(vals_comp[0], -100.0);

    // 3. ZSTD + explicit Predictor 1 + styled RGBA on /stac/tiles.
    let r = get_hdrs(&engine, &format!("/stac/tiles/WebMercatorQuad/10/163/395.tif?url={u_stac}&assets=band1&rescale=-100,400&tiff_compression=zstd&tiff_predictor=1&tiff_tiled=true&tiff_tile_size=64"), &[("accept-encoding", "br")]).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.header("content-encoding").is_none());
    assert_ifd_tags_strictly_ascending(&r.body);
    let idx_stac = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_stac.full_res().compression,
            idx_stac.full_res().predictor,
            idx_stac.full_res().is_stripped,
            idx_stac.full_res().tile_width,
            idx_stac.full_res().sample_type
        ),
        (
            Compression::Zstd,
            Predictor::None,
            false,
            64,
            SampleType::Uint8
        )
    );

    // 4. Unstyled /stac/tiles preserves Int16 + ZSTD + Predictor 2.
    let r = get(&engine, &format!("/stac/tiles/WebMercatorQuad/10/163/395.tif?url={u_stac}&assets=band1&tiff_compression=zstd")).await;
    assert_eq!(r.status, StatusCode::OK);
    let idx_stac_i16 = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_stac_i16.full_res().compression,
            idx_stac_i16.full_res().predictor,
            idx_stac_i16.full_res().sample_type
        ),
        (
            Compression::Zstd,
            Predictor::HorizontalInt,
            SampleType::Int16
        )
    );

    // 5. /mosaicjson/bbox/...tif?pixel_selection=stdev emits SampleType::Float64 + Predictor 3!
    let r = get_hdrs(&engine, &format!("/mosaicjson/bbox/-122.4,37.6,-122.1,37.9/64x64.tif?url={u_mj}&pixel_selection=stdev&tiff_compression=deflate"), &[("accept-encoding", "gzip")]).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.header("content-encoding").is_none());
    let (idx_mj, vals_mj) = decode_first_block_values(&r.body);
    assert_eq!(
        (
            idx_mj.full_res().sample_type,
            idx_mj.full_res().compression,
            idx_mj.full_res().predictor
        ),
        (
            SampleType::Float64,
            Compression::Deflate,
            Predictor::FloatingPoint
        )
    );
    assert!(vals_mj.iter().any(|&v| v.is_finite() && v > 1.0));

    // 6. Dynamic /mosaic/tiles/...tif?pixel_selection=stdev also emits Float64 + ZSTD.
    let r = get(&engine, &format!("/mosaic/tiles/WebMercatorQuad/10/163/395.tif?url={}&url={}&pixel_selection=stdev&tiff_compression=zstd", cog_i16.display(), cog_i16_b.display())).await;
    assert_eq!(r.status, StatusCode::OK);
    let idx_dyn = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_dyn.full_res().sample_type,
            idx_dyn.full_res().compression,
            idx_dyn.full_res().predictor
        ),
        (
            SampleType::Float64,
            Compression::Zstd,
            Predictor::FloatingPoint
        )
    );

    // 7. Invalid tiff_* params yield 422 (FastAPI query validation) on /cog, /stac, /mosaicjson.
    for bad in [
        format!("/cog/preview/32x32.tif?url={u_i16}&tiff_compression=lzw"),
        format!("/cog/preview/32x32.tif?url={u_i16}&tiff_tile_size=100"),
        format!("/cog/preview/32x32.tif?url={u_i16}&tiff_predictor=9"),
        format!("/stac/preview/32x32.tif?url={u_stac}&assets=band1&tiff_tiled=maybe"),
        format!(
            "/mosaicjson/bbox/-122.4,37.6,-122.1,37.9/32x32.tif?url={u_mj}&tiff_overviews=nope"
        ),
    ] {
        assert_eq!(
            get(&engine, &bad).await.status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "expected 422 for {bad}"
        );
    }
}

#[tokio::test]
async fn zarr_tif_preserves_native_dtypes_and_supports_compressed_tiled_cog() {
    let tmp = TempDir::new("786_zarr_tif");
    let bbox = [-122.5, 37.5, -122.0, 38.0];
    let (w, h) = (64usize, 64usize);

    let i16_raw: Vec<u8> = (0..h)
        .flat_map(|r| (0..w).flat_map(move |c| (((r * 3 + c) as i16) - 50).to_le_bytes()))
        .collect();
    let f64_raw: Vec<u8> = (0..h)
        .flat_map(|r| {
            (0..w).flat_map(move |c| (1000.125 + (r * w + c) as f64 * 0.25).to_le_bytes())
        })
        .collect();
    let (z_i16, z_f64) = (tmp.join("i16.zarr"), tmp.join("f64.zarr"));
    write_zarr_v2_geo_store(&z_i16, "<i2", w, h, bbox, &i16_raw);
    write_zarr_v2_geo_store(&z_f64, "<f8", w, h, bbox, &f64_raw);

    let engine = test_engine();
    let (u_i16, u_f64) = (z_i16.display().to_string(), z_f64.display().to_string());

    // 1. Default unparameterized /zarr/tiles/...tif preserves Int16 + Classic uncompressed strip.
    let r = get(
        &engine,
        &format!("/zarr/tiles/WebMercatorQuad/10/163/395.tif?url={u_i16}&variable=val"),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(&r.body[..4], b"II*\0");
    assert_ifd_tags_strictly_ascending(&r.body);
    let idx_def = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_def.full_res().sample_type,
            idx_def.full_res().compression
        ),
        (SampleType::Int16, Compression::None)
    );

    // 2. ZSTD + tiled 128x128 + Predictor 2 on /zarr/tiles/...tif, skipping gzip middleware.
    let r = get_hdrs(&engine, &format!("/zarr/tiles/WebMercatorQuad/10/163/395.tif?url={u_i16}&variable=val&tiff_compression=zstd&tiff_tiled=true&tiff_tile_size=128"), &[("accept-encoding", "gzip, br")]).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.header("content-encoding").is_none());
    assert_ifd_tags_strictly_ascending(&r.body);
    let (idx_z, vals_z) = decode_first_block_values(&r.body);
    assert_eq!(
        (
            idx_z.full_res().sample_type,
            idx_z.full_res().compression,
            idx_z.full_res().predictor,
            idx_z.full_res().is_stripped,
            idx_z.full_res().tile_width
        ),
        (
            SampleType::Int16,
            Compression::Zstd,
            Predictor::HorizontalInt,
            false,
            128
        )
    );
    assert!(vals_z.iter().any(|&v| (-50.0..=300.0).contains(&v)));

    // 3. /zarr/preview/64x64.tif on Float64 store preserves Float64 + DEFLATE Predictor 3.
    let r = get(
        &engine,
        &format!("/zarr/preview/64x64.tif?url={u_f64}&variable=val&tiff_compression=deflate"),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    let (idx_f64, vals_f64) = decode_first_block_values(&r.body);
    assert_eq!(
        (
            idx_f64.full_res().sample_type,
            idx_f64.full_res().compression,
            idx_f64.full_res().predictor
        ),
        (
            SampleType::Float64,
            Compression::Deflate,
            Predictor::FloatingPoint
        )
    );
    assert!(vals_f64[0] >= 1000.0);

    // 4. Styled /zarr/tiles/...tif?rescale=-50,250&colormap_name=viridis&tiff_compression=deflate -> Uint8 RGBA DEFLATE.
    let r = get(&engine, &format!("/zarr/tiles/WebMercatorQuad/10/163/395.tif?url={u_i16}&variable=val&rescale=-50,250&colormap_name=viridis&tiff_compression=deflate")).await;
    assert_eq!(r.status, StatusCode::OK);
    let idx_rgba = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_rgba.full_res().sample_type,
            idx_rgba.full_res().compression,
            idx_rgba.full_res().predictor
        ),
        (
            SampleType::Uint8,
            Compression::Deflate,
            Predictor::HorizontalInt
        )
    );

    // 5. POST /zarr/feature.tif preserves Int16 + compression.
    let feature = json!({
        "type": "Feature", "properties": {},
        "geometry": { "type": "Polygon", "coordinates": [[[-122.4, 37.6], [-122.1, 37.6], [-122.1, 37.9], [-122.4, 37.9], [-122.4, 37.6]]] }
    });
    let r = post_json_raw(
        &engine,
        &format!("/zarr/feature/32x32.tif?url={u_i16}&variable=val&tiff_compression=zstd"),
        &feature,
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    let idx_feat = parse_cog(&r.body).unwrap();
    assert_eq!(
        (
            idx_feat.full_res().sample_type,
            idx_feat.full_res().compression
        ),
        (SampleType::Int16, Compression::Zstd)
    );

    // 6. Invalid tiff_* parameters return 422 on /zarr (consistent with /cog, #1215).
    assert_eq!(
        get(
            &engine,
            &format!("/zarr/preview/32x32.tif?url={u_i16}&variable=val&tiff_compression=lzw")
        )
        .await
        .status,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}
