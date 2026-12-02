//! TiTiler metadata, validation, WMTS capabilities, TileJSON, and map viewer builders.

use cogzilla_io::OpenedCog;
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::cog::TilerContext;
use crate::error::TilerError;

fn infer_colorinterp(full: &cogzilla_tiff::IfdMeta, has_color_map: bool) -> Vec<&'static str> {
    let count = full.samples_per_pixel as usize;
    if has_color_map || full.photometric == 3 {
        return vec!["palette"; count];
    }
    let alpha_idx = cogzilla_codec::alpha_channel_index(count, &full.extra_samples);
    match full.photometric {
        // RGB (2) or YCbCr (6)
        2 | 6 if count >= 3 => (0..count)
            .map(|i| match i {
                0 => "red",
                1 => "green",
                2 => "blue",
                _ if Some(i) == alpha_idx => "alpha",
                _ => "undefined",
            })
            .collect(),
        // MinIsWhite (0) or MinIsBlack (1)
        0 | 1 => (0..count)
            .map(|i| {
                if Some(i) == alpha_idx {
                    "alpha"
                } else if i == 0 {
                    "gray"
                } else {
                    "undefined"
                }
            })
            .collect(),
        _ => match count {
            3 => vec!["red", "green", "blue"],
            4 => vec!["red", "green", "blue", "alpha"],
            _ => vec!["gray"; count],
        },
    }
}

#[derive(Debug)]
struct CogGeoDesc {
    epsg: u16,
    reported_bounds: [f64; 4],
    wgs84_bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
}

#[derive(Debug)]
struct CogDatasetDesc {
    count: usize,
    has_alpha: bool,
    colorinterp: Vec<&'static str>,
    scales: Vec<f64>,
    offsets: Vec<f64>,
    nodata_exact: Option<f64>,
    geo: Option<CogGeoDesc>,
}

/// Canonical dataset description shared by `/cog/info` and `/cog/validate` so both
/// agree on CRS, bounds, zoom range, color interpretation, scales, offsets, and nodata.
///
/// When `warnings` is `Some`, missing/unsupported georeferencing records a warning and
/// yields `geo: None` instead of returning an error (matching `/cog/validate` semantics).
fn describe_cog_dataset<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
    warnings: Option<&mut Vec<String>>,
) -> Result<CogDatasetDesc, TilerError> {
    let full = cog.index.full_res();
    let count = full.samples_per_pixel as usize;
    let has_alpha = cogzilla_codec::alpha_channel_index(count, &full.extra_samples).is_some();
    let colorinterp = infer_colorinterp(full, cog.index.color_map.is_some());
    let scales: Vec<f64> = (0..count)
        .map(|i| cog.index.scales_f64.get(i).copied().unwrap_or(1.0))
        .collect();
    let offsets: Vec<f64> = (0..count)
        .map(|i| cog.index.offsets_f64.get(i).copied().unwrap_or(0.0))
        .collect();
    let nodata_exact = cog
        .index
        .nodata_f64
        .or_else(|| cog.index.nodata.map(|v| v as f64));

    let geo = if !cog.index.is_georeferenced {
        if let Some(w) = warnings {
            let msg = if cog.index.has_rpc {
                "Dataset has no supported georeferencing (missing GeoTransform/GCPs; RPC georeferencing is not supported)"
            } else {
                "Dataset has no georeferencing (missing GeoTransform/GCPs; RPCs are not supported)"
            };
            w.push(msg.into());
        }
        None
    } else if let Some(resolved_rpc) = crate::ortho::resolve_cog_rpc(cog, ortho)? {
        let bounds = resolved_rpc
            .model
            .wgs84_bounds(full.width, full.height, resolved_rpc.base_height);
        let (minzoom, maxzoom) = resolved_rpc.model.web_mercator_zoom_range(
            full.width,
            full.height,
            resolved_rpc.base_height,
        );
        Some(CogGeoDesc {
            epsg: 4326,
            reported_bounds: bounds,
            wgs84_bounds: bounds,
            minzoom,
            maxzoom,
        })
    } else {
        match engine.get_or_build_crs_arc(cog) {
            Ok(crs) => {
                let wgs84_bounds = cog.cached_wgs84_bounds(|| {
                    crs.wgs84_bounds(
                        &full.pixel_to_crs,
                        full.gcp_poly.as_deref(),
                        full.width,
                        full.height,
                    )
                });
                let coarsest = cog.index.ifds.last().unwrap_or(full);
                let ov_factor = (full.width as f64 / coarsest.width.max(1) as f64)
                    .max(full.height as f64 / coarsest.height.max(1) as f64);
                let (minzoom, maxzoom) = crs.web_mercator_zoom_range(
                    &full.pixel_to_crs,
                    full.width,
                    full.height,
                    ov_factor,
                );

                let gk = &cog.index.geo_keys;
                let std_proj_epsg = gk.projected_cs_type.filter(|&c| c > 0 && c != 32767);
                let is_user_defined_projected = std_proj_epsg.is_none()
                    && (gk.model_type == Some(1)
                        || gk.projected_cs_type == Some(32767)
                        || gk.proj_coord_trans.is_some());
                let epsg = if let Some(code) = std_proj_epsg {
                    code
                } else if !is_user_defined_projected
                    && let Some(code) = gk.geographic_type.filter(|&c| c > 0 && c != 32767)
                {
                    code
                } else {
                    4326
                };

                let (x00, y00) = full.pixel_to_crs_pt(0.0, 0.0);
                let (x10, y10) = full.pixel_to_crs_pt(full.width as f64, 0.0);
                let (x01, y01) = full.pixel_to_crs_pt(0.0, full.height as f64);
                let (x11, y11) = full.pixel_to_crs_pt(full.width as f64, full.height as f64);
                let native_bounds = [
                    x00.min(x10).min(x01).min(x11),
                    y00.min(y10).min(y01).min(y11),
                    x00.max(x10).max(x01).max(x11),
                    y00.max(y10).max(y01).max(y11),
                ];
                let reported_bounds = if is_user_defined_projected {
                    wgs84_bounds
                } else {
                    native_bounds
                };

                Some(CogGeoDesc {
                    epsg,
                    reported_bounds,
                    wgs84_bounds,
                    minzoom,
                    maxzoom,
                })
            }
            Err(e) => {
                if let Some(w) = warnings {
                    w.push(format!("Unsupported CRS metadata: {e}"));
                    None
                } else {
                    return Err(e);
                }
            }
        }
    };

    Ok(CogDatasetDesc {
        count,
        has_alpha,
        colorinterp,
        scales,
        offsets,
        nodata_exact,
        geo,
    })
}

/// TiTiler-compatible `/cog/info` JSON payload honouring active RPC orthorectification options.
pub fn build_cog_info_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let full = cog.index.full_res();
    let desc = describe_cog_dataset(engine, cog, ortho, None)?;
    let band_metadata: Vec<_> = (0..desc.count)
        .map(|i| {
            let mut m = serde_json::Map::new();
            if let Some(tags) = cog.index.band_metadata.get(i) {
                for (k, v) in tags {
                    m.insert(k.clone(), serde_json::json!(v));
                }
            }
            serde_json::json!([format!("b{}", i + 1), serde_json::Value::Object(m)])
        })
        .collect();
    let band_descriptions: Vec<_> = (0..desc.count)
        .map(|i| {
            let bname = format!("b{}", i + 1);
            let bdesc = cog
                .index
                .band_descriptions
                .get(i)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| bname.clone());
            serde_json::json!([bname, bdesc])
        })
        .collect();
    let overviews: Vec<u32> = cog
        .index
        .ifds
        .iter()
        .skip(1)
        .map(|ifd| (full.width as f64 / ifd.width.max(1) as f64).round() as u32)
        .collect();

    let (nodata_type, nodata_value) = match desc.nodata_exact {
        Some(v) if v.is_nan() => ("Nodata", Some(serde_json::Value::Null)),
        Some(v) if v.is_infinite() => (
            "Nodata",
            Some(serde_json::json!(if v.is_sign_negative() { "-inf" } else { "inf" })),
        ),
        Some(v) => ("Nodata", Some(serde_json::json!(v))),
        None if desc.has_alpha => ("Alpha", None),
        None if full.mask_ifd.is_some() => ("Mask", None),
        None => ("None", None),
    };

    let (bounds_val, crs_val, wgs84_val, minzoom_val, maxzoom_val) = match desc.geo {
        Some(g) => (
            serde_json::json!(g.reported_bounds),
            serde_json::json!(format!("http://www.opengis.net/def/crs/EPSG/0/{}", g.epsg)),
            serde_json::json!(g.wgs84_bounds),
            serde_json::json!(g.minzoom),
            serde_json::json!(g.maxzoom),
        ),
        None => (
            serde_json::Value::Null,
            serde_json::Value::Null,
            serde_json::Value::Null,
            serde_json::Value::Null,
            serde_json::Value::Null,
        ),
    };

    let mut info = serde_json::json!({
        "bounds": bounds_val,
        "crs": crs_val,
        "wgs84_bounds": wgs84_val,
        "minzoom": minzoom_val,
        "maxzoom": maxzoom_val,
        "band_metadata": band_metadata,
        "band_descriptions": band_descriptions,
        "dtype": full.sample_type.numpy_name(),
        "nodata_type": nodata_type,
        "colorinterp": desc.colorinterp,
        "scales": desc.scales,
        "offsets": desc.offsets,
        "driver": "GTiff",
        "count": desc.count,
        "width": full.width,
        "height": full.height,
        "overviews": overviews,
    });
    if let Some(res) = cog.index.gcp_residual_px {
        info["gcp_residual_px"] = serde_json::json!(res);
    }
    if let Some(nv) = nodata_value {
        info["nodata_value"] = nv;
    }
    if let Some(ref raw_nd) = cog.index.nodata_raw {
        info["nodata_raw"] = serde_json::json!(raw_nd);
        info["warnings"] = serde_json::json!([format!(
            "GDAL_NODATA tag {raw_nd:?} has no numeric prefix and was ignored"
        )]);
    }
    if let Some(ref pal) = cog.index.color_map {
        let nd_idx: Option<usize> = cog
            .index
            .nodata
            .filter(|v| v.is_finite() && *v >= 0.0 && v.fract() == 0.0)
            .map(|v| v as usize);
        let mut cmap = serde_json::Map::with_capacity(pal.len());
        for (i, &[r, g, b, a]) in pal.iter().enumerate() {
            let eff_a = if nd_idx == Some(i) { 0 } else { a };
            cmap.insert(i.to_string(), serde_json::json!([r, g, b, eff_a]));
        }
        info["colormap"] = serde_json::Value::Object(cmap);
    }
    Ok(info)
}

/// TiTiler-compatible `/cog/info.geojson` Feature honouring active RPC orthorectification options.
pub fn build_cog_info_geojson_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let _ = engine.get_or_build_crs_arc(cog)?;
    let info = build_cog_info_with_ortho(engine, cog, ortho)?;
    let b = info["wgs84_bounds"]
        .as_array()
        .ok_or_else(|| TilerError::BadRequest("invalid wgs84_bounds".into()))?;
    let (Some(w), Some(s), Some(e), Some(n)) = (
        b.first().and_then(|v| v.as_f64()),
        b.get(1).and_then(|v| v.as_f64()),
        b.get(2).and_then(|v| v.as_f64()),
        b.get(3).and_then(|v| v.as_f64()),
    ) else {
        return Err(TilerError::BadRequest(
            "dataset has non-finite wgs84 bounds".into(),
        ));
    };
    Ok(serde_json::json!({
        "type": "Feature",
        "bbox": [w, s, e, n],
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
        },
        "properties": info,
    }))
}

/// TiTiler / `rio-cogeo`-compatible `/cog/validate` JSON payload.
///
/// Structural COG validation (tiling, overviews, IFD/block layout) works for any readable TIFF,
/// including ungeoreferenced and RPC-only TIFFs; missing/unsupported georeferencing is reported
/// as a warning in `COG_warnings` with `GEO` fields set to `null` rather than failing with 400.
pub fn build_cog_validate<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    url: &str,
    strict: bool,
) -> Result<serde_json::Value, TilerError> {
    let full = cog.index.full_res();
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let desc = describe_cog_dataset(
        engine,
        cog,
        &crate::ortho::OrthoOptions::default(),
        Some(&mut warnings),
    )?;

    if full.is_stripped && (full.width > 512 || full.height > 512) {
        errors.push(
            "The file is not tiled (strip-organized); COGs must use tiled IFD layout".into(),
        );
    }
    if (full.width > 512 || full.height > 512) && cog.index.ifds.len() <= 1 {
        warnings.push(
            "The file is greater than 512x512 pixels, it is recommended to include internal overviews"
                .into(),
        );
    }
    for (idx, ifd) in cog.index.ifds.iter().enumerate().skip(1) {
        if ifd.is_stripped && (ifd.width > 512 || ifd.height > 512) {
            errors.push(format!("Overview IFD {idx} is not tiled"));
        }
    }
    // rio-cogeo COG header & block-offset layout checks:
    // 1. Main IFD must sit near the front of the file (< 300 bytes) so a single initial range read
    //    can parse the header without extra round-trips.
    if cog.index.main_ifd_offset >= 300 {
        errors.push(format!(
            "The offset of the main IFD should be < 300. It is {} instead",
            cog.index.main_ifd_offset
        ));
    }
    let first_block_offset = |ifd: &cogzilla_tiff::IfdMeta| -> Option<u64> {
        ifd.tile_offsets.iter().copied().find(|&o| o > 0)
    };
    // 2. Image block data must be stored after its IFD (plain GTiff writes data first, IFD at EOF).
    if let (Some(first_blk), Some(&main_ifd_off)) = (
        first_block_offset(&cog.index.ifds[0]),
        cog.index.ifd_offsets.first(),
    ) && first_blk < main_ifd_off
    {
        errors.push(format!(
            "The offset of the first block of the image should be after its IFD (block offset {first_blk} < IFD offset {main_ifd_off})"
        ));
    }
    for (idx, ifd) in cog.index.ifds.iter().enumerate().skip(1) {
        if let (Some(first_blk), Some(&ifd_off)) =
            (first_block_offset(ifd), cog.index.ifd_offsets.get(idx))
            && first_blk < ifd_off
        {
            errors.push(format!(
                "The offset of the first block of overview of index {idx} should be after its IFD (block offset {first_blk} < IFD offset {ifd_off})"
            ));
        }
    }
    // 3. Coarser overviews must be stored before finer levels.
    if cog.index.ifds.len() > 1 {
        if let (Some(main_off), Some(ov1_off)) = (
            first_block_offset(&cog.index.ifds[0]),
            first_block_offset(&cog.index.ifds[1]),
        ) && main_off < ov1_off
        {
            errors.push(
                "The offset of the first block of the main resolution image should be after the one of the overview of index 1"
                    .into(),
            );
        }
        for idx in 1..(cog.index.ifds.len() - 1) {
            if let (Some(finer_off), Some(coarser_off)) = (
                first_block_offset(&cog.index.ifds[idx]),
                first_block_offset(&cog.index.ifds[idx + 1]),
            ) && finer_off < coarser_off
            {
                errors.push(format!(
                    "The offset of the first block of overview of index {idx} should be after the one of the overview of index {}",
                    idx + 1
                ));
            }
        }
    }

    if let Some(ref raw_nd) = cog.index.nodata_raw {
        warnings.push(format!(
            "GDAL_NODATA tag {raw_nd:?} has no numeric prefix and was ignored"
        ));
    }

    let is_cog = errors.is_empty() && (!strict || warnings.is_empty());

    let compression = match full.compression {
        cogzilla_tiff::Compression::None => None,
        cogzilla_tiff::Compression::Lzw => Some("LZW"),
        cogzilla_tiff::Compression::Jpeg => Some("JPEG"),
        cogzilla_tiff::Compression::Deflate => Some("DEFLATE"),
        cogzilla_tiff::Compression::PackBits => Some("PACKBITS"),
        cogzilla_tiff::Compression::Zstd => Some("ZSTD"),
        cogzilla_tiff::Compression::Webp => Some("WEBP"),
        cogzilla_tiff::Compression::Jxl => Some("JXL"),
        cogzilla_tiff::Compression::Lerc => Some("LERC"),
        cogzilla_tiff::Compression::LercDeflate => Some("LERC_DEFLATE"),
        cogzilla_tiff::Compression::LercZstd => Some("LERC_ZSTD"),
    };
    let color_space = cogzilla_tiff::photometric_name(full.photometric);
    let interleave = match full.planar_config {
        PlanarConfig::Chunky => "pixel",
        PlanarConfig::Planar => "band",
    };
    let nodata_json = match desc.nodata_exact {
        Some(v) if v.is_nan() => serde_json::json!("nan"),
        Some(v) if v.is_infinite() => {
            serde_json::json!(if v.is_sign_negative() { "-inf" } else { "inf" })
        }
        Some(v) => serde_json::json!(v),
        None => serde_json::Value::Null,
    };

    let geo_json = if let Some(g) = desc.geo {
        let (res_x, res_y) = full.pixel_resolution();
        serde_json::json!({
            "CRS": format!("EPSG:{}", g.epsg),
            "BoundingBox": g.reported_bounds,
            "Origin": [full.pixel_to_crs.c, full.pixel_to_crs.f],
            "Resolution": [res_x, res_y],
            "MinZoom": g.minzoom,
            "MaxZoom": g.maxzoom,
        })
    } else {
        serde_json::json!({
            "CRS": null,
            "BoundingBox": null,
            "Origin": null,
            "Resolution": null,
            "MinZoom": null,
            "MaxZoom": null,
        })
    };

    let ifds: Vec<serde_json::Value> = cog
        .index
        .ifds
        .iter()
        .enumerate()
        .map(|(level, ifd)| {
            let decimation = if level == 0 {
                0
            } else {
                (full.width as f64 / ifd.width.max(1) as f64).round() as u32
            };
            serde_json::json!({
                "Level": level,
                "Width": ifd.width,
                "Height": ifd.height,
                "Blocksize": [ifd.tile_width, ifd.tile_height],
                "Decimation": decimation,
            })
        })
        .collect();

    Ok(serde_json::json!({
        "Path": url,
        "Driver": "GTiff",
        "COG": is_cog,
        "Compression": compression,
        "ColorSpace": color_space,
        "COG_errors": errors,
        "COG_warnings": warnings,
        "Profile": {
            "Bands": desc.count,
            "Width": full.width,
            "Height": full.height,
            "Tiled": !full.is_stripped,
            "Dtype": full.sample_type.numpy_name(),
            "Interleave": interleave,
            "AlphaBand": desc.has_alpha,
            "InternalMask": full.mask_ifd.is_some(),
            "Nodata": nodata_json,
            "ColorInterp": desc.colorinterp,
            "ColorMap": cog.index.color_map.is_some(),
            "Scales": desc.scales,
            "Offsets": desc.offsets,
        },
        "GEO": geo_json,
        "Tags": {},
        "IFD": ifds,
    }))
}

/// Escape XML text and attribute special characters.
pub use cogzilla_raster::text::xml_escape;

/// Interactive MapLibre HTML viewer (`/cog/{tms}/map.html`), matching TiTiler's built-in viewer.
pub fn build_map_html(tilejson_url: &str) -> String {
    // Escape `</` so an untrusted query string can never break out of the inline `<script>` tag.
    let safe_url_js = serde_json::to_string(tilejson_url)
        .unwrap_or_else(|_| "\"\"".to_string())
        .replace("</", "<\\/");
    format!(
        r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>cogzilla Map Viewer</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet" integrity="sha384-MinO0mNliZ3vwppuPOUnGa+iq619pfMhLVUXfC4LHwSCvF9H+6P/KO4Q7qBOYV5V" crossorigin="anonymous" />
  <script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js" integrity="sha384-SYKAG6cglRMN0RVvhNeBY0r3FYKNOJtznwA0v7B5Vp9tr31xAHsZC0DqkQ/pZDmj" crossorigin="anonymous"></script>
  <style>body {{ margin: 0; padding: 0; }} #map {{ position: absolute; top: 0; bottom: 0; width: 100%; }}</style>
</head>
<body>
  <div id="map"></div>
  <script>
    fetch({safe_url_js}).then(r => r.json()).then(tj => {{
      const map = new maplibregl.Map({{
        container: 'map',
        style: {{
          version: 8,
          sources: {{
            osm: {{ type: 'raster', tiles: ['https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png'], tileSize: 256 }},
            cog: {{ type: 'raster', tiles: tj.tiles, tileSize: 256, bounds: tj.bounds }}
          }},
          layers: [
            {{ id: 'osm', type: 'raster', source: 'osm' }},
            {{ id: 'cog', type: 'raster', source: 'cog' }}
          ]
        }},
        center: [tj.center[0], tj.center[1]],
        zoom: tj.center[2]
      }});
      map.fitBounds([[tj.bounds[0], tj.bounds[1]], [tj.bounds[2], tj.bounds[3]]], {{ padding: 40 }});
    }});
  </script>
</body>
</html>"#
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cogzilla_io::{MemoryByteStore, OpenedCog};
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::{
        Affine2D, BlockLayout, ByteOrder, CogIndex, Compression, GeoKeys, IfdMeta, PlanarConfig,
        Predictor,
    };

    use super::*;

    fn synthetic_cog(id: u64, is_georeferenced: bool, geo_keys: GeoKeys) -> OpenedCog {
        let pixel_to_crs = Affine2D::from_gdal([0.0, 1.0, 0.0, 16.0, 0.0, -1.0]);
        let ifd = IfdMeta {
            width: 16,
            height: 16,
            tile_width: 16,
            tile_height: 16,
            tiles_across: 1,
            tiles_down: 1,
            samples_per_pixel: 1,
            sample_type: SampleType::Uint8,
            planar_config: PlanarConfig::Chunky,
            compression: Compression::None,
            predictor: Predictor::None,
            photometric: 1,
            extra_samples: vec![],
            is_stripped: false,
            layout: BlockLayout {
                tile_width: 16,
                tile_height: 16,
                sample_type: SampleType::Uint8,
                samples_per_pixel: 1,
                planar_config: PlanarConfig::Chunky,
                compression: Compression::None,
                predictor: Predictor::None,
                byte_order: ByteOrder::Little,
                photometric: 1,
                extra_samples: vec![],
                jpeg_tables: None,
                is_stripped: false,
            },
            tile_offsets: vec![256].into_boxed_slice(),
            tile_byte_counts: vec![256].into_boxed_slice(),
            jpeg_tables: None,
            pixel_to_crs,
            crs_to_pixel: pixel_to_crs.invert().unwrap(),
            gcp_poly: None,
            mask_ifd: None,
        };
        let index = CogIndex {
            byte_order: ByteOrder::Little,
            is_bigtiff: false,
            main_ifd_offset: 8,
            ifd_offsets: vec![8],
            geo_keys,
            nodata: None,
            nodata_f64: None,
            nodata_i64: None,
            nodata_u64: None,
            nodata_raw: None,
            color_map: None,
            scales: vec![1.0],
            offsets: vec![0.0],
            scales_f64: vec![1.0],
            offsets_f64: vec![0.0],
            band_descriptions: vec!["b1".into()],
            band_metadata: vec![],
            is_georeferenced,
            has_geo_transform: is_georeferenced,
            has_rpc: false,
            rpc: None,
            gcp_residual_px: None,
            ifds: vec![ifd].into(),
        };
        OpenedCog::from_index(id, "mem://meta_test.tif", index)
    }

    #[test]
    fn ungeoreferenced_cog_metadata_outcomes_are_explicit() {
        let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
        let cog = synthetic_cog(9001, false, GeoKeys::default());
        let ortho = crate::ortho::OrthoOptions::default();

        // /cog/info returns explicit nulls for geo fields (never silent EPSG:4326 / world bounds).
        let info = build_cog_info_with_ortho(&ctx, &cog, &ortho).expect("info json");
        assert!(info["crs"].is_null(), "expected null crs, got {}", info["crs"]);
        assert!(info["bounds"].is_null(), "expected null bounds, got {}", info["bounds"]);
        assert!(
            info["wgs84_bounds"].is_null(),
            "expected null wgs84_bounds, got {}",
            info["wgs84_bounds"]
        );
        assert!(info["minzoom"].is_null());
        assert!(info["maxzoom"].is_null());

        // /cog/info.geojson must return an explicit BadRequest error rather than fabricating bounds.
        let geojson_err = build_cog_info_geojson_with_ortho(&ctx, &cog, &ortho)
            .expect_err("ungeoreferenced cog geojson must fail");
        assert!(
            matches!(geojson_err, TilerError::BadRequest(_)),
            "expected BadRequest, got {geojson_err:?}"
        );

        // /cog/validate returns null GEO fields and records a warning.
        let val = build_cog_validate(&ctx, &cog, "mem://meta_test.tif", false).expect("validate");
        assert!(val["GEO"]["CRS"].is_null());
        assert!(val["GEO"]["BoundingBox"].is_null());
        let warnings = val["COG_warnings"].as_array().expect("warnings array");
        assert!(
            warnings.iter().any(|w| w.as_str().is_some_and(|s| s.contains("no georeferencing"))),
            "expected missing-georeferencing warning, got {warnings:?}"
        );
    }

    #[test]
    fn unsupported_crs_cog_metadata_outcomes_are_explicit() {
        let ctx = Arc::new(TilerContext::new(MemoryByteStore::new(), 1024 * 1024));
        let cog = synthetic_cog(
            9002,
            true,
            GeoKeys {
                model_type: Some(1),
                projected_cs_type: Some(65000),
                ..GeoKeys::default()
            },
        );
        let ortho = crate::ortho::OrthoOptions::default();

        // /cog/info and /cog/info.geojson must return explicit Proj errors (never silent EPSG:4326).
        let info_err = build_cog_info_with_ortho(&ctx, &cog, &ortho)
            .expect_err("unsupported EPSG must fail /cog/info");
        assert!(
            matches!(info_err, TilerError::Proj(_)),
            "expected TilerError::Proj, got {info_err:?}"
        );
        let geojson_err = build_cog_info_geojson_with_ortho(&ctx, &cog, &ortho)
            .expect_err("unsupported EPSG must fail /cog/info.geojson");
        assert!(
            matches!(geojson_err, TilerError::Proj(_)),
            "expected TilerError::Proj, got {geojson_err:?}"
        );

        // /cog/validate reports null GEO fields and an explicit Unsupported CRS warning.
        let val = build_cog_validate(&ctx, &cog, "mem://meta_test.tif", false).expect("validate");
        assert!(val["GEO"]["CRS"].is_null());
        assert!(val["GEO"]["BoundingBox"].is_null());
        let warnings = val["COG_warnings"].as_array().expect("warnings array");
        assert!(
            warnings.iter().any(|w| w.as_str().is_some_and(|s| s.contains("Unsupported CRS"))),
            "expected Unsupported CRS warning, got {warnings:?}"
        );
    }
}
