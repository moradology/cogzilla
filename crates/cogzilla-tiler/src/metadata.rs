//! COG dataset metadata, GeoJSON feature, and structural validation builders.

use cogzilla_io::OpenedCog;
use cogzilla_proj::CrsZoomExt;
use cogzilla_raster::geojson::info_feature;
use cogzilla_tiff::PlanarConfig;

use crate::block_store::CogBlockStore;
use crate::context::TilerContext;
use crate::error::TilerError;

fn normalize_gdal_colorinterp(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "undefined" => Some("undefined"),
        "gray" | "grey" => Some("gray"),
        "palette" | "paletteindex" => Some("palette"),
        "red" => Some("red"),
        "green" => Some("green"),
        "blue" => Some("blue"),
        "alpha" => Some("alpha"),
        "hue" => Some("hue"),
        "saturation" => Some("saturation"),
        "lightness" => Some("lightness"),
        "cyan" => Some("cyan"),
        "magenta" => Some("magenta"),
        "yellow" => Some("yellow"),
        "black" => Some("black"),
        "ycbcr_y" => Some("ycbcr_y"),
        "ycbcr_cb" => Some("ycbcr_cb"),
        "ycbcr_cr" => Some("ycbcr_cr"),
        "pan" => Some("pan"),
        "coastal" => Some("coastal"),
        "rededge" => Some("rededge"),
        "nir" => Some("nir"),
        "swir" => Some("swir"),
        "mwir" => Some("mwir"),
        "lwir" => Some("lwir"),
        "tir" => Some("tir"),
        "otherir" => Some("otherir"),
        "sar_ka" => Some("sar_ka"),
        "sar_k" => Some("sar_k"),
        "sar_ku" => Some("sar_ku"),
        "sar_x" => Some("sar_x"),
        "sar_c" => Some("sar_c"),
        "sar_s" => Some("sar_s"),
        "sar_l" => Some("sar_l"),
        "sar_p" => Some("sar_p"),
        _ => None,
    }
}

fn infer_colorinterp(
    full: &cogzilla_tiff::IfdMeta,
    has_color_map: bool,
    band_color_interp: &[Option<String>],
) -> Vec<&'static str> {
    let count = full.samples_per_pixel as usize;
    let mut out: Vec<&'static str> = if has_color_map || full.photometric == 3 {
        vec!["palette"; count]
    } else {
        let alpha_idx = cogzilla_codec::alpha_channel_index(count, &full.extra_samples);
        match full.photometric {
            // RGB (2) or YCbCr (6) — accepted YCbCr IFDs are always decoded to RGB by the codec
            // (JPEG color-aware decode or ITU-R BT.601 1x1 conversion), so band order is R, G, B.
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
    };
    // #3255: an explicit GDAL_METADATA `role="colorinterp"` overrides Photometric/ExtraSamples.
    // Like GDAL's `GDALGetColorInterpretationByName`, a name it does not know means Undefined.
    for (i, slot) in out.iter_mut().enumerate() {
        if let Some(Some(raw)) = band_color_interp.get(i) {
            *slot = normalize_gdal_colorinterp(raw).unwrap_or("undefined");
        }
    }
    out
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
    nodata_exact: Option<cogzilla_raster::ScalarValue>,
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
    rpc: Option<&crate::ortho::ResolvedCogRpc>,
    warnings: Option<&mut Vec<String>>,
) -> Result<CogDatasetDesc, TilerError> {
    let full = cog.index.full_res();
    let count = full.samples_per_pixel as usize;
    let has_alpha = cogzilla_codec::alpha_channel_index(count, &full.extra_samples).is_some();
    let colorinterp = infer_colorinterp(
        full,
        cog.index.color_map.is_some(),
        &cog.index.band_color_interp,
    );
    let scales: Vec<f64> = (0..count)
        .map(|i| cog.index.scales_f64.get(i).copied().unwrap_or(1.0))
        .collect();
    let offsets: Vec<f64> = (0..count)
        .map(|i| cog.index.offsets_f64.get(i).copied().unwrap_or(0.0))
        .collect();
    let nodata_exact = cog.index.scalar_nodata();

    let geo = if !cog.index.is_georeferenced() {
        if let Some(w) = warnings {
            let msg = if cog.index.has_unusable_rpc() {
                "Dataset has no supported georeferencing (missing GeoTransform/GCPs; invalid or singular RPC coefficients)"
            } else {
                "Dataset has no georeferencing (missing GeoTransform/GCPs and RPCs)"
            };
            w.push(msg.into());
        }
        None
    } else if let Some(resolved_rpc) = rpc {
        let bounds = resolved_rpc.wgs84_bounds(full);
        let (minzoom, maxzoom) = crate::ortho::cog_tms_zoom_range_resolved(
            engine,
            cog,
            "WebMercatorQuad",
            Some(resolved_rpc),
        )?;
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
                let wgs84_bounds =
                    cog.cached_wgs84_bounds(|| crate::geo::ifd_wgs84_bounds(&crs, full));
                let (minzoom, maxzoom) =
                    crs.web_mercator_zoom_range(&full.pixel_to_crs, full.width, full.height, 1.0);

                let (std_epsg, native_bounds) = crate::geo::cog_native_epsg_and_bounds(cog);
                let (epsg, reported_bounds) = match std_epsg {
                    Some(code) => (code, native_bounds),
                    None => (4326, wgs84_bounds),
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

/// The sensor model behind a dataset's metadata, draped over `ortho.dem_url` when given.
/// Ungeoreferenced datasets have none, whatever `ortho` asks.
pub async fn resolve_metadata_rpc<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<Option<crate::ortho::ResolvedCogRpc>, TilerError> {
    if !cog.index.is_georeferenced() {
        return Ok(None);
    }
    crate::ortho::resolve_cog_rpc_with_terrain(engine, cog, ortho).await
}

/// TiTiler-compatible `/cog/info` JSON payload honouring active RPC orthorectification options.
pub async fn build_cog_info_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let rpc = resolve_metadata_rpc(engine, cog, ortho).await?;
    build_cog_info_resolved(engine, cog, rpc.as_ref())
}

/// [`build_cog_info_with_ortho`] for a sensor model from [`resolve_metadata_rpc`].
pub fn build_cog_info_resolved<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    rpc: Option<&crate::ortho::ResolvedCogRpc>,
) -> Result<serde_json::Value, TilerError> {
    let full = cog.index.full_res();
    let desc = describe_cog_dataset(engine, cog, rpc, None)?;
    let band_metadata: Vec<_> = (0..desc.count)
        .map(|i| {
            let mut m = serde_json::Map::new();
            if let Some(tags) = cog.index.band_metadata.get(i) {
                for (k, v) in tags {
                    m.insert(k.clone(), serde_json::json!(v));
                }
            }
            // GDAL keeps a `role="colorinterp"` name it does not recognise as
            // `COLOR_INTERPRETATION` band metadata (TiTiler `src.tags(bidx)`).
            if let Some(Some(raw)) = cog.index.band_color_interp.get(i)
                && normalize_gdal_colorinterp(raw).is_none()
            {
                m.insert("COLOR_INTERPRETATION".into(), serde_json::json!(raw));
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
        Some(v) => ("Nodata", Some(scalar_nodata_to_json(v, false))),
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
    if let Some(res) = cog.index.gcp_residual_px() {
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
pub async fn build_cog_info_geojson_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let rpc = resolve_metadata_rpc(engine, cog, ortho).await?;
    build_cog_info_geojson_resolved(engine, cog, rpc.as_ref())
}

/// [`build_cog_info_geojson_with_ortho`] for a sensor model from [`resolve_metadata_rpc`].
pub fn build_cog_info_geojson_resolved<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    rpc: Option<&crate::ortho::ResolvedCogRpc>,
) -> Result<serde_json::Value, TilerError> {
    let _ = engine.get_or_build_crs_arc(cog)?;
    let info = build_cog_info_resolved(engine, cog, rpc)?;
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
    Ok(info_feature([w, s, e, n], info))
}

/// TiTiler / `rio-cogeo`-compatible `/cog/validate` JSON payload.
///
/// Structural COG validation (tiling, overviews, IFD/block layout) works for any readable TIFF,
/// including ungeoreferenced and RPC-only TIFFs; missing/unsupported georeferencing is reported
/// as a warning in `COG_warnings` with `GEO` fields set to `null` rather than failing with 400.
pub async fn build_cog_validate<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    url: &str,
    strict: bool,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let full = cog.index.full_res();
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    let rpc = resolve_metadata_rpc(engine, cog, ortho).await?;
    let desc = describe_cog_dataset(engine, cog, rpc.as_ref(), Some(&mut warnings))?;

    if full.is_stripped && (full.width > 512 || full.height > 512) {
        errors
            .push("The file is not tiled (strip-organized); COGs must use tiled IFD layout".into());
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
    if cog.index.known_incompatible_edition {
        errors.push("GDAL structural metadata reports KNOWN_INCOMPATIBLE_EDITION=YES".into());
    }
    // Image directories exclude the masks attached to each level.
    for (idx, pair) in cog.index.ifd_offsets.windows(2).enumerate() {
        if pair[1] <= pair[0] {
            errors.push(format!(
                "The overview IFD offset at level {} ({}) must exceed the preceding IFD offset ({})",
                idx + 1, pair[1], pair[0]
            ));
        }
    }
    let first_block_offset = |ifd: &cogzilla_tiff::IfdMeta| -> Option<u64> {
        ifd.tile_offsets.iter().copied().find(|&o| o > 0)
    };
    // 2. Image block data must be stored after its IFD (plain GTiff writes data first, IFD at EOF).
    if let (Some(first_blk), Some(&main_ifd_off)) = (
        cog.index.ifds.first().and_then(first_block_offset),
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
        Some(v) => scalar_nodata_to_json(v, true),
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
                let factor = (full.width as f64 / ifd.width.max(1) as f64).round() as u32;
                if factor <= 1 {
                    errors.push(format!(
                        "Invalid Decimation {factor} for overview level {level}"
                    ));
                }
                factor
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

    let is_cog = errors.is_empty() && (!strict || warnings.is_empty());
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

/// Serialize a [`cogzilla_raster::ScalarValue`] nodata sentinel to JSON without losing 64-bit
/// integer precision above `2^53`, while keeping existing float JSON formatting for values
/// representable exactly in `f64` (#3304).
fn scalar_nodata_to_json(nd: cogzilla_raster::ScalarValue, nan_as_str: bool) -> serde_json::Value {
    match nd {
        cogzilla_raster::ScalarValue::I64(v)
            if cogzilla_raster::exact_i64_from_f64(v as f64) != Some(v) =>
        {
            serde_json::json!(v)
        }
        cogzilla_raster::ScalarValue::U64(v)
            if cogzilla_raster::exact_u64_from_f64(v as f64) != Some(v) =>
        {
            serde_json::json!(v)
        }
        other => {
            let v = other.as_f64();
            if v.is_nan() {
                if nan_as_str {
                    serde_json::json!("nan")
                } else {
                    serde_json::Value::Null
                }
            } else if v.is_infinite() {
                serde_json::json!(if v.is_sign_negative() { "-inf" } else { "inf" })
            } else {
                serde_json::json!(v)
            }
        }
    }
}

/// Legacy re-export for `cogzilla-api` WMS XML builders (use `cogzilla_rt::text::xml_escape`).
#[doc(hidden)]
pub use cogzilla_rt::text::xml_escape;

#[cfg(test)]
mod tests;
