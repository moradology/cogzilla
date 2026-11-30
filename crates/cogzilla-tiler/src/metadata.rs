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
    let color_space = match full.photometric {
        0 => "MinIsWhite",
        1 => "MinIsBlack",
        2 => "RGB",
        3 => "Palette",
        5 => "CMYK",
        6 => "YCbCr",
        _ => "Unknown",
    };
    let interleave = match full.planar_config {
        PlanarConfig::Chunky => "pixel",
        PlanarConfig::Planar => "band",
    };
    let nodata_json = match desc.nodata_exact {
        Some(v) if v.is_nan() => serde_json::json!("nan"),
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

/// Build an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document for `/cog`, `/stac`, or `/mosaicjson`
/// advertising a single TileMatrixSet.
#[allow(clippy::too_many_arguments)]
pub fn build_wmts_capabilities(
    host: &str,
    family: &str,
    tms: &str,
    title: &str,
    bounds: [f64; 4],
    minzoom: u8,
    maxzoom: u8,
    tile_format: &str,
    tile_scale: u32,
    tile_query: &str,
    capabilities_query: &str,
    use_epsg: bool,
) -> String {
    build_wmts_capabilities_multi(
        host,
        family,
        &[(tms, minzoom, maxzoom)],
        Some(tms),
        title,
        bounds,
        tile_format,
        tile_scale,
        tile_query,
        capabilities_query,
        use_epsg,
    )
}

/// Build an OGC WMTS 1.0.0 `WMTSCapabilities.xml` document advertising one or more TileMatrixSets.
/// When `explicit_tms` is `None` (root `/{family}/WMTSCapabilities.xml`), advertises a `<Layer>`
/// and `<TileMatrixSet>` for every entry in `tms_entries` (all 13 supported TMSs).
#[allow(clippy::too_many_arguments)]
pub fn build_wmts_capabilities_multi(
    host: &str,
    family: &str,
    tms_entries: &[(&str, u8, u8)],
    explicit_tms: Option<&str>,
    title: &str,
    bounds: [f64; 4],
    tile_format: &str,
    tile_scale: u32,
    tile_query: &str,
    capabilities_query: &str,
    use_epsg: bool,
) -> String {
    let origin = cogzilla_tms::normalize_http_origin(host);
    let scale_str = if tile_scale > 1 {
        format!("@{tile_scale}x")
    } else {
        String::new()
    };
    let media_type = cogzilla_tms::wmts_media_type(tile_format);
    let q_tile = if tile_query.is_empty() {
        String::new()
    } else {
        format!("?{tile_query}")
    };
    let q_cap = if capabilities_query.is_empty() {
        String::new()
    } else {
        format!("?{capabilities_query}")
    };
    let capabilities_url = if let Some(tms) = explicit_tms {
        format!("{origin}/{family}/{tms}/WMTSCapabilities.xml{q_cap}")
    } else {
        format!("{origin}/{family}/WMTSCapabilities.xml{q_cap}")
    };
    let tile_base = if let Some(tms) = explicit_tms {
        format!("{origin}/{family}/tiles/{tms}")
    } else {
        format!("{origin}/{family}/tiles")
    };
    let multi = explicit_tms.is_none() && tms_entries.len() > 1;

    let layer_titles: Vec<String> = tms_entries
        .iter()
        .map(|&(tms, _, _)| {
            if multi {
                format!("{title}_{tms}")
            } else {
                title.to_string()
            }
        })
        .collect();
    let layers: Vec<cogzilla_tms::WmtsLayerSpec<'_>> = tms_entries
        .iter()
        .zip(&layer_titles)
        .map(|(&(tms, minzoom, maxzoom), layer_title)| cogzilla_tms::WmtsLayerSpec {
            title: layer_title.as_str(),
            identifier: if multi { tms } else { "cogeo" },
            style_id: "default",
            style_title: None,
            bounds,
            tms_id: tms,
            minzoom,
            maxzoom,
            media_type,
            tile_template: format!(
                "{origin}/{family}/tiles/{tms}/{{TileMatrix}}/{{TileCol}}/{{TileRow}}{scale_str}.{tile_format}{q_tile}"
            ),
        })
        .collect();

    cogzilla_tms::build_wmts_capabilities_xml(&cogzilla_tms::WmtsCapabilitiesSpec {
        service_title: title,
        capabilities_url: &capabilities_url,
        tile_base_url: &tile_base,
        tile_scale,
        use_epsg,
        layers: &layers,
    })
}

/// TiTiler-compatible TileJSON 3.0.0 (`/cog/{tms}/tilejson.json`) honouring RPC orthorectification.
pub fn build_tilejson_with_ortho<S: CogBlockStore>(
    engine: &TilerContext<S>,
    cog: &OpenedCog,
    host: &str,
    tms: &str,
    raw_query: &str,
    ortho: &crate::ortho::OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let _ = engine.get_or_build_crs_arc(cog)?;
    let full = cog.index.full_res();
    let bounds = if let Some(resolved) = crate::ortho::resolve_cog_rpc(cog, ortho)? {
        resolved.model.wgs84_bounds(full.width, full.height, resolved.base_height)
    } else {
        engine.cached_wgs84_bounds(cog)?
    };
    let (minzoom, maxzoom) = crate::ortho::cog_tms_zoom_range_with_ortho(engine, cog, tms, ortho)?;
    let origin = cogzilla_tms::normalize_http_origin(host);
    let tile_url = if raw_query.is_empty() {
        format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}")
    } else {
        format!("{origin}/cog/tiles/{tms}/{{z}}/{{x}}/{{y}}?{raw_query}")
    };
    let count = full.samples_per_pixel as usize;
    let band_descriptions: Vec<_> = (0..count)
        .map(|i| {
            let bname = format!("b{}", i + 1);
            let desc = cog
                .index
                .band_descriptions
                .get(i)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| bname.clone());
            serde_json::json!([bname, desc])
        })
        .collect();
    let mut tj = cogzilla_tms::build_tilejson_3(&cogzilla_tms::TileJsonSpec {
        name: Some(&cog.uri),
        version: "1.0.0",
        tiles: vec![tile_url],
        minzoom: i64::from(minzoom),
        maxzoom: i64::from(maxzoom),
        bounds,
    });
    if let Some(obj) = tj.as_object_mut() {
        obj.insert("raster_layers".into(), serde_json::json!({}));
        obj.insert("band_descriptions".into(), serde_json::json!(band_descriptions));
        obj.insert("data_type".into(), serde_json::json!(full.sample_type.numpy_name()));
    }
    Ok(tj)
}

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
  <link href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css" rel="stylesheet" />
  <script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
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
