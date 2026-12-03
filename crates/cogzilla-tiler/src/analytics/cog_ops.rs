//! Shared COG metadata/STAC-item assembly, multi-COG point query, and whole-COG DEM statistics.

use std::sync::Arc;

use cogzilla_io::OpenedCog;
use cogzilla_kernel::{OutputFormat, ResampleMode};
use cogzilla_proj::CrsModel;
use cogzilla_zonal::StatsOptions;

use crate::band_stats::compute_f32_band_stats_with_context;
use crate::bbox::{
    BboxStatsRequest, render_native_preview, render_native_preview_stats_style,
    render_wgs84_bbox_stats_with_ortho,
};
use crate::block_store::CogBlockStore;
use crate::cog::BandRequest;
use crate::context::TilerContext;
use crate::error::TilerError;
use crate::geo::{
    dataset_native_crs_and_bounds_with_ortho, normalize_render_bbox, reproject_wgs84_bounds,
};
use crate::ortho::{OrthoOptions, cog_wgs84_bounds_with_ortho, resolve_cog_rpc};
use crate::statistics::compute_statistics_with_options;

/// Options for building a STAC 1.1.0 Item JSON from a COG (`GET /cog/stac`).
#[derive(Debug, Clone)]
pub struct CogStacItemOpts {
    pub id: Option<String>,
    pub collection: Option<String>,
    pub collection_url: Option<String>,
    pub asset_name: Option<String>,
    pub asset_href: Option<String>,
    pub asset_media_type: Option<String>,
    pub asset_roles: Vec<String>,
    pub extensions: Vec<String>,
    pub datetime: String,
    pub with_proj: bool,
    pub with_raster: bool,
    pub with_eo: bool,
}

/// Build a STAC 1.1.0 Item GeoJSON document describing a COG (matching TiTiler / rio-stac).
pub async fn build_cog_stac_item<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cog: &Arc<OpenedCog>,
    ortho: &OrthoOptions,
    opts: CogStacItemOpts,
) -> Result<serde_json::Value, TilerError> {
    let (_crs, native_epsg, native_bounds) =
        dataset_native_crs_and_bounds_with_ortho(tiler, cog, ortho)?;
    let full = cog.index.full_res();
    let wgs_bbox = cog_wgs84_bounds_with_ortho(tiler, cog, ortho)?;
    let [w, s, e, n] = wgs_bbox;
    let [nw, ns, ne, nn] = native_bounds;

    let item_id = opts.id.unwrap_or_else(|| {
        std::path::Path::new(&cog.uri)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cog-item")
            .to_string()
    });
    let asset_name = opts.asset_name.unwrap_or_else(|| "data".to_string());
    let asset_href = opts.asset_href.unwrap_or_else(|| cog.uri.clone());
    let media_type = match opts.asset_media_type.as_deref() {
        None | Some("auto") => "image/tiff; application=geotiff".to_string(),
        Some("cog") => "image/tiff; application=geotiff; profile=cloud-optimized".to_string(),
        Some(other) => other.to_string(),
    };

    let mut extensions: Vec<String> = Vec::new();
    let mut push_ext = |uri: &str| {
        if !extensions.iter().any(|e| e == uri) {
            extensions.push(uri.to_string());
        }
    };
    let mut props = serde_json::Map::new();
    props.insert("datetime".into(), serde_json::json!(opts.datetime));
    if opts.with_proj {
        push_ext("https://stac-extensions.github.io/projection/v2.0.0/schema.json");
        props.insert("proj:epsg".into(), serde_json::json!(native_epsg));
        props.insert("proj:shape".into(), serde_json::json!([full.height, full.width]));
        props.insert(
            "proj:transform".into(),
            serde_json::json!([
                full.pixel_to_crs.a,
                full.pixel_to_crs.b,
                full.pixel_to_crs.c,
                full.pixel_to_crs.d,
                full.pixel_to_crs.e,
                full.pixel_to_crs.f,
                0.0,
                0.0,
                1.0
            ]),
        );
        props.insert("proj:bbox".into(), serde_json::json!(native_bounds));
        props.insert(
            "proj:geometry".into(),
            serde_json::json!({
                "type": "Polygon",
                "coordinates": [[[nw, ns], [ne, ns], [ne, nn], [nw, nn], [nw, ns]]]
            }),
        );
    }

    let count = full.samples_per_pixel as usize;
    let mut asset_obj = serde_json::json!({
        "href": asset_href,
        "type": media_type,
        "roles": opts.asset_roles,
    });
    if opts.with_raster {
        push_ext("https://stac-extensions.github.io/raster/v1.1.0/schema.json");
        let sampling = if cog.index.geo_keys.raster_type == Some(2) { "point" } else { "area" };
        let stats_json =
            compute_statistics_with_options(tiler, cog, 128, None, false, None, &StatsOptions::default())
                .await
                .ok();
        let rb: Vec<serde_json::Value> = (0..count)
            .map(|i| {
                let mut b = serde_json::Map::new();
                b.insert("data_type".into(), serde_json::json!(full.sample_type.numpy_name()));
                b.insert(
                    "scale".into(),
                    serde_json::json!(cog.index.scales_f64.get(i).copied().unwrap_or(1.0)),
                );
                b.insert(
                    "offset".into(),
                    serde_json::json!(cog.index.offsets_f64.get(i).copied().unwrap_or(0.0)),
                );
                b.insert("sampling".into(), serde_json::json!(sampling));
                if let Some(nd) = cog.index.nodata_f64.or_else(|| cog.index.nodata.map(|v| v as f64)) {
                    if nd.is_nan() {
                        b.insert("nodata".into(), serde_json::json!("nan"));
                    } else {
                        b.insert("nodata".into(), serde_json::json!(nd));
                    }
                }
                if let Some(bs) = stats_json.as_ref().and_then(|s| s.get(format!("b{}", i + 1))) {
                    b.insert(
                        "statistics".into(),
                        serde_json::json!({
                            "mean": bs["mean"],
                            "minimum": bs["min"],
                            "maximum": bs["max"],
                            "stddev": bs["std"],
                            "valid_percent": bs["valid_percent"],
                        }),
                    );
                    if let Some(h) = bs.get("histogram").and_then(|h| h.as_array())
                        && h.len() == 2
                        && let (Some(counts), Some(edges)) = (h[0].as_array(), h[1].as_array())
                        && edges.len() >= 2
                    {
                        b.insert(
                            "histogram".into(),
                            serde_json::json!({
                                "count": counts.len() + 1,
                                "min": edges.first(),
                                "max": edges.last(),
                                "buckets": counts,
                            }),
                        );
                    }
                }
                serde_json::Value::Object(b)
            })
            .collect();
        asset_obj["raster:bands"] = serde_json::Value::Array(rb);
    }
    if opts.with_eo {
        push_ext("https://stac-extensions.github.io/eo/v1.1.0/schema.json");
        let eb: Vec<serde_json::Value> = (0..count)
            .map(|i| {
                let name = format!("b{}", i + 1);
                let desc = cog
                    .index
                    .band_descriptions
                    .get(i)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| name.clone());
                serde_json::json!({ "name": name, "description": desc })
            })
            .collect();
        asset_obj["eo:bands"] = serde_json::Value::Array(eb);
    }
    for ext in &opts.extensions {
        push_ext(ext);
    }
    let mut links: Vec<serde_json::Value> = Vec::new();
    if let Some(col_url) = opts.collection_url {
        links.push(serde_json::json!({
            "rel": "collection",
            "type": "application/json",
            "href": col_url,
        }));
    }
    let mut assets_map = serde_json::Map::new();
    assets_map.insert(asset_name, asset_obj);
    let mut item = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.1.0",
        "stac_extensions": extensions,
        "id": item_id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
        },
        "bbox": wgs_bbox,
        "properties": serde_json::Value::Object(props),
        "links": links,
        "assets": serde_json::Value::Object(assets_map),
    });
    if let Some(col) = opts.collection {
        item["collection"] = serde_json::json!(col);
    }
    Ok(item)
}

/// Compute whole-COG DEM/windowed-algorithm statistics over `TilerContext<S>`.
#[allow(clippy::too_many_arguments)]
pub async fn compute_cog_whole_dem_stats<S: CogBlockStore>(
    tiler: &Arc<TilerContext<S>>,
    cogs: &[Arc<OpenedCog>],
    bbox: [f64; 4],
    out_w: u32,
    out_h: u32,
    bands: &BandRequest,
    resample: ResampleMode,
    nodata: Option<f64>,
    unscale: bool,
    alg_name: &str,
    stats_opts: &StatsOptions,
    ortho: &OrthoOptions,
) -> Result<serde_json::Value, TilerError> {
    let use_rpc = resolve_cog_rpc(&cogs[0], ortho)?.is_some();
    if bands.output_bands() == 1
        && matches!(
            bands,
            BandRequest::Single { .. }
                | BandRequest::Dem { .. }
                | BandRequest::CustomExpr { .. }
                | BandRequest::Spectral { .. }
                | BandRequest::Speckle { .. }
        )
    {
        let stat = if use_rpc {
            render_wgs84_bbox_stats_with_ortho(
                tiler, cogs, bbox, out_w, out_h, None, bands, resample, nodata, unscale, alg_name,
                stats_opts, ortho,
            )
            .await?
        } else {
            let style = crate::RenderStyle::from(bands);
            let default_ortho = OrthoOptions::default();
            render_native_preview_stats_style(
                tiler,
                cogs,
                &BboxStatsRequest {
                    bbox,
                    width: out_w,
                    height: out_h,
                    poly_mask: None,
                    style: &style,
                    resample,
                    nodata_override: nodata,
                    unscale,
                    description: alg_name,
                    stats_opts,
                    ortho: &default_ortho,
                },
            )
            .await?
        };
        let mut map = serde_json::Map::new();
        map.insert("b1".into(), stat);
        return Ok(serde_json::Value::Object(map));
    }
    let raw = render_native_preview(
        tiler,
        cogs,
        bbox,
        out_w,
        out_h,
        bands,
        resample,
        OutputFormat::RawF32,
        nodata,
        None,
        None,
        true,
        unscale,
    )
    .await?;
    let n_px = (out_w as usize) * (out_h as usize);
    let nb = if n_px > 0 && raw.len() >= n_px * 4 {
        (raw.len() / (n_px * 4)).clamp(1, 16)
    } else {
        1
    };
    let mut map = serde_json::Map::new();
    for b in 0..nb {
        let start = b * n_px * 4;
        let end = (start + n_px * 4).min(raw.len());
        let plane: Vec<f32> = raw[start..end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let desc = if nb == 1 { alg_name.to_string() } else { format!("{alg_name}_b{}", b + 1) };
        map.insert(
            format!("b{}", b + 1),
            compute_f32_band_stats_with_context(tiler, &plane, &desc, stats_opts),
        );
    }
    Ok(serde_json::Value::Object(map))
}

/// Resolve CRS, WGS84 bbox, and output bbox for OGC API - Maps (`GET /cog/map`).
/// Resolved map CRS and bounding boxes: `(dst_crs, dst_epsg, used_native_crs, wgs84_bbox, out_bbox)`.
pub type ResolvedCogMapBboxes = (CrsModel, Option<u16>, bool, [f64; 4], [f64; 4]);

#[allow(clippy::too_many_arguments)]
pub fn resolve_cog_map_crs_and_bboxes<S: CogBlockStore>(
    tiler: &TilerContext<S>,
    cog: &OpenedCog,
    ortho: &OrthoOptions,
    native_crs: CrsModel,
    native_epsg: Option<u16>,
    native_bounds: [f64; 4],
    explicit_crs: Option<(CrsModel, u16)>,
    is_geotiff: bool,
    resolved_raw_bbox: Option<[f64; 4]>,
    bbox_crs: Option<&(CrsModel, u16)>,
) -> Result<ResolvedCogMapBboxes, TilerError> {
    let (dst_crs, dst_epsg, used_native_crs) = match explicit_crs {
        Some((c, e)) => (c, Some(e), native_epsg == Some(e)),
        None if is_geotiff && native_epsg.is_none() => (CrsModel::Geographic, Some(4326), false),
        None => (native_crs, native_epsg, true),
    };
    let (wgs_bbox, out_bbox) = if let Some(raw_bbox) = resolved_raw_bbox {
        let wb = crate::geo::bbox_to_wgs84(raw_bbox, bbox_crs.map(|(c, _)| c))?;
        let ob = if (dst_epsg.is_some() && bbox_crs.map(|(_, e)| *e) == dst_epsg)
            || (bbox_crs.is_none() && dst_epsg == Some(4326))
        {
            normalize_render_bbox(raw_bbox, &dst_crs)?
        } else {
            normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
        };
        (wb, ob)
    } else {
        let wb = cog_wgs84_bounds_with_ortho(tiler, cog, ortho)?;
        let ob = if !used_native_crs {
            normalize_render_bbox(reproject_wgs84_bounds(wb, &dst_crs)?, &dst_crs)?
        } else {
            native_bounds
        };
        (wb, ob)
    };
    Ok((dst_crs, dst_epsg, used_native_crs, wgs_bbox, out_bbox))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cogzilla_io::MemoryByteStore;
    use cogzilla_kernel::DemAlgorithm;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, GeoTiffWriteOptions, write_geotiff_typed_f32_chw_with_options};

    fn make_synthetic_cog(bands: usize, w: u32, h: u32) -> Vec<u8> {
        let mut raw = Vec::with_capacity(bands * (w * h) as usize * 4);
        for b in 0..bands {
            for y in 0..h {
                for x in 0..w {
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
            GeoTiffGridSpec {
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
    async fn build_cog_stac_item_assembles_proj_raster_eo_and_media_types() {
        let store = MemoryByteStore::new();
        store.insert("mem://scene_dem.tif", make_synthetic_cog(2, 16, 16));
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog = tiler.open_cog("mem://scene_dem.tif").await.unwrap();

        let item = build_cog_stac_item(
            &tiler,
            &cog,
            &OrthoOptions::default(),
            CogStacItemOpts {
                id: None,
                collection: Some("dem-col".into()),
                collection_url: Some("https://example.com/col.json".into()),
                asset_name: Some("elev".into()),
                asset_href: None,
                asset_media_type: Some("cog".into()),
                asset_roles: vec!["data".into()],
                extensions: vec!["https://example.com/custom.json".into()],
                datetime: "2026-01-01T00:00:00Z".into(),
                with_proj: true,
                with_raster: true,
                with_eo: true,
            },
        )
        .await
        .unwrap();

        assert_eq!(item["stac_version"], "1.1.0");
        assert_eq!(item["id"], "scene_dem.tif");
        assert_eq!(item["collection"], "dem-col");
        assert_eq!(item["properties"]["proj:epsg"], 4326);
        assert_eq!(item["properties"]["proj:shape"], serde_json::json!([16, 16]));
        assert_eq!(
            item["assets"]["elev"]["type"],
            "image/tiff; application=geotiff; profile=cloud-optimized"
        );
        assert_eq!(item["assets"]["elev"]["raster:bands"].as_array().unwrap().len(), 2);
        assert_eq!(item["assets"]["elev"]["eo:bands"].as_array().unwrap().len(), 2);
        assert_eq!(item["links"].as_array().unwrap().len(), 1);
        assert!(
            item["stac_extensions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e == "https://example.com/custom.json")
        );
    }

    #[tokio::test]
    async fn compute_cog_whole_dem_stats_covers_single_dem_and_multiband_paths() {
        let store = MemoryByteStore::new();
        store.insert("mem://dem.tif", make_synthetic_cog(3, 16, 16));
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog = tiler.open_cog("mem://dem.tif").await.unwrap();
        let bbox = [-10.0, 40.0, -9.0, 41.0];

        // Single-band DEM slope path
        let dem_band = BandRequest::Dem {
            band_1based: 1,
            math: None,
            algorithm: DemAlgorithm::Slope { z_factor: 1.0 },
            rescale: (0.0, 90.0),
            colormap: cogzilla_kernel::ColormapName::Grayscale,
        };
        let slope_stats = compute_cog_whole_dem_stats(
            &tiler,
            std::slice::from_ref(&cog),
            bbox,
            16,
            16,
            &dem_band,
            ResampleMode::Nearest,
            None,
            false,
            "slope",
            &StatsOptions::default(),
            &OrthoOptions::default(),
        )
        .await
        .unwrap();
        assert!(slope_stats["b1"]["valid_pixels"].as_u64().unwrap() > 0);

        // Multi-band RawF32 fallback path
        let multi = BandRequest::MultiBand { bands_1based: vec![1, 2] };
        let multi_stats = compute_cog_whole_dem_stats(
            &tiler,
            &[cog],
            bbox,
            16,
            16,
            &multi,
            ResampleMode::Nearest,
            None,
            false,
            "stack",
            &StatsOptions::default(),
            &OrthoOptions::default(),
        )
        .await
        .unwrap();
        assert!(multi_stats["b1"]["mean"].as_f64().unwrap() > 0.0);
        assert!(multi_stats["b2"]["mean"].as_f64().unwrap() > multi_stats["b1"]["mean"].as_f64().unwrap());
    }

    #[tokio::test]
    async fn resolve_cog_map_crs_and_bboxes_handles_native_explicit_and_raw_bbox() {
        let store = MemoryByteStore::new();
        store.insert("mem://map.tif", make_synthetic_cog(1, 16, 16));
        let tiler = Arc::new(TilerContext::new(store, 4 * 1024 * 1024));
        let cog = tiler.open_cog("mem://map.tif").await.unwrap();
        let native_bounds = [-10.0, 40.0, -9.0, 41.0];

        // Native CRS, no bbox override
        let (_crs, epsg, used_native, wb, ob) = resolve_cog_map_crs_and_bboxes(
            &tiler,
            &cog,
            &OrthoOptions::default(),
            CrsModel::Geographic,
            Some(4326),
            native_bounds,
            None,
            false,
            None,
            None,
        )
        .unwrap();
        assert_eq!(epsg, Some(4326));
        assert!(used_native);
        assert_eq!(ob, native_bounds);
        assert!((wb[0] - (-10.0)).abs() < 1e-6);

        // Explicit EPSG:3857 with raw WGS84 bbox
        let (_, epsg2, used_native2, wb2, ob2) = resolve_cog_map_crs_and_bboxes(
            &tiler,
            &cog,
            &OrthoOptions::default(),
            CrsModel::Geographic,
            Some(4326),
            native_bounds,
            Some((CrsModel::Epsg3857, 3857)),
            true,
            Some([-9.8, 40.2, -9.2, 40.8]),
            None,
        )
        .unwrap();
        assert_eq!(epsg2, Some(3857));
        assert!(!used_native2);
        assert!((wb2[0] - (-9.8)).abs() < 1e-6);
        assert!(ob2[0] < -1_000_000.0 && ob2[2] > ob2[0]);
    }
}
