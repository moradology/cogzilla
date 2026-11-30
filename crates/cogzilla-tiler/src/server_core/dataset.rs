//! Reusable generic HTTP endpoint helpers parameterized over [`DatasetReader`] (#861).
//!
//! Any dataset protocol (`CogReader`, `MultiCogReader`, `ZarrReader`, `StacReader`,
//! `StacMultiEpochReader`, `MosaicReader`, `MosaicDiffReader`) can serve standard TiTiler
//! endpoints (`tile`, `bbox`, `preview`, `point`, `statistics`, `tilejson`, `bounds`, `info`,
//! `WMTSCapabilities.xml`) through these adapters without duplicating per-router boilerplate.

use cogzilla_proj::CrsModel;
use crate::{
    DatasetReader, DatasetStatsOpts, EncodedOutput, PointOpts, RenderPlan,
};
use cogzilla_tms::{GeoBox, TmsDef};
use serde_json::{Value, json};

use crate::error::TilerError;
use crate::metadata::build_wmts_capabilities;

/// Serve a single tile `(z, x, y)` in `tms` from any [`DatasetReader`].
pub async fn serve_dataset_tile<R: DatasetReader>(
    reader: &R,
    tms: &TmsDef,
    z: u8,
    x: u32,
    y: u32,
    tile_size: u32,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let dim = tile_size.clamp(1, 4096);
    let geobox = GeoBox::from_tms_tile(tms, z, x, y, Some(dim)).map_err(TilerError::from)?;
    reader.render(&geobox, plan).await
}

/// Serve a bounding-box crop in `crs` from any [`DatasetReader`].
pub async fn serve_dataset_bbox<R: DatasetReader>(
    reader: &R,
    bbox: [f64; 4],
    crs: CrsModel,
    width: u32,
    height: u32,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let w = width.clamp(1, 4096);
    let h = height.clamp(1, 4096);
    let geobox = GeoBox::from_bbox(bbox, crs, w, h).map_err(TilerError::from)?;
    reader.render(&geobox, plan).await
}

/// Serve a downsampled WGS84 preview image bounded by `max_size` from any [`DatasetReader`].
pub async fn serve_dataset_preview<R: DatasetReader>(
    reader: &R,
    max_size: u32,
    plan: &RenderPlan,
) -> Result<EncodedOutput, TilerError> {
    let info = reader.info();
    let cap = max_size.clamp(1, 4096);
    let src_w = info.width.max(1);
    let src_h = info.height.max(1);
    let (w, h) = if src_w >= src_h {
        let w = cap.min(src_w);
        let h = ((f64::from(src_h) * f64::from(w) / f64::from(src_w)).round() as u32).clamp(1, cap);
        (w, h)
    } else {
        let h = cap.min(src_h);
        let w = ((f64::from(src_w) * f64::from(h) / f64::from(src_h)).round() as u32).clamp(1, cap);
        (w, h)
    };
    let geobox = GeoBox::from_bbox(info.bounds_wgs84, CrsModel::Geographic, w, h)
        .map_err(TilerError::from)?;
    reader.render(&geobox, plan).await
}

/// Sample a WGS84 `(lon, lat)` point from any [`DatasetReader`] and format TiTiler JSON.
pub async fn serve_dataset_point<R: DatasetReader>(
    reader: &R,
    lon: f64,
    lat: f64,
    opts: &PointOpts,
) -> Result<Value, TilerError> {
    let res = reader.point(lon, lat, opts).await?;
    Ok(json!({
        "coordinates": res.coordinates,
        "values": res.values,
        "band_names": res.band_names,
    }))
}

/// Compute per-band summary statistics from any [`DatasetReader`] and serialize as JSON.
pub async fn serve_dataset_statistics<R: DatasetReader>(
    reader: &R,
    opts: &DatasetStatsOpts,
) -> Result<Value, TilerError> {
    let stats = reader.statistics(opts).await?;
    let mut map = serde_json::Map::with_capacity(stats.bands.len());
    for (k, v) in stats.bands {
        map.insert(k, v.to_json());
    }
    Ok(Value::Object(map))
}

/// Build a TileJSON 2.2.0 response from [`DatasetReader::info`].
pub fn serve_dataset_tilejson<R: DatasetReader>(
    reader: &R,
    tile_url: String,
    minzoom: Option<u8>,
    maxzoom: Option<u8>,
) -> Value {
    let info = reader.info();
    let [w, s, e, n] = info.bounds_wgs84;
    let minz = minzoom.unwrap_or(info.minzoom);
    let maxz = maxzoom.unwrap_or(info.maxzoom).max(minz);
    let cx = (w + e) * 0.5;
    let cy = (s + n) * 0.5;
    json!({
        "tilejson": "2.2.0",
        "version": "1.0.0",
        "scheme": "xyz",
        "tiles": [tile_url],
        "minzoom": minz,
        "maxzoom": maxz,
        "bounds": [w, s, e, n],
        "center": [cx, cy, minz],
    })
}

/// Build a TiTiler `/bounds` JSON response from [`DatasetReader::info`].
pub fn serve_dataset_bounds<R: DatasetReader>(reader: &R) -> Value {
    let info = reader.info();
    json!({
        "bounds": info.bounds_wgs84,
        "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
    })
}

/// Build a TiTiler `/info` JSON response from [`DatasetReader::info`].
pub fn serve_dataset_info<R: DatasetReader>(reader: &R) -> Value {
    let info = reader.info();
    let band_metadata: Vec<Value> = (1..=info.band_count)
        .map(|b| json!([format!("b{b}"), {}]))
        .collect();
    let band_descriptions: Vec<Value> = (1..=info.band_count)
        .map(|b| {
            let desc = info
                .band_descriptions
                .get((b - 1) as usize)
                .cloned()
                .unwrap_or_default();
            json!([format!("b{b}"), desc])
        })
        .collect();
    json!({
        "bounds": info.bounds_wgs84,
        "crs": "http://www.opengis.net/def/crs/EPSG/0/4326",
        "band_metadata": band_metadata,
        "band_descriptions": band_descriptions,
        "dtype": format!("{:?}", info.sample_type).to_lowercase(),
        "nodata_value": info.nodata,
        "width": info.width,
        "height": info.height,
        "count": info.band_count,
        "minzoom": info.minzoom,
        "maxzoom": info.maxzoom,
    })
}

/// Build an OGC `WMTSCapabilities.xml` document from [`DatasetReader::info`].
#[allow(clippy::too_many_arguments)]
pub fn serve_dataset_wmts<R: DatasetReader>(
    reader: &R,
    host: &str,
    prefix: &str,
    tms_id: &str,
    layer_title: &str,
    tile_format: &str,
    tile_scale: u32,
    tile_query: &str,
    capabilities_query: &str,
    use_epsg: bool,
) -> String {
    serve_dataset_wmts_with_zooms(
        reader,
        host,
        prefix,
        tms_id,
        layer_title,
        None,
        None,
        tile_format,
        tile_scale,
        tile_query,
        capabilities_query,
        use_epsg,
    )
}

/// Build an OGC `WMTSCapabilities.xml` document from [`DatasetReader::info`] with optional zoom overrides.
#[allow(clippy::too_many_arguments)]
pub fn serve_dataset_wmts_with_zooms<R: DatasetReader>(
    reader: &R,
    host: &str,
    prefix: &str,
    tms_id: &str,
    layer_title: &str,
    minzoom: Option<u8>,
    maxzoom: Option<u8>,
    tile_format: &str,
    tile_scale: u32,
    tile_query: &str,
    capabilities_query: &str,
    use_epsg: bool,
) -> String {
    let info = reader.info();
    build_wmts_capabilities(
        host,
        prefix,
        tms_id,
        layer_title,
        info.bounds_wgs84,
        minzoom.unwrap_or(info.minzoom),
        maxzoom.unwrap_or(info.maxzoom),
        tile_format,
        tile_scale,
        tile_query,
        capabilities_query,
        use_epsg,
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use cogzilla_raster::SampleType;
    use crate::{
        BandMeta, DatasetInfo, DatasetStatistics, PointResult, RasterBuffer, RasterMask,
        RasterPlanes, RasterStorage, ReadOpts, TilerError,
    };

    struct MockReader;

    impl DatasetReader for MockReader {
        fn info(&self) -> DatasetInfo {
            DatasetInfo {
                bounds_wgs84: [-122.5, 37.7, -122.3, 37.8],
                minzoom: 8,
                maxzoom: 14,
                width: 1024,
                height: 512,
                band_count: 1,
                sample_type: SampleType::Float32,
                nodata: Some(-9999.0),
                band_descriptions: vec!["elevation".into()],
            }
        }

        async fn read(&self, geobox: &GeoBox, _opts: &ReadOpts) -> Result<RasterBuffer, TilerError> {
            let n = (geobox.width as usize) * (geobox.height as usize);
            let plane = vec![42.0f32; n];
            Ok(RasterBuffer {
                geobox: geobox.clone(),
                storage: RasterStorage::ContiguousChw {
                    bands: 1,
                    data: RasterPlanes::from_f32_planes(&[plane.as_slice()]),
                },
                mask: RasterMask::AllValid,
                band_meta: vec![BandMeta {
                    name: "elevation".into(),
                    source_sample_type: SampleType::Float32,
                    nodata: Some(-9999.0),
                    ..Default::default()
                }],
            })
        }

        async fn render(
            &self,
            geobox: &GeoBox,
            plan: &RenderPlan,
        ) -> Result<EncodedOutput, TilerError> {
            crate::reader::render_via_read(self, geobox, plan).await
        }

        async fn point(
            &self,
            lon: f64,
            lat: f64,
            _opts: &PointOpts,
        ) -> Result<PointResult, TilerError> {
            Ok(PointResult {
                coordinates: [lon, lat],
                values: vec![Some(42.0)],
                band_names: vec!["elevation".into()],
            })
        }

        async fn statistics(&self, _opts: &DatasetStatsOpts) -> Result<DatasetStatistics, TilerError> {
            Ok(DatasetStatistics::new())
        }
    }

    #[test]
    fn generic_metadata_and_render_helpers_work() {
        let reader = MockReader;
        let bounds = serve_dataset_bounds(&reader);
        assert_eq!(bounds["bounds"], json!([-122.5, 37.7, -122.3, 37.8]));

        let info = serve_dataset_info(&reader);
        assert_eq!(info["count"], 1);
        assert_eq!(info["width"], 1024);
        assert_eq!(info["band_descriptions"][0][1], "elevation");

        let tj = serve_dataset_tilejson(&reader, "http://host/tiles/{z}/{x}/{y}".into(), None, None);
        assert_eq!(tj["minzoom"], 8);
        assert_eq!(tj["maxzoom"], 14);

        let wmts = serve_dataset_wmts(
            &reader,
            "http://host",
            "cog",
            "WebMercatorQuad",
            "dem",
            "png",
            1,
            "",
            "",
            false,
        );
        assert!(wmts.contains("<Capabilities"));
        assert!(wmts.contains("WebMercatorQuad"));

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let pt = rt
            .block_on(serve_dataset_point(&reader, -122.4, 37.75, &PointOpts::default()))
            .unwrap();
        assert_eq!(pt["values"], json!([42.0]));

        let stats = rt
            .block_on(serve_dataset_statistics(&reader, &DatasetStatsOpts::default()))
            .unwrap();
        assert!(stats.is_object());

        let tms = cogzilla_tms::lookup_tms("WebMercatorQuad").unwrap();
        let plan = RenderPlan::new(
            crate::RenderStyle::SingleBand {
                band_1based: 1,
                rescale: (0.0, 100.0),
                colormap: cogzilla_kernel::ColormapName::Grayscale,
            },
            crate::TilerOutputFormat::Raster(cogzilla_kernel::OutputFormat::Png),
        );
        let tile = rt
            .block_on(serve_dataset_tile(&reader, tms, 10, 163, 395, 64, &plan))
            .unwrap();
        assert!(!tile.bytes.is_empty());

        let bbox = rt
            .block_on(serve_dataset_bbox(
                &reader,
                [-122.5, 37.7, -122.3, 37.8],
                CrsModel::Geographic,
                32,
                16,
                &plan,
            ))
            .unwrap();
        assert!(!bbox.bytes.is_empty());

        let preview = rt
            .block_on(serve_dataset_preview(&reader, 64, &plan))
            .unwrap();
        assert!(!preview.bytes.is_empty());
    }
}
