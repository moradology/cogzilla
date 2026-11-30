//! [`SceneCatalog`] adapter over [`cogzilla_pgstac::PgStac`] (#861).
//!
//! Bridges pgSTAC's `geojsonsearch` / lean pixel-coverage lookup (`PgStac::items_for_pixels`),
//! arbitrary WGS84 GeoJSON geometry queries, `SearchLimits` (`scan_limit`, `items_limit`,
//! `time_limit_secs`, `exitwhenfull`, `skipcovered`), `Lookup` mode, and single-item bypass
//! (`only` for `/collections/{c}/items/{i}/...`) onto [`cogzilla_catalog::catalog::SceneCatalog`]
//! so `cogzilla-tiler`'s [`cogzilla_tiler::mosaic::MosaicReader`] can render pgSTAC searches
//! directly without duplicating mosaic compositing logic.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use cogzilla_catalog::CatalogError;
use cogzilla_catalog::catalog::{CatalogQuery, CatalogScene, SceneCatalog};
use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, PgStacError, SearchLimits};
use cogzilla_proj::mercator_to_lonlat_deg;
use cogzilla_raster::coverage::SampleGrid;
use serde_json::{Value, json};

/// [`SceneCatalog`] implementation backed by a pgSTAC search hash (or a single-item bypass).
pub struct PgStacCatalog {
    pg: Option<Arc<PgStac>>,
    search_hash: String,
    limits: SearchLimits,
    lookup: Lookup,
    geometry_wgs84: Option<Value>,
    only: Option<Arc<Vec<MosaicItem>>>,
    assets_hint: Vec<String>,
    pixel_selection: Selection,
    nodata_present: bool,
}

impl PgStacCatalog {
    /// Construct a catalog adapter bound to a registered pgSTAC `search_hash`.
    pub fn new(
        pg: Arc<PgStac>,
        search_hash: impl Into<String>,
        limits: SearchLimits,
        lookup: Lookup,
    ) -> Self {
        Self {
            pg: Some(pg),
            search_hash: search_hash.into(),
            limits,
            lookup,
            geometry_wgs84: None,
            only: None,
            assets_hint: Vec::new(),
            pixel_selection: Selection::First,
            nodata_present: false,
        }
    }

    /// Construct a single-item (or pre-resolved item list) catalog bypass for
    /// `/collections/{collection_id}/items/{item_id}/...` routes without querying Postgres.
    pub fn from_items(items: Arc<Vec<MosaicItem>>) -> Self {
        Self {
            pg: None,
            search_hash: String::new(),
            limits: SearchLimits::default(),
            lookup: Lookup::Configured,
            geometry_wgs84: None,
            only: Some(items),
            assets_hint: Vec::new(),
            pixel_selection: Selection::First,
            nodata_present: false,
        }
    }

    /// Supply an explicit WGS84 GeoJSON geometry (`Polygon`, `Point`, `FeatureCollection`, ...)
    /// instead of synthesizing a polygon from `CatalogQuery::bbox_3857`.
    pub fn with_geometry_wgs84(mut self, geom: Value) -> Self {
        self.geometry_wgs84 = Some(geom);
        self
    }

    /// Provide default asset names used as a filter hint for pgSTAC lean lookup.
    pub fn with_assets_hint(mut self, assets: Vec<String>) -> Self {
        self.assets_hint = assets;
        self
    }

    /// Record the active `pixel_selection` and whether a `nodata` override is set so
    /// [`Self::effective_limits`] enforces `exitwhenfull = false, skipcovered = false`
    /// whenever every overlapping scene must be visited.
    pub fn with_compositing_constraints(
        mut self,
        pixel_selection: Selection,
        nodata_present: bool,
    ) -> Self {
        self.pixel_selection = pixel_selection;
        self.nodata_present = nodata_present;
        self
    }

    /// Effective `SearchLimits` honouring titiler-pgstac's parity rule: non-`First`
    /// `pixel_selection` or an explicit `nodata` override disables `exitwhenfull` and
    /// `skipcovered` so no contributing scene is pruned early.
    pub fn effective_limits(&self) -> SearchLimits {
        let mut limits = self.limits;
        if self.pixel_selection != Selection::First || self.nodata_present {
            limits.exitwhenfull = false;
            limits.skipcovered = false;
        }
        limits
    }

    /// Whether pixel-coverage early-exit `SampleGrid` is permitted for this query.
    pub fn allows_coverage_grid(&self) -> bool {
        self.pixel_selection == Selection::First && !self.nodata_present
    }

    /// Resolve matching [`MosaicItem`]s directly, preserving the underlying [`PgStacError`]
    /// so HTTP callers can map pgSTAC errors (`404`/`408`/`503`) without losing fidelity.
    pub async fn query_items_pg(
        &self,
        bbox_3857: [f64; 4],
        assets: &[String],
        grid: Option<SampleGrid>,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        if let Some(ref only) = self.only {
            return Ok(Arc::clone(only));
        }
        let Some(ref pg) = self.pg else {
            return Ok(Arc::new(Vec::new()));
        };
        let geom = match &self.geometry_wgs84 {
            Some(g) => g.clone(),
            None => bbox_3857_to_wgs84_polygon(bbox_3857),
        };
        let eff_assets = if assets.is_empty() {
            self.assets_hint.as_slice()
        } else {
            assets
        };
        let eff_grid = if self.allows_coverage_grid() {
            grid
        } else {
            None
        };
        pg.items_for_pixels(
            &geom,
            &self.search_hash,
            self.effective_limits(),
            eff_assets,
            eff_grid,
            self.lookup,
        )
        .await
    }

    /// Resolve matching [`MosaicItem`]s directly (honouring `only`, `geometry_wgs84`,
    /// `effective_limits`, and `allows_coverage_grid`).
    pub async fn query_items(
        &self,
        bbox_3857: [f64; 4],
        assets: &[String],
        grid: Option<SampleGrid>,
    ) -> Result<Arc<Vec<MosaicItem>>, CatalogError> {
        self.query_items_pg(bbox_3857, assets, grid)
            .await
            .map_err(|e| CatalogError::Io(cogzilla_io::IoError::Transport(e.to_string())))
    }
}

/// Convert a [`MosaicItem`] returned by pgSTAC into a [`CatalogScene`] with asset hrefs
/// resolved relative to `item.self_href`.
pub fn mosaic_item_to_catalog_scene(item: &MosaicItem) -> CatalogScene {
    let mut assets = BTreeMap::new();
    for (name, val) in &item.assets {
        if let Some(raw_href) = val.get("href").and_then(Value::as_str) {
            let resolved = match item.self_href.as_deref() {
                Some(base) if !base.is_empty() => cogzilla_tiler::stac::resolve_href(base, raw_href),
                _ => raw_href.to_string(),
            };
            assets.insert(name.clone(), resolved);
        }
    }
    CatalogScene {
        id: Some(item.id.clone()),
        collection: item.collection.clone(),
        bbox_wgs84: item.bbox,
        assets,
    }
}

/// Convert an EPSG:3857 `[min_x, min_y, max_x, max_y]` bounding box to a closed WGS84
/// GeoJSON `Polygon` geometry.
pub fn bbox_3857_to_wgs84_polygon(bbox: [f64; 4]) -> Value {
    let (w, s) = mercator_to_lonlat_deg(bbox[0], bbox[1]);
    let (e, n) = mercator_to_lonlat_deg(bbox[2], bbox[3]);
    json!({
        "type": "Polygon",
        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
    })
}

impl SceneCatalog for PgStacCatalog {
    fn len(&self) -> usize {
        self.only.as_ref().map_or(0, |items| items.len())
    }

    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        // Synchronous path only serves pre-resolved `only` items; async callers use
        // `query_bbox_3857_async` / `query_scenes_3857_async`.
        self.only
            .as_ref()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        mosaic_item_to_catalog_scene(item)
                            .primary_href()
                            .map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn query_bbox_3857_async<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        Box::pin(async move {
            let items = self
                .query_items([min_x, min_y, max_x, max_y], &[], grid)
                .await?;
            Ok(items
                .iter()
                .filter_map(|item| {
                    mosaic_item_to_catalog_scene(item)
                        .primary_href()
                        .map(str::to_string)
                })
                .collect())
        })
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CatalogScene>, CatalogError>> + Send + 'a>> {
        Box::pin(async move {
            let items = self.query_items(q.bbox_3857, &q.assets, q.grid).await?;
            Ok(items.iter().map(mosaic_item_to_catalog_scene).collect())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_item() -> MosaicItem {
        let mut assets = BTreeMap::new();
        assets.insert("red".into(), json!({"href": "B04.tif"}));
        assets.insert("nir".into(), json!({"href": "https://example.com/B08.tif"}));
        MosaicItem {
            id: "item-1".into(),
            collection: Some("sentinel-2".into()),
            bbox: Some([-122.5, 37.7, -122.3, 37.8]),
            assets,
            self_href: Some("https://stac.example.com/items/scene/item.json".into()),
        }
    }

    #[test]
    fn single_item_bypass_resolves_relative_hrefs() {
        let cat = PgStacCatalog::from_items(Arc::new(vec![sample_item()]));
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let scenes = rt
            .block_on(cat.query_scenes_3857_async(&CatalogQuery::default()))
            .unwrap();
        assert_eq!(scenes.len(), 1);
        assert_eq!(scenes[0].id.as_deref(), Some("item-1"));
        assert_eq!(scenes[0].collection.as_deref(), Some("sentinel-2"));
        assert_eq!(
            scenes[0].assets.get("red").map(String::as_str),
            Some("https://stac.example.com/items/scene/B04.tif")
        );
        assert_eq!(
            scenes[0].assets.get("nir").map(String::as_str),
            Some("https://example.com/B08.tif")
        );
    }

    #[test]
    fn compositing_constraints_disable_early_exit() {
        let base = PgStacCatalog::from_items(Arc::new(vec![]));
        assert!(base.effective_limits().exitwhenfull);
        assert!(base.effective_limits().skipcovered);
        assert!(base.allows_coverage_grid());

        let median = PgStacCatalog::from_items(Arc::new(vec![]))
            .with_compositing_constraints(Selection::Median, false);
        assert!(!median.effective_limits().exitwhenfull);
        assert!(!median.effective_limits().skipcovered);
        assert!(!median.allows_coverage_grid());

        let with_nodata = PgStacCatalog::from_items(Arc::new(vec![]))
            .with_compositing_constraints(Selection::First, true);
        assert!(!with_nodata.effective_limits().exitwhenfull);
        assert!(!with_nodata.effective_limits().skipcovered);
        assert!(!with_nodata.allows_coverage_grid());
    }

    #[test]
    fn bbox_3857_polygon_is_closed_wgs84_ring() {
        let poly = bbox_3857_to_wgs84_polygon([0.0, 0.0, 1_000_000.0, 1_000_000.0]);
        assert_eq!(poly["type"], "Polygon");
        let ring = poly["coordinates"][0].as_array().unwrap();
        assert_eq!(ring.len(), 5);
        assert_eq!(ring[0], ring[4]);
    }
}
