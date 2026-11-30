//! [`SceneCatalog`] adapter over [`cogzilla_pgstac::PgStac`] (#861).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use cogzilla_catalog::CatalogError;
use cogzilla_catalog::catalog::{CatalogQuery, CatalogScene, SceneCatalog};
use cogzilla_catalog::pixel_selection::Selection;
use cogzilla_pgstac::{Lookup, MosaicItem, PgStac, PgStacError, SearchLimits};
use cogzilla_raster::coverage::SampleGrid;
use cogzilla_tiler::pgstac_ops::{bbox_3857_to_wgs84_polygon, mosaic_item_assets_to_catalog_scene};
use serde_json::Value;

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
    pub fn new(pg: Arc<PgStac>, search_hash: impl Into<String>, limits: SearchLimits, lookup: Lookup) -> Self {
        Self {
            pg: Some(pg), search_hash: search_hash.into(), limits, lookup,
            geometry_wgs84: None, only: None, assets_hint: Vec::new(),
            pixel_selection: Selection::First, nodata_present: false,
        }
    }

    pub fn from_items(items: Arc<Vec<MosaicItem>>) -> Self {
        Self {
            pg: None, search_hash: String::new(), limits: SearchLimits::default(), lookup: Lookup::Configured,
            geometry_wgs84: None, only: Some(items), assets_hint: Vec::new(),
            pixel_selection: Selection::First, nodata_present: false,
        }
    }

    pub fn with_geometry_wgs84(mut self, geom: Value) -> Self { self.geometry_wgs84 = Some(geom); self }
    pub fn with_assets_hint(mut self, assets: Vec<String>) -> Self { self.assets_hint = assets; self }
    #[allow(dead_code)]
    pub fn with_compositing_constraints(mut self, pixel_selection: Selection, nodata_present: bool) -> Self {
        (self.pixel_selection, self.nodata_present) = (pixel_selection, nodata_present);
        self
    }

    pub fn effective_limits(&self) -> SearchLimits {
        let mut limits = self.limits;
        if self.pixel_selection != Selection::First || self.nodata_present {
            (limits.exitwhenfull, limits.skipcovered) = (false, false);
        }
        limits
    }

    pub fn allows_coverage_grid(&self) -> bool {
        self.pixel_selection == Selection::First && !self.nodata_present
    }

    pub async fn query_items_pg(
        &self, bbox_3857: [f64; 4], assets: &[String], grid: Option<SampleGrid>,
    ) -> Result<Arc<Vec<MosaicItem>>, PgStacError> {
        if let Some(ref only) = self.only { return Ok(Arc::clone(only)); }
        let Some(ref pg) = self.pg else { return Ok(Arc::new(Vec::new())); };
        let geom = self.geometry_wgs84.clone().unwrap_or_else(|| bbox_3857_to_wgs84_polygon(bbox_3857));
        let eff_assets = if assets.is_empty() { self.assets_hint.as_slice() } else { assets };
        let eff_grid = self.allows_coverage_grid().then_some(grid).flatten();
        pg.items_for_pixels(&geom, &self.search_hash, self.effective_limits(), eff_assets, eff_grid, self.lookup).await
    }

    pub async fn query_items(
        &self, bbox_3857: [f64; 4], assets: &[String], grid: Option<SampleGrid>,
    ) -> Result<Arc<Vec<MosaicItem>>, CatalogError> {
        self.query_items_pg(bbox_3857, assets, grid).await
            .map_err(|e| CatalogError::Io(cogzilla_io::IoError::Transport(e.to_string())))
    }
}

pub fn mosaic_item_to_catalog_scene(item: &MosaicItem) -> CatalogScene {
    mosaic_item_assets_to_catalog_scene(&item.id, item.collection.as_deref(), item.bbox, &item.assets, item.self_href.as_deref())
}

impl SceneCatalog for PgStacCatalog {
    fn len(&self) -> usize { self.only.as_ref().map_or(0, |items| items.len()) }

    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        self.only.as_ref().map(|items| {
            items.iter().filter_map(|i| mosaic_item_to_catalog_scene(i).primary_href().map(str::to_string)).collect()
        }).unwrap_or_default()
    }

    fn query_bbox_3857_async<'a>(
        &'a self, min_x: f64, min_y: f64, max_x: f64, max_y: f64, grid: Option<SampleGrid>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, CatalogError>> + Send + 'a>> {
        Box::pin(async move {
            let items = self.query_items([min_x, min_y, max_x, max_y], &[], grid).await?;
            Ok(items.iter().filter_map(|i| mosaic_item_to_catalog_scene(i).primary_href().map(str::to_string)).collect())
        })
    }

    fn query_scenes_3857_async<'a>(
        &'a self, q: &'a CatalogQuery,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<CatalogScene>, CatalogError>> + Send + 'a>> {
        Box::pin(async move {
            let items = self.query_items(q.bbox_3857, &q.assets, q.grid).await?;
            Ok(items.iter().map(mosaic_item_to_catalog_scene).collect())
        })
    }
}
