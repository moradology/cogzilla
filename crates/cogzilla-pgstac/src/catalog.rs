//! Spatial catalog of the ordered results of a pgSTAC search.

use std::sync::Arc;

use cogzilla_catalog::{
    CatalogLookup, CatalogQuery, CatalogScene, InMemoryCatalog, SceneCatalog, SceneEntry,
    SceneUris, wgs84_bbox_to_3857,
};

use crate::{MosaicItem, PgStacError};

/// A single-asset snapshot of pgSTAC search results, indexed for synchronous and
/// asynchronous bounding-box queries without further database access. Search order
/// determines scene priority. Construct a fresh snapshot to see database changes.
#[derive(Debug)]
pub struct PgStacSearchCatalog {
    index: InMemoryCatalog,
    scene_count: usize,
}

impl PgStacSearchCatalog {
    /// Index the named asset in search order. Items lacking that asset are skipped.
    /// An item contributing an asset must have bounds and pass its remote-href policy.
    pub fn from_items(items: &[MosaicItem], asset: &str) -> Result<Self, PgStacError> {
        let mut entries = Vec::new();
        let mut scene_count = 0usize;
        for item in items {
            if let Some(href) = item.asset_href(asset) {
                item.check_asset_href_remote_policy(&href)?;
                let bbox = item
                    .bbox
                    .filter(|b| b.iter().all(|v| v.is_finite()) && b[1] <= b[3])
                    .ok_or_else(|| {
                        PgStacError::Shape(format!(
                            "missing or invalid bounds for item {:?}",
                            item.id
                        ))
                    })?;
                let uri = href.into_owned();
                scene_count += 1;
                if bbox[0] > bbox[2] {
                    // Dateline-crossing bbox: split into east and west hemispheres so
                    // queries near Greenwich do not false-match.
                    for hemi in [
                        [bbox[0], bbox[1], 180.0, bbox[3]],
                        [-180.0, bbox[1], bbox[2], bbox[3]],
                    ] {
                        entries.push(SceneEntry {
                            uri: uri.clone(),
                            bbox_3857: wgs84_bbox_to_3857(hemi),
                            priority: 0,
                        });
                    }
                } else {
                    entries.push(SceneEntry {
                        uri,
                        bbox_3857: wgs84_bbox_to_3857(bbox),
                        // The index's stable sort preserves search order among equal priorities.
                        priority: 0,
                    });
                }
            }
        }
        Ok(Self {
            index: InMemoryCatalog::new(entries),
            scene_count,
        })
    }
}

impl PgStacSearchCatalog {
    fn query_dedup_uris(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<Arc<str>> {
        let mut hits = self.index.query_bbox_3857_uris(min_x, min_y, max_x, max_y);
        if hits.len() > 1 {
            if hits.len() <= 16 {
                let mut write = 1usize;
                for read in 1..hits.len() {
                    let dup = hits[..write]
                        .iter()
                        .any(|u| u.as_ref() == hits[read].as_ref());
                    if !dup {
                        if write != read {
                            hits.swap(write, read);
                        }
                        write += 1;
                    }
                }
                hits.truncate(write);
            } else {
                let mut seen = std::collections::HashSet::with_capacity(hits.len());
                hits.retain(|uri| seen.insert(Arc::clone(uri)));
            }
        }
        hits
    }
}

impl SceneCatalog for PgStacSearchCatalog {
    fn query_bbox_3857(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<String> {
        self.query_dedup_uris(min_x, min_y, max_x, max_y)
            .into_iter()
            .map(|u| u.as_ref().to_owned())
            .collect()
    }

    fn query_bbox_3857_uris(
        &self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Vec<Arc<str>> {
        self.query_dedup_uris(min_x, min_y, max_x, max_y)
    }

    fn lookup_bbox_3857<'a>(
        &'a self,
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        _grid: Option<cogzilla_catalog::SampleGrid>,
    ) -> CatalogLookup<'a, Vec<Arc<str>>> {
        CatalogLookup::ok(self.query_dedup_uris(min_x, min_y, max_x, max_y))
    }

    fn lookup_scenes_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<CatalogScene>> {
        if q.filter.is_some() || !q.collections.is_empty() {
            return CatalogLookup::err(cogzilla_catalog::CatalogError::BadRequest(
                "catalog backend does not support CQL2 / collection filtering".into(),
            ));
        }
        if let Some(ref dt) = q.datetime {
            if let Err(e) = cogzilla_catalog::DatetimeRange::parse(dt) {
                return CatalogLookup::err(e);
            }
            return CatalogLookup::err(cogzilla_catalog::CatalogError::BadRequest(
                "temporal datetime filtering (datetime_a / datetime_b) is not supported by this catalog (use STAC FeatureCollection, GeoParquet, or pgSTAC)"
                    .into(),
            ));
        }
        let [min_x, min_y, max_x, max_y] = q.bbox_3857;
        let mut uris = self.query_dedup_uris(min_x, min_y, max_x, max_y);
        if let Some(limit) = q.scan_limit {
            uris.truncate(limit);
        }
        CatalogLookup::ok(
            uris.into_iter()
                .map(|u| CatalogScene::from_single_uri(u.as_ref().to_owned()))
                .collect(),
        )
    }

    fn lookup_scene_uris_3857<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> CatalogLookup<'a, Vec<SceneUris>> {
        if q.filter.is_some() || !q.collections.is_empty() {
            return CatalogLookup::err(cogzilla_catalog::CatalogError::BadRequest(
                "catalog backend does not support CQL2 / collection filtering".into(),
            ));
        }
        if let Some(ref dt) = q.datetime {
            if let Err(e) = cogzilla_catalog::DatetimeRange::parse(dt) {
                return CatalogLookup::err(e);
            }
            return CatalogLookup::err(cogzilla_catalog::CatalogError::BadRequest(
                "temporal datetime filtering (datetime_a / datetime_b) is not supported by this catalog (use STAC FeatureCollection, GeoParquet, or pgSTAC)"
                    .into(),
            ));
        }
        let [min_x, min_y, max_x, max_y] = q.bbox_3857;
        let mut uris = self.query_dedup_uris(min_x, min_y, max_x, max_y);
        if let Some(limit) = q.scan_limit {
            uris.truncate(limit);
        }
        CatalogLookup::ok(uris.into_iter().map(SceneUris::Single).collect())
    }

    fn bounds_wgs84(&self) -> Option<[f64; 4]> {
        self.index.bounds_wgs84()
    }

    fn len(&self) -> usize {
        self.scene_count
    }

    fn cache_generation(&self) -> u64 {
        self.index.cache_generation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn indexes_resolved_assets_in_search_order_and_rejects_local_children() {
        let item = |href: &str| MosaicItem {
            id: "scene".into(),
            collection: None,
            bbox: Some([0., 0., 1., 1.]),
            assets: [("red".into(), json!({"href": href}))].into(),
            self_href: Some("https://example.org/items/scene.json".into()),
        };
        let catalog =
            PgStacSearchCatalog::from_items(&[item("b.tif"), item("a.tif")], "red").unwrap();
        assert_eq!(
            catalog.query_bbox_3857(1., 1., 2., 2.),
            [
                "https://example.org/items/b.tif",
                "https://example.org/items/a.tif",
            ]
        );
        assert!(catalog.query_bbox_3857(-10., -10., -1., -1.).is_empty());
        assert!(matches!(
            PgStacSearchCatalog::from_items(&[item("file:///private/a")], "red"),
            Err(PgStacError::ForbiddenLocalAsset(_))
        ));

        let antimeridian = MosaicItem {
            id: "fiji".into(),
            collection: None,
            bbox: Some([170., -10., -170., 10.]),
            assets: [(
                "red".into(),
                json!({"href": "https://example.org/fiji.tif"}),
            )]
            .into(),
            self_href: None,
        };
        let split = PgStacSearchCatalog::from_items(&[antimeridian], "red").unwrap();
        assert_eq!(split.len(), 1);
        // Greenwich (0 lon) must not false-match a dateline-crossing scene.
        assert!(
            split
                .query_bbox_3857(-1000., -1000., 1000., 1000.)
                .is_empty()
        );
        // Full-world query must return the scene once, not twice.
        assert_eq!(
            split.query_bbox_3857(-20_037_508., -1_000_000., 20_037_508., 1_000_000.),
            ["https://example.org/fiji.tif"]
        );
    }
}
