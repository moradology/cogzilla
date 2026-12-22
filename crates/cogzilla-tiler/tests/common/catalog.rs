//! `SceneCatalog` whose scenes are selected by an exact datetime tag.

use std::collections::BTreeMap;
use std::pin::Pin;

use cogzilla_catalog::{CatalogError, CatalogQuery, CatalogScene, SceneCatalog};

pub struct TimedTestCatalog {
    /// `(datetime_tag, uri)`
    pub entries: Vec<(String, String)>,
}

impl SceneCatalog for TimedTestCatalog {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn query_bbox_3857(&self, _min_x: f64, _min_y: f64, _max_x: f64, _max_y: f64) -> Vec<String> {
        self.entries.iter().map(|(_, u)| u.clone()).collect()
    }

    fn query_scenes_3857_async<'a>(
        &'a self,
        q: &'a CatalogQuery,
    ) -> Pin<
        Box<dyn std::future::Future<Output = Result<Vec<CatalogScene>, CatalogError>> + Send + 'a>,
    > {
        let dt = q.datetime.clone();
        let matched: Vec<CatalogScene> = self
            .entries
            .iter()
            .filter(|(tag, _)| dt.as_deref().is_none_or(|d| d == tag))
            .map(|(_, uri)| {
                let mut assets = BTreeMap::new();
                assets.insert("data".into(), uri.clone());
                CatalogScene {
                    id: None,
                    collection: None,
                    bbox_wgs84: None,
                    assets,
                }
            })
            .collect();
        Box::pin(async move { Ok(matched) })
    }
}
