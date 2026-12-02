//! Thin server-side STAC facade delegating to [`cogzilla_tiler::stac`] and [`cogzilla_tiler::zarr`].

use std::sync::Arc;

use cogzilla_tiler::deps::io::OpenedCog;
use cogzilla_tiler::stac::native_assets::{
    open_multi_epoch_assets_with_zarr, resolve_stac_assets_with_zarr,
};

pub(crate) use cogzilla_tiler::stac::native_assets::{
    NativeResolvedAssets as ResolvedAssets, NativeStacAsset as StacRasterAsset,
    finalize_multi_epoch_expr_native as finalize_multi_epoch_expr,
};
pub use cogzilla_tiler::stac::native_assets::load_stac_item_cached as load_stac_item;
pub use crate::api::list_colormaps_json;
pub use cogzilla_tiler::stac::{
    AVAILABLE_COLORMAPS, AssetFormat, AssetSpec, EpochAssetSelection, EpochFootprintMode,
    MAX_STAC_EPOCHS, MAX_STAC_EXPR_SLOTS, MAX_STAC_JSON_BYTES, MultiEpochPlan, StacAssetMeta,
    StacItem, StacZarrSlotOpts, resolve_href, stac_item_from_json,
};

use crate::engine::{EngineError, TileEngine};

#[derive(Clone, Debug)]
pub enum StacSource {
    Urls(Vec<String>),
    Item(Arc<StacItem>),
}

impl StacSource {
    pub fn from_urls(urls: Vec<String>) -> Result<Self, EngineError> {
        if urls.len() > MAX_STAC_EPOCHS { return Err(EngineError::BadRequest(format!("too many STAC ?url= items ({}; max {MAX_STAC_EPOCHS})", urls.len()))); }
        Ok(Self::Urls(urls))
    }
    #[inline] pub fn urls(&self) -> &[String] { match self { Self::Urls(u) => u.as_slice(), Self::Item(_) => &[] } }
    #[inline] pub fn is_multi_epoch(&self) -> bool { matches!(self, Self::Urls(u) if u.len() > 1) }

    pub async fn load(self, engine: &TileEngine) -> Result<Arc<StacItem>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(item),
            StacSource::Urls(urls) => match urls.as_slice() {
                [] => Err(EngineError::BadRequest("missing ?url=".into())),
                [url] => load_stac_item(&engine.stac_cache, &engine.store, url).await,
                _ => Err(EngineError::BadRequest(format!("this endpoint requires a single STAC ?url= (got {})", urls.len()))),
            },
        }
    }

    pub async fn load_epochs(&self, engine: &TileEngine) -> Result<Vec<Arc<StacItem>>, EngineError> {
        match self {
            StacSource::Item(item) => Ok(vec![item.clone()]),
            StacSource::Urls(urls) => cogzilla_tiler::stac::route_ops::load_stac_urls_cached(&engine.stac_cache, &engine.store, urls).await,
        }
    }
}

pub use cogzilla_tiler::stac::{
    get_colormap_image, get_colormap_json, get_colormap_png, select_stac_asset_names,
};
pub(crate) use cogzilla_tiler::stac::rewrite_stac_expr;
#[cfg(feature = "pgstac")]
pub(crate) use cogzilla_tiler::stac::inspect_temporal_window_expr;

#[derive(Debug, Clone, Copy)]
pub(crate) struct StacZarrOpenOpts<'a> {
    pub(crate) top_variable: Option<&'a str>,
    pub(crate) top_group: Option<&'a str>,
    pub(crate) top_sel: &'a [String],
    pub(crate) decode_times: bool,
    pub(crate) nodata: Option<f64>,
    pub(crate) require_pinned: bool,
}

impl Default for StacZarrOpenOpts<'_> {
    fn default() -> Self {
        Self {
            top_variable: None,
            top_group: None,
            top_sel: &[],
            decode_times: true,
            nodata: None,
            require_pinned: false,
        }
    }
}

pub(crate) async fn resolve_stac_assets_poly(
    engine: &TileEngine,
    item: &StacItem,
    requested_assets: &[String],
    slot_zarr_opts: &[StacZarrSlotOpts],
    expr_raw: Option<&str>,
    opts: &StacZarrOpenOpts<'_>,
) -> Result<(Vec<String>, ResolvedAssets, Option<String>), EngineError> {
    resolve_stac_assets_with_zarr(
        &engine.store,
        item,
        requested_assets,
        slot_zarr_opts,
        opts.top_variable,
        opts.top_group,
        opts.top_sel,
        opts.decode_times,
        expr_raw,
        opts.nodata,
        opts.require_pinned,
        |store: Arc<cogzilla_tiler::deps::io::CogStore>, href: String, v: Option<String>, g: Option<String>, sel: Vec<String>, bidx: Option<u64>, decode_times: bool, cube_hint: Option<Vec<String>>, require_pinned: bool| async move {
            crate::http::zarr::open_zarr_asset(
                &store,
                &href,
                &crate::http::zarr::ZarrOpenOpts {
                    variable_hint: v.as_deref(),
                    group_hint: g.as_deref(),
                    sel: &sel,
                    bidx_0based: bidx,
                    decode_times,
                    cube_vars_hint: cube_hint.as_deref(),
                    require_pinned,
                },
            ).await
        },
    ).await
}

pub async fn resolve_stac_assets(
    engine: &TileEngine, item: &StacItem, requested_assets: &[String], expr_raw: Option<&str>, nodata: Option<f64>,
) -> Result<(Vec<String>, Vec<Arc<OpenedCog>>, Option<String>), EngineError> {
    let (names, resolved, rewritten_expr) = resolve_stac_assets_poly(
        engine, item, requested_assets, &[], expr_raw, &StacZarrOpenOpts { nodata, ..Default::default() },
    ).await?;
    match resolved {
        ResolvedAssets::AllCog(cogs) => Ok((names, cogs, rewritten_expr)),
        ResolvedAssets::Mixed(_) => Err(EngineError::BadRequest("this operation requires COG/GeoTIFF assets; found a Zarr asset".into())),
    }
}

pub(crate) fn plan_multi_epoch_stac(
    items: &[Arc<StacItem>], asset_entries: &[crate::http::query::AssetEntry],
    asset_bidx_by_name: &[(String, Vec<u16>)], expr_raw: Option<&str>, top_bidx: &[u16],
) -> Result<MultiEpochPlan, EngineError> {
    let specs: Vec<AssetSpec> = asset_entries.iter().map(|e| AssetSpec {
        name: e.name.clone(), bands: e.bands.clone(), expression: e.expression.clone(),
        variable: e.variable.clone(), group: e.group.clone(), sel: e.sel.clone(),
    }).collect();
    cogzilla_tiler::stac::plan_multi_epoch_stac(items, &specs, asset_bidx_by_name, expr_raw, top_bidx)
}

pub(crate) async fn open_multi_epoch_assets(
    engine: &TileEngine,
    items: &[Arc<StacItem>],
    plan: &MultiEpochPlan,
    opts: &StacZarrOpenOpts<'_>,
) -> Result<ResolvedAssets, EngineError> {
    open_multi_epoch_assets_with_zarr(
        &engine.store,
        items,
        plan,
        opts.top_variable,
        opts.top_group,
        opts.top_sel,
        opts.decode_times,
        opts.nodata,
        opts.require_pinned,
        |store: Arc<cogzilla_tiler::deps::io::CogStore>, href: String, v: Option<String>, g: Option<String>, sel: Vec<String>, bidx: Option<u64>, decode_times: bool, cube_hint: Option<Vec<String>>, require_pinned: bool| async move {
            crate::http::zarr::open_zarr_asset(
                &store,
                &href,
                &crate::http::zarr::ZarrOpenOpts {
                    variable_hint: v.as_deref(),
                    group_hint: g.as_deref(),
                    sel: &sel,
                    bidx_0based: bidx,
                    decode_times,
                    cube_vars_hint: cube_hint.as_deref(),
                    require_pinned,
                },
            ).await
        },
    ).await
}

pub(crate) fn multi_epoch_slot_epochs(plan: &MultiEpochPlan, pre_expansion_assets: &[StacRasterAsset], asset_as_band: bool) -> Vec<usize> {
    let tiler_assets: Vec<_> = pre_expansion_assets.iter().map(StacRasterAsset::to_tiler_asset).collect();
    cogzilla_tiler::stac::multi_epoch_slot_epochs(plan, &tiler_assets, asset_as_band)
}

pub fn list_tms_json(host: &str) -> serde_json::Value { crate::api::list_all_tms_json(host) }
pub fn get_tms_json(id: &str) -> Result<serde_json::Value, EngineError> { Ok(cogzilla_tiler::deps::tms::get_tms_def_json(id)?) }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::query::AssetEntry;

    fn sample_stac_item(id: &str) -> Arc<StacItem> {
        let json = serde_json::json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]
            },
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "properties": { "datetime": "2024-06-01T00:00:00Z" },
            "links": [],
            "assets": {
                "red": { "href": "https://example.com/red.tif", "type": "image/tiff; application=geotiff; profile=cloud-optimized" },
                "nir": { "href": "https://example.com/nir.tif", "type": "image/tiff; application=geotiff; profile=cloud-optimized" }
            }
        });
        Arc::new(stac_item_from_json(&json, "https://example.com/item.json"))
    }

    #[test]
    fn stac_source_from_urls_enforces_max_epochs_and_accessors() {
        let empty = StacSource::from_urls(vec![]).unwrap();
        assert!(empty.urls().is_empty());
        assert!(!empty.is_multi_epoch());

        let single = StacSource::from_urls(vec!["https://example.com/1.json".into()]).unwrap();
        assert_eq!(single.urls(), &["https://example.com/1.json"]);
        assert!(!single.is_multi_epoch());

        let multi = StacSource::from_urls(vec![
            "https://example.com/1.json".into(),
            "https://example.com/2.json".into(),
        ])
        .unwrap();
        assert!(multi.is_multi_epoch());
        assert_eq!(multi.urls().len(), 2);

        let at_cap: Vec<String> = (0..MAX_STAC_EPOCHS).map(|i| format!("https://example.com/{i}.json")).collect();
        assert!(StacSource::from_urls(at_cap).is_ok());

        let over_cap: Vec<String> = (0..=MAX_STAC_EPOCHS).map(|i| format!("https://example.com/{i}.json")).collect();
        let err = StacSource::from_urls(over_cap).unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(ref s) if s.contains("too many STAC ?url=")));

        let item_src = StacSource::Item(sample_stac_item("item-1"));
        assert!(item_src.urls().is_empty());
        assert!(!item_src.is_multi_epoch());
    }

    #[tokio::test]
    async fn stac_source_load_and_load_epochs_handle_in_memory_and_error_cases() {
        let engine = TileEngine::new(1024 * 1024);

        let item = sample_stac_item("in-mem-1");
        let loaded = StacSource::Item(Arc::clone(&item)).load(&engine).await.unwrap();
        assert_eq!(loaded.id, "in-mem-1");

        let epochs = StacSource::Item(Arc::clone(&item)).load_epochs(&engine).await.unwrap();
        assert_eq!(epochs.len(), 1);
        assert_eq!(epochs[0].id, "in-mem-1");

        let err_empty = StacSource::Urls(vec![]).load(&engine).await.unwrap_err();
        assert!(matches!(err_empty, EngineError::BadRequest(ref s) if s.contains("missing ?url=")));

        let err_multi = StacSource::Urls(vec!["a.json".into(), "b.json".into()])
            .load(&engine)
            .await
            .unwrap_err();
        assert!(matches!(err_multi, EngineError::BadRequest(ref s) if s.contains("requires a single STAC ?url=")));
    }

    #[test]
    fn stac_zarr_open_opts_defaults() {
        let opts = StacZarrOpenOpts::default();
        assert!(opts.top_variable.is_none());
        assert!(opts.top_group.is_none());
        assert!(opts.top_sel.is_empty());
        assert!(opts.decode_times);
        assert!(opts.nodata.is_none());
        assert!(!opts.require_pinned);
    }

    #[test]
    fn plan_multi_epoch_stac_builds_plan_for_two_epochs() {
        let items = vec![sample_stac_item("epoch-1"), sample_stac_item("epoch-2")];
        let entries = vec![AssetEntry {
            name: "red".into(),
            ..Default::default()
        }];
        let plan = plan_multi_epoch_stac(&items, &entries, &[], Some("t2_red - t1_red"), &[]).unwrap();
        assert_eq!(plan.selections.len(), 2);

        // Unqualified asset name in multi-epoch expression must fail.
        let err = plan_multi_epoch_stac(&items, &entries, &[], Some("red - nir"), &[]).unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(ref s) if s.contains("epoch prefix")));
    }

    #[test]
    fn list_and_get_tms_json_expose_web_mercator_and_reject_unknown() {
        let list = list_tms_json("https://tiles.example.com");
        let sets = list["tileMatrixSets"].as_array().expect("tileMatrixSets array");
        assert!(sets.iter().any(|s| s["id"] == "WebMercatorQuad"));

        let wmq = get_tms_json("WebMercatorQuad").unwrap();
        assert_eq!(wmq["id"], "WebMercatorQuad");

        assert!(get_tms_json("NonExistentTmsId").is_err());
    }
}
