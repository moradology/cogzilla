use super::*;
use crate::http::query::parse_query as parse_query_opt;
use crate::stac::stac_item_from_json;
use cogzilla_tiler::CrsModel;
use cogzilla_tiler::SampleType;

fn parse_query(raw: &str) -> ParsedQuery {
    parse_query_opt((!raw.is_empty()).then_some(raw))
}

use crate::http::test_support::TempTestFile;

fn write_tiny_cog(tag: &str, bounds: [f64; 4], fill: f64) -> TempTestFile {
    TempTestFile::write_geotiff(tag, 4326, bounds, 1, SampleType::Uint8, &[fill; 16], 4, 4)
}

fn item_json_with_assets(
    id: &str,
    bbox: [f64; 4],
    red_href: &str,
    nir_href: &str,
    zarr_href: Option<&str>,
) -> serde_json::Value {
    let mut assets = serde_json::json!({
        "red": {
            "href": red_href,
            "type": "image/tiff; application=geotiff; profile=cloud-optimized"
        },
        "red_dup": {
            "href": red_href,
            "type": "image/tiff; application=geotiff; profile=cloud-optimized"
        },
        "nir": {
            "href": nir_href,
            "type": "image/tiff; application=geotiff; profile=cloud-optimized"
        }
    });
    if let Some(zh) = zarr_href {
        assets["temp"] = serde_json::json!({
            "href": zh,
            "type": "application/vnd+zarr"
        });
    }
    serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [bbox[0], bbox[1]], [bbox[2], bbox[1]],
                [bbox[2], bbox[3]], [bbox[0], bbox[3]], [bbox[0], bbox[1]]
            ]]
        },
        "bbox": bbox,
        "properties": { "datetime": "2025-06-01T00:00:00Z" },
        "links": [],
        "assets": assets
    })
}

fn item_with_assets(
    id: &str,
    bbox: [f64; 4],
    red_href: &str,
    nir_href: &str,
    zarr_href: Option<&str>,
) -> Arc<StacItem> {
    let json = item_json_with_assets(id, bbox, red_href, nir_href, zarr_href);
    let base = std::env::temp_dir().join("cogzilla_stac_base_item.json");
    Arc::new(stac_item_from_json(&json, &base.to_string_lossy()))
}

fn write_item_json(tag: &str, json: &serde_json::Value) -> TempTestFile {
    TempTestFile::write_json(tag, json)
}

#[test]
fn push_unique_url_deduplicates_preserving_order() {
    let mut urls = Vec::new();
    push_unique_url(&mut urls, "https://a.example/1.tif");
    push_unique_url(&mut urls, "https://a.example/2.tif");
    push_unique_url(&mut urls, "https://a.example/1.tif");
    push_unique_url(&mut urls, "https://a.example/3.tif");
    assert_eq!(
        urls,
        vec![
            "https://a.example/1.tif".to_string(),
            "https://a.example/2.tif".to_string(),
            "https://a.example/3.tif".to_string(),
        ]
    );
}

#[tokio::test]
async fn plan_stac_tile_assets_single_epoch_handles_cogs_zarr_dedup_expr_and_errors() {
    let engine = TileEngine::new(1024 * 1024);
    let item = item_with_assets(
        "single-1",
        [0.0, 0.0, 1.0, 1.0],
        "https://example.com/red.tif",
        "https://example.com/nir.tif",
        Some("https://example.com/temp.zarr"),
    );
    let src = StacSource::Item(Arc::clone(&item));

    // Duplicate href across red + red_dup is deduplicated in cog_urls
    let pq_dup = parse_query("assets=red&assets=red_dup");
    let plan_dup = plan_stac_tile_assets(&engine, &src, &pq_dup).await.unwrap();
    assert_eq!(plan_dup.names, vec!["red", "red_dup"]);
    assert!(plan_dup.multi_epoch_plan.is_none());
    assert_eq!(plan_dup.cog_urls, vec!["https://example.com/red.tif"]);
    assert!(plan_dup.zarr_urls.is_empty());

    // Zarr asset goes to zarr_urls
    let pq_zarr = parse_query("assets=temp");
    let plan_zarr = plan_stac_tile_assets(&engine, &src, &pq_zarr)
        .await
        .unwrap();
    assert_eq!(plan_zarr.zarr_urls, vec!["https://example.com/temp.zarr"]);
    assert!(plan_zarr.cog_urls.is_empty());

    // Expression resolves referenced assets without explicit assets=
    let pq_expr = parse_query("expression=(nir-red)/(nir+red)");
    let plan_expr = plan_stac_tile_assets(&engine, &src, &pq_expr)
        .await
        .unwrap();
    assert_eq!(plan_expr.cog_urls.len(), 2);
    assert!(
        plan_expr
            .cog_urls
            .contains(&"https://example.com/red.tif".to_string())
    );
    assert!(
        plan_expr
            .cog_urls
            .contains(&"https://example.com/nir.tif".to_string())
    );

    // Unknown asset name leaves cog_urls/zarr_urls empty; item with no assets errors when none requested
    let pq_missing = parse_query("assets=does_not_exist");
    let plan_missing = plan_stac_tile_assets(&engine, &src, &pq_missing)
        .await
        .unwrap();
    assert!(plan_missing.cog_urls.is_empty() && plan_missing.zarr_urls.is_empty());

    let empty_json = serde_json::json!({
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "empty",
        "geometry": null,
        "properties": {},
        "links": [],
        "assets": {}
    });
    let empty_item = Arc::new(stac_item_from_json(&empty_json, "/tmp/empty.json"));
    let pq_empty = parse_query("");
    assert!(
        plan_stac_tile_assets(&engine, &StacSource::Item(empty_item), &pq_empty)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn plan_stac_tile_assets_multi_epoch_loads_local_items_offline() {
    let engine = TileEngine::new(1024 * 1024);
    let j1 = item_json_with_assets(
        "ep-1",
        [0.0, 0.0, 1.0, 1.0],
        "https://example.com/e1_red.tif",
        "https://example.com/e1_nir.tif",
        Some("https://example.com/e1_temp.zarr"),
    );
    let j2 = item_json_with_assets(
        "ep-2",
        [0.5, 0.5, 1.5, 1.5],
        "https://example.com/e2_red.tif",
        "https://example.com/e2_nir.tif",
        Some("https://example.com/e2_temp.zarr"),
    );
    let f1 = write_item_json("multi_plan_1", &j1);
    let f2 = write_item_json("multi_plan_2", &j2);

    let src = StacSource::Urls(vec![f1.url(), f2.url()]);
    let pq = parse_query("assets=red&assets=temp");
    let plan = plan_stac_tile_assets(&engine, &src, &pq).await.unwrap();
    assert_eq!(plan.items.len(), 2);
    assert!(plan.multi_epoch_plan.is_some());
    assert_eq!(plan.cog_urls.len(), 2);
    assert_eq!(plan.zarr_urls.len(), 2);
}

#[tokio::test]
async fn open_stac_tile_plan_for_render_errors_when_multi_epoch_plan_missing() {
    let engine = TileEngine::new(1024 * 1024);
    let item1 = item_with_assets("e1", [0.0, 0.0, 1.0, 1.0], "a.tif", "b.tif", None);
    let item2 = item_with_assets("e2", [0.0, 0.0, 1.0, 1.0], "c.tif", "d.tif", None);
    let plan = SelectedStacTilePlan {
        items: vec![item1, item2],
        names: vec!["1:red".into(), "2:red".into()],
        multi_epoch_plan: None,
        zarr_urls: vec![],
        cog_urls: vec![],
    };
    let mut pq = parse_query("assets=red");
    let err = open_stac_tile_plan_for_render(&engine, plan, &mut pq, StacRouteMode::Stac, false)
        .await
        .expect_err("missing multi-epoch plan should error");
    assert!(matches!(err, TilerError::BadRequest(ref s) if s.contains("multi-epoch plan missing")));
}

#[tokio::test]
async fn single_and_multi_epoch_cog_helpers_work_offline_with_synthetic_tiffs() {
    let engine = TileEngine::new(8 * 1024 * 1024);
    let cog1 = write_tiny_cog("ep1_red", [0.0, 0.0, 2.0, 2.0], 10.0);
    let cog2 = write_tiny_cog("ep2_red", [1.0, 1.0, 3.0, 3.0], 20.0);
    let href1 = cog1.url();
    let href2 = cog2.url();

    let item1 = item_with_assets("synth-1", [0.0, 0.0, 2.0, 2.0], &href1, &href1, None);

    // Single-epoch resolve + plan + open + metadata/style/dims/resample helpers
    let src1 = StacSource::Item(Arc::clone(&item1));
    let mut pq1 = parse_query("assets=red&resampling=bilinear");
    let expanded1 =
        resolve_stac_epochs_for_render(&engine, &src1, &mut pq1, StacRouteMode::Stac, false)
            .await
            .expect("single-epoch resolve");
    assert_eq!(expanded1.assets.len(), 1);
    assert_eq!(expanded1.slot_epochs, vec![1]);

    let asset0 = &expanded1.assets[0];
    let ortho = cogzilla_tiler::ortho::OrthoOptions::default();

    // primary_resample & primary_query_dims_with_ortho
    assert_eq!(
        primary_resample(&engine, &pq1, asset0, 4326),
        ResampleMode::Bilinear
    );
    let dims = primary_query_dims_with_ortho(
        &engine,
        asset0,
        &BboxDimsQuery {
            wgs_bbox: [0.0, 0.0, 2.0, 2.0],
            dst_bbox: [0.0, 0.0, 2.0, 2.0],
            dst_crs: &CrsModel::WGS84,
            q_w: Some(64),
            q_h: Some(32),
            max_dim: 256,
            ortho: &ortho,
        },
    );
    assert_eq!(dims, (64, 32));

    // asset_info_json (default WGS84 + explicit EPSG:3857 bounds_crs)
    let (info_wgs, _) = asset_info_json(&engine, asset0, None, &ortho)
        .await
        .unwrap();
    assert!(info_wgs.get("bounds").is_some());
    let (info_3857, _) = asset_info_json(
        &engine,
        asset0,
        Some(&(CrsModel::WEB_MERCATOR, 3857)),
        &ortho,
    )
    .await
    .unwrap();
    assert!(info_3857.get("bounds").is_some());

    // build_resolved_style_for_assets & target_grid_asset & stac_reader_from_assets
    let spec = OutputStyleSpec {
        default_bands: 1.into(),
        sample_type: SampleType::Uint8,
        fmt: cogzilla_tiler::OutputFormat::Png,
        ct: "image/png",
        slot_bands: None,
    };
    let style = build_resolved_style_for_assets(&engine, &mut pq1, &expanded1.assets, &spec)
        .await
        .unwrap();
    let grid_asset = target_grid_asset(&expanded1.assets, &style);
    assert!(matches!(grid_asset, StacRasterAsset::Cog(_)));
    let _reader = stac_reader_from_assets(
        &engine,
        &item1,
        expanded1.names.clone(),
        &expanded1.assets,
        expanded1.slot_bands.clone(),
        None,
    );

    // check_epochs_intersect_wgs84 short-circuits for <= 1 item
    assert!(check_epochs_intersect_wgs84(&engine, &expanded1, [100.0, 50.0, 101.0, 51.0]).is_ok());

    // Multi-epoch via local JSON files: plan -> open -> bounds -> overlap check
    let j1 = item_json_with_assets("synth-1", [0.0, 0.0, 2.0, 2.0], &href1, &href1, None);
    let j2 = item_json_with_assets("synth-2", [1.0, 1.0, 3.0, 3.0], &href2, &href2, None);
    let f1 = write_item_json("synth_item_1", &j1);
    let f2 = write_item_json("synth_item_2", &j2);
    let src2 = StacSource::Urls(vec![f1.url(), f2.url()]);

    let mut pq2 = parse_query("assets=red");
    let plan2 = plan_stac_tile_assets(&engine, &src2, &pq2).await.unwrap();
    let expanded2 =
        open_stac_tile_plan_for_render(&engine, plan2, &mut pq2, StacRouteMode::Stac, false)
            .await
            .expect("multi-epoch open");
    assert_eq!(expanded2.items.len(), 2);
    assert_eq!(expanded2.assets.len(), 2);

    let epoch_bounds = expanded2.epochs_wgs84_bounds(&engine, &pq2).await.unwrap();
    let expected_bounds = match expanded2.footprint_mode {
        EpochFootprintMode::Intersection => [1.0, 1.0, 2.0, 2.0],
        EpochFootprintMode::Union => [0.0, 0.0, 3.0, 3.0],
    };
    for (got, want) in epoch_bounds.iter().zip(expected_bounds.iter()) {
        assert!(
            (got - want).abs() < 1e-6,
            "got {epoch_bounds:?}, want {expected_bounds:?}"
        );
    }

    // Overlapping query succeeds; disjoint query fails
    assert!(check_epochs_intersect_wgs84(&engine, &expanded2, [0.5, 0.5, 1.5, 1.5]).is_ok());
    assert!(check_epochs_intersect_wgs84(&engine, &expanded2, [50.0, 50.0, 51.0, 51.0]).is_err());
}

#[derive(Clone, Debug)]
struct MockAsset {
    bands: u16,
    sample_type: cogzilla_tiler::SampleType,
}

impl StacAssetLike for MockAsset {
    fn asset_band_count(&self) -> u16 {
        self.bands
    }
    fn asset_sample_type(&self) -> cogzilla_tiler::SampleType {
        self.sample_type
    }
    fn asset_scale_offset(&self, _band_0based: usize) -> (f32, f32) {
        (1.0, 0.0)
    }
    fn asset_nodata_f64(&self) -> Option<f64> {
        None
    }
    fn asset_as_cog(&self) -> Option<&cogzilla_tiler::OpenedCog> {
        None
    }
}

#[test]
fn stac_zarr_slot_opts_aligned_and_fallback_lookup() {
    use crate::http::query::{AssetEntry, parse_query};
    let mut pq = parse_query(None);
    pq.asset_entries = vec![
        AssetEntry {
            name: "temp".into(),
            variable: Some("t2m".into()),
            group: Some("surface".into()),
            sel: vec!["time=0".into()],
            bands: Some(vec![3]),
            ..Default::default()
        },
        AssetEntry {
            name: "precip".into(),
            variable: Some("tp".into()),
            bands: Some(vec![1]),
            ..Default::default()
        },
    ];
    let aligned = stac_zarr_slot_opts(&pq, &["temp".into(), "precip".into()]);
    assert_eq!(aligned.len(), 2);
    assert_eq!(aligned[0].variable.as_deref(), Some("t2m"));
    assert_eq!(aligned[0].group.as_deref(), Some("surface"));
    assert_eq!(aligned[0].sel, vec!["time=0"]);
    assert_eq!(aligned[0].bidx_0based, Some(2));
    assert_eq!(aligned[1].variable.as_deref(), Some("tp"));
    assert_eq!(aligned[1].bidx_0based, Some(0));

    let unaligned = stac_zarr_slot_opts(&pq, &["precip".into(), "missing".into()]);
    assert_eq!(unaligned.len(), 2);
    assert_eq!(unaligned[0].variable.as_deref(), Some("tp"));
    assert_eq!(unaligned[1].variable, None);
    assert_eq!(unaligned[1].bidx_0based, None);
}

#[test]
fn stac_slots_consume_reordered_duplicates_and_apply_named_band_defaults() {
    let mut pq = crate::http::query::parse_query(Some(
        "assets=A|sel=t=0|expression=b1&assets=A|sel=t=1|bidx=3&assets=B&asset_bidx=A|2",
    ));
    let names = ["B".into(), "A".into(), "A".into()];
    let zarr = stac_zarr_slot_opts(&pq, &names);
    assert_eq!(
        (&zarr[1].sel[..], zarr[1].bidx_0based),
        (&["t=0".to_string()][..], Some(1))
    );
    assert_eq!(
        (&zarr[2].sel[..], zarr[2].bidx_0based),
        (&["t=1".to_string()][..], Some(2))
    );
    assert_eq!(
        stac_entry_options(&pq, &names),
        [
            (None, None),
            (Some("b1".into()), Some(vec![2])),
            (None, Some(vec![3]))
        ]
    );
    assert_eq!(stac_asset_selected_bands(&pq, "A"), Some([3, 2].as_slice()));
    assert_eq!(stac_asset_selected_bands(&pq, "B"), None);
    pq.asset_entries.clear();
    pq.asset_bidx_by_name.clear();
    assert_eq!(
        stac_entry_options(&pq, &names)[2],
        (Some("b1".into()), Some(vec![3, 2]))
    );
}

#[test]
fn expand_stac_asset_bidx_and_stats_band_math_work() {
    use crate::http::query::parse_query;
    use cogzilla_tiler::SampleType;
    use cogzilla_tiler::stac::statistics::StatsQuery;
    let mut pq_single = parse_query(Some("asset_bidx=visual|1,2"));
    let (single_cogs, single_slots) = expand_stac_asset_bidx(
        &mut pq_single,
        &["visual".to_string()],
        vec![MockAsset {
            bands: 3,
            sample_type: SampleType::Uint8,
        }],
        None,
        true,
    )
    .unwrap();
    assert_eq!(single_cogs.len(), 1);
    assert!(single_slots.is_none());
    assert_eq!(pq_single.bidx, vec![1, 2]);

    let mut pq_multi = parse_query(Some("asset_bidx=visual|1,2"));
    let names = vec!["visual".to_string(), "nir".to_string()];
    let cogs = vec![
        MockAsset {
            bands: 3,
            sample_type: SampleType::Uint8,
        },
        MockAsset {
            bands: 1,
            sample_type: SampleType::Uint8,
        },
    ];
    let (expanded, slot_bands) =
        expand_stac_asset_bidx(&mut pq_multi, &names, cogs, None, true).unwrap();
    assert_eq!(expanded.len(), 3);
    assert_eq!(slot_bands, Some(vec![1, 2, 1]));

    let pq_plain = parse_query(None);
    let names = vec!["red".to_string(), "nir".to_string()];
    let cogs = vec![
        MockAsset {
            bands: 1,
            sample_type: SampleType::Uint16,
        },
        MockAsset {
            bands: 1,
            sample_type: SampleType::Uint16,
        },
    ];
    let (out_cogs, slots, compiled) = pq_plain
        .band_math(&names, cogs.clone(), None, true)
        .unwrap();
    assert_eq!(out_cogs.len(), 2);
    assert!(slots.is_none());
    assert!(compiled.is_none());

    let pq_expr = parse_query(Some("expression=(nir-red)/(nir+red)"));
    let (out_cogs2, slots2, compiled2) = pq_expr
        .band_math(&names, cogs, Some("(b2-b1)/(b2+b1)".into()), true)
        .unwrap();
    assert_eq!(out_cogs2.len(), 2);
    assert!(slots2.is_none());
    assert!(compiled2.is_some());
}

#[test]
fn resolve_bbox_dst_crs_and_parse_dims_and_ext_work() {
    use crate::http::query::parse_query;
    assert!(resolve_bbox_dst_crs(&parse_query(None)).is_none());
    assert_eq!(
        resolve_bbox_dst_crs(&parse_query(Some("coord_crs=EPSG:4326")))
            .unwrap()
            .1,
        4326
    );
    assert_eq!(
        resolve_bbox_dst_crs(&parse_query(Some("coord_crs=EPSG:4326&dst_crs=EPSG:3857")))
            .unwrap()
            .1,
        3857
    );
    assert_eq!(
        parse_dims_and_ext(Some("256x128.png"), Some("jpg")).unwrap(),
        (Some((256, 128)), Some("png"))
    );
    assert_eq!(
        parse_dims_and_ext(Some("512x512"), Some("jpg")).unwrap(),
        (Some((512, 512)), None)
    );
    assert_eq!(
        parse_dims_and_ext(None, Some("webp")).unwrap(),
        (None, Some("webp"))
    );
    assert!(matches!(
        parse_dims_and_ext(Some("badxdims"), None),
        Err(TilerError::BadRequest(_))
    ));
}

#[tokio::test]
async fn primary_resample_and_tms_handle_zarr_stac_assets_3289() {
    use crate::http::query::parse_query;

    let engine = Arc::new(TileEngine::new(4 * 1024 * 1024));
    let dir = tempfile::tempdir().unwrap();
    let vals: [f32; 16] = std::array::from_fn(|i| (i * i) as f32);
    let url = crate::http::zarr::test_fixtures::write_geo_zarr_v3(dir.path(), &vals);
    let reader = cogzilla_tiler::ZarrReader::open_zarr(
        &engine.store,
        &engine.tiler.zarr_caches,
        engine.gpu.clone(),
        None,
        &url,
        Some("band"),
        None,
        &cogzilla_tiler::ZarrOpenOpts::default(),
    )
    .await
    .expect("open zarr");
    let asset = StacRasterAsset::Zarr(Arc::clone(&reader.asset));
    let pq = parse_query(Some("resampling=nearest&reproject=bilinear"));

    assert_eq!(
        primary_resample(&engine, &pq, &asset, 4326),
        ResampleMode::Nearest
    );
    assert_eq!(
        primary_resample(&engine, &pq, &asset, 3857),
        ResampleMode::Bilinear
    );
    assert_eq!(
        primary_resample_for_tms(&engine, &pq, &asset, "WGS1984Quad"),
        ResampleMode::Nearest
    );
    assert_eq!(
        primary_resample_for_tms(&engine, &pq, &asset, "WorldCRS84Quad"),
        ResampleMode::Bilinear
    );
    assert_eq!(
        primary_resample_for_tms(&engine, &pq, &asset, "WebMercatorQuad"),
        ResampleMode::Bilinear
    );
}
