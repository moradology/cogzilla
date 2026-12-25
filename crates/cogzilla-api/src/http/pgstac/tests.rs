use super::*;
use crate::http::pgstac::collections::{WmtsSource, collection_search, wmts};
use crate::http::pgstac::items::grid_extent;
use crate::http::pgstac::point::point_asset_math;
use crate::http::pgstac::search::{split_register_body, tile_polygon};
use crate::http::pgstac::stats::stats_options;
use crate::http::pgstac::validation::{
    check_mosaic_query, normalized_index_as_band_math, parse_assets, parse_limits, parse_zxy,
    part_size_from_query, planes_read_all, point_coords, renderer_assets, tileset_format_error,
    wants_planes,
};
use crate::http::query::QueryDialect;
use crate::pgstac_http::item_meta::is_item_picture_by_asset;
use crate::pgstac_http::query_params::{request_expression, sample_grid_for_part};
use crate::pgstac_http::search_meta::{encoded_query, quote_plus};
use bytes::Bytes;
use cogzilla_proj::lonlat_deg_to_mercator;
use cogzilla_proj::{CrsModel, TileCoord, mercator_to_lonlat_deg, tile_bounds_3857};
use cogzilla_tiler::RenderStyle;
use cogzilla_tiler::ResampleMode;
use cogzilla_tiler::SampleType;
use cogzilla_tiler::output::select::item_stack_names;
use cogzilla_tiler::pgstac_ops::*;
use cogzilla_tiler::zonal_grid as zonal;
fn paint_ok(
    sel: &Selected,
    pixels: usize,
    rescale: &[(f32, f32)],
    default: (f32, f32),
    cmap: ColormapName,
    custom: Option<&MosaicColormap>,
) -> Vec<u8> {
    paint_bands(sel, pixels, rescale, default, cmap, custom, None).unwrap()
}
fn npy_to_geotiff(
    npy: Bytes,
    w: u32,
    h: u32,
    bbox: [f64; 4],
    epsg: u16,
    mask: bool,
) -> (Bytes, &'static str) {
    use cogzilla_tiler::output::finalize::{
        FinalDestination, FinalGrid, StagedInput, finalize_staged,
    };
    let grid = FinalGrid {
        width: w,
        height: h,
        bbox,
        epsg,
        return_mask: mask,
        tiff_options: Default::default(),
    };
    finalize_staged(
        StagedInput::Npy {
            bytes: npy,
            width: w,
            height: h,
        },
        FinalDestination::GeoTiff { grid, nodata: None },
    )
    .unwrap()
}
fn strs(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}
fn utm(epsg: u16) -> CrsModel {
    let mut gk = cogzilla_tiff::GeoKeys::default();
    gk.model_type = Some(1);
    gk.projected_cs_type = Some(epsg);
    CrsModel::from_geokeys(&gk).unwrap()
}
fn empty_resp(status: StatusCode) -> Resp {
    Response::builder()
        .status(status)
        .body(super::super::RespBody::empty())
        .unwrap()
}
fn hdr(resp: &Resp, name: &str) -> Option<String> {
    resp.headers()
        .get(name)
        .map(|v| v.to_str().unwrap().to_string())
}
fn crs_uri(epsg: u16) -> String {
    format!("<http://www.opengis.net/def/crs/EPSG/0/{epsg}>")
}
fn parse_npy_hdr(buf: &[u8]) -> (&str, &[u8]) {
    let n = 10 + u16::from_le_bytes([buf[8], buf[9]]) as usize;
    (std::str::from_utf8(&buf[10..n]).unwrap(), &buf[n..])
}
fn assert_closed_ring(poly: &Value) -> &Vec<Value> {
    let r = poly["coordinates"][0].as_array().unwrap();
    assert!(r.len() == 5 && r[0] == r[4]);
    r
}
#[test]
fn stacked_bands_have_titiler_pgstacs_names() {
    let own = |e: &str| (Some(e.to_string()), None);
    let plain = (None, None);
    assert_eq!(
        item_stack_names(
            &strs(&["visual", "red"]),
            &[3, 1],
            &[own("b1+b2;b3"), own("b1*2")],
            false
        ),
        ["visual_b1+b2", "visual_b3", "red_b1*2"]
    );
    assert_eq!(
        item_stack_names(
            &strs(&["visual", "red"]),
            &[3, 1],
            &[plain.clone(), plain.clone()],
            false
        ),
        ["visual_b1", "visual_b2", "visual_b3", "red_b1"]
    );
    assert_eq!(
        item_stack_names(
            &strs(&["visual", "red"]),
            &[3, 1],
            &[(None, Some(vec![3, 1])), plain.clone()],
            false
        ),
        ["visual_b3", "visual_b1", "red_b1"]
    );
    assert_eq!(
        item_stack_names(
            &strs(&["nir", "red"]),
            &[1, 1],
            &[plain.clone(), plain],
            true
        ),
        ["nir", "red"]
    );
}
#[test]
fn asset_math_drops_the_assets_own_band_choice() {
    let options = |q: &str| {
        items::item_asset_options(&["point", "1,2"], &query_pairs(q))
            .ok()
            .flatten()
    };
    assert_eq!(
        options("assets=visual%7Cexpression%3Db3%7Cbidx%3D1"),
        Some((vec![], vec![]))
    );
    assert_eq!(
        options("assets=visual%7Cexpression%3Db3%7Cbidx%3D1&assets=red%7Cbidx%3D1"),
        Some((vec![("red".into(), vec![1])], vec![]))
    );
    assert_eq!(options("assets=visual%7Cexpression%3Db3"), None);
}
#[test]
fn asset_math_is_an_expression_option() {
    for (q, want) in [
        ("assets=red%7Cexpression%3Db1*2", true),
        ("assets=visual%7Cbidx%3D1%7Cexpression%3Db1", true),
        ("assets=visual%7Ccustom_expression%3Db1*2%7Cbidx%3D3", false),
        ("assets=red&expression=b1*2", false),
    ] {
        assert_eq!(asset_math_asked(&query_pairs(q)), want, "{q}");
    }
}
#[test]
fn point_asset_math_applies_each_assets_band_math() {
    let mut doc = json!({ "values": [77.0, 81.0, 83.0, 750.0, 1234.0], "band_descriptions": ["visual_b1", "visual_b2", "visual_b3", "red_b1", "nir_b1"] });
    point_asset_math(
        &mut doc,
        &query_pairs(
            "assets=visual%7Cexpression%3Db1%2Bb2%3Bb3&assets=red%7Cexpression%3Db1*2&assets=nir",
        ),
    )
    .unwrap();
    assert_eq!(doc["values"], json!([158.0, 83.0, 1500.0, 1234.0]));
    assert_eq!(doc["band_names"], json!(["b1", "b2", "b3", "b4"]));
    assert_eq!(
        doc["band_descriptions"],
        json!(["visual_b1+b2", "visual_b3", "red_b1*2", "nir_b1"])
    );
    let whole = || json!({ "values": [77.0, 81.0, 83.0, 750.0], "band_descriptions": ["visual_b1", "visual_b2", "visual_b3", "red_b1"] });
    let mut doc = whole();
    point_asset_math(
        &mut doc,
        &query_pairs("assets=visual%7Cexpression%3Db3&assets=red&asset_as_band=true"),
    )
    .unwrap();
    assert_eq!(
        (&doc["values"], &doc["band_descriptions"]),
        (&json!([83.0, 750.0]), &json!(["visual", "red"]))
    );
    assert!(
        point_asset_math(
            &mut whole(),
            &query_pairs("assets=visual&assets=red%7Cexpression%3Db1&asset_as_band=true")
        )
        .is_err()
    );
    for (vals, descs, q, want_v, want_d) in [
        (
            json!([750.0, 750.0]),
            json!(["red_b1", "red_b1"]),
            "assets=red%7Cexpression%3Db1*2&assets=red%7Cexpression%3Db1*3",
            json!([1500.0, 2250.0]),
            json!(["red_b1*2", "red_b1*3"]),
        ),
        (
            json!([10.0, 750.0]),
            json!(["red_b1_b1", "red_b1"]),
            "assets=red_b1%7Cexpression%3Db1*2&assets=red",
            json!([20.0, 750.0]),
            json!(["red_b1_b1*2", "red_b1"]),
        ),
        (
            json!([77.0, 81.0, 83.0, 77.0, 81.0, 83.0]),
            json!([
                "visual_b1",
                "visual_b2",
                "visual_b3",
                "visual_b1",
                "visual_b2",
                "visual_b3"
            ]),
            "assets=visual%7Cexpression%3Db3&assets=visual%7Cbidx%3D1",
            json!([83.0, 77.0]),
            json!(["visual_b3", "visual_b1"]),
        ),
    ] {
        let mut doc = json!({ "values": vals, "band_descriptions": descs });
        point_asset_math(&mut doc, &query_pairs(q)).unwrap();
        assert_eq!(
            (&doc["values"], &doc["band_descriptions"]),
            (&want_v, &want_d),
            "{q}"
        );
    }
    for (q, want) in [
        (
            "assets=visual%7Cbidx%3D3,1&assets=red%7Cexpression%3Db1*2",
            json!([83.0, 77.0, 1500.0]),
        ),
        (
            "assets=visual%7Cindexes%3D3&assets=red%7Cexpression%3Db1*2",
            json!([83.0, 1500.0]),
        ),
        (
            "assets=visual&assets=red%7Cexpression%3Db1*2&asset_bidx=visual%7C3",
            json!([83.0, 1500.0]),
        ),
        (
            "assets=visual&assets=red%7Cexpression%3Db1*2&asset_bidx=red%7C1",
            json!([77.0, 81.0, 83.0, 1500.0]),
        ),
    ] {
        let mut doc = whole();
        point_asset_math(&mut doc, &query_pairs(q)).unwrap();
        assert_eq!(doc["values"], want, "{q}");
    }
    let mut doc = json!({ "values": [null, 0.0], "band_descriptions": ["red_b1", "nir_b1"] });
    point_asset_math(
        &mut doc,
        &query_pairs("assets=red%7Cexpression%3Db1*2&assets=nir%7Cexpression%3Db1/b1"),
    )
    .unwrap();
    assert_eq!(doc["values"], json!([null, 0.0]));
    for bad in [
        "assets=red%7Cexpression%3D",
        "assets=:all:%7Cexpression%3Db1*2",
    ] {
        assert!(
            point_asset_math(
                &mut json!({ "values": [10.0], "band_descriptions": ["red_b1"] }),
                &query_pairs(bad)
            )
            .is_err()
        );
    }
    let raw =
        "assets=red%7Cexpression%3Db1*2&assets=red&bidx=1&asset_bidx=red%7C1&asset_as_band=true";
    let mut pq = crate::http::query::parse_query(Some(raw));
    point_asset_math_reads(&mut pq, &query_pairs(raw)).unwrap();
    assert_eq!(pq.assets, strs(&["red", "red"]));
    assert!(
        pq.bidx.is_empty()
            && pq.asset_bidx.is_empty()
            && pq.asset_exprs.is_empty()
            && !pq.asset_as_band
    );
}
#[test]
fn every_resampling_method_is_its_own_kernel() {
    for p in ["resampling", "reproject"] {
        assert_eq!(
            QueryDialect::StrictTiTilerPgStac.parse_resample(p, "cubic_spline"),
            Some(ResampleMode::CubicSpline)
        );
        assert_eq!(
            QueryDialect::StrictTiTilerPgStac.parse_resample(p, "lanczos"),
            Some(ResampleMode::Lanczos)
        );
        assert_eq!(
            QueryDialect::StrictTiTilerPgStac.parse_resample(p, "cubic"),
            Some(ResampleMode::Cubic)
        );
        assert_eq!(
            QueryDialect::StrictTiTilerPgStac.parse_resample(p, "cubicspline"),
            None
        );
    }
    assert_eq!(
        QueryDialect::StrictTiTilerPgStac.parse_resample("reproject", "gauss"),
        None
    );
    assert_eq!(
        QueryDialect::StrictTiTilerPgStac.parse_resample("resampling", "sum"),
        None
    );
}
#[test]
fn complaints_are_matched_by_the_parameter_they_name() {
    use crate::http::query::{QueryErrorKind, QueryParseError};
    assert_eq!(
        error_parameter(&QueryParseError::invalid_value(
            "width",
            "expected width in 1..=4096"
        )),
        Some("width")
    );
    assert_eq!(
        error_parameter(&QueryParseError::with_kind(
            "cover_scale",
            QueryErrorKind::UnsupportedParam,
            "not supported"
        )),
        Some("cover_scale")
    );
    assert!(own_error(&QueryParseError::invalid_value(
        "asset_as_band",
        "expected a boolean"
    )));
    assert!(own_error(&QueryParseError::with_kind(
        "assets",
        QueryErrorKind::InvalidAssetBidx,
        "expected positive integer band indices"
    )));
    assert!(!own_error(&QueryParseError::invalid_value(
        "nodata",
        "histogram_bins: expected a number"
    )));
    assert!(!own_size_error(&QueryParseError::invalid_value(
        "nodata",
        "width=3: expected a number"
    )));
    assert_eq!(
        request_expression(&query_pairs("assets=red&expr=b1*2")),
        Some("b1*2")
    );
    assert_eq!(
        request_expression(&query_pairs("expression=b1&index=b2")),
        Some("b2")
    );
    assert_eq!(request_expression(&query_pairs("assets=red")), None);
}
#[test]
fn register_body_is_split_like_titiler_pgstac() {
    let (search, metadata) = split_register_body(json!({ "collections": ["sentinel-2-l2a"], "datetime": null, "metadata": { "name": "alps", "minzoom": null } })).unwrap();
    assert_eq!(
        search,
        json!({ "collections": ["sentinel-2-l2a"], "filter-lang": "cql2-json" })
    );
    assert_eq!(metadata, json!({ "name": "alps", "type": "mosaic" }));
    assert_eq!(
        split_register_body(json!({ "metadata": { "type": "search" } }))
            .unwrap()
            .1,
        json!({ "type": "search" })
    );
}
#[test]
fn register_body_rejects_what_titiler_pgstac_rejects() {
    assert_eq!(split_register_body(json!({ "bbox": [0, 0, 1, 1], "intersects": { "type": "Point", "coordinates": [0, 0] } })).unwrap_err().status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        split_register_body(json!({ "filter-lang": "cql2-text" }))
            .unwrap_err()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert!(split_register_body(json!([1, 2])).is_err());
}
#[test]
fn limits_default_and_parse() {
    assert_eq!(parse_limits(&[]).unwrap(), SearchLimits::default());
    let l = parse_limits(&query_pairs(
        "scan_limit=50&items_limit=3&time_limit=1&exitwhenfull=false&skipcovered=0",
    ))
    .unwrap();
    assert_eq!((l.scan_limit, l.items_limit, l.time_limit_secs), (50, 3, 1));
    assert!(!l.exitwhenfull && !l.skipcovered);
    assert!(
        parse_limits(&query_pairs("items_limit=many")).is_err()
            && parse_limits(&query_pairs("scan_limit=-1")).is_err()
    );
}
#[test]
fn tile_polygon_is_a_closed_wgs84_ring() {
    let poly = tile_polygon(TileCoord::new(1, 0, 0));
    let ring = assert_closed_ring(&poly);
    assert!((ring[0][0].as_f64().unwrap() + 180.0).abs() < 1e-9);
    assert!((ring[1][1].as_f64().unwrap() - 85.0511287798066).abs() < 1e-6);
    assert!(ring[2][0].as_f64().unwrap().abs() < 1e-9);
}
#[test]
fn collection_search_is_built_like_titiler_pgstac() {
    let collection = json!({
        "extent": { "spatial": { "bbox": [[-180.0, -90.0, 180.0, 90.0], [1.0, 2.0, 3.0, 4.0]] } },
        "item_assets": { "visual": {}, "aot": {}, "red-jp2": {}, "nir": {}, "blue": {} }
    });
    let (search, metadata) = collection_search("c", &collection, &[]).unwrap();
    assert_eq!(
        search,
        json!({ "collections": ["c"], "filter-lang": "cql2-json" })
    );
    assert_eq!(
        metadata,
        json!({ "type": "mosaic", "name": "Mosaic for 'c' Collection", "bounds": [-180.0, -90.0, 180.0, 90.0], "assets": ["aot", "nir", "blue", "visual", "red-jp2"] })
    );
    let pairs = query_pairs(
        "ids=a,b&bbox=6,44,8,46&datetime=2024-01-01T00:00:00Z/..&sortby=%2Bproperties.eo:cloud_cover,-datetime,id\
         &query=%7B%22eo%3Acloud_cover%22%3A%7B%22lt%22%3A20%7D%7D\
         &filter=%7B%22op%22%3A%22%3D%22%2C%22args%22%3A%5B1%2C1%5D%7D&filter-lang=cql2-json",
    );
    let (search, metadata) = collection_search("c", &json!({}), &pairs).unwrap();
    assert_eq!(
        search,
        json!({
            "collections": ["c"], "filter-lang": "cql2-json", "ids": ["a", "b"], "bbox": [6.0, 44.0, 8.0, 46.0],
            "datetime": "2024-01-01T00:00:00Z/..",
            "sortby": [{ "field": "properties.eo:cloud_cover", "direction": "asc" }, { "field": "datetime", "direction": "desc" }, { "field": "id", "direction": "asc" }],
            "query": { "eo:cloud_cover": { "lt": 20 } }, "filter": { "op": "=", "args": [1, 1] }
        })
    );
    assert_eq!(metadata["bounds"], json!([6.0, 44.0, 8.0, 46.0]));
    assert!(metadata.get("assets").is_none());
    let with_renders = json!({ "renders": {
        "rgb": { "title": "True colour", "assets": ["visual"], "minmax_zoom": [8, 14], "tilematrixsets": {} },
        "ndvi": { "expression": "(nir-red)/(nir+red)", "rescale": [[-1, 1]], "minmax_zoom": [8] },
        "broken": "not an object"
    }});
    let (_, metadata) = collection_search("c", &with_renders, &[]).unwrap();
    assert_eq!(
        metadata["defaults"],
        json!({ "rgb": { "assets": ["visual"], "minzoom": 8, "maxzoom": 14 }, "ndvi": { "expression": "(nir-red)/(nir+red)", "rescale": [[-1, 1]] } })
    );
    for bad in [
        "bbox=1,2,3",
        "bbox=1,2,x,4",
        "query=nope",
        "filter=eo:cloud_cover%3C",
        "filter=eo:cloud_cover",
        "filter=a%3D1&filter-lang=cql2-nope",
        "filter=a%3D1&filter-lang=cql2-json",
    ] {
        assert_eq!(
            collection_search("c", &json!({}), &query_pairs(bad))
                .unwrap_err()
                .status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad}"
        );
    }
    for query in [
        "filter=eo:cloud_cover%20%3C%2020%20AND%20platform%20%3D%20%27sentinel-2b%27",
        "filter=eo:cloud_cover%3C20+and+platform%3D%27sentinel-2b%27&filter-lang=cql2-text",
    ] {
        let (search, _) = collection_search("c", &json!({}), &query_pairs(query)).unwrap();
        assert_eq!(
            search,
            json!({ "collections": ["c"], "filter-lang": "cql2-json", "filter": { "op": "and", "args": [{ "op": "<", "args": [{ "property": "eo:cloud_cover" }, 20.0] }, { "op": "=", "args": [{ "property": "platform" }, "sentinel-2b"] }] } }),
            "{query}"
        );
        assert!(search.to_string().contains("20.0"), "{query}");
    }
}
#[test]
fn default_layers_become_link_query_strings() {
    let metadata = json!({ "defaults": {
        "rgb": { "assets": ["visual"], "minzoom": 8, "maxzoom": 14 },
        "ndvi": { "expression": "(nir-red)/(nir+red)", "rescale": [[-1, 1]], "colormap_name": "viridis" },
        "bands": { "assets": "red", "asset_bidx": ["red|1"], "rescale": [[0, 3000], "0,1"], "colormap": { "1": [0, 0, 0, 255] }, "unscale": true }
    }});
    assert_eq!(layer_queries(&metadata, true), vec![
        ("rgb".into(), "maxzoom=14&minzoom=8&assets=visual".into()),
        ("bands".into(), "unscale=True&rescale=0%2C3000&rescale=0%2C1&colormap=%7B%221%22%3A+%5B0%2C+0%2C+0%2C+255%5D%7D&assets=red%7Cbidx%3D1".into()),
    ]);
    assert!(
        layer_queries(&metadata, false)[1]
            .1
            .ends_with("&assets=red&asset_bidx=red%7C1")
    );
    assert!(layer_queries(&json!({ "name": "x" }), true).is_empty());
}
#[test]
fn item_zooms_follow_rio_tiler() {
    let s2 = [699_960.0, 4_790_220.0, 809_760.0, 4_900_020.0];
    for (crs, w, h, b, want) in [
        (utm(32631), 10980.0, 10980.0, s2, (7, 13)),
        (utm(32631), 5490.0, 5490.0, s2, (7, 12)),
        (utm(32631), 1830.0, 1830.0, s2, (8, 11)),
        (
            utm(32632),
            10980.0,
            10980.0,
            [399_960.0, 5_090_220.0, 509_760.0, 5_200_020.0],
            (7, 13),
        ),
        (
            utm(32633),
            10980.0,
            10980.0,
            [499_980.0, 6_790_200.0, 609_780.0, 6_900_000.0],
            (7, 13),
        ),
        (
            utm(32619),
            7621.0,
            7791.0,
            [300_000.0, 100_000.0, 528_630.0, 333_730.0],
            (7, 12),
        ),
        (
            utm(32755),
            10980.0,
            10980.0,
            [300_000.0, 5_690_220.0, 409_800.0, 5_800_020.0],
            (8, 14),
        ),
        (
            CrsModel::WGS84,
            3600.0,
            1800.0,
            [-10.0, 30.0, 26.0, 48.0],
            (3, 7),
        ),
        (
            CrsModel::WEB_MERCATOR,
            4096.0,
            2048.0,
            [500_000.0, 5_300_000.0, 622_304.0, 5_361_152.0],
            (9, 12),
        ),
    ] {
        let e = grid_extent(
            &crs,
            ProjGrid {
                bounds: b,
                width: w,
                height: h,
            },
        );
        assert_eq!((e.minzoom, e.maxzoom), want);
    }
    let e = grid_extent(
        &utm(32631),
        ProjGrid {
            bounds: s2,
            width: 10980.0,
            height: 10980.0,
        },
    );
    for (got, want) in e.wgs84.iter().zip([
        5.462735477681616,
        43.201211354944526,
        6.875738946301351,
        44.22597512756446,
    ]) {
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
    }
    assert!(e.mercator.is_some());
}
#[test]
fn item_grid_comes_from_the_projection_extension() {
    let tiff = "image/tiff; application=geotiff; profile=cloud-optimized";
    let item = json!({
        "properties": { "proj:epsg": 32631 },
        "assets": {
            "visual": { "href": "v.tif", "type": tiff, "proj:shape": [10980, 10980], "proj:transform": [10, 0, 699960, 0, -10, 4900020] },
            "aot": { "href": "a.tif", "type": tiff, "proj:shape": [5490, 5490], "proj:transform": [20, 0, 699960, 0, -20, 4900020] },
            "aot-jp2": { "href": "a.jp2", "type": "image/jp2" },
            "untyped": { "href": "u.bin" },
            "thumbnail": { "href": "t.jpg", "type": "image/jpeg" },
            "granule_metadata": { "href": "m.xml", "type": "application/xml" }
        }
    });
    let readable = readable_assets(&item);
    assert_eq!(readable, ["aot", "visual", "aot-jp2", "untyped"]);
    let grid = item_proj_grid(&item, &readable).unwrap();
    assert_eq!(
        (grid.bounds, grid.width, grid.height),
        (
            [699_960.0, 4_790_220.0, 809_760.0, 4_900_020.0],
            10980.0,
            10980.0
        )
    );
    let item_level = json!({ "properties": { "proj:code": "EPSG:32631", "proj:shape": [100, 200], "proj:transform": [30, 0, 500000, 0, -30, 4000000] }, "assets": { "data": { "href": "d.tif" } } });
    let grid = item_proj_grid(&item_level, &strs(&["data"])).unwrap();
    assert_eq!(
        (grid.bounds, grid.width, grid.height),
        (
            [500_000.0, 3_997_000.0, 506_000.0, 4_000_000.0],
            200.0,
            100.0
        )
    );
    let mixed = json!({ "properties": { "proj:epsg": 32631 }, "assets": { "a": { "href": "a.tif", "proj:epsg": 32632, "proj:shape": [10, 10], "proj:transform": [10, 0, 0, 0, -10, 0] } } });
    assert!(item_proj_grid(&mixed, &strs(&["a"])).is_none());
    assert!(
        item_proj_grid(
            &json!({ "properties": {}, "assets": { "a": { "href": "a.tif" } } }),
            &strs(&["a"])
        )
        .is_none()
    );
}
#[test]
fn item_answers_are_reshaped_like_titiler_pgstac() {
    let extent = ItemExtent {
        wgs84: [5.0, 43.0, 7.0, 44.0],
        mercator: None,
        minzoom: 7,
        maxzoom: 13,
    };
    let fix = |sub: &[&str], q: &str, body: Value| -> Value {
        serde_json::from_slice(
            &item_fixup(
                sub,
                Some(&extent),
                &query_pairs(q),
                Bytes::from(body.to_string()),
                "application/json",
            )
            .unwrap()
            .0,
        )
        .unwrap()
    };
    let info = json!({ "visual": { "dtype": "uint8", "minzoom": 9, "maxzoom": 14, "wgs84_bounds": [1, 2, 3, 4] } });
    assert_eq!(
        fix(&["info"], "", info.clone()),
        json!({ "visual": { "dtype": "uint8" } })
    );
    let feature = fix(
        &["info.geojson"],
        "",
        json!({ "type": "Feature", "geometry": null, "properties": info }),
    );
    assert_eq!(
        (
            &feature["bbox"],
            &feature["geometry"]["coordinates"][0][2],
            &feature["properties"]
        ),
        (
            &json!([5.0, 43.0, 7.0, 44.0]),
            &json!([7.0, 44.0]),
            &json!({ "visual": { "dtype": "uint8" } })
        )
    );
    assert_eq!(
        fix(
            &["point", "6,43"],
            "",
            json!({ "band_names": ["red_b1", "nir_b1"], "values": [1.0, 2.0] })
        )["band_names"],
        json!(["b1", "b2"])
    );
    let tj =
        json!({ "minzoom": 9, "maxzoom": 14, "bounds": [0, 0, 1, 1], "center": [0.5, 0.5, 9] });
    let fixed = fix(
        &["WebMercatorQuad", "tilejson.json"],
        "assets=visual",
        tj.clone(),
    );
    assert_eq!(
        (&fixed["minzoom"], &fixed["maxzoom"], &fixed["center"]),
        (&json!(7), &json!(13), &json!([6.0, 43.5, 7]))
    );
    let fixed = fix(
        &["WebMercatorQuad", "tilejson.json"],
        "assets=visual&minzoom=10",
        tj,
    );
    assert_eq!(
        (&fixed["minzoom"], &fixed["maxzoom"]),
        (&json!(9), &json!(13))
    );
    assert_eq!(
        item_fixup(
            &["tiles", "WebMercatorQuad", "1", "2", "3.jpg"],
            None,
            &[],
            Bytes::from_static(b"x"),
            "image/jpeg"
        )
        .unwrap()
        .1,
        "image/jpg"
    );
    let png = item_fixup(
        &["tiles", "WebMercatorQuad", "1", "2", "3.png"],
        None,
        &[],
        Bytes::from_static(b"x"),
        "image/png",
    )
    .unwrap();
    assert_eq!((png.0.as_ref(), png.1), (b"x".as_ref(), "image/png"));
    for (sub, want) in [
        (&["info"][..], true),
        (&["preview.png"], true),
        (&["tiles", "WebMercatorQuad", "1", "2", "3"], true),
        (&["assets"], false),
        (&["tiles", "WebMercatorQuad"], false),
        (&["nope"], false),
    ] {
        assert_eq!(item_route_needs_assets(sub), want, "{sub:?}");
    }
}
#[test]
fn wmts_lists_default_layers_and_the_query_layer() {
    let engine = Arc::new(TileEngine::new(1 << 20));
    let raw_query =
        "assets=visual&rescale=0,255&tilesize=512&tile_format=jpg&zooms=WebMercatorQuad::8,9";
    let pairs = query_pairs(raw_query);
    let ctx = Ctx {
        engine: &engine,
        host: "http://example.test",
        forwarded_prefix: "",
        path: "/searches/abc/WMTSCapabilities.xml",
        raw_query,
        query_pairs: &pairs,
        if_none_match: None,
        only: None,
    };
    let source = || WmtsSource {
        title: "abc",
        bounds: [5.0, 43.5, 12.0, 48.0],
        minzoom: 7,
        maxzoom: 8,
        default_layers: vec![("rgb".into(), "tilesize=256&assets=visual".into())],
    };
    let body = |resp: Resp| {
        use http_body_util::BodyExt;
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let std::task::Poll::Ready(bytes) = std::pin::pin!(resp.into_body().collect())
            .as_mut()
            .poll(&mut cx)
        else {
            panic!("body was not ready")
        };
        String::from_utf8(bytes.unwrap().to_bytes().to_vec()).unwrap()
    };
    let resp = wmts(&ctx, "/searches/abc", source(), &query_pairs(raw_query));
    assert!(resp.status() == StatusCode::OK && resp.headers()[CONTENT_TYPE] == "application/xml");
    let xml = body(resp);
    for needle in [
        "<ows:Identifier>abc_WebMercatorQuad_rgb</ows:Identifier>",
        r#"template="http://example.test/searches/abc/tiles/WebMercatorQuad/{TileMatrix}/{TileCol}/{TileRow}.jpg?assets=visual"/>"#,
        "<TileMatrix>7</TileMatrix>",
        "<ows:Identifier>abc_WebMercatorQuad_default</ows:Identifier>",
        r#"{TileRow}.jpg?assets=visual&amp;rescale=0%2C255"/>"#,
        "<TileMatrix>9</TileMatrix>",
        "<MinTileRow>177</MinTileRow>",
        "<ows:LowerCorner>5.0 43.5</ows:LowerCorner>",
        "<ows:SupportedCRS>http://www.opengis.net/def/crs/EPSG/0/3857</ows:SupportedCRS>",
        "<ows:Identifier>7</ows:Identifier>",
        "<ows:Identifier>9</ows:Identifier>",
        "WMTSCapabilities.xml?assets=visual&amp;rescale=0,255&amp;tilesize=512",
    ] {
        assert!(xml.contains(needle), "missing {needle}");
    }
    assert!(
        !xml.contains("<ows:Identifier>0</ows:Identifier>"),
        "TileMatrix zoom range should align with TileMatrixSetLimits (7..=9)"
    );
    assert_eq!(
        (
            xml.matches("<Layer>").count(),
            xml.matches("<Format>image/jpeg</Format>").count()
        ),
        (2, 2)
    );
    assert_eq!(
        wmts(
            &ctx,
            "/searches/abc",
            WmtsSource {
                default_layers: Vec::new(),
                ..source()
            },
            &[]
        )
        .status(),
        StatusCode::BAD_REQUEST
    );
    for (q, want) in [
        ("tile_format=nope", StatusCode::UNPROCESSABLE_ENTITY),
        ("tile_format=jp2", StatusCode::BAD_REQUEST),
        ("tile_format=tif", StatusCode::OK),
        ("use_epsg=maybe", StatusCode::UNPROCESSABLE_ENTITY),
        ("zooms=WebMercatorQuad", StatusCode::UNPROCESSABLE_ENTITY),
        ("", StatusCode::OK),
    ] {
        assert_eq!(
            wmts(&ctx, "/searches/abc", source(), &query_pairs(q)).status(),
            want,
            "{q}"
        );
    }
}
#[test]
fn an_item_preview_with_a_side_of_zero_is_sized_from_the_query() {
    let sized = |dims: &str| {
        let mut pq = crate::http::query::parse_query(Some("max_size=32"));
        (
            item_preview_by_query(&["preview", dims], &mut pq),
            pq.width,
            pq.height,
            pq.image_max_size(),
        )
    };
    assert_eq!(
        sized("0x64.png"),
        (Some("preview.png".into()), None, Some(64), 32)
    );
    assert_eq!(
        sized("100x0.jpg"),
        (Some("preview.jpg".into()), Some(100), None, 32)
    );
    assert_eq!(
        sized("0x0.tif"),
        (Some("preview.tif".into()), None, None, 32)
    );
    for dims in [
        "64x64.png",
        "0x64",
        "0x5000.png",
        "0x-1.png",
        "ax0.png",
        "64.png",
    ] {
        assert_eq!(sized(dims), (None, None, None, 32), "{dims}");
    }
    let mut pq = crate::http::query::parse_query(None);
    assert_eq!(item_preview_by_query(&["bbox", "0x64.png"], &mut pq), None);
    assert_eq!(
        item_preview_by_query(&["preview", "0x64.png", "more"], &mut pq),
        None
    );
}
#[test]
fn selected_values_are_painted_with_the_requests_own_rescale() {
    let nan = f32::NAN;
    let gray = Paint::of(&RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 100.0),
        colormap: ColormapName::Grayscale,
    })
    .unwrap();
    assert_eq!(
        gray.rgba(
            &Selected {
                bands: 1,
                values: vec![0.0, 50.0, 100.0, 250.0, -5.0, nan]
            },
            6
        ),
        [
            0, 0, 0, 255, 127, 127, 127, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0, 255,
            0, 0, 0, 0
        ]
    );
    let viridis = Paint::of(&RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Viridis,
    })
    .unwrap();
    let rgba = viridis.rgba(
        &Selected {
            bands: 1,
            values: vec![0.0, 255.0],
        },
        2,
    );
    let vlut = ColormapName::Viridis.lut();
    assert_eq!(
        rgba[..4],
        [
            vlut.rgb_table()[0][0],
            vlut.rgb_table()[0][1],
            vlut.rgb_table()[0][2],
            255
        ]
    );
    assert_eq!(rgba[4..7], vlut.rgb_table()[255]);
    let rgb = Paint::of(&RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0, 100.0, 10.0],
    })
    .unwrap();
    assert_eq!(
        rgb.rgba(
            &Selected {
                bands: 3,
                values: vec![255.0, nan, nan, 50.0, 50.0, nan, 5.0, nan, nan]
            },
            3
        ),
        [255, 127, 127, 255, 0, 127, 0, 255, 0, 0, 0, 0]
    );
    assert_eq!(
        rgb.rgba(
            &Selected {
                bands: 1,
                values: vec![0.0, 255.0]
            },
            2
        ),
        [0, 0, 0, 255, 255, 255, 255, 255]
    );
    assert!(
        Paint::of(&RenderStyle::Terrain {
            band_1based: 1,
            algorithm: cogzilla_tiler::DemAlgorithm::Terrarium {
                nodata_height: None
            },
            math: None
        })
        .is_none()
    );
}
#[test]
fn bands_are_painted_as_titiler_encodes_them() {
    let nan = f32::NAN;
    let ranges = [(0.0, 100.0), (0.0, 10.0), (0.0, 1.0)];
    let one = Selected {
        bands: 1,
        values: vec![50.0, nan],
    };
    assert_eq!(
        paint_ok(
            &one,
            2,
            &ranges[..1],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None
        ),
        [127, 127, 127, 255, 0, 0, 0, 0]
    );
    assert_eq!(
        paint_ok(&one, 2, &[], (0.0, 50.0), ColormapName::Grayscale, None)[..4],
        [255, 255, 255, 255]
    );
    let map = |json: &str| MosaicColormap::parse(json).unwrap().unwrap();
    let classes = map(r#"{"50": [1, 2, 3, 200], "127": [9, 9, 9, 255], "700": [7, 7, 7, 255]}"#);
    assert_eq!(
        paint_ok(
            &one,
            2,
            &[],
            (0.0, 1.0),
            ColormapName::Grayscale,
            Some(&classes)
        ),
        [1, 2, 3, 200, 0, 0, 0, 0]
    );
    assert_eq!(
        paint_ok(
            &one,
            2,
            &ranges[..1],
            (0.0, 1.0),
            ColormapName::Grayscale,
            Some(&classes)
        )[..4],
        [9, 9, 9, 255]
    );
    assert_eq!(
        paint_ok(
            &Selected {
                bands: 1,
                values: vec![50.4, 70.0, 700.0]
            },
            3,
            &[],
            (0.0, 1.0),
            ColormapName::Grayscale,
            Some(&classes)
        ),
        [0, 0, 0, 0, 0, 0, 0, 0, 7, 7, 7, 255]
    );
    let spans = map(
        "[[[0, 40], [1, 1, 1, 255]], [[40, 60], [2, 2, 2, 255]], [[45, 55], [3, 3, 3, 255]], [[120, 130], [4, 4, 4, 255]]]",
    );
    assert_eq!(
        paint_ok(
            &one,
            2,
            &[],
            (0.0, 1.0),
            ColormapName::Grayscale,
            Some(&spans)
        )[..4],
        [3, 3, 3, 255]
    );
    assert_eq!(
        paint_ok(
            &one,
            2,
            &ranges[..1],
            (0.0, 1.0),
            ColormapName::Grayscale,
            Some(&spans)
        )[..4],
        [4, 4, 4, 255]
    );
    let bytes = map(&format!(
        "{{{}}}",
        (0..256)
            .map(|k| format!(r#""{k}": [{k}, 0, 0, 255]"#))
            .collect::<Vec<_>>()
            .join(",")
    ));
    assert_eq!(
        paint_ok(
            &Selected {
                bands: 1,
                values: vec![300.9, -1.0, 7.9]
            },
            3,
            &[],
            (0.0, 1.0),
            ColormapName::Grayscale,
            Some(&bytes)
        ),
        [44, 0, 0, 255, 255, 0, 0, 255, 7, 0, 0, 255]
    );
    assert!(
        MosaicColormap::parse("{}").unwrap().is_none()
            && MosaicColormap::parse("[]").unwrap().is_none()
    );
    let many = (0..257)
        .map(|k| format!("[[{k}, {}], [1, 1, 1, 255]]", k + 1))
        .collect::<Vec<_>>()
        .join(",");
    assert!(
        MosaicColormap::parse(&format!("[{many}]")).is_err()
            && MosaicColormap::parse("{nope").is_err()
    );
    let three = Selected {
        bands: 3,
        values: vec![50.0, 5.0, 0.5],
    };
    assert_eq!(
        paint_ok(
            &three,
            1,
            &ranges,
            (0.0, 1.0),
            ColormapName::Grayscale,
            None
        ),
        [127, 127, 127, 255]
    );
    assert_eq!(
        paint_ok(
            &three,
            1,
            &ranges[..1],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None
        ),
        [127, 12, 1, 255]
    );
    let two = Selected {
        bands: 2,
        values: vec![50.0, nan, nan, 5.0, 10.0, nan],
    };
    assert_eq!(
        paint_ok(
            &two,
            3,
            &ranges[..2],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None
        ),
        [127, 127, 255, 255, 0, 255, 255, 255, 0, 0, 0, 255]
    );
    assert_eq!(
        paint_bands(
            &Selected {
                bands: 4,
                values: vec![1.0; 4]
            },
            1,
            &[],
            (0.0, 1.0),
            ColormapName::Grayscale,
            None,
            None
        )
        .unwrap_err(),
        4
    );
}
#[test]
fn band_math_is_held_to_what_a_tile_needs() {
    let bands = [vec![1.0f32; 4]];
    for (expr, msg) in [
        (
            vec!["b1"; cogzilla_kernel::point_expr::MAX_RESULTS + 1].join(";"),
            "result count",
        ),
        (
            format!(
                "b1{}",
                "+b1".repeat(cogzilla_kernel::point_expr::MAX_EXPRESSION_BYTES / 3)
            ),
            "expression length in bytes",
        ),
        (
            format!("{}b1{}", "(".repeat(1000), ")".repeat(1000)),
            "nesting depth",
        ),
        (format!("{}b1", "-".repeat(1000)), "nesting depth"),
    ] {
        assert!(
            band_math(&expr, &bands)
                .unwrap_err()
                .to_string()
                .contains(msg),
            "{msg}"
        );
    }
    assert_eq!(
        band_math(&format!("b1{}", "+b1".repeat(500)), &bands).unwrap()[0][0],
        501.0
    );
    assert_eq!(
        band_math("((((b1+1)*2)-3)/(b1+1))**2", &bands).unwrap()[0][0],
        0.25
    );
}
#[test]
fn bytes_are_rio_tilers_to_the_level() {
    for (v, lo, hi, want) in [
        (1600.0, 0.0, 4000.0, 102),
        (51.0, 0.0, 255.0, 51),
        (1168.0, 0.0, 4000.0, 74),
        (-5.0, 0.0, 100.0, 0),
        (500.0, 0.0, 100.0, 255),
        (3.0, 3.0, 3.0, 0),
        (3.0, 10.0, 0.0, 178),
    ] {
        assert_eq!(rescale_byte(v, lo, hi), want);
    }
    let grey = Paint::Gray {
        min: 0.0,
        max: 255.0,
        colormap: ColormapName::Grayscale,
    };
    let rgba = grey.rgba(
        &Selected {
            bands: 1,
            values: (0..=255).map(|v| v as f32).collect(),
        },
        256,
    );
    for (level, px) in rgba.chunks_exact(4).enumerate() {
        assert_eq!(px, [level as u8, level as u8, level as u8, 255]);
    }
}
#[test]
fn band_math_is_over_whole_planes() {
    let bands = [
        vec![1.0f32, 2.0, f32::NAN, 4.0, -2.0, 0.0],
        vec![3.0, 0.0, 1.0, 4.0, 0.0, 0.0],
    ];
    let out = band_math("(b2-b1)/(b2+b1);b1/b2", &bands).unwrap();
    assert_eq!(
        (out.len(), out[0][0], out[0][1], out[0][3]),
        (2, 0.5, -1.0, 0.0)
    );
    assert!(out[0][2].is_nan());
    assert_eq!((out[1][1], out[1][4], out[1][5]), (f32::MAX, f32::MIN, 0.0));
    for px in 0..bands[0].len() {
        let expected = if bands[0][px].is_nan() || bands[1][px].is_nan() {
            f32::NAN
        } else {
            cogzilla_kernel::band_math_nan_to_num(bands[0][px] / bands[1][px])
        };
        assert_eq!(out[1][px].to_bits(), expected.to_bits(), "px {px}");
    }
    let (p64, n64) = (
        cogzilla_kernel::band_math_nan_to_num_f64(2.0 / 0.0),
        cogzilla_kernel::band_math_nan_to_num_f64(-2.0 / 0.0),
    );
    assert_eq!(
        (
            p64,
            cogzilla_kernel::band_math_nan_to_num(p64 as f32),
            n64,
            cogzilla_kernel::band_math_nan_to_num(n64 as f32)
        ),
        (f64::MAX, f32::MAX, f64::MIN, f32::MIN)
    );
    assert!(band_math("b3", &bands).is_err());
}
#[test]
fn part_sizes_follow_rio_tiler() {
    let (bbox, res) = ([8.4, 45.7, 8.6, 45.8], 0.2 / 1802.0);
    let q = |max_size, width, height| PartSize::Query {
        max_size,
        width,
        height,
    };
    for (sz, b, want) in [
        (q(None, None, None), bbox, (1802, 901)),
        (q(Some(256), None, None), bbox, (256, 128)),
        (q(None, Some(300), None), bbox, (300, 150)),
        (q(None, None, Some(90)), bbox, (180, 90)),
        (q(None, Some(300), Some(200)), bbox, (300, 200)),
        (PartSize::Exact(64, 48), bbox, (64, 48)),
        (q(Some(4096), None, None), bbox, (1802, 901)),
        (q(Some(100), None, None), [0.0, 0.0, 0.1, 0.2], (50, 100)),
    ] {
        assert_eq!(part_dims(sz, b, res), want);
    }
    let grid = |w, h| SampleGrid::for_image(w, h, false);
    for (sz, b, want) in [
        (q(Some(256), None, None), bbox, grid(256, 128)),
        (q(None, Some(300), None), bbox, grid(300, 150)),
        (q(None, None, Some(90)), bbox, grid(180, 90)),
        (q(None, Some(300), Some(200)), bbox, grid(300, 200)),
        (PartSize::Exact(64, 48), bbox, grid(64, 48)),
        (
            q(Some(100), None, None),
            [0.0, 0.0, 0.1, 0.2],
            grid(50, 100),
        ),
        (q(None, None, None), bbox, None),
        (PartSize::Exact(5000, 10), bbox, None),
        (PartSize::Exact(64, 48), [0.0, 0.0, 0.0, 1.0], None),
    ] {
        assert_eq!(sample_grid_for_part(sz, b), want);
    }
    assert!(grid(64, 48).is_some());
    assert_eq!(
        part_size_from_query(&query_pairs("max_size=64&width=300")).unwrap(),
        q(None, Some(300), None)
    );
    assert_eq!(
        part_size_from_query(&query_pairs("max_size=64")).unwrap(),
        q(Some(64), None, None)
    );
    assert!(
        part_size_from_query(&query_pairs("width=wide")).is_err()
            && part_size_from_query(&query_pairs("height=0")).is_err()
    );
}
#[test]
fn item_renders_are_presented_like_titiler() {
    let item = json!({ "properties": { "renders": {
        "ndvi": { "title": "NDVI", "assets": ["red", "nir"], "expression": "(nir-red)/(nir+red)", "rescale": [[-1, 1]], "colormap_name": "viridis" },
        "one_band": { "assets": ["red"], "asset_bidx": ["red|1"], "minmax_zoom": [8, 12] },
        "no_assets": { "expression": "b1*2" },
        "rgb": { "assets": "visual" }
    }}});
    let renders = item_renders(&item);
    assert_eq!(
        renders.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
        ["rgb", "ndvi", "one_band", "no_assets"]
    );
    assert_eq!(
        (&renders[0].params["assets"], &renders[2].params["assets"]),
        (&json!(["visual"]), &json!(["red|bidx=1"]))
    );
    assert!(renders[2].params.get("asset_bidx").is_none() && !renders[3].valid && renders[1].valid);
    assert_eq!(
        urlencode_doseq(&renders[1].params),
        "title=NDVI&assets=red&assets=nir&rescale=%5B-1%2C+1%5D&expression=%28nir-red%29%2F%28nir%2Bred%29&colormap_name=viridis"
    );
    assert_eq!(
        urlencode_doseq(&renders[2].params),
        "assets=red%7Cbidx%3D1&minmax_zoom=8&minmax_zoom=12"
    );
    let doc = item_render_json("http://h", "/collections/c/items/i", "i", &renders[1]);
    assert_eq!(
        (
            &doc["valid"],
            &doc["links"][0]["href"],
            &doc["links"][1]["rel"]
        ),
        (
            &json!(true),
            &json!("http://h/collections/c/items/i/renders/ndvi?url=%3CItem+id%3Di%3E"),
            &json!("tilesets-map")
        )
    );
    assert!(doc["links"][1]["href"].as_str().unwrap().starts_with("http://h/collections/c/items/i/%7BtileMatrixSetId%7D/tilejson.json?url=%3CItem+id%3Di%3E&title=NDVI&"));
    assert!(
        doc["links"][2]["href"]
            .as_str()
            .unwrap()
            .contains("/WMTSCapabilities.xml?url=")
    );
    let doc = item_render_json("http://h", "/collections/c/items/i", "i", &renders[3]);
    assert_eq!(
        (doc["valid"].clone(), doc["links"].as_array().unwrap().len()),
        (json!(false), 1)
    );
    assert!(item_renders(&json!({ "properties": {} })).is_empty());
}
#[test]
fn point_values_take_band_math() {
    let (values, names) = ([json!(1060.0), json!(2386.0)], strs(&["red_b1", "nir_b1"]));
    let (v, bn, desc) = point_expression("(b2-b1)/(b2+b1);b1*2", &values, &names).unwrap();
    assert_eq!(
        (v, bn, desc),
        (
            vec![json!(0.3847939640162507), json!(2120.0)],
            strs(&["b1", "b2"]),
            strs(&["(nir_b1-red_b1)/(nir_b1+red_b1)", "red_b1*2"])
        )
    );
    assert_eq!(
        point_expression("b1+b2", &[Value::Null, json!(1.0)], &names)
            .unwrap()
            .0,
        [Value::Null]
    );
    assert!(
        point_expression("nir-red", &values, &names)
            .unwrap_err()
            .to_string()
            .starts_with("invalid request: Invalid band/asset name 'nir'")
    );
    let body = json!({ "coordinates": [1.0, 2.0], "values": [1060.0, 2386.0], "band_names": ["red_b1", "nir_b1"], "band_descriptions": ["red_b1", "nir_b1"] });
    let fix = |q: &str| {
        item_fixup(
            &["point", "1,2"],
            None,
            &query_pairs(q),
            Bytes::from(body.to_string()),
            "application/json",
        )
    };
    let doc: Value =
        serde_json::from_slice(&fix("assets=red&assets=nir&expression=b2-b1").unwrap().0).unwrap();
    assert_eq!(
        (
            &doc["values"],
            &doc["band_names"],
            &doc["band_descriptions"]
        ),
        (&json!([1326.0]), &json!(["b1"]), &json!(["nir_b1-red_b1"]))
    );
    assert_eq!(
        fix("assets=red&expression=nope").unwrap_err().status(),
        StatusCode::BAD_REQUEST
    );
}
#[test]
fn statistics_grid_follows_gdal() {
    let levels = [
        (10980, 10980),
        (5490, 5490),
        (2745, 2745),
        (1373, 1373),
        (687, 687),
    ];
    for (lvls, src, dst, want) in [
        (&levels[..], (541, 542), (541, 542), 0),
        (&levels[..], (541, 542), (512, 512), 0),
        (&levels[..], (541, 542), (300, 300), 1),
        (&levels[..], (541, 542), (64, 64), 3),
        (&levels[..], (1000, 4000), (500, 500), 1),
        (&levels[..], (10000, 10000), (100, 100), 4),
        (&levels[..1], (1000, 1000), (10, 10), 0),
    ] {
        assert_eq!(gdal_overview_level(lvls, src, dst), want);
    }
    let grid = Wgs84Grid {
        west: 0.0,
        north: 10.0,
        res: 0.5,
    };
    assert_eq!(grid.align([0.6, 8.1, 1.9, 9.4]), [0.5, 8.0, 2.0, 9.5]);
    assert_eq!(grid.align([0.5, 8.0, 2.0, 9.5]), [0.5, 8.0, 2.0, 9.5]);
    let plane = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    assert_eq!(resize_nearest(plane.clone(), (4, 2), (2, 1)), [6.0, 8.0]);
    assert_eq!(
        resize_nearest(plane.clone(), (4, 2), (2, 2)),
        [2.0, 4.0, 6.0, 8.0]
    );
    assert_eq!(
        resize_nearest(vec![1.0, 2.0], (2, 1), (4, 1)),
        [1.0, 1.0, 2.0, 2.0]
    );
    assert_eq!(resize_nearest(plane.clone(), (4, 2), (4, 2)), plane);
}
#[test]
fn scanlines_are_approximated_like_gdal() {
    let mut out = vec![(0.0, 0.0); 100];
    approx_scanline(
        &|i| (i as f64 * 2.0 + 1.0, 7.0 - i as f64 * 0.01),
        &mut out,
        0.125,
    );
    assert!((out[50].0 - 101.0).abs() < 1e-9 && (out[50].1 - 6.5).abs() < 1e-9);
    let bend = |i: usize| (i as f64, 0.4 * (i as f64 / 99.0) * (1.0 - i as f64 / 99.0));
    approx_scanline(&bend, &mut out, 0.125);
    assert!(out[49].1 == 0.0 && (bend(49).1 - 0.1).abs() < 0.001);
    let curve = |i: usize| (i as f64, 40.0 * (i as f64 / 99.0) * (1.0 - i as f64 / 99.0));
    approx_scanline(&curve, &mut out, 0.125);
    for (i, got) in out.iter().enumerate() {
        assert!((got.1 - curve(i).1).abs() <= 0.125);
    }
    let mut short = vec![(0.0, 0.0); 5];
    approx_scanline(&curve, &mut short, 0.125);
    assert_eq!(short[2], curve(2));
    let broken = |i: usize| {
        if i < 30 {
            (f64::NAN, f64::NAN)
        } else {
            (i as f64, 1.0)
        }
    };
    approx_scanline(&broken, &mut out, 0.125);
    assert!(out[10].0.is_nan() && out[60] == (60.0, 1.0));
    let wave = |i: usize| {
        (
            i as f64 * 0.37,
            300.0 * ((i as f64) / 255.0).powi(2) + (i as f64 * 0.05).sin(),
        )
    };
    let mut row = vec![(0.0, 0.0); 256];
    curved_scanline(&wave, &mut row, PICTURE_TOLERANCE);
    for (i, drawn) in row.iter().enumerate() {
        let exact = wave(i);
        assert!(
            (drawn.0 - exact.0).abs().max((drawn.1 - exact.1).abs()) <= 2.0 * PICTURE_TOLERANCE
        );
        if (drawn.0.floor(), drawn.1.floor()) != (exact.0.floor(), exact.1.floor()) {
            assert!(
                near_pixel_edge(drawn.0) || near_pixel_edge(drawn.1),
                "column {i}"
            );
        }
    }
    assert!(
        near_pixel_edge(7.001)
            && near_pixel_edge(7.999)
            && !near_pixel_edge(7.5)
            && !near_pixel_edge(7.01)
    );
    let asked = std::cell::Cell::new(0);
    let bow = |i: usize| {
        asked.set(asked.get() + 1);
        (i as f64 * 0.9, 50.0 * (i as f64 / 255.0).powi(2))
    };
    curved_scanline(&bow, &mut row, PICTURE_TOLERANCE);
    assert!(asked.get() == 5 && (row[100].1 - 50.0 * (100.0f64 / 255.0).powi(2)).abs() < 1e-9);
    curved_scanline(&broken, &mut row, PICTURE_TOLERANCE);
    assert!(row[10].0.is_nan() && row[60] == (60.0, 1.0));
}
#[test]
fn pictures_take_the_projections_pixel_in_hostile_cases() {
    use cogzilla_proj::{Ellipsoid, Sinusoidal};
    use cogzilla_tiler::Affine2D;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut pick = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let mut systems: Vec<(String, CrsModel, (f64, f64))> = [
        (3857u16, (10.0, 45.0)),
        (3395, (10.0, 45.0)),
        (4326, (10.0, 45.0)),
        (32601, (-177.0, 10.0)),
        (32631, (3.0, 50.0)),
        (32660, (177.0, 70.0)),
        (32733, (15.0, -30.0)),
        (32760, (177.0, -79.0)),
        (3031, (0.0, -80.0)),
        (3413, (-45.0, 75.0)),
        (3995, (0.0, 85.0)),
        (3035, (10.0, 52.0)),
        (3575, (10.0, 80.0)),
        (5070, (-96.0, 37.0)),
        (3338, (-154.0, 60.0)),
        (2154, (3.0, 46.5)),
        (3978, (-95.0, 60.0)),
        (2193, (173.0, -41.0)),
        (3006, (15.0, 62.0)),
    ]
    .into_iter()
    .map(|(c, h)| {
        (
            format!("EPSG:{c}"),
            CrsModel::from_epsg(u32::from(c)).unwrap(),
            h,
        )
    })
    .collect();
    systems.push((
        "sinusoidal".into(),
        cogzilla_proj::CrsModel::new(cogzilla_proj::Projection::Sinusoidal(Sinusoidal::new(
            Ellipsoid::sphere(6_371_007.181),
            0.0,
            0.0,
            0.0,
        ))),
        (20.0, 40.0),
    ));
    let world = cogzilla_proj::ORIGIN_SHIFT;
    let cases: usize = std::env::var("HOSTILE_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let (mut pixels, mut worst_off) = (0u64, 0f64);
    for case in 0..cases {
        let (name, crs, natural) = &systems[pick(systems.len())];
        let home = match pick(6) {
            0 | 1 => *natural,
            2 => (natural.0 + 60.0, natural.1),
            3 => (179.9, natural.1),
            4 => (natural.0, 84.0f64.copysign(natural.1)),
            _ => (natural.0 - 90.0, -natural.1),
        };
        let (mercator, view) = (pick(3) != 0, pick(7));
        let bounds: [f64; 4] = if mercator {
            let z = [0u8, 1, 2, 3, 5, 8, 12, 16, 20][pick(9)];
            let n = 1u32 << z;
            let (mx, my) = lonlat_deg_to_mercator(home.0.clamp(-179.99, 179.99), home.1);
            let hx = (((mx + world) / (2.0 * world) * f64::from(n)) as u32).min(n - 1);
            let hy = (((world - my) / (2.0 * world) * f64::from(n)) as u32).min(n - 1);
            let (x, y) = match view {
                0..=2 => (hx, hy),
                3 => ((hx + 1) % n, hy),
                4 => (0, hy),
                5 => (n - 1, hy),
                _ => (hx, if home.1 > 0.0 { 0 } else { n - 1 }),
            };
            let [a, b, c, d] = tile_bounds_3857(TileCoord::new(z, x, y)).to_array();
            [a, b, c, d]
        } else {
            match view {
                0 | 1 => [home.0 - 0.5, home.1 - 0.5, home.0 + 0.5, home.1 + 0.5],
                2 => [
                    home.0 - 0.001,
                    home.1 - 0.001,
                    home.0 + 0.001,
                    home.1 + 0.001,
                ],
                3 => [-180.0, -90.0, 180.0, 90.0],
                4 => [-200.0, -95.0, 200.0, 95.0],
                5 => [170.0, home.1 - 10.0, 190.0, home.1 + 10.0],
                _ => [
                    -180.0,
                    80.0f64.copysign(home.1).min(90.0f64.copysign(home.1)),
                    180.0,
                    80.0f64.copysign(home.1).max(90.0f64.copysign(home.1)),
                ],
            }
        };
        let (grid_w, grid_h) = [
            (256, 256),
            (512, 512),
            (1024, 1024),
            (4096, 64),
            (37, 1000),
            (10, 10),
            (2048, 2048),
            (1531, 311),
        ][pick(8)];
        let block = [grid_w, 512.min(grid_w), 100.min(grid_w)][pick(3)];
        let (dx, dy) = (
            (bounds[2] - bounds[0]) / grid_w as f64,
            (bounds[3] - bounds[1]) / grid_h as f64,
        );
        let project = |a: f64, u: f64| {
            if mercator && matches!(*crs, CrsModel::WEB_MERCATOR) {
                return (a, u);
            }
            let (lon, lat) = if mercator {
                mercator_to_lonlat_deg(a, u)
            } else {
                (a, u)
            };
            crs.from_lonlat_deg_raw(lon, lat)
        };
        let h = if mercator && matches!(*crs, CrsModel::WEB_MERCATOR) {
            lonlat_deg_to_mercator(home.0, home.1)
        } else {
            crs.from_lonlat_deg_raw(home.0, home.1)
        };
        let centre = if h.0.is_finite() && h.1.is_finite() {
            h
        } else {
            (0.0, 0.0)
        };
        let (p, q) = (
            project((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0),
            project(
                (bounds[0] + bounds[2]) / 2.0 + dx,
                (bounds[1] + bounds[3]) / 2.0,
            ),
        );
        let step = (q.0 - p.0).hypot(q.1 - p.1);
        let res = (if step.is_finite() && step > 0.0 {
            step
        } else {
            10.0
        }) * [0.05, 0.7, 1.0, 1.7, 30.0][pick(5)];
        let turn = [0.0f64, 0.0, 30.0, 90.0, -137.0][pick(5)].to_radians();
        let side = [1u32 << 20, 1000, 257][pick(3)];
        let (half, cos, sin) = (f64::from(side) / 2.0, turn.cos() * res, turn.sin() * res);
        let Some(to_pixel) = (Affine2D {
            a: cos,
            b: sin,
            c: centre.0 - cos * half - sin * half,
            d: sin,
            e: -cos,
            f: centre.1 - sin * half + cos * half,
        })
        .invert() else {
            continue;
        };
        let rows: Vec<usize> = if grid_h <= 24 {
            (0..grid_h).collect()
        } else {
            (0..24).map(|k| k * (grid_h - 1) / 23).collect()
        };
        let mut row_positions = vec![(0f64, 0f64); grid_w];
        for &j in &rows {
            let up = bounds[3] - (j as f64 + 0.5) * dy;
            let exact = |i: usize| {
                let (x, y) = project(bounds[0] + (i as f64 + 0.5) * dx, up);
                to_pixel.forward(x, y)
            };
            row_source_positions(&exact, block, true, &mut row_positions);
            for (i, &drawn) in row_positions.iter().enumerate() {
                let real = exact(i);
                assert_eq!(
                    source_cell(drawn, (side, side), true, || exact(i)),
                    source_cell(real, (side, side), true, || real),
                    "case {case} {name}"
                );
                pixels += 1;
                let reach = f64::from(side) + 2.0;
                if drawn.0.is_finite()
                    && drawn.1.is_finite()
                    && real.0 > -2.0
                    && real.1 > -2.0
                    && real.0 < reach
                    && real.1 < reach
                {
                    worst_off =
                        worst_off.max((drawn.0 - real.0).abs().max((drawn.1 - real.1).abs()));
                }
            }
        }
    }
    assert!(pixels > 1_000_000 && worst_off <= 2.0 * PICTURE_TOLERANCE);
}
#[test]
fn rows_that_jump_turn_or_break_are_not_drawn_across() {
    let (mut worst_jump, mut worst_kink) = (0f64, 0f64);
    for &points in &[10usize, 11, 64, 255, 256, 257, 512, 1000] {
        let (n, mut row) = ((points - 1) as f64, vec![(0.0, 0.0); points]);
        for at in 0..points - 1 {
            for &jump in &[
                0.2, 0.5, 0.9, 1.0, 1.5, 2.0, 2.6, 3.0, 5.0, 7.9, 12.0, 100.0,
            ] {
                for &bend in &[0.0, 1.0, -2.0 / 3.0, 2.0 / 3.0, -2.0, 6.0] {
                    let j = jump * PICTURE_TOLERANCE;
                    let real = |i: usize| {
                        let x = i as f64 / n;
                        let step = if i > at { j } else { 0.0 };
                        (
                            i as f64 * 0.83
                                + 0.4 * x * x
                                + step
                                + bend * j * 8.0 * x * (x - 0.5) * (x - 1.0),
                            100.0 + 3.0 * x - step,
                        )
                    };
                    curved_scanline(&real, &mut row, PICTURE_TOLERANCE);
                    for (i, d) in row.iter().enumerate() {
                        let w = real(i);
                        worst_jump = worst_jump.max((d.0 - w.0).abs().max((d.1 - w.1).abs()));
                    }
                }
            }
            for &turn in &[0.5, 1.0, 3.0, 10.0, 40.0, 1000.0] {
                let t = turn * PICTURE_TOLERANCE / n;
                let real = |i: usize| {
                    (
                        i as f64 * 1.3,
                        7.0 + t * (i as f64 - at as f64 - 0.5).abs() * 4.0,
                    )
                };
                curved_scanline(&real, &mut row, PICTURE_TOLERANCE);
                for (i, d) in row.iter().enumerate() {
                    worst_kink = worst_kink.max((d.1 - real(i).1).abs());
                }
            }
            for hole in [
                (f64::NAN, 1.0),
                (1.0, f64::NAN),
                (f64::INFINITY, 1.0),
                (f64::NAN, f64::NAN),
            ] {
                let end = (at + points / 4 + 2).min(points);
                let real = |i: usize| {
                    if (at..end).contains(&i) {
                        hole
                    } else {
                        (i as f64 * 0.5, 9.0)
                    }
                };
                curved_scanline(&real, &mut row, PICTURE_TOLERANCE);
                let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
                for (i, d) in row.iter().enumerate() {
                    let w = real(i);
                    assert!(same(d.0, w.0) && same(d.1, w.1));
                }
            }
        }
    }
    assert!(worst_jump <= 2.0 * PICTURE_TOLERANCE && worst_kink <= 2.0 * PICTURE_TOLERANCE);
}
#[test]
fn item_pictures_with_options_on_assets_go_to_the_search_routes() {
    let tile = ["tiles", "WebMercatorQuad", "11", "1059", "746.png"];
    let yes: &[(&[&str], &str)] = &[
        (
            &["tiles", "WebMercatorQuad", "11", "1059", "746.npy"],
            "assets=red",
        ),
        (
            &["tiles", "WebMercatorQuad", "11", "1059", "746.tif"],
            "assets=red",
        ),
        (
            &["tiles", "WebMercatorQuad", "11", "1059", "746.tiff"],
            "assets=red",
        ),
        (
            &["tiles", "WebMercatorQuad", "11", "1059", "746"],
            "assets=red&format=npy",
        ),
        (&["bbox", "6.3,43.6,6.5,43.8.npy"], "assets=red"),
        (&["bbox", "6.3,43.6,6.5,43.8", "64x64.tif"], "assets=red"),
        (&tile, "assets=red%7Cexpression=b1*2"),
        (&tile, "assets=visual%7Cbidx=1&assets=red%7Cbidx=1"),
        (&tile, "assets=visual%7Cbidx=3,1&assets=red"),
        (&["bbox", "6,43,7,44.png"], "assets=red%7Cexpression=b1*2"),
        (
            &["bbox", "6,43,7,44", "256x256.png"],
            "assets=red%7Cexpression=b1*2",
        ),
    ];
    let no: &[(&[&str], &str)] = &[
        (&["bbox", "6.3,43.6,6.5,43.8", "64x64.png"], "assets=red"),
        (
            &["bbox", "6.3,43.6,6.5,43.8", "64x64"],
            "assets=red&format=npy",
        ),
        (&["preview.npy"], "assets=red"),
        (&tile, "assets=red"),
        (&tile, "assets=visual"),
        (&tile, "assets=red&assets=green&expression=b1/b2"),
        (&tile, "assets=visual%7Cbidx=1"),
        (&["preview.png"], "assets=red%7Cexpression=b1*2"),
        (&["info"], "assets=red%7Cexpression=b1*2"),
        (&["statistics"], "assets=red%7Cexpression=b1*2"),
        (&["point", "6,43"], "assets=red%7Cexpression=b1*2"),
        (
            &["bbox", "6,43,7,44", "assets"],
            "assets=red%7Cexpression=b1*2",
        ),
        (
            &["tiles", "WGS1984Quad", "11", "1059", "746.png"],
            "assets=red%7Cexpression=b1*2",
        ),
        (&tile, "assets=red%7Cbidx=x&assets=green"),
        (&["bbox", "6,43,7,44"], "assets=red%7Cexpression=b1*2"),
        (
            &["bbox", "6,43,7,44", "64x64"],
            "assets=red%7Cexpression=b1*2",
        ),
    ];
    for &(r, q) in yes {
        assert!(is_item_picture_by_asset(r, &query_pairs(q)), "{r:?} {q}");
    }
    for &(r, q) in no {
        assert!(!is_item_picture_by_asset(r, &query_pairs(q)), "{r:?} {q}");
    }
}
#[test]
fn an_array_asked_for_as_a_geotiff_is_one() {
    let opts = cogzilla_tiff::geotiff::GeoTiffWriteOptions::default();
    let npy = npy_array(
        &[1.0, f32::NAN, 3.0, 4.0],
        2,
        2,
        1,
        SampleType::Uint16,
        true,
        None,
    );
    let (tiff, kind) = npy_to_geotiff(npy.clone(), 2, 1, [8.0, 45.0, 9.0, 46.0], 4326, true);
    assert_eq!(
        (kind, &tiff[..4], u16::from_le_bytes([tiff[8], tiff[9]])),
        (crate::http::format::GEOTIFF_CONTENT_TYPE, &b"II*\0"[..], 15)
    );
    // 2-band Uint16 with return_mask=true uses an internal 1-bit mask IFD (#2990)
    // rather than an ExtraSamples alpha band, preserving the 2 data planes intact.
    let parsed = cogzilla_tiff::parse_cog(&tiff).expect("valid geotiff");
    let ifd = parsed.full_res();
    assert_eq!(ifd.samples_per_pixel, 2);
    assert!(
        ifd.mask_ifd.is_some(),
        "2-band u16 mask must use internal IFD"
    );
    assert_eq!(
        &tiff[ifd.tile_offsets[0] as usize..ifd.tile_offsets[0] as usize + 8],
        &[1, 0, 0, 0, 3, 0, 4, 0]
    );
    assert_eq!(
        cogzilla_tiler::output::finalize::finalize_staged(
            cogzilla_tiler::output::finalize::StagedInput::Npy {
                bytes: npy.clone(),
                width: 2,
                height: 1,
            },
            cogzilla_tiler::output::finalize::FinalDestination::Passthrough("application/x-binary"),
        )
        .unwrap(),
        (npy, "application/x-binary")
    );
    let png = Bytes::from_static(b"\x89PNG....");
    assert_eq!(
        cogzilla_tiler::output::finalize::finalize_staged(
            cogzilla_tiler::output::finalize::StagedInput::Final {
                bytes: png.clone(),
                content_type: "image/png",
            },
            cogzilla_tiler::output::finalize::FinalDestination::GeoTiff {
                grid: cogzilla_tiler::output::finalize::FinalGrid {
                    width: 2,
                    height: 1,
                    bbox: [0.0, 0.0, 1.0, 1.0],
                    epsg: 3857,
                    return_mask: true,
                    tiff_options: opts,
                },
                nodata: None,
            },
        )
        .unwrap()
        .0,
        png
    );
}
#[test]
fn assets_take_titilers_options() {
    let parse = |q: &str| parse_assets(&query_pairs(q));
    let spec = |name: &str, indexes: Option<Vec<u16>>, expression: Option<&str>| AssetSpec {
        name: name.into(),
        indexes,
        expression: expression.map(str::to_string),
    };
    assert_eq!(
        parse("assets=red&assets=nir").unwrap(),
        [spec("red", None, None), spec("nir", None, None)]
    );
    assert_eq!(
        parse("assets=visual%7Cbidx%3D3,2,1&assets=red,nir").unwrap(),
        [
            spec("visual", Some(vec![3, 2, 1]), None),
            spec("red", None, None),
            spec("nir", None, None)
        ]
    );
    assert_eq!(
        parse("assets=red%7Cexpression%3Db1*2%7Cnope%3D1%7Cbands%3Dx").unwrap(),
        [spec("red", None, Some("b1*2"))]
    );
    for bad in [
        "assets=visual%7Cbidx",
        "assets=visual%7Cbidx%3Dx",
        "assets=visual%7Cbidx%3D1,",
    ] {
        assert_eq!(
            parse(bad).unwrap_err().status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad}"
        );
    }
    assert_eq!(
        parse("assets=%7Cbidx%3D1").unwrap_err().status(),
        StatusCode::BAD_REQUEST
    );
    let pixel = |s: &AssetSpec, as_band: bool| {
        let (plan, described) = asset_bands(s, 3, as_band)?;
        let mut out = Vec::new();
        plan.pixel(&[109.0, 79.0, 46.0], &mut out);
        Ok::<_, TilerError>((out, described))
    };
    assert_eq!(
        pixel(&spec("visual", None, None), false).unwrap(),
        (
            vec![109.0, 79.0, 46.0],
            strs(&["visual_b1", "visual_b2", "visual_b3"])
        )
    );
    assert_eq!(
        pixel(&spec("visual", Some(vec![3, 1]), None), false).unwrap(),
        (vec![46.0, 109.0], strs(&["visual_b3", "visual_b1"]))
    );
    assert_eq!(
        pixel(&spec("visual", None, Some("b1+b2;b3")), false).unwrap(),
        (vec![188.0, 46.0], strs(&["visual_b1+b2", "visual_b3"]))
    );
    assert_eq!(
        pixel(&spec("visual", Some(vec![3]), Some("b1*2")), false)
            .unwrap()
            .0,
        [218.0]
    );
    assert_eq!(
        pixel(&spec("visual", Some(vec![2]), None), true).unwrap(),
        (vec![79.0], strs(&["visual"]))
    );
    assert_eq!(
        pixel(&spec("visual", None, None), true)
            .unwrap_err()
            .to_string(),
        "invalid request: Can't use `asset_as_band` for multibands asset"
    );
    assert_eq!(
        pixel(&spec("visual", Some(vec![9]), None), false)
            .unwrap_err()
            .to_string(),
        "invalid request: band index 9 out of range (not in (1, 2, 3))"
    );
    assert_eq!(
        asset_bands(&spec("red", Some(vec![0]), None), 1, false)
            .err()
            .unwrap()
            .to_string(),
        "invalid request: band index 0 out of range (not in (1,))"
    );
    let planes = asset_bands(&spec("v", None, Some("b2/b1")), 2, false)
        .unwrap()
        .0
        .planes(&[vec![2.0, 0.0], vec![1.0, 1.0]]);
    assert_eq!((planes[0][0], planes[0][1]), (0.5, f64::MAX));
}
#[test]
fn the_renderer_gets_what_it_can_draw() {
    let run = |q: &str| {
        let mut pq = crate::http::query::parse_query(Some(q));
        let query = check_mosaic_query(&pq, &query_pairs(q)).map_err(|r| r.status())?;
        let names = renderer_assets(&mut pq, &query).map_err(|r| r.status())?;
        Ok::<_, StatusCode>((names, pq.bidx, pq.expr_raw, query.asset_as_band))
    };
    let planes = |q: &str| {
        let pq = crate::http::query::parse_query(Some(q));
        wants_planes(&pq, &check_mosaic_query(&pq, &query_pairs(q)).unwrap())
    };
    assert_eq!(
        run("assets=visual").unwrap(),
        (strs(&["visual"]), vec![], None, false)
    );
    assert_eq!(run("assets=visual&bidx=2").unwrap().1, vec![2]);
    assert_eq!(
        run("assets=visual&asset_bidx=visual%7C2").unwrap().1,
        vec![2]
    );
    assert_eq!(
        run("assets=visual%7Cbidx%3D3,2,1").unwrap(),
        (strs(&["visual"]), vec![3, 2, 1], None, false)
    );
    assert_eq!(
        run("assets=red%7Cexpression%3Db1*2").unwrap().2.as_deref(),
        Some("b1*2")
    );
    assert_eq!(
        run("assets=red%7Cbidx%3D1&assets=nir&asset_as_band=true&expression=b2-b1").unwrap(),
        (strs(&["red", "nir"]), vec![], Some("b2-b1".into()), true)
    );
    assert_eq!(
        run("assets=red&assets=nir&expression=nir-red").unwrap_err(),
        StatusCode::BAD_REQUEST
    );
    for q in [
        "assets=visual",
        "assets=visual%7Cbidx%3D3,2,1",
        "assets=red%7Cexpression%3Db1*2",
        "assets=red&assets=green&assets=blue",
        "assets=red%7Cbidx%3D1&assets=nir&asset_as_band=true&expression=b2-b1",
        "assets=visual&pixel_selection=median",
    ] {
        assert!(run(q).is_ok() && !planes(q), "{q}");
    }
    for q in [
        "assets=red&assets=nir",
        "assets=red&assets=green&assets=blue&assets=nir",
        "assets=visual&pixel_selection=lastbandlow",
        "assets=red&assets=nir&expression=b1;b2",
    ] {
        assert!(planes(q), "{q}");
    }
    for q in [
        "assets=visual%7Cbidx%3D2&assets=nir",
        "assets=visual%7Cbidx%3D1,2",
        "assets=visual%7Cbidx%3D1&expression=b1*2",
        "assets=visual%7Cexpression%3Db1;b2",
        "assets=red%7Cexpression%3Db1*2&assets=nir",
        "assets=red%7Cexpression%3Db1*2&expression=b1%2B1",
    ] {
        assert_eq!(run(q).unwrap_err(), StatusCode::BAD_REQUEST, "{q}");
        assert!(planes(q), "{q}");
    }
    assert_eq!(
        run("assets=red&asset_as_band=perhaps").unwrap_err(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        run("assets=,").unwrap_err(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
}
#[test]
fn statistics_options_are_titilers() {
    let (opts, cover) = stats_options(&query_pairs("assets=red")).unwrap();
    assert_eq!(
        (
            opts.categorical,
            opts.percentiles,
            opts.bins,
            opts.range,
            cover
        ),
        (false, vec![2, 98], Bins::Count(10), None, 10)
    );
    let (opts, cover) = stats_options(&query_pairs("categorical=true&c=1&c=2.5&p=5&p=95&histogram_bins=4&histogram_range=0,2000.5&cover_scale=4")).unwrap();
    assert_eq!(
        (
            opts.categorical,
            opts.categories,
            opts.percentiles,
            opts.bins,
            opts.range,
            cover
        ),
        (
            true,
            vec![1.0, 2.5],
            vec![5, 95],
            Bins::Count(4),
            Some((0.0, 2000.5)),
            4
        )
    );
    assert_eq!(
        stats_options(&query_pairs("histogram_bins=0,100,255"))
            .unwrap()
            .0
            .bins,
        Bins::Edges(vec![0.0, 100.0, 255.0])
    );
    for bad in [
        "categorical=maybe",
        "c=x",
        "p=101",
        "p=1.5",
        "histogram_bins=ten",
        "histogram_bins=0",
        "histogram_bins=3,2,1",
        "histogram_range=5",
        "histogram_range=9,1",
        "cover_scale=0",
        "cover_scale=1001",
    ] {
        assert_eq!(
            stats_options(&query_pairs(bad)).unwrap_err().status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad}"
        );
    }
}
#[test]
fn tile_limits_cover_the_bounds() {
    for (z, b, want) in [
        (
            8,
            [5.0, 43.5, 12.0, 48.0],
            json!({ "tileMatrix": "8", "minTileRow": 88, "maxTileRow": 93, "minTileCol": 131, "maxTileCol": 136 }),
        ),
        (
            7,
            [6.0, 44.0, 8.0, 46.0],
            json!({ "tileMatrix": "7", "minTileRow": 45, "maxTileRow": 46, "minTileCol": 66, "maxTileCol": 66 }),
        ),
        (
            0,
            [-180.0, -90.0, 180.0, 90.0],
            json!({ "tileMatrix": "0", "minTileRow": 0, "maxTileRow": 0, "minTileCol": 0, "maxTileCol": 0 }),
        ),
        (
            3,
            [-180.0, -90.0, 180.0, 90.0],
            json!({ "tileMatrix": "3", "minTileRow": 0, "maxTileRow": 7, "minTileCol": 0, "maxTileCol": 7 }),
        ),
    ] {
        assert_eq!(tile_limits(z, b), want);
    }
}
#[test]
fn query_strings_are_written_like_python() {
    assert_eq!(quote_plus("(b1-b2)/(b1+b2)"), "%28b1-b2%29%2F%28b1%2Bb2%29");
    assert_eq!(quote_plus("a b~c_d.e"), "a+b~c_d.e");
}
#[test]
fn tile_coordinates_are_parsed() {
    assert!(parse_zxy("3", "7", 7).unwrap().is_some());
    assert!(
        parse_zxy("3", "8", 0).unwrap().is_none() && parse_zxy("31", "0", 0).unwrap().is_none()
    );
    assert_eq!(
        parse_zxy("x", "0", 0).unwrap_err().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
}
#[test]
fn bounds_are_written_as_python_writes_floats() {
    for (g, w) in [
        (6.0, "6.0"),
        (43.580390855607845, "43.580390855607845"),
        (-0.0, "0.0"),
        (0.00001, "1e-05"),
        (-0.00001234, "-1.234e-05"),
        (0.0001, "0.0001"),
        (1e16, "1e+16"),
        (1234567890123456.0, "1234567890123456.0"),
        (-20037508.342789244, "-20037508.342789244"),
    ] {
        assert_eq!(python_float(g), w);
    }
}
#[test]
fn a_nodata_the_samples_cannot_hold_is_refused() {
    use cogzilla_tiler::SampleType as T;
    assert!(
        nodata_fits(1000.0, T::Uint16)
            && nodata_fits(1000.5, T::Uint16)
            && nodata_fits(-1.0, T::Int16)
    );
    for bad in [f64::NAN, f64::INFINITY, -1.0, 70000.0] {
        assert!(!nodata_fits(bad, T::Uint16));
    }
    assert!(!nodata_fits(256.0, T::Uint8) && nodata_fits(f64::NAN, T::Float32));
}
#[test]
fn item_pictures_say_where_they_lie() {
    let said = |sub: &[&str], q: &str| {
        let r = item_placed(empty_resp(StatusCode::OK), sub, q);
        hdr(&r, "content-bbox").zip(hdr(&r, "content-crs"))
    };
    let (bbox, sys) = said(
        &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
        "assets=visual",
    )
    .unwrap();
    assert!(
        sys == crs_uri(3857) && bbox.starts_with("-20037508.34278") && bbox.split(',').count() == 4
    );
    assert_eq!(
        said(&["bbox", "6.3,43.6,6.5,43.8.png"], "assets=visual").unwrap(),
        ("6.3,43.6,6.5,43.8".into(), crs_uri(4326))
    );
    assert_eq!(
        said(
            &["bbox", "701000,5404000,720000,5420000", "64x64.png"],
            "coord_crs=epsg:3857"
        )
        .unwrap(),
        (
            "701000.0,5404000.0,720000.0,5420000.0".into(),
            crs_uri(3857)
        )
    );
    let ogc = "<http://www.opengis.net/def/crs/OGC/0/CRS84>".to_string();
    for (sub, q, want) in [
        (
            &["bbox", "6.3,43.6,6.5,43.8.png"][..],
            "dst_crs=EPSG%3A3857",
            crs_uri(3857),
        ),
        (
            &["bbox", "701000,5404000,720000,5420000.png"],
            "coord_crs=epsg:3857&dst_crs=epsg:4326",
            crs_uri(4326),
        ),
        (
            &["bbox", "6.3,43.6,6.5,43.8.png"],
            "dst_crs=epsg:32631",
            crs_uri(32631),
        ),
        (
            &["bbox", "765000,4832000,782000,4855000.png"],
            "coord_crs=epsg:32631",
            crs_uri(32631),
        ),
        (
            &["bbox", "6.3,43.6,6.5,43.8.png"],
            "dst%5Fcrs=EPSG:3857",
            crs_uri(3857),
        ),
        (
            &["bbox", "6.3,43.6,6.5,43.8.png"],
            "dst_crs=epsg:3857&dst_crs=epsg:4326",
            crs_uri(4326),
        ),
        (
            &["bbox", "6.3,43.6,6.5,43.8.png"],
            "coord_crs=OGC:CRS84",
            ogc.clone(),
        ),
        (
            &["bbox", "701000,5404000,720000,5420000.png"],
            "coord_crs=epsg:3857&dst_crs=OGC%3ACRS84",
            ogc,
        ),
    ] {
        assert_eq!(said(sub, q).unwrap().1, want, "{sub:?} {q}");
    }
    for (sub, q) in [
        (&["bbox", "6.3,43.6,6.5,43.8.png"][..], "dst_crs=epsg:4275"),
        (&["tiles", "WebMercatorQuad", "1", "2", "0.png"], ""),
        (&["tiles", "WGS1984Quad", "0", "0", "0.png"], ""),
        (&["preview.png"], ""),
        (&["info"], ""),
        (
            &["tiles", "WebMercatorQuad", "0", "0", "0.png"],
            "buffer=10",
        ),
    ] {
        assert_eq!(said(sub, q), None, "{sub:?} {q}");
    }
    assert!(said(&["tiles", "WebMercatorQuad", "0", "0", "0.png"], "buffer=0").is_some());
    assert!(
        hdr(
            &item_placed(
                empty_resp(StatusCode::NOT_FOUND),
                &["bbox", "6.3,43.6,6.5,43.8.png"],
                ""
            ),
            "content-bbox"
        )
        .is_none()
    );
    let utm_tile = Response::builder()
        .status(StatusCode::OK)
        .header("content-bbox", "500000,4800000,510000,4810000")
        .header("content-crs", crs_uri(32631))
        .body(super::super::RespBody::empty())
        .unwrap();
    let res = item_placed(utm_tile, &["tiles", "UTM31N", "0", "0", "0.png"], "");
    assert_eq!(
        (hdr(&res, "content-crs"), hdr(&res, "content-bbox")),
        (
            Some(crs_uri(32631)),
            Some("500000.0,4800000.0,510000.0,4810000.0".into())
        )
    );
}
#[test]
fn rgba_to_npy_u8_writes_chw_planes_and_optional_mask() {
    let rgba = [10u8, 20, 30, 255, 40, 50, 60, 0];
    let with_mask = rgba_to_npy_u8(&rgba, 2, 1, false, true);
    assert!(with_mask.starts_with(b"\x93NUMPY"));
    let (h1, b1) = parse_npy_hdr(&with_mask);
    assert!(
        h1.contains("'|u1'") && h1.contains("(4, 1, 2)") && b1 == [10, 40, 20, 50, 30, 60, 255, 0]
    );
    let no_mask = rgba_to_npy_u8(&rgba, 2, 1, false, false);
    let (h2, b2) = parse_npy_hdr(&no_mask);
    assert!(h2.contains("(3, 1, 2)") && b2 == [10, 40, 20, 50, 30, 60]);
    let grey = rgba_to_npy_u8(&[77, 77, 77, 255], 2, 1, true, true);
    let (h3, b3) = parse_npy_hdr(&grey);
    assert!(h3.contains("(2, 1, 2)") && b3 == [77, 0, 255, 0]);
}
#[test]
fn a_normalized_index_over_assets_is_band_math() {
    let asked = |q: &str, ext: Option<&str>| {
        let mut pq = crate::http::query::parse_query(Some(q));
        let idx = normalized_index_as_band_math(&mut pq, ext);
        assert_eq!(idx, pq.algorithm.is_none(), "{q}");
        (pq.algorithm, pq.expr_raw, pq.rescale)
    };
    let math = (None, Some("(b2-b1)/(b2+b1)".to_string()));
    let (a, e, r) = asked(
        "assets=red&assets=nir&algorithm=normalizedIndex",
        Some("png"),
    );
    assert_eq!(
        ((a, e), r),
        (
            math.clone(),
            vec![crate::http::query::RescaleSpec::Numeric(-1.0, 1.0)]
        )
    );
    let (a, e, r) = asked(
        "assets=red&assets=nir&algorithm=normalizedIndex&rescale=0,1",
        None,
    );
    assert_eq!(
        ((a, e), r),
        (
            math.clone(),
            vec![crate::http::query::RescaleSpec::Numeric(0.0, 1.0)]
        )
    );
    for (q, ext) in [
        (
            "assets=red&assets=nir&algorithm=normalizedIndex",
            Some("npy"),
        ),
        (
            "assets=red&assets=nir&algorithm=normalizedIndex&format=tif",
            None,
        ),
    ] {
        let (a, e, r) = asked(q, ext);
        assert!((a, e) == math && r.is_empty(), "{q}");
    }
    for (q, ext) in [
        ("assets=visual&algorithm=normalizedIndex", Some("png")),
        (
            "assets=red&assets=nir&algorithm=normalizedIndex",
            Some("bin"),
        ),
        (
            "assets=red&assets=nir&algorithm=normalizedIndex&expression=b1",
            Some("png"),
        ),
        ("assets=red&assets=nir&algorithm=hillshade", Some("png")),
    ] {
        assert!(asked(q, ext).0.is_some(), "{q}");
    }
}
#[test]
fn algorithms_on_a_mosaic_s_bands() {
    let nan = f64::NAN;
    let bands = vec![
        vec![1.0, 10.0, nan],
        vec![2.0, nan, nan],
        vec![4.0, 20.0, nan],
    ];
    let first = |a: BandAlgorithm| {
        a.apply(bands.clone(), true, 3, (1.0, 1.0))
            .unwrap()
            .0
            .remove(0)
    };
    assert_eq!(first(BandAlgorithm::Min)[..2], [1.0, 10.0]);
    assert_eq!(first(BandAlgorithm::Sum)[..2], [7.0, 30.0]);
    assert_eq!(first(BandAlgorithm::Mean)[..2], [7.0 / 3.0, 15.0]);
    assert_eq!(first(BandAlgorithm::Median)[..2], [2.0, 15.0]);
    let var = first(BandAlgorithm::Var);
    assert!(
        (var[0] - 7.0 / 3.0).abs() < 1e-12
            && (var[1] - 50.0).abs() < 1e-12
            && first(BandAlgorithm::Std)[2].is_nan()
    );
    assert_eq!(first(BandAlgorithm::Grayscale)[0], 1.0);
    assert!(
        (BandAlgorithm::Grayscale
            .apply(bands, false, 3, (1.0, 1.0))
            .unwrap()
            .0[0][0]
            - 1.929)
            .abs()
            < 1e-12
    );
    assert!(
        BandAlgorithm::Grayscale
            .apply(vec![vec![1.0]], true, 1, (1.0, 1.0))
            .is_err()
    );
    assert_eq!(
        BandAlgorithm::Bitonal
            .apply(vec![vec![127.0, 128.0, nan]], true, 1, (1.0, 1.0))
            .unwrap()
            .0[0][..2],
        [0.0, 255.0]
    );
    let (cast, desc) = BandAlgorithm::Cast
        .apply(vec![vec![300.0, -1.0, 255.9]], true, 1, (1.0, 1.0))
        .unwrap();
    assert_eq!(
        (cast[0].as_slice(), desc.len()),
        (&[44.0, 255.0, 255.0][..], 0)
    );
    assert_eq!(
        BandAlgorithm::Ceil
            .apply(vec![vec![255.5]], false, 1, (1.0, 1.0))
            .unwrap()
            .0[0],
        [0.0]
    );
    assert_eq!(
        BandAlgorithm::TerrainRgb {
            interval: 0.1,
            baseval: -10000.0
        }
        .apply(vec![vec![100.0]], true, 1, (1.0, 1.0))
        .unwrap(),
        (
            vec![vec![1.0], vec![138.0], vec![136.0]],
            strs(&["terrain_r", "terrain_g", "terrain_b"])
        )
    );
    assert_eq!(
        BandAlgorithm::Terrarium
            .apply(vec![vec![100.0]], true, 1, (1.0, 1.0))
            .unwrap()
            .0,
        [vec![128.0], vec![100.0], vec![0.0]]
    );
    // Parse valid & invalid params across DEM/terrain algorithms.
    for (name, params, want) in [
        ("aspect", None, BandAlgorithm::Aspect { buffer: 3, z: 1.0 }),
        (
            "multidirectional_hillshade",
            None,
            BandAlgorithm::MultidirectionalHillshade {
                altitude: 30.0,
                buffer: 3,
                z: 1.0,
            },
        ),
        (
            "shaded_relief",
            Some(r#"{"multidirectional":true,"blend_intensity":0.5,"minz":0,"maxz":100}"#),
            BandAlgorithm::ShadedRelief {
                azimuth: 45.0,
                altitude: 45.0,
                buffer: 3,
                z: 1.0,
                blend_intensity: 0.5,
                multidirectional: true,
                minz: 0.0,
                maxz: 100.0,
                cast_shadows: false,
                ambient_svf: 0.0,
                shadow_radius: 32,
                penumbra_deg: 0.53,
            },
        ),
        (
            "terrainrgb",
            Some(r#"{"interval":1}"#),
            BandAlgorithm::TerrainRgb {
                interval: 1.0,
                baseval: -10000.0,
            },
        ),
        (
            "terrain-rgb",
            None,
            BandAlgorithm::TerrainRgb {
                interval: 0.1,
                baseval: -10000.0,
            },
        ),
        (
            "mapbox",
            None,
            BandAlgorithm::TerrainRgb {
                interval: 0.1,
                baseval: -10000.0,
            },
        ),
        ("tri", None, BandAlgorithm::Tri),
        ("roughness", None, BandAlgorithm::Roughness),
        (
            "tpi",
            Some(r#"{"radius":4}"#),
            BandAlgorithm::Tpi { radius: 4 },
        ),
        (
            "svf",
            Some(r#"{"radius":16,"directions":8,"z_exaggeration":1.5}"#),
            BandAlgorithm::Svf {
                radius: 16,
                directions: 8,
                z: 1.5,
            },
        ),
        (
            "openness",
            Some(r#"{"kind":"negative","radius":12,"directions":8}"#),
            BandAlgorithm::Openness {
                kind: cogzilla_tiler::OpennessKind::Negative,
                radius: 12,
                directions: 8,
                z: 1.0,
            },
        ),
        (
            "shadows",
            Some(r#"{"azimuth":180,"altitude":20,"radius":16,"penumbra_deg":0}"#),
            BandAlgorithm::Shadows {
                azimuth: 180.0,
                altitude: 20.0,
                radius: 16,
                z: 1.0,
                penumbra_deg: 0.0,
            },
        ),
    ] {
        assert_eq!(
            BandAlgorithm::parse(name, params).unwrap(),
            Some(want),
            "{name}"
        );
    }
    assert!(
        matches!(BandAlgorithm::parse("contours", Some(r#"{"increment":2.5}"#)), Ok(Some(BandAlgorithm::Contours { increment, .. })) if increment == 2.5)
    );
    assert!(matches!(
        BandAlgorithm::parse("curvature", Some(r#"{"kind":"profile"}"#)),
        Ok(Some(BandAlgorithm::Curvature {
            kind: cogzilla_tiler::CurvatureKind::Profile,
            buffer: 3,
            ..
        }))
    ));
    for (name, bad) in [
        ("aspect", r#"{"buffer":100}"#),
        ("multidirectional_hillshade", r#"{"altitude":120}"#),
        ("shaded_relief", r#"{"blend_intensity":2.0}"#),
        ("hillshade", r#"{"azimuth":400}"#),
        ("contours", r#"{"increment":1000}"#),
        ("tpi", r#"{"radius":33}"#),
        ("svf", r#"{"radius":65}"#),
        ("svf", r#"{"directions":3}"#),
    ] {
        assert!(
            BandAlgorithm::parse(name, Some(bad)).is_err(),
            "{name} {bad}"
        );
    }
    assert!(
        BandAlgorithm::parse("curvature", Some(r#"{"kind":"bogus"}"#))
            .unwrap_err()
            .to_string()
            .contains("literal_error")
    );
    assert!(
        BandAlgorithm::parse("openness", Some(r#"{"kind":"bad"}"#))
            .unwrap_err()
            .to_string()
            .contains("literal_error")
    );
    // Aspect, multidirectional hillshade, curvature, roughness, TPI, SVF, openness, shadows.
    let (east, en) = BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
        .apply(
            vec![vec![20.0, 10.0, 0.0, 20.0, 10.0, 0.0, 20.0, 10.0, 0.0]],
            false,
            3,
            (1.0, 1.0),
        )
        .unwrap();
    assert!(en == ["aspect"] && (east[0][4] - 90.0).abs() < 1e-4);
    assert!(
        BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
            .apply(
                vec![vec![0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0]],
                false,
                3,
                (1.0, 1.0)
            )
            .unwrap()
            .0[0][4]
            .abs()
            < 1e-4
    );
    assert!(
        BandAlgorithm::Aspect { buffer: 0, z: 1.0 }
            .apply(vec![vec![5.0; 9]], false, 3, (1.0, 1.0))
            .unwrap()
            .0[0][4]
            .is_nan()
    );
    let (m_out, mn) = BandAlgorithm::MultidirectionalHillshade {
        altitude: 30.0,
        buffer: 0,
        z: 1.5,
    }
    .apply(
        vec![vec![
            100.0, 110.0, 120.0, 95.0, 105.0, 118.0, 90.0, 100.0, 112.0,
        ]],
        false,
        3,
        (1.0, 1.0),
    )
    .unwrap();
    let m_ref = cogzilla_kernel::eval_dem_stencil(
        cogzilla_kernel::DemStencil3x3::cross(110.0, 95.0, 105.0, 118.0, 100.0),
        1.0,
        1.0,
        cogzilla_tiler::DemAlgorithm::MultidirectionalHillshade {
            altitude_deg: 30.0,
            z_factor: 1.5,
        },
    );
    assert!(mn == ["multidirectional_hillshade"] && m_out[0][4] == f64::from(m_ref));
    let saddle: Vec<f64> = (0..9)
        .map(|i| 1e-3 * (((i % 3) as f64 - 1.0) * 10.0) * ((1.0 - (i / 3) as f64) * 10.0))
        .collect();
    let (hv, hn) = BandAlgorithm::Curvature {
        kind: cogzilla_tiler::CurvatureKind::Mean,
        buffer: 0,
        z: 1.0,
    }
    .apply(vec![saddle.clone()], false, 3, (10.0, 10.0))
    .unwrap();
    let (kv, _) = BandAlgorithm::Curvature {
        kind: cogzilla_tiler::CurvatureKind::Gaussian,
        buffer: 0,
        z: 1.0,
    }
    .apply(vec![saddle], false, 3, (10.0, 10.0))
    .unwrap();
    assert!(hn == ["curvature"] && hv[0][4].abs() < 1e-9 && (kv[0][4] + 1e-6).abs() < 1e-9);
    let spike = vec![10.0, 12.0, 14.0, 8.0, 25.0, 11.0, 6.0, 9.0, 15.0];
    let (rv, rn) = BandAlgorithm::Roughness
        .apply(vec![spike.clone()], false, 3, (1.0, 1.0))
        .unwrap();
    let (tv, tn) = BandAlgorithm::Tpi { radius: 1 }
        .apply(vec![spike], false, 3, (1.0, 1.0))
        .unwrap();
    assert!(
        rn == ["roughness"]
            && (rv[0][4] - 19.0).abs() < 1e-6
            && tn == ["tpi"]
            && (tv[0][4] - 14.375).abs() < 1e-5
    );
    let tile_8x8 = vec![100.0; 64];
    for (alg, want_name, want_val, tol) in [
        (
            BandAlgorithm::Svf {
                radius: 32,
                directions: 8,
                z: 1.0,
            },
            "svf",
            1.0,
            1e-5,
        ),
        (
            BandAlgorithm::Openness {
                kind: cogzilla_tiler::OpennessKind::Positive,
                radius: 16,
                directions: 8,
                z: 1.0,
            },
            "openness",
            90.0,
            1e-4,
        ),
        (
            BandAlgorithm::Shadows {
                azimuth: 315.0,
                altitude: 25.0,
                radius: 16,
                z: 1.0,
                penumbra_deg: 0.53,
            },
            "shadows",
            1.0,
            1e-5,
        ),
    ] {
        let (v, n) = alg
            .apply(vec![tile_8x8.clone()], false, 8, (10.0, 10.0))
            .unwrap();
        assert!(
            n == [want_name] && v[0].iter().all(|x| (x - want_val).abs() < tol),
            "{want_name}"
        );
    }
    let (down, across) = gradient(&[0.0, 1.0, 4.0, 2.0, 4.0, 8.0], 3, 2).unwrap();
    assert_eq!(
        (down, across),
        (
            vec![2.0, 3.0, 4.0, 2.0, 3.0, 4.0],
            vec![1.0, 2.0, 3.0, 2.0, 3.0, 4.0]
        )
    );
    assert_eq!(
        crop((0..16).map(f64::from).collect(), 4, 4, 1),
        [5.0, 6.0, 9.0, 10.0]
    );
}
#[test]
fn every_advertised_algorithm_is_applied_on_both_route_stacks() {
    use cogzilla_tiler::algorithms::{ALGORITHMS, AlgorithmId, AlgorithmKind};
    let plane = |o: f64| -> Vec<f64> {
        (0..64)
            .map(|i| o + (i % 8) as f64 * 10.0 + (i / 8) as f64 * 5.0)
            .collect()
    };
    let (one, three, four) = (
        vec![plane(10.0)],
        vec![plane(10.0), plane(50.0), plane(100.0)],
        vec![plane(10.0), plane(50.0), plane(100.0), plane(75.0)],
    );
    for def in ALGORITHMS {
        let pq = crate::http::query::parse_query(Some(&format!("algorithm={}", def.name)));
        if matches!(def.kind, AlgorithmKind::Vector | AlgorithmKind::VectorField) {
            assert!(
                crate::http::band_request::build_render_style(&pq, 1, SampleType::Float32).is_err()
                    && BandAlgorithm::parse(def.name, None).is_err(),
                "{}",
                def.name
            );
            continue;
        }
        let req = crate::http::band_request::build_render_style(
            &pq,
            if def.id == AlgorithmId::Pansharpen {
                4
            } else {
                3
            },
            SampleType::Float32,
        )
        .unwrap();
        assert!(
            matches!(
                req,
                RenderStyle::Dem { .. }
                    | RenderStyle::Terrain { .. }
                    | RenderStyle::LuptonRgb { .. }
                    | RenderStyle::Pansharpen { .. }
                    | RenderStyle::ExprVm { .. }
                    | RenderStyle::ExprRgb { .. }
                    | RenderStyle::Speckle { .. }
            ),
            "{}",
            def.name
        );
        if def.id == AlgorithmId::NormalizedIndex {
            assert_eq!(BandAlgorithm::parse(def.name, None).unwrap(), None);
            let mut pq_ni = crate::http::query::parse_query(Some(
                "assets=red&assets=nir&algorithm=normalizedIndex",
            ));
            assert!(
                normalized_index_as_band_math(&mut pq_ni, Some("png"))
                    && pq_ni.expr_raw.as_deref() == Some("(b2-b1)/(b2+b1)")
            );
            continue;
        }
        let parsed = BandAlgorithm::parse(def.name, None).unwrap().unwrap();
        let input = if def.input_bands == Some(1) {
            one.clone()
        } else if def.id == AlgorithmId::Pansharpen {
            four.clone()
        } else {
            three.clone()
        };
        let (out_bands, _) = parsed.apply(input, false, 8, (1.0, 1.0)).unwrap();
        assert!(!out_bands.is_empty(), "{}", def.name);
        if let Some(nb) = def.out_bands {
            assert_eq!(out_bands.len(), usize::from(nb), "{}", def.name);
        }
    }
}
#[test]
fn a_point_s_numbers_and_a_tileset_s_format() {
    assert_eq!(point_coords("6.73%20,%2043.402").ok(), Some((6.73, 43.402)));
    assert_eq!(point_coords(" 1 , 2 ").ok(), Some((1.0, 2.0)));
    assert!(point_coords("1,abc").is_err());
    let f_pair = |f: &str| vec![("f".into(), f.into())];
    assert!(
        tileset_format_error(&f_pair("html")).is_none()
            && tileset_format_error(&f_pair("json")).is_none()
            && tileset_format_error(&[]).is_none()
    );
    for f in ["png", "HTML", ""] {
        assert_eq!(
            tileset_format_error(&f_pair(f)).map(|r| r.status()),
            Some(StatusCode::UNPROCESSABLE_ENTITY),
            "{f:?}"
        );
    }
}
#[test]
fn a_float32_band_s_bins_are_numpy_s() {
    let edges = |opts: &StatsOptions, band: &[f64]| match float32_bins(opts, band).unwrap().bins {
        zonal::Bins::Edges(e) => e,
        zonal::Bins::Count(_) => vec![],
    };
    let (lo, hi) = (-0.759_312_33_f32, 0.759_312_33_f32);
    let band = [f64::from(lo), 0.1, f64::NAN, f64::from(hi)];
    let from_values = edges(
        &StatsOptions {
            bins: zonal::Bins::Count(10),
            ..Default::default()
        },
        &band,
    );
    assert_eq!(
        (from_values.len(), from_values[3], from_values[10]),
        (11, f64::from(3.0 * ((hi - lo) / 10.0) + lo), f64::from(hi))
    );
    assert_eq!(
        edges(
            &StatsOptions {
                bins: zonal::Bins::Count(7),
                range: Some((-1.0, 1.0)),
                ..Default::default()
            },
            &band
        )[1],
        f64::from((-1.0 + 2.0 / 7.0) as f32)
    );
    assert!(
        matches!(float32_bins(&StatsOptions { bins: zonal::Bins::Edges(vec![0.0, 1.0]), ..Default::default() }, &band).unwrap().bins, zonal::Bins::Edges(ref e) if e == &[0.0, 1.0])
    );
    assert!(matches!(
        float32_bins(
            &StatsOptions {
                bins: zonal::Bins::Count(10),
                ..Default::default()
            },
            &[2.0, 2.0]
        )
        .unwrap()
        .bins,
        zonal::Bins::Count(10)
    ));
}
#[test]
fn band_math_on_an_item_s_statistics() {
    assert!(
        check_item_band_math_names("(b1-b2)/(b1+b2)").is_ok()
            && check_item_band_math_names("b1-b3;b4*2").is_ok()
    );
    assert!(
        check_item_band_math_names("(nir-red)/(nir+red)")
            .unwrap_err()
            .to_string()
            .contains("Invalid band/asset name 'nir'")
    );
}
#[test]
fn an_item_preview_and_feature_say_where_they_were_drawn() {
    let drawn = Some((
        [699960.0, 4790220.0, 809760.0, 4900020.0],
        Some(32631),
        false,
    ));
    for sub in [
        &["preview.png"][..],
        &["preview"],
        &["preview", "100x80.png"],
        &["feature", "64x64.png"],
        &["feature.png"],
    ] {
        let resp = item_drawn_placed(empty_resp(StatusCode::OK), sub, drawn);
        assert_eq!(
            (
                hdr(&resp, "content-bbox").as_deref(),
                hdr(&resp, "content-crs").as_deref()
            ),
            (
                Some("699960.0,4790220.0,809760.0,4900020.0"),
                Some(crs_uri(32631).as_str())
            ),
            "{sub:?}"
        );
    }
    let resp = item_drawn_placed(
        empty_resp(StatusCode::OK),
        &["feature.png"],
        Some(([6.5, 43.3, 6.6, 43.4], Some(4326), true)),
    );
    assert_eq!(
        hdr(&resp, "content-crs").as_deref(),
        Some("<http://www.opengis.net/def/crs/OGC/0/CRS84>")
    );
    assert!(
        hdr(
            &item_drawn_placed(empty_resp(StatusCode::OK), &["info"], drawn),
            "content-bbox"
        )
        .is_none()
    );
    assert!(
        hdr(
            &item_drawn_placed(
                empty_resp(StatusCode::OK),
                &["preview.png"],
                Some(([0.0, 0.0, 1.0, 1.0], None, false))
            ),
            "content-crs"
        )
        .is_none()
    );
    assert!(
        hdr(
            &item_drawn_placed(empty_resp(StatusCode::NOT_FOUND), &["preview.png"], drawn),
            "content-bbox"
        )
        .is_none()
    );
}
#[test]
fn arrays_are_written_in_the_datas_type_with_a_mask() {
    let values = [1.0f32, f32::NAN, 300.0, 4.0];
    let made = npy_array(&values, 2, 2, 1, SampleType::Uint16, true, None);
    assert_eq!(&made[..8], b"\x93NUMPY\x01\x00");
    let (dict, body) = parse_npy_hdr(&made);
    assert_eq!((made.len() - body.len()) % 64, 0);
    assert!(
        dict.starts_with("{'descr': '<u2', 'fortran_order': False, 'shape': (3, 1, 2), }")
            && dict.ends_with('\n')
    );
    let words: Vec<u16> = body
        .chunks_exact(2)
        .map(|w| u16::from_le_bytes([w[0], w[1]]))
        .collect();
    assert_eq!(words, [1, 0, 300, 4, u16::MAX, u16::MAX]);
    let bare = npy_array(&values, 2, 2, 1, SampleType::Uint8, false, Some(9.0));
    assert_eq!(&bare[bare.len() - 4..], [1, 9, 255, 4]);
    let doubles = npy_array(&[f32::NAN, 0.5], 1, 2, 1, SampleType::Float64, true, None);
    assert_eq!(
        (
            &doubles[doubles.len() - 16..doubles.len() - 8],
            &doubles[doubles.len() - 8..]
        ),
        (
            f64::MIN.to_le_bytes().as_slice(),
            f64::MAX.to_le_bytes().as_slice()
        )
    );
}
#[test]
fn a_colour_formula_comes_before_the_colour_map() {
    let one = Selected {
        bands: 1,
        values: vec![64.0, f32::NAN],
    };
    let formula = "gamma r 2".parse::<cogzilla_tiler::ColorFormula>().unwrap();
    let mut px = [[64u8, 64, 64, 255]];
    formula.apply_rgba(&mut px, cogzilla_kernel::color_formula::Transparent::Skip);
    let level = px[0];
    assert_ne!(level[0], 64);
    let got = paint_bands(
        &one,
        2,
        &[(0.0, 255.0)],
        (0.0, 255.0),
        ColormapName::Viridis,
        None,
        Some(&formula),
    )
    .unwrap();
    assert_eq!(
        (&got[..3], &got[3..]),
        (
            ColormapName::Viridis.lut().rgb_table()[usize::from(level[0])].as_slice(),
            &[255, 0, 0, 0, 0][..]
        )
    );
}
#[test]
fn the_renderers_grey_takes_the_formula_and_then_the_map() {
    let formula = "gamma r 2".parse::<cogzilla_tiler::ColorFormula>().unwrap();
    let level = formula_levels(&formula)[64];
    let want_rgb = ColormapName::Viridis.lut().rgb_table()[usize::from(level)];
    let mut bands = RenderStyle::SingleBand {
        band_1based: 1,
        rescale: (0.0, 255.0),
        colormap: ColormapName::Viridis,
    };
    let after = MapAfterFormula::take(&formula, &mut bands).unwrap();
    assert!(
        matches!(
            bands,
            RenderStyle::SingleBand {
                colormap: ColormapName::Grayscale,
                ..
            }
        ) && level != 64
    );
    let mut rgba = [64u8, 64, 64, 255, 9, 9, 9, 0];
    after.colour(&mut rgba);
    assert_eq!(
        (&rgba[..3], &rgba[3..]),
        (want_rgb.as_slice(), &[255, 9, 9, 9, 0][..])
    );
    assert!(MapAfterFormula::take(&formula, &mut bands).is_none());
    let mut rgb = RenderStyle::Rgb {
        require_all_valid: false,
        bands_1based: [1, 2, 3],
        rescale_min: [0.0; 3],
        rescale_max: [255.0; 3],
    };
    assert!(MapAfterFormula::take(&formula, &mut rgb).is_none());
    let mut dem = RenderStyle::Dem {
        band_1based: 1,
        algorithm: cogzilla_tiler::DemAlgorithm::Hillshade {
            azimuth_deg: 315.0,
            altitude_deg: 45.0,
            z_factor: 1.0,
        },
        rescale: (0.0, 255.0),
        colormap: ColormapName::Viridis,
        math: None,
    };
    assert!(!one_grey_band(&dem));
    let dem_after = MapAfterFormula::take(&formula, &mut dem).unwrap();
    assert!(one_grey_band(&dem));
    let mut dem_px = [64u8, 64, 64, 255];
    dem_after.colour(&mut dem_px);
    assert_eq!(dem_px[..3], want_rgb);
}
#[test]
fn encoded_query_strips_doc_negotiation_params() {
    assert_eq!(
        encoded_query(&query_pairs("assets=data&f=html&format=json&rescale=0,255")),
        "assets=data&rescale=0%2C255"
    );
    assert_eq!(
        encoded_query(&query_pairs("assets=data&format=png")),
        "assets=data&format=png"
    );
}
#[test]
fn in_raster_type_clamps_packed_overshoot_to_storable_range() {
    use cogzilla_tiler::SampleType as T;
    let u1 = in_raster_type(vec![vec![-0.4, 0.4, 0.6, 5.2, f32::NAN]], T::Uint1, false);
    assert!(u1[0][..4] == [0.0, 0.0, 1.0, 1.0] && u1[0][4].is_nan());
    let u4 = in_raster_type(vec![vec![-3.0, 7.6, 42.0, f32::NAN]], T::Uint4, false);
    assert!(u4[0][..3] == [0.0, 8.0, 15.0] && u4[0][3].is_nan());
    let u12 = in_raster_type(
        vec![vec![-12.3, 2048.4, 5120.7, 65_000.0, f32::NAN]],
        T::Uint12,
        false,
    );
    assert!(u12[0][..4] == [0.0, 2048.0, 4095.0, 4095.0] && u12[0][4].is_nan());
    assert_eq!(
        in_raster_type(vec![vec![-12.3, 5120.7]], T::Uint12, true)[0],
        vec![-12.3, 5120.7]
    );
}
#[test]
fn pgstac_spatial_expressions_reject_point_and_route_away_from_planes_preferred() {
    for op in [
        "focal_max(b1, 2)",
        "focal_min(b1, 2)",
        "focal_mean(b1, 2)",
        "focal_std(b1, 2)",
        "dx(b1)",
        "dy(b1)",
        "grad(b1)",
    ] {
        let err = cogzilla_kernel::point_expr::NumexprProgram::compile(op, 2)
            .expect_err("expected error");
        assert!(
            err.to_string().contains(op.split('(').next().unwrap()),
            "{op}: {err}"
        );
    }
    let q_str = "assets=b04&assets=scl&expression=where(focal_max(in(b2,3,8,9),4),nan,b1)";
    let pq = crate::http::query::parse_query(Some(q_str));
    let q = check_mosaic_query(&pq, &query_pairs(q_str)).unwrap();
    assert!(!wants_planes(&pq, &q) && !planes_read_all(&pq, &q));
}
#[test]
fn pgstac_catalog_bbox_3857_polygon_is_closed_wgs84_ring() {
    let poly = bbox_3857_to_wgs84_polygon([0.0, 0.0, 1_000_000.0, 1_000_000.0]);
    assert_eq!(poly["type"], "Polygon");
    assert_closed_ring(&poly);
}
#[test]
fn pgstac_stats_feature_collection_cap_and_width_height_bounds() {
    let feat = json!({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]}, "properties": {}});
    let fc = json!({"type": "FeatureCollection", "features": vec![feat; 5]});
    let body = serde_json::to_vec(&fc).unwrap();
    let err =
        crate::pgstac_http::query_params::parse_feature_or_fc_capped(Some(&body), 4).unwrap_err();
    assert_eq!(param_error(err).status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        crate::pgstac_http::query_params::parse_feature_or_fc_capped(Some(&body), 5)
            .unwrap()
            .0
            .len(),
        5
    );
    assert_eq!(
        part_size_from_query(&query_pairs("width=4097"))
            .unwrap_err()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        part_size_from_query(&query_pairs("height=5000"))
            .unwrap_err()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert!(part_size_from_query(&query_pairs("width=4096&height=4096")).is_ok());
}
#[test]
fn pgstac_point_and_bitemporal_scene_caps() {
    use std::collections::BTreeMap;
    let items: Vec<MosaicItem> = (0..50)
        .map(|i| {
            let mut assets = BTreeMap::new();
            assets.insert(
                "visual".to_string(),
                json!({"href": format!("https://example.com/item-{i}.tif")}),
            );
            MosaicItem {
                id: format!("item-{i}"),
                collection: Some("col".to_string()),
                bbox: Some([0.0, 0.0, 1.0, 1.0]),
                assets,
                self_href: None,
            }
        })
        .collect();
    let specs = vec![AssetSpec {
        name: "visual".to_string(),
        indexes: None,
        expression: None,
    }];
    let jobs = point::collect_point_jobs(&items, &specs, &[]).unwrap();
    assert_eq!(jobs.len(), MAX_SCENES_PER_POINT);
    assert_eq!(jobs[0].0, "col/item-0");

    // Multi-window temporal budgets never exceed the single-window scene cap.
    for windows in 1..=4usize {
        let tile_per_win = per_window_scene_cap(MAX_SCENES_PER_TILE, windows);
        assert!(
            tile_per_win * windows <= MAX_SCENES_PER_TILE,
            "windows={windows}, tile_per_win={tile_per_win}"
        );
        let pt_per_win = per_window_scene_cap(MAX_SCENES_PER_POINT, windows);
        assert!(
            pt_per_win * windows <= MAX_SCENES_PER_POINT,
            "windows={windows}, pt_per_win={pt_per_win}"
        );
    }
}

#[test]
fn pgstac_temporal_bbox_coord_crs_parity() {
    use validation::{resolve_coord_crs, resolve_dst_crs, resolve_pg_part_bboxes};

    // EPSG:3857 bbox with no dst_crs: converts to WGS84 for STAC search and preserves 3857 output bbox.
    let q_3857 = "assets=visual&coord_crs=epsg:3857";
    let pq = crate::http::query::parse_query(Some(q_3857));
    let pairs = query_pairs(q_3857);
    let (given_crs, given_epsg) = resolve_coord_crs(&pq, &pairs).unwrap();
    assert_eq!(given_epsg, 3857);
    let (drawn_crs, drawn_epsg) = resolve_dst_crs(&pairs, (given_crs.clone(), given_epsg)).unwrap();
    assert_eq!(drawn_epsg, 3857);
    let ((w, s), (e, n)) = (
        lonlat_deg_to_mercator(10.0, 45.0),
        lonlat_deg_to_mercator(11.0, 46.0),
    );
    let (wgs, out) = resolve_pg_part_bboxes(
        [w, s, e, n],
        given_epsg,
        &given_crs,
        drawn_epsg,
        &drawn_crs,
        false,
    )
    .unwrap()
    .unwrap();
    assert!((wgs[0] - 10.0).abs() < 1e-6 && (wgs[1] - 45.0).abs() < 1e-6);
    assert!((wgs[2] - 11.0).abs() < 1e-6 && (wgs[3] - 46.0).abs() < 1e-6);
    assert_eq!(out, [w, s, e, n]);

    // EPSG:3857 coord_crs with explicit dst_crs=epsg:4326: output bbox is in WGS84 degrees.
    let q_to_4326 = "assets=visual&coord_crs=epsg:3857&dst_crs=epsg:4326";
    let pq2 = crate::http::query::parse_query(Some(q_to_4326));
    let pairs2 = query_pairs(q_to_4326);
    let (g2, g2_epsg) = resolve_coord_crs(&pq2, &pairs2).unwrap();
    let (d2, d2_epsg) = resolve_dst_crs(&pairs2, (g2.clone(), g2_epsg)).unwrap();
    assert_eq!((g2_epsg, d2_epsg), (3857, 4326));
    let (wgs2, out2) = resolve_pg_part_bboxes([w, s, e, n], g2_epsg, &g2, d2_epsg, &d2, false)
        .unwrap()
        .unwrap();
    assert_eq!(wgs2, out2);

    // Invalid coord_crs and dst_crs return 400 Bad Request.
    let q_bad_coord = "assets=visual&coord_crs=epsg:999999";
    let pq_bad = crate::http::query::parse_query(Some(q_bad_coord));
    assert_eq!(
        resolve_coord_crs(&pq_bad, &query_pairs(q_bad_coord))
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        resolve_dst_crs(&query_pairs("dst_crs=not-a-crs"), (CrsModel::WGS84, 4326))
            .unwrap_err()
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn pgstac_temporal_and_nontemporal_histogram_options_parity() {
    // Invalid histogram_bins and histogram_range must be rejected with 422 rather than silently defaulted.
    for bad_q in [
        "histogram_bins=abc",
        "histogram_bins=0",
        "histogram_bins=10,5",
        "histogram_bins=-3",
        "histogram_range=10,5",
        "histogram_range=foo,bar",
        "histogram_range=1,2,3",
    ] {
        let resp = stats_options(&query_pairs(bad_q)).unwrap_err();
        assert_eq!(
            resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "query={bad_q}"
        );
    }

    // Valid options convert cleanly to cogzilla_tiler::StatsOptions with identical parameters.
    let (opts, _) = stats_options(&query_pairs(
        "categorical=true&c=1&c=2&p=5&p=95&histogram_bins=0,10,20&histogram_range=0,20",
    ))
    .unwrap();
    let zonal = opts.to_zonal_options();
    assert!(zonal.categorical);
    assert_eq!(zonal.categories, Some(vec![1.0, 2.0]));
    assert_eq!(zonal.percentiles, vec![5.0, 95.0]);
    assert_eq!(zonal.histogram_edges, Some(vec![0.0, 10.0, 20.0]));
    assert_eq!(zonal.histogram_range, Some((0.0, 20.0)));

    let (opts_count, _) = stats_options(&query_pairs("histogram_bins=16")).unwrap();
    let zonal_count = opts_count.to_zonal_options();
    assert_eq!(zonal_count.histogram_bins, 16);
    assert!(zonal_count.histogram_edges.is_none());
}

#[test]
fn pgstac_feature_body_validation_and_shape_mask_parity() {
    use validation::{parse_feature_body, parse_feature_path};

    let valid_feature = Bytes::from_static(
        br#"{"type":"Feature","geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]},"properties":{}}"#,
    );
    assert!(parse_feature_body(Some(&valid_feature)).is_ok());

    // Both temporal and non-temporal /feature share parse_feature_body and reject non-Feature / null geometry with 422.
    let invalid_bodies: &[Option<&[u8]>] = &[
        None,
        Some(b""),
        Some(b"not-json"),
        Some(br#"{"type":"Feature","geometry":null,"properties":{}}"#),
        Some(br#"{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}"#),
        Some(br#"{"type":"FeatureCollection","features":[]}"#),
        Some(br#"{"foo":"bar"}"#),
    ];
    for body in invalid_bodies {
        let b = body.map(Bytes::copy_from_slice);
        let resp = parse_feature_body(b.as_ref()).unwrap_err();
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    // Shared /feature path parsing.
    assert!(parse_feature_path(&["feature"], &[]).is_ok());
    assert_eq!(
        parse_feature_path(&["feature.png"], &[]).unwrap().1,
        Some("png")
    );
    assert_eq!(
        parse_feature_path(&["feature", "64x64.png"], &[])
            .unwrap()
            .1,
        Some("png")
    );
    assert_eq!(
        parse_feature_path(&["feature", "extra", "seg"], &[])
            .unwrap_err()
            .status(),
        StatusCode::NOT_FOUND
    );

    // shape_mask=false disables polygon masking on non-temporal pgSTAC /feature just like temporal routes.
    let pq_default = crate::http::query::parse_query(Some("assets=visual"));
    assert!(pq_default.shape_mask);
    let pq_unmasked = crate::http::query::parse_query(Some("assets=visual&shape_mask=false"));
    assert!(!pq_unmasked.shape_mask);
    let geojson = parse_feature_body(Some(&valid_feature)).unwrap();
    let (mask, _) =
        crate::stats::PolygonMask::from_geojson(&polygons_of_collection(&geojson)).unwrap();
    assert!(pq_default.shape_mask.then_some(&mask).is_some());
    assert!(pq_unmasked.shape_mask.then_some(&mask).is_none());
}

#[test]
fn pgstac_bbox_assets_not_routed_to_temporal_part() {
    use routes::is_temporal_mosaic_route;

    // Asset discovery endpoints must NEVER route to temporal raster/part handlers.
    assert!(!is_temporal_mosaic_route(&["bbox", "0,0,1,1", "assets"]));
    assert!(!is_temporal_mosaic_route(&[
        "tiles",
        "WebMercatorQuad",
        "0",
        "0",
        "0",
        "assets"
    ]));
    assert!(!is_temporal_mosaic_route(&["point", "0,0", "assets"]));
    assert!(!is_temporal_mosaic_route(&["feature", "a", "b"]));

    // Temporal raster/point/stats/feature endpoints DO route to temporal handlers.
    assert!(is_temporal_mosaic_route(&["bbox", "0,0,1,1.png"]));
    assert!(is_temporal_mosaic_route(&[
        "bbox",
        "0,0,1,1",
        "256x256.png"
    ]));
    assert!(is_temporal_mosaic_route(&[
        "tiles",
        "WebMercatorQuad",
        "0",
        "0",
        "0.png"
    ]));
    assert!(is_temporal_mosaic_route(&["point", "0,0"]));
    assert!(is_temporal_mosaic_route(&["statistics"]));
    assert!(is_temporal_mosaic_route(&["feature"]));
    assert!(is_temporal_mosaic_route(&["feature.png"]));
    assert!(is_temporal_mosaic_route(&["feature", "128x128.png"]));
}

#[test]
fn temporal_output_encoder_colour_and_band_parity() {
    use cogzilla_tiler::OutputFormat;

    let pq = crate::http::query::parse_query(Some("rescale=0,255"));

    use crate::http::mosaic_bitemporal::{TemporalOutputSpec, encode_temporal_selected_output};
    let encode = |bands, values, fmt, ct| {
        let spec = TemporalOutputSpec {
            out_w: 2,
            out_h: 2,
            bbox: [0.0, 0.0, 1.0, 1.0],
            epsg: 4326,
            fmt,
            ct,
            auto_fmt: false,
        };
        encode_temporal_selected_output(Selected { bands, values }, &spec, &pq)
    };
    // 1-band greyscale PNG encodes as PNG greyscale-alpha (color type 4) or greyscale (0).
    let (png1, ct1) = encode(
        1,
        vec![10.0, 20.0, 30.0, 40.0],
        OutputFormat::Png,
        "image/png",
    )
    .unwrap();
    assert_eq!(ct1, "image/png");
    assert_eq!(&png1[..8], b"\x89PNG\r\n\x1a\n");
    // IHDR color type byte is at offset 25: 0 (grey) or 4 (grey+alpha).
    assert!(
        matches!(png1[25], 0 | 4),
        "expected greyscale PNG, got color_type={}",
        png1[25]
    );

    // 3-band PNG with identical RGB values still encodes as colour RGB/RGBA (color type 2 or 6).
    let (png3, ct3) = encode(3, vec![100.0; 12], OutputFormat::Png, "image/png").unwrap();
    assert_eq!(ct3, "image/png");
    assert!(
        matches!(png3[25], 2 | 6),
        "expected RGB/RGBA PNG, got color_type={}",
        png3[25]
    );

    // 2-band visual output is rejected consistently.
    assert!(encode(2, vec![1.0; 8], OutputFormat::Png, "image/png").is_err());

    // NPY output produces a valid NPY header.
    let (npy, ct_npy) = encode(
        1,
        vec![1.5, 2.5, 3.5, 4.5],
        OutputFormat::Npy,
        "application/x-binary",
    )
    .unwrap();
    assert_eq!(ct_npy, "application/x-binary");
    let (hdr_str, _) = parse_npy_hdr(&npy);
    assert!(
        hdr_str.contains("'shape': (2, 2, 2)") || hdr_str.contains("'shape': (1, 2, 2)"),
        "hdr={hdr_str}"
    );
}

#[test]
fn issue_1286_pgstac_asset_bidx_and_bidx_parsing_and_validation() {
    use crate::pgstac_http::item_meta::validate_item_asset_bidx;
    use crate::pgstac_http::query_params::ParamError;

    let parse = |q: &str| parse_assets(&query_pairs(q));
    let spec = |name: &str, indexes: Option<Vec<u16>>, expression: Option<&str>| AssetSpec {
        name: name.into(),
        indexes,
        expression: expression.map(str::to_string),
    };

    // asset_bidx and bidx both populate AssetSpec.indexes cleanly; precedence: inline |bidx= > asset_bidx > bidx.
    for (q, want) in [
        (
            "assets=data&asset_bidx=data%7C2",
            vec![spec("data", Some(vec![2]), None)],
        ),
        (
            "assets=data&asset_bidx=data%7C3,2,1",
            vec![spec("data", Some(vec![3, 2, 1]), None)],
        ),
        (
            "assets=data&asset_bidx=data%7C1&asset_bidx=data%7C2",
            vec![spec("data", Some(vec![1, 2]), None)],
        ),
        (
            "assets=data&bidx=2",
            vec![spec("data", Some(vec![2]), None)],
        ),
        (
            "assets=data&bidx=1&bidx=3",
            vec![spec("data", Some(vec![1, 3]), None)],
        ),
        (
            "assets=data&indexes=2",
            vec![spec("data", Some(vec![2]), None)],
        ),
        (
            "assets=data%7Cbidx%3D3&asset_bidx=data%7C2&bidx=1",
            vec![spec("data", Some(vec![3]), None)],
        ),
        (
            "assets=data&asset_bidx=data%7C2&bidx=1",
            vec![spec("data", Some(vec![2]), None)],
        ),
        (
            "assets=red&assets=nir&asset_bidx=red%7C2&bidx=1",
            vec![
                spec("red", Some(vec![2]), None),
                spec("nir", Some(vec![1]), None),
            ],
        ),
    ] {
        assert_eq!(parse(q).unwrap(), want, "{q}");
    }

    // Unknown asset name in asset_bidx and invalid syntax are rejected with HTTP 400.
    for bad in [
        "assets=data&asset_bidx=nosuch%7C1",
        "assets=data&asset_bidx=data%7Cx",
        "assets=data&asset_bidx=data%7C0",
        "assets=data&asset_bidx=data",
        "assets=data&asset_bidx=%7C1",
        "assets=data&bidx=0",
        "assets=data&bidx=x",
    ] {
        assert_eq!(
            parse(bad).unwrap_err().status(),
            StatusCode::BAD_REQUEST,
            "{bad}"
        );
        let pq = crate::http::query::parse_query(Some(bad));
        assert_eq!(
            check_mosaic_query(&pq, &query_pairs(bad))
                .err()
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST,
            "mosaic {bad}"
        );
    }

    // Propagation through check_mosaic_query -> renderer_assets / wants_planes.
    for q in ["assets=data&asset_bidx=data%7C2", "assets=data&bidx=2"] {
        let mut pq = crate::http::query::parse_query(Some(q));
        let query = check_mosaic_query(&pq, &query_pairs(q)).unwrap();
        assert_eq!(query.assets[0].indexes, Some(vec![2]), "{q}");
        assert!(!wants_planes(&pq, &query), "{q}");
        let names = renderer_assets(&mut pq, &query).unwrap();
        assert_eq!(names, strs(&["data"]));
        assert_eq!(pq.bidx, vec![2], "{q}");
    }
    for q in ["assets=data&asset_bidx=data%7C1,2", "assets=data&bidx=1,2"] {
        let pq = crate::http::query::parse_query(Some(q));
        let query = check_mosaic_query(&pq, &query_pairs(q)).unwrap();
        assert!(wants_planes(&pq, &query), "{q}");
    }

    // Item route asset_bidx validation: unknown asset_bidx -> 400, unknown assets= -> allowed through to 404.
    let readable = strs(&["data"]);
    assert!(
        validate_item_asset_bidx(&query_pairs("assets=data&asset_bidx=data%7C2"), &readable)
            .is_ok()
    );
    assert!(validate_item_asset_bidx(&query_pairs("assets=nosuch"), &readable).is_ok());
    for bad in [
        "assets=data&asset_bidx=nosuch%7C1",
        "asset_bidx=nosuch%7C1",
        "assets=data&asset_bidx=data%7Cx",
    ] {
        assert!(
            matches!(
                validate_item_asset_bidx(&query_pairs(bad), &readable),
                Err(ParamError::BadRequest(_))
            ),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn issue_1286_pgstac_asset_bidx_and_bidx_e2e_pixels_and_oob() {
    use cogzilla_tiler::Selection;

    // Build a 3-band uint16 GeoTIFF covering [8, 45, 9, 46] in EPSG:4326:
    // band 1 = 100, band 2 = 200, band 3 = 300 (band-planar input; npy_array appends mask, as_geotiff strips it).
    let mut vals = Vec::with_capacity(4 * 3);
    vals.extend([100.0f32; 4]);
    vals.extend([200.0f32; 4]);
    vals.extend([300.0f32; 4]);
    let npy = npy_array(&vals, 3, 2, 2, SampleType::Uint16, true, None);
    let (tiff_bytes, _) = npy_to_geotiff(npy, 2, 2, [8.0, 45.0, 9.0, 46.0], 4326, false);
    let tmp = std::env::temp_dir().join(format!("cogzilla_issue_1286_{}.tif", std::process::id()));
    std::fs::write(&tmp, &tiff_bytes).unwrap();
    let href = tmp.to_string_lossy().into_owned();

    let engine = Arc::new(TileEngine::new(1 << 20));
    let look = Look {
        rescale: &[],
        colormap: ColormapName::Viridis,
        mapped: false,
        custom: None,
        formula: None,
        asked: Some((cogzilla_tiler::OutputFormat::Npy, "application/x-binary")),
        jpeg_quality: 85,
        return_mask: true,
    };

    let sample = async |q: &str| {
        let specs = parse_assets(&query_pairs(q)).unwrap();
        let jobs = vec![("item-1".to_string(), vec![(specs[0].clone(), href.clone())])];
        sample_mosaic_points(
            Arc::clone(&engine.tiler),
            jobs,
            8.5,
            45.5,
            false,
            None,
            false,
            None,
            4,
        )
        .await
    };

    // 1. Collection/search point sampling: asset_bidx=data|2 and bidx=2 return [200.0]; band 9 -> BadRequest (400).
    for q in [
        "assets=data&asset_bidx=data%7C2",
        "assets=data&bidx=2",
        "assets=data%7Cbidx%3D2",
    ] {
        let out = sample(q).await.unwrap();
        assert_eq!(out[0]["values"], json!([200.0]), "point {q}");
    }
    for bad_q in ["assets=data&asset_bidx=data%7C9", "assets=data&bidx=9"] {
        let err = sample(bad_q).await.unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "point {bad_q}: {err:?}"
        );
    }

    // 2. Collection/search bbox/part (PlanesTile): asset_bidx=data|2 and bidx=2 produce 1-band + mask NPY (shape (2, 2, 2)); band 9 -> BadRequest (400).
    let scenes = vec![vec![href.clone()]];
    for q in ["assets=data&asset_bidx=data%7C2", "assets=data&bidx=2"] {
        let pq = crate::http::query::parse_query(Some(q));
        let query = check_mosaic_query(&pq, &query_pairs(q)).unwrap();
        let job = PlanesTile {
            assets: query.assets,
            as_band: false,
            expression: None,
            selection: Selection::First,
            quality_expr: None,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            nodata: None,
            array: true,
            window: Window::Part {
                bbox: [8.0, 45.0, 9.0, 46.0],
                mercator: false,
                width: 2,
                height: 2,
                size: PartSize::Exact(2, 2),
                mask: None,
                burn_mask: burn_polygon_mask,
                unscale: false,
            },
            pool: false,
            index: false,
        };
        let (npy_out, _) = job
            .picture(&engine.tiler, &scenes, 2, 2, &look, |w, m| {
                job.array_kind(w, m)
            })
            .await
            .unwrap();
        let (hdr, _) = parse_npy_hdr(&npy_out);
        assert!(hdr.contains("'shape': (2, 2, 2)"), "bbox {q}: {hdr}");
    }
    for bad_q in ["assets=data&asset_bidx=data%7C9", "assets=data&bidx=9"] {
        let pq = crate::http::query::parse_query(Some(bad_q));
        let query = check_mosaic_query(&pq, &query_pairs(bad_q)).unwrap();
        let job = PlanesTile {
            assets: query.assets,
            as_band: false,
            expression: None,
            selection: Selection::First,
            quality_expr: None,
            resampling: ResampleMode::Nearest,
            reproject: ResampleMode::Nearest,
            nodata: None,
            array: true,
            window: Window::Part {
                bbox: [8.0, 45.0, 9.0, 46.0],
                mercator: false,
                width: 2,
                height: 2,
                size: PartSize::Exact(2, 2),
                mask: None,
                burn_mask: burn_polygon_mask,
                unscale: false,
            },
            pool: false,
            index: false,
        };
        let err = job
            .picture(&engine.tiler, &scenes, 2, 2, &look, |w, m| {
                job.array_kind(w, m)
            })
            .await
            .unwrap_err();
        assert!(
            matches!(err, TilerError::BadRequest(_)),
            "bbox {bad_q}: {err:?}"
        );
    }

    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn issue_1269_search_register_requires_admin_token_and_respects_public_opt_out() {
    use http_body_util::Full;
    use hyper::Request;

    let dummy_pg = || {
        let cfg =
            cogzilla_pgstac::PgStacConfig::from_connection_string("postgresql://127.0.0.1:1/dummy")
                .unwrap();
        Arc::new(PgStac::new(cfg).unwrap())
    };
    let send = |engine: Arc<TileEngine>,
                auth: Option<(&'static str, &'static str)>,
                body: Vec<u8>| async move {
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri("/searches/register")
            .header("content-type", "application/json");
        if let Some((k, v)) = auth {
            builder = builder.header(k, v);
        }
        let req = builder.body(Full::new(bytes::Bytes::from(body))).unwrap();
        crate::http::handle_request(engine, req).await.unwrap()
    };

    let protected =
        Arc::new(TileEngine::new(1024 * 1024).with_admin_token(Some("s3cr3t-pgstac".into())));
    assert!(protected.set_pgstac(dummy_pg()));

    // Missing token -> 401 with WWW-Authenticate: Bearer.
    let resp = send(protected.clone(), None, b"{}".to_vec()).await;
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        resp.headers()
            .get(hyper::header::WWW_AUTHENTICATE)
            .and_then(|v| v.to_str().ok()),
        Some("Bearer"),
    );

    // Wrong Bearer or X-Admin-Token -> 401.
    for (k, v) in [
        ("authorization", "Bearer wrong"),
        ("x-admin-token", "wrong"),
    ] {
        let resp = send(protected.clone(), Some((k, v)), b"{}".to_vec()).await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{k}: {v}");
    }

    // Valid Bearer or X-Admin-Token passes auth and reaches JSON validation (422 on invalid JSON).
    for (k, v) in [
        ("authorization", "Bearer s3cr3t-pgstac"),
        ("x-admin-token", "s3cr3t-pgstac"),
    ] {
        let resp = send(protected.clone(), Some((k, v)), b"not json".to_vec()).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY, "{k}: {v}");
    }

    // Explicit opt-out allows unauthenticated POST /searches/register even when admin token is set.
    let public_opt_out = Arc::new(
        TileEngine::new(1024 * 1024)
            .with_admin_token(Some("s3cr3t-pgstac".into()))
            .with_allow_public_search_register(true),
    );
    assert!(public_opt_out.set_pgstac(dummy_pg()));
    let resp = send(public_opt_out, None, b"not json".to_vec()).await;
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn issue_1269_search_register_enforces_body_size_cap() {
    use http_body_util::Full;
    use hyper::Request;

    let dummy_pg = || {
        let cfg =
            cogzilla_pgstac::PgStacConfig::from_connection_string("postgresql://127.0.0.1:1/dummy")
                .unwrap();
        Arc::new(PgStac::new(cfg).unwrap())
    };
    let send = |engine: Arc<TileEngine>, body: Vec<u8>| async move {
        let req = Request::builder()
            .method(Method::POST)
            .uri("/searches/register")
            .header("content-type", "application/json")
            .body(Full::new(bytes::Bytes::from(body)))
            .unwrap();
        crate::http::handle_request(engine, req).await.unwrap()
    };

    // Default cap is 1 MiB (well under the global 16 MiB POST body cap).
    let engine = Arc::new(TileEngine::new(1024 * 1024));
    assert_eq!(
        engine.max_search_register_bytes(),
        crate::engine::DEFAULT_MAX_SEARCH_REGISTER_BYTES
    );
    assert!(engine.set_pgstac(dummy_pg()));

    let over_default = vec![b' '; crate::engine::DEFAULT_MAX_SEARCH_REGISTER_BYTES + 1];
    let resp = send(engine.clone(), over_default).await;
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let four_mib_metadata = format!(
        r#"{{"collections":["c"],"metadata":{{"blob":"{}"}}}}"#,
        "x".repeat(4 * 1024 * 1024)
    );
    let resp = send(engine, four_mib_metadata.into_bytes()).await;
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // Custom cap is also enforced.
    let small_cap = Arc::new(TileEngine::new(1024 * 1024).with_max_search_register_bytes(1024));
    assert!(small_cap.set_pgstac(dummy_pg()));
    assert_eq!(
        send(small_cap.clone(), vec![b'a'; 1025]).await.status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        send(small_cap, vec![b'a'; 1024]).await.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[test]
fn pgstac_collection_datetime_order() {
    let run = |v: &str| collection_search("c", &json!({}), &[("datetime".into(), v.into())]);
    for v in [
        "2024-01-02T00:00:00Z/2024-01-01T00:00:00Z",
        "2024-01-02/2024-01-01",
        "2024-01-01T00:00:00Z/2024-01-01T01:00:00+02:00",
    ] {
        assert_eq!(
            run(v).unwrap_err().status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{v}"
        );
    }
    for v in [
        "../2024-01-01T00:00:00Z",
        "2024-01-01T00:00:00Z/..",
        "2024-01-01/2024-01-01",
        "2024-01-01T12:00:00Z/2024-01-01",
        "2024-01-01T02:00:00+02:00/2024-01-01T00:00:00Z",
        "2024-01-01T01:00:00+02:00/2024-01-01T00:00:00Z",
    ] {
        assert_eq!(run(v).unwrap().0["datetime"], v);
    }
}

#[tokio::test]
async fn pgstac_named_bands_on_registered_and_collection_points() {
    use crate::http::test_support::TempTestFile;
    use cogzilla_pgstac::PgStacConfig;
    use http_body_util::BodyExt;
    let engine = Arc::new(TileEngine::new(1 << 20));
    let pg =
        PgStac::new(PgStacConfig::from_connection_string("postgresql://localhost/test").unwrap())
            .unwrap();
    let rec = SearchRecord {
        hash: "named".into(),
        search: json!({}),
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata: json!({}),
    };
    let file = TempTestFile::write_geotiff(
        "pg_named",
        4326,
        [10., 20., 11., 21.],
        2,
        SampleType::Uint16,
        &[23., 29.],
        1,
        1,
    );
    for (path, source, key, common) in [
        (
            "/searches/named/point/10.5,20.5",
            MosaicSource::Registered(&rec),
            "eo:bands",
            "common_name",
        ),
        (
            "/collections/named/point/10.5,20.5",
            MosaicSource::Ephemeral(&rec),
            "bands",
            "eo:common_name",
        ),
    ] {
        let items=Arc::new(vec![MosaicItem{id:"item".into(),collection:None,bbox:None,self_href:None,assets:[("B".into(),json!({"href":file.url(),(key):[{"name":"b04",(common):"red"},{"name":"b08",(common):"nir"}]}))].into()}]);
        for (suffix, expected) in [
            ("nir", vec![29.]),
            ("nir,red", vec![29., 23.]),
            ("nir&expression=b1", vec![29.]),
            ("bogus", vec![]),
        ] {
            let raw_query = format!("assets=B%7Cbands%3D{suffix}");
            let q = crate::http::query::parse_searches_request(&raw_query);
            let ctx = Ctx {
                engine: &engine,
                host: "localhost",
                forwarded_prefix: "",
                path,
                raw_query: &raw_query,
                query_pairs: &q.pairs,
                if_none_match: None,
                only: Some(&items),
            };
            let resp =
                point::point_values(&ctx, &pg, source, "10.5,20.5", &q.common, &q.pairs).await;
            let status = resp.status();
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(
                status,
                if expected.is_empty() {
                    StatusCode::BAD_REQUEST
                } else {
                    StatusCode::OK
                },
                "{path} {suffix} {body:?}"
            );
            if !expected.is_empty() {
                let doc: Value = serde_json::from_slice(&body).unwrap();
                let values: Vec<f64> =
                    serde_json::from_value(doc["assets"][0]["values"].clone()).unwrap();
                assert_eq!(values, expected, "{path} {suffix}");
            }
        }
    }
}

#[test]
fn pgstac_parse_named_bands_per_asset_and_validate_scene_layout() {
    let raw = "assets=B|bands=nir,red&assets=B|bands=red&item_lookup=lean";
    let parsed = crate::http::query::parse_searches_request(raw);
    let query = check_mosaic_query(&parsed.common, &parsed.pairs).unwrap();
    assert_eq!(query.lookup, cogzilla_pgstac::Lookup::Reference);
    let scene = |names: [&str; 2]| MosaicItem {
        id: "scene".into(),
        collection: None,
        bbox: None,
        self_href: None,
        assets: [(
            "B".into(),
            json!({"bands":[{"name":names[0]},{"name":names[1]}]}),
        )]
        .into(),
    };
    let scenes = [scene(["red", "nir"]), scene(["nir", "red"])];
    let specs = query.resolved_assets(scenes[..1].iter()).unwrap();
    assert_eq!(specs[0].indexes.as_deref(), Some([2, 1].as_slice()));
    assert_eq!(specs[1].indexes.as_deref(), Some([1].as_slice()));
    assert!(matches!(
        query.resolved_assets(scenes.iter()),
        Err(TilerError::BadRequest(_))
    ));
}

/// The TileJSON a registered search with this `search` and `metadata` is answered with.
fn registered_tilejson(search: Value, metadata: Value, tms: &str) -> Value {
    let engine = Arc::new(TileEngine::new(1 << 20));
    let pairs = query_pairs("assets=visual");
    let ctx = Ctx {
        engine: &engine,
        host: "http://example.test",
        forwarded_prefix: "",
        path: "/searches/abc/WebMercatorQuad/tilejson.json",
        raw_query: "assets=visual",
        query_pairs: &pairs,
        if_none_match: None,
        only: None,
    };
    let rec = SearchRecord {
        hash: "abc".into(),
        search,
        where_clause: None,
        orderby: None,
        lastused: None,
        usecount: None,
        metadata,
    };
    let resp = crate::http::pgstac::collections::tilejson(&ctx, "/searches/abc", &rec, tms, &pairs);
    use http_body_util::BodyExt;
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let std::task::Poll::Ready(bytes) = std::pin::pin!(resp.into_body().collect())
        .as_mut()
        .poll(&mut cx)
    else {
        panic!("body was not ready")
    };
    serde_json::from_slice(&bytes.unwrap().to_bytes()).unwrap()
}

#[test]
fn a_registered_search_bbox_bounds_the_mosaic_like_titiler_pgstac() {
    let wanted = json!([-10.0, -10.0, 10.0, 10.0]);
    for (search, metadata) in [
        (json!({ "bbox": [-10, -10, 10, 10] }), json!({})),
        // The search's bbox wins over the metadata's bounds.
        (
            json!({ "bbox": [-10, -10, 10, 10] }),
            json!({ "bounds": [1, 2, 3, 4] }),
        ),
        // A 3D bbox is placed by its horizontal corners.
        (json!({ "bbox": [-10, -10, -5, 10, 10, 5] }), json!({})),
        (json!({}), json!({ "bounds": [-10, -10, -5, 10, 10, 5] })),
        (
            json!({ "bbox": [1, 2, 3] }),
            json!({ "bounds": [-10, -10, 10, 10] }),
        ),
    ] {
        let doc = registered_tilejson(search.clone(), metadata.clone(), "WebMercatorQuad");
        assert_eq!(doc["bounds"], wanted, "{search} {metadata}");
    }
    let from_search = registered_tilejson(
        json!({ "bbox": [-10, -10, 10, 10] }),
        json!({}),
        "WorldCRS84Quad",
    );
    let from_metadata = registered_tilejson(
        json!({}),
        json!({ "bounds": [-10, -10, 10, 10] }),
        "WorldCRS84Quad",
    );
    assert_eq!(from_search["bounds"], from_metadata["bounds"]);
}

#[test]
fn metadata_zooms_are_read_as_pydantic_reads_integers() {
    for (min, max) in [
        (json!(3.0), json!(9.0)),
        (json!("3"), json!(" 9 ")),
        (json!("3.0"), json!("+9")),
    ] {
        let doc = registered_tilejson(
            json!({}),
            json!({ "minzoom": min, "maxzoom": max }),
            "WebMercatorQuad",
        );
        assert_eq!((&doc["minzoom"], &doc["maxzoom"]), (&json!(3), &json!(9)));
        let (_, metadata) =
            split_register_body(json!({ "metadata": { "minzoom": min, "maxzoom": max } })).unwrap();
        assert_eq!(metadata["minzoom"], json!(3), "{min}");
        assert_eq!(metadata["maxzoom"], json!(9), "{max}");
    }
    for bad in [
        json!(3.5),
        json!("3.5"),
        json!("1e1"),
        json!(""),
        json!("nan"),
        json!(1e30),
        json!(u64::MAX),
        json!("99999999999999999999"),
        json!([3]),
    ] {
        let doc = registered_tilejson(json!({}), json!({ "minzoom": bad }), "WebMercatorQuad");
        assert_eq!(doc["minzoom"], json!(0), "{bad}");
        for key in ["minzoom", "maxzoom"] {
            assert_eq!(
                split_register_body(json!({ "metadata": { key: bad } }))
                    .unwrap_err()
                    .status(),
                StatusCode::UNPROCESSABLE_ENTITY,
                "{key} {bad}"
            );
        }
    }
}

#[test]
fn an_empty_ids_does_not_narrow_a_collection() {
    for query in ["ids=", "ids", "ids=a&ids="] {
        let (search, _) = collection_search("c", &json!({}), &query_pairs(query)).unwrap();
        assert!(search.get("ids").is_none(), "{query}: {search}");
    }
    // Only an empty value is dropped, and the last one given counts.
    for (query, ids) in [
        ("ids=,", json!(["", ""])),
        ("ids=a,,b", json!(["a", "", "b"])),
        ("ids=&ids=a", json!(["a"])),
    ] {
        let (search, _) = collection_search("c", &json!({}), &query_pairs(query)).unwrap();
        assert_eq!(search["ids"], ids, "{query}");
    }
}

#[test]
fn empty_sort_fields_and_unbounded_boxes_are_unprocessable() {
    for bad in [
        "sortby=-",
        "sortby=%2B",
        "sortby=+",
        "sortby=-,",
        "sortby=id,",
        "sortby=,id",
        "sortby=-%20",
        "bbox=inf,0,1,1",
        "bbox=0,-inf,1,1",
        "bbox=0,0,NaN,1",
        "bbox=0,0,1,1e999",
        "bbox=0,0,inf,1,1,1",
    ] {
        match collection_search("c", &json!({}), &query_pairs(bad)) {
            Err(resp) => assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY, "{bad}"),
            Ok(built) => panic!("{bad} was accepted: {built:?}"),
        }
    }
    let (search, _) = collection_search("c", &json!({}), &query_pairs("sortby=")).unwrap();
    assert!(search.get("sortby").is_none(), "{search}");
    let (search, _) = collection_search("c", &json!({}), &query_pairs("sortby=+id,-%20x")).unwrap();
    assert_eq!(
        search["sortby"],
        json!([{ "field": "id", "direction": "asc" }, { "field": "x", "direction": "desc" }])
    );

    for bad in [
        json!({ "sortby": [{ "field": "", "direction": "asc" }] }),
        json!({ "sortby": [{ "direction": "asc" }] }),
        json!({ "sortby": [{ "field": 1, "direction": "asc" }] }),
        json!({ "sortby": ["id"] }),
        json!({ "sortby": "-" }),
        json!({ "bbox": ["inf", 0, 1, 1] }),
        json!({ "bbox": [0, 0, "NaN", 1] }),
        json!({ "bbox": [0, 0, null, 1] }),
        json!({ "bbox": [0, 0, 1] }),
        json!({ "bbox": "0,0,1,1" }),
    ] {
        match split_register_body(bad.clone()) {
            Err(resp) => assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY, "{bad}"),
            Ok(parts) => panic!("{bad} was accepted: {parts:?}"),
        }
    }
    let (search, _) = split_register_body(json!({
        "bbox": [-10, "-10", 10.5, 10],
        "sortby": [{ "field": "datetime", "direction": "desc" }]
    }))
    .unwrap();
    assert_eq!(search["bbox"], json!([-10.0, -10.0, 10.5, 10.0]));
}

#[test]
fn pgstac_p2_antimeridian_center_zoom_overflow_and_strict_register_validation_3276() {
    // 1. Antimeridian-crossing registered search bbox produces center at ±180, not 0.
    let doc = registered_tilejson(
        json!({ "bbox": [170, -10, -170, 10] }),
        json!({}),
        "WebMercatorQuad",
    );
    assert_eq!(doc["bounds"], json!([170.0, -10.0, -170.0, 10.0]));
    assert_eq!(doc["center"], json!([180.0, 0.0, 0]));

    // 2. Geographically invalid bboxes (inverted lat/elev, out-of-range lon/lat) rejected with 422,
    // while valid antimeridian-crossing and polar bboxes pass.
    for bad_q in [
        "bbox=0,50,10,20",
        "bbox=-181,0,10,20",
        "bbox=0,-91,10,20",
        "bbox=0,0,100,10,20,50",
    ] {
        assert_eq!(
            collection_search("c", &json!({}), &query_pairs(bad_q))
                .unwrap_err()
                .status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad_q}"
        );
    }
    assert!(collection_search("c", &json!({}), &query_pairs("bbox=170,-90,-170,90")).is_ok());

    for bad_body in [
        json!({ "bbox": [0, 50, 10, 20] }),
        json!({ "bbox": [-181, 0, 10, 20] }),
        json!({ "bbox": [0, -91, 10, 20] }),
        json!({ "bbox": [0, 0, 100, 10, 20, 50] }),
        json!({ "sortby": [{ "field": "datetime" }] }),
        json!({ "sortby": [{ "field": "datetime", "direction": "invalid" }] }),
        json!({ "sortby": [{ "field": "   ", "direction": "asc" }] }),
        json!({ "ids": "" }),
        json!({ "ids": "a,b" }),
        json!({ "ids": [1, null] }),
    ] {
        assert_eq!(
            split_register_body(bad_body.clone()).unwrap_err().status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad_body}"
        );
    }
    // Valid empty ids list and antimeridian bbox pass register.
    assert!(split_register_body(json!({ "ids": [], "bbox": [170, -10, -170, 10] })).is_ok());

    // 3. Query zoom overflow returns 422 instead of saturating to i64::MAX, and preserves 64-bit precision.
    assert!(
        crate::pgstac_http::search_meta::mosaic_extent(
            &json!({}),
            &json!({}),
            &query_pairs("minzoom=9223372036854775808"),
        )
        .is_err()
    );
    let (mn, _, _) = crate::pgstac_http::search_meta::mosaic_extent(
        &json!({}),
        &json!({}),
        &query_pairs("minzoom=9007199254740993"),
    )
    .unwrap();
    assert_eq!(mn, 9_007_199_254_740_993);
}
