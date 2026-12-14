//! HTTP tests for the pgSTAC `/searches`, `/collections` and item routes.
//!
//! The first two tests need nothing. The others talk to a real pgSTAC database and run only
//! when `COGZILLA_TEST_DATABASE_URL` is set.

mod common;

use std::sync::Arc;

use cogzilla_pgstac::{LeanMode, PgStac, PgStacConfig};
use cogzilla_server::TileEngine;
use common::spawn_http_server as start;
use serde_json::{Value, json};

struct PgHttp {
    client: reqwest::Client,
    base: String,
}

impl PgHttp {
    async fn start(engine: Arc<TileEngine>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base: start(engine).await,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    async fn get(&self, path: &str) -> reqwest::Response {
        self.client.get(self.url(path)).send().await.unwrap()
    }

    async fn get_json(&self, path: &str) -> Value {
        body_json(self.get(path).await).await
    }

    async fn post_json(&self, path: &str, body: &Value) -> reqwest::Response {
        self.client
            .post(self.url(path))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }

    async fn assert_status(&self, path: &str, code: u16) {
        assert_eq!(self.get(path).await.status().as_u16(), code, "{path}");
    }

    async fn assert_statuses(&self, prefix: &str, cases: &[(&str, u16)]) {
        for &(path, code) in cases {
            self.assert_status(&format!("{prefix}/{path}"), code).await;
        }
    }

    async fn assert_404_detail(&self, prefix: &str, paths: &[&str], detail: &str) {
        for &path in paths {
            let full = format!("{prefix}/{path}");
            let resp = self.get(&full).await;
            assert_eq!(resp.status().as_u16(), 404, "{full}");
            assert_eq!(body_json(resp).await["detail"], detail, "{full}");
        }
    }
}

async fn body_json(resp: reqwest::Response) -> Value {
    serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap()
}

async fn start_pgstac(url: &str, lean: Option<LeanMode>) -> (Arc<TileEngine>, PgHttp) {
    let engine = Arc::new(TileEngine::new(8 * 1024 * 1024));
    let mut config = PgStacConfig::from_connection_string(url).unwrap();
    if let Some(mode) = lean {
        config.lean = mode;
    }
    assert!(engine.set_pgstac(Arc::new(PgStac::new(config).unwrap())));
    let http = PgHttp::start(engine.clone()).await;
    (engine, http)
}

/// Session-locked DB connection so concurrent tests writing to pgSTAC don't deadlock.
async fn writer(url: &str) -> tokio_postgres::Client {
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.execute("SELECT pg_advisory_lock(7203117)", &[])
        .await
        .unwrap();
    db
}

fn collection_doc(id: &str, bbox: [f64; 4], item_assets: Option<Value>) -> Value {
    let mut doc = json!({
        "id": id, "type": "Collection", "stac_version": "1.0.0",
        "description": "cogzilla HTTP test", "license": "proprietary", "links": [],
        "extent": { "spatial": { "bbox": [bbox] }, "temporal": { "interval": [[null, null]] } }
    });
    if let Some(assets) = item_assets {
        doc["item_assets"] = assets;
    }
    doc
}

fn item_doc(
    cid: &str,
    id: &str,
    day: &str,
    [w, s, e, n]: [f64; 4],
    props: Value,
    assets: Value,
) -> Value {
    let mut properties = props;
    properties["datetime"] = json!(format!("{day}T00:00:00Z"));
    json!({
        "type": "Feature", "stac_version": "1.0.0", "id": id, "collection": cid,
        "bbox": [w, s, e, n],
        "geometry": { "type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
        "properties": properties, "links": [], "assets": assets
    })
}

async fn upsert(db: &tokio_postgres::Client, fn_name: &str, doc: &Value) {
    db.execute(
        &format!("SELECT pgstac.{fn_name}($1::text::jsonb)"),
        &[&doc.to_string()],
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn search_routes_say_so_when_no_database_is_configured() {
    let http = PgHttp::start(Arc::new(TileEngine::new(8 * 1024 * 1024))).await;
    for path in [
        "/searches/",
        "/searches/abc/info",
        "/searches/abc/tiles/WebMercatorQuad/0/0/0?assets=visual",
        "/searches/abc/tiles",
        "/collections/abc/info",
        "/collections/abc/point/1,2/assets",
        "/collections/abc/items/def/assets",
        "/collections/abc/items/def/tiles/WebMercatorQuad/0/0/0?assets=visual",
    ] {
        let resp = http.get(path).await;
        assert_eq!(resp.status().as_u16(), 503, "{path}");
        assert!(
            body_json(resp).await["detail"]
                .as_str()
                .unwrap()
                .contains("pgSTAC is not configured"),
            "{path}"
        );
    }
    http.assert_status("/healthz", 200).await;
}

#[tokio::test]
async fn openapi_lists_every_pgstac_operation() {
    let http = PgHttp::start(Arc::new(TileEngine::new(8 * 1024 * 1024))).await;
    let spec = http.get_json("/openapi.json").await;
    let paths = spec["paths"].as_object().unwrap();
    let statistics = &paths["/collections/{collection_id}/items/{item_id}/statistics"];
    assert!(
        statistics["get"]["summary"].is_string() && statistics["post"]["summary"].is_string(),
        "{statistics}"
    );
    for (path, method) in [
        ("/searches/list", "get"),
        (
            "/searches/{search_id}/tiles/{tileMatrixSetId}/{z}/{x}/{y}",
            "get",
        ),
        ("/searches/{search_id}/feature", "post"),
        (
            "/searches/{search_id}/feature/{width}x{height}.{format}",
            "post",
        ),
        (
            "/collections/{collection_id}/bbox/{minx},{miny},{maxx},{maxy}/{width}x{height}.{format}",
            "get",
        ),
        (
            "/collections/{collection_id}/items/{item_id}/preview/{width}x{height}.{format}",
            "get",
        ),
        ("/collections/{collection_id}/wms", "get"),
        ("/searches/{search_id}/wms", "get"),
    ] {
        assert!(
            paths[path][method]["summary"].is_string(),
            "{method} {path}"
        );
    }
    // titiler-pgstac 3.2 has 63 operations under these two prefixes, plus cogzilla's 2 /wms routes.
    let listed: usize = paths
        .iter()
        .filter(|(p, _)| p.starts_with("/searches") || p.starts_with("/collections"))
        .map(|(_, m)| m.as_object().map_or(0, |o| o.len()))
        .sum();
    assert_eq!(listed, 65);
}

#[tokio::test]
async fn search_routes_match_titiler_pgstac_shapes() {
    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        eprintln!("COGZILLA_TEST_DATABASE_URL not set; skipping pgSTAC HTTP test");
        return;
    };
    let (engine, http) = start_pgstac(&url, None).await;
    let base = &http.base;
    assert!(!engine.pgstac().unwrap().version().await.unwrap().is_empty());

    // Register twice -> identical 32-char hash id.
    let body = json!({
        "collections": ["cogzilla-test-collection-that-does-not-exist"],
        "metadata": { "name": "cogzilla test", "minzoom": 3, "maxzoom": 9, "bounds": [5.0, 43.5, 12.0, 48.0] }
    });
    let mut ids = Vec::new();
    for _ in 0..2 {
        let resp = http.post_json("/searches/register", &body).await;
        assert_eq!(resp.status().as_u16(), 200);
        let reg = body_json(resp).await;
        let rels: Vec<&str> = reg["links"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["rel"].as_str().unwrap())
            .collect();
        assert_eq!(rels, ["metadata", "tilejson", "map", "wmts"]);
        ids.push(reg["id"].as_str().unwrap().to_string());
    }
    assert_eq!(ids[0], ids[1]);
    let id = &ids[0];
    assert_eq!(id.len(), 32);
    let spfx = format!("/searches/{id}");

    let info = http.get_json(&format!("{spfx}/info")).await;
    assert_eq!(info["search"]["hash"], json!(id));
    assert_eq!(info["search"]["search"]["filter-lang"], "cql2-json");
    assert_eq!(info["search"]["metadata"]["type"], "mosaic");
    assert_eq!(info["search"]["metadata"]["name"], "cogzilla test");
    assert_eq!(info["links"][0]["rel"], "self");

    let list = http.get_json("/searches/?limit=1000").await;
    assert!(list["context"]["matched"].as_i64().unwrap() >= 1);
    assert!(
        list["searches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["search"]["hash"] == json!(id))
    );

    let tj = http
        .get_json(&format!(
            "{spfx}/WebMercatorQuad/tilejson.json?assets=visual&rescale=0,255"
        ))
        .await;
    assert_eq!((&tj["minzoom"], &tj["maxzoom"]), (&json!(3), &json!(9)));
    assert_eq!(tj["bounds"], json!([5.0, 43.5, 12.0, 48.0]));
    assert_eq!(tj["center"], json!([8.5, 45.75, 3]));
    assert_eq!(
        tj["tiles"][0],
        json!(format!(
            "{base}{spfx}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}?assets=visual&rescale=0%2C255&tilesize=512"
        ))
    );

    // Empty search: empty asset list, 204 tiles, 422 missing assets, 404 unknown search.
    let tile = format!("{spfx}/tiles/WebMercatorQuad/8/133/91");
    assert_eq!(http.get_json(&format!("{tile}/assets")).await, json!([]));
    let empty = http.get(&format!("{tile}.png?assets=visual")).await;
    assert_eq!(empty.status().as_u16(), 204);
    assert!(empty.bytes().await.unwrap().is_empty());
    http.assert_status(
        &format!("{spfx}/tiles/WebMercatorQuad/3/99/0?assets=visual"),
        204,
    )
    .await;

    let missing = http.get(&format!("{tile}.png")).await;
    assert_eq!(missing.status().as_u16(), 422);
    let missing = body_json(missing).await;
    assert_eq!(
        (&missing["detail"][0]["loc"], &missing["detail"][0]["type"]),
        (&json!(["query", "assets"]), &json!("missing"))
    );

    http.assert_404_detail(
        "/searches/deadbeef",
        &[
            "info",
            "WebMercatorQuad/tilejson.json?assets=visual",
            "tiles/WebMercatorQuad/8/133/91?assets=visual",
            "tiles/WebMercatorQuad/8/133/91/assets",
        ],
        "SearchId `deadbeef` not found",
    )
    .await;

    http.assert_statuses(
        &spfx,
        &[
            ("tiles/Nope/8/133/91?assets=visual", 422),
            ("tiles/WorldCRS84Quad/4/8/5?assets=visual", 204),
            ("tiles/EuropeanETRS89_LAEAQuad/4/8/5?assets=visual", 204),
        ],
    )
    .await;

    for (what, query) in [
        (
            "a pixel selection nobody has",
            "assets=visual&pixel_selection=nope",
        ),
        ("an asset option without a value", "assets=visual%7Cbidx"),
        (
            "asset names in an expression",
            "assets=red&assets=nir&expression=nir-red",
        ),
        (
            "too many assets",
            "assets=a&assets=b&assets=c&assets=d&assets=e&assets=f&assets=g&assets=h&assets=i&assets=j&assets=k&assets=l&assets=m&assets=n&assets=o&assets=p&assets=q",
        ),
        ("bad limit", "assets=visual&items_limit=many"),
    ] {
        let resp = http.get(&format!("{tile}.png?{query}")).await;
        assert!(
            matches!(resp.status().as_u16(), 400 | 422),
            "{what}: {}",
            resp.status()
        );
    }

    // Pixel selection methods on tiles & bbox.
    let unknown = http
        .get(&format!("{tile}.png?assets=visual&pixel_selection=nope"))
        .await;
    assert_eq!(unknown.status().as_u16(), 422);
    assert_eq!(
        body_json(unknown).await["detail"][0]["loc"],
        json!(["query", "pixel_selection"])
    );
    let methods = [
        "first",
        "highest",
        "lowest",
        "mean",
        "median",
        "stdev",
        "count",
        "lastbandlow",
        "lastbandhigh",
    ];
    for method in methods {
        http.assert_status(
            &format!("{tile}.png?assets=visual&pixel_selection={method}"),
            204,
        )
        .await;
    }
    let bbox = format!("{spfx}/bbox/6,44,7,45.png?assets=visual&max_size=64");
    let plain = http.get(&bbox).await.status().as_u16();
    for method in &methods[1..] {
        http.assert_status(&format!("{bbox}&pixel_selection={method}"), plain)
            .await;
    }
    for assets in [
        "assets=red&assets=green&assets=blue&assets=nir&asset_as_band=true",
        "assets=red&assets=nir",
    ] {
        http.assert_status(&format!("{tile}.png?{assets}"), 204)
            .await;
    }
    http.assert_status(
        &format!(
            "{spfx}/bbox/6,44,7,45.png?assets=red&assets=green&assets=blue&assets=nir&max_size=64"
        ),
        plain,
    )
    .await;
    let seventeen: String = (0..17).map(|n| format!("assets=a{n}&")).collect();
    http.assert_status(&format!("{tile}.png?{seventeen}"), 400)
        .await;
    http.assert_status(&format!("{bbox}&pixel_selection=nope"), 422)
        .await;

    let both =
        json!({ "bbox": [0, 0, 1, 1], "intersects": { "type": "Point", "coordinates": [0, 0] } });
    assert_eq!(
        http.post_json("/searches/register", &both)
            .await
            .status()
            .as_u16(),
        422
    );
    assert_eq!(
        http.client
            .post(http.url("/searches/register"))
            .body("not json")
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        422
    );
    http.assert_status(&format!("{spfx}/nope"), 404).await;

    // Tilesets & WMTS.
    let list = http.get_json(&format!("{spfx}/tiles?assets=visual")).await;
    let sets = list["tilesets"].as_array().unwrap();
    assert_eq!(sets.len(), 13);
    assert_eq!(
        sets[0]["links"][0]["href"],
        json!(format!("{base}{spfx}/tiles/WebMercatorQuad?assets=visual"))
    );
    let set = http
        .get_json(&format!("{spfx}/tiles/WebMercatorQuad?assets=visual"))
        .await;
    assert_eq!(
        set["links"][0]["href"],
        json!(format!("{base}{spfx}/tiles/WebMercatorQuad"))
    );
    assert_eq!(
        set["links"][1]["href"],
        json!(format!(
            "{base}{spfx}/tiles/WebMercatorQuad/%7Bz%7D/%7Bx%7D/%7By%7D?assets=visual"
        ))
    );
    assert_eq!(set["boundingBox"]["lowerLeft"], json!([5.0, 43.5]));
    let limits = set["tileMatrixSetLimits"].as_array().unwrap();
    assert_eq!(limits.len(), 7);
    assert_eq!(
        limits[5],
        json!({ "tileMatrix": "8", "minTileRow": 88, "maxTileRow": 93, "minTileCol": 131, "maxTileCol": 136 })
    );
    assert_eq!(
        http.get_json(&format!("{spfx}/tiles/WebMercatorQuad?minzoom=6&maxzoom=6"))
            .await["tileMatrixSetLimits"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let wmts = http
        .get(&format!(
            "{spfx}/WMTSCapabilities.xml?assets=visual&tile_format=jpg"
        ))
        .await;
    assert_eq!(wmts.status().as_u16(), 200);
    assert_eq!(wmts.headers()["content-type"], "application/xml");
    let xml = String::from_utf8(wmts.bytes().await.unwrap().to_vec()).unwrap();
    assert!(xml.contains(&format!(
        "<ows:Identifier>{id}_WebMercatorQuad_default</ows:Identifier>"
    )));
    assert!(xml.contains(&format!("template=\"{base}{spfx}/tiles/WebMercatorQuad/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.jpg?assets=visual\"")));
    assert_eq!(xml.matches("<TileMatrixLimits>").count(), 7);
    assert!(xml.contains("<ows:LowerCorner>5.0 43.5</ows:LowerCorner>"));
    http.assert_status(&format!("{spfx}/WMTSCapabilities.xml"), 400)
        .await;

    for path in [
        "bbox/6,44,8,46/assets",
        "point/8.5,45.75/assets",
        "point/8.5,45.75/assets?items_limit=3",
    ] {
        assert_eq!(
            http.get_json(&format!("{spfx}/{path}")).await,
            json!([]),
            "{path}"
        );
    }

    // bbox, point, and asset validation table.
    http.assert_statuses(
        &spfx,
        &[
            ("bbox/6,44,8,46.png?assets=visual&max_size=64", 204),
            ("bbox/6,44,8,46/64x64.png?assets=visual", 204),
            ("bbox/6,44,8,46.png", 422),
            ("bbox/6,44,8,46?assets=visual", 422),
            ("bbox/6,44,8,46.png?assets=visual&width=wide", 422),
            ("bbox/6,44,8,46.png?assets=visual&dst_crs=epsg:3857", 204),
            ("bbox/667916,5465442,890555,5780349.png?assets=visual&coord_crs=epsg:3857", 204),
            ("bbox/667916,5465442,890555,5780349.png?assets=visual&coord_crs=epsg:3857&dst_crs=epsg:4326", 204),
            ("bbox/6,44,8,46.png?assets=visual&dst_crs=urn:ogc:def:crs:EPSG::3857", 204),
            ("bbox/6,44,8,46.png?assets=visual&dst_crs=EPSG:4326", 204),
            ("bbox/6,80,8,88.png?assets=visual&dst_crs=epsg:3857", 400),
            ("bbox/6,44,8,46.png?assets=visual&dst_crs=epsg:32632", 204),
            ("bbox/6,44,8,46.png?assets=visual&coord_crs=epsg:32632", 204),
            ("bbox/6,44,8,46.png?assets=visual&dst_crs=epsg:9999", 422),
            ("bbox/6,44,8,46.png?assets=visual&coord_crs=epsg:9999", 422),
            ("bbox/6,44,8,46.png?assets=visual&dst_crs=epsg:3857&resampling=bilinear", 204),
            ("bbox/6,44,8,46.bin?assets=visual", 400),
            ("bbox/6,44,8.png?assets=visual", 404),
            ("feature.png?assets=visual", 405),
            ("statistics?assets=visual", 405),
            ("point/8.5,45.75?assets=visual", 204),
            ("point/945000,5740000?assets=visual&coord_crs=epsg:3857", 204),
            ("point/8.5,45.75", 422),
            ("point/8.5,45.75?assets=visual&expression=b1*2", 204),
            ("point/8.5,45.75?assets=visual&asset_as_band=true", 204),
            ("point/8.5,45.75?assets=visual%7Cbidx%3D3,1", 204),
            ("point/8.5,45.75?assets=visual%7Cbidx%3Dx", 422),
            ("point/8.5,45.75?assets=visual&asset_as_band=perhaps", 422),
            ("point/8.5,45.75?assets=,", 422),
            ("point/461000,5066000?assets=visual&coord_crs=epsg:32632", 204),
            ("point/8.5,45.75?assets=visual&coord_crs=epsg:9999", 422),
            ("point/8.5,45.75?assets=visual&items_limit=many", 422),
            ("point/8.5?assets=visual", 404),
            ("bbox/6,44,8/assets", 404),
            ("point/8.5/assets", 404),
            ("bbox/461000,5066000,462000,5067000/assets?coord_crs=epsg:32632", 200),
            ("bbox/6,44,8,46/assets?coord_crs=epsg:9999", 422),
            ("bbox/6,44,8,46/assets?items_limit=many", 422),
            ("tiles/Nope", 422),
        ],
    )
    .await;

    // POST feature & statistics validation table.
    let triangle = json!({ "type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [[[6.0, 44.0], [8.0, 44.0], [7.0, 46.0], [6.0, 44.0]]] } });
    let collection = json!({ "type": "FeatureCollection", "features": [triangle.clone()] });
    let empty_obj = json!({});
    for (path, body, status) in [
        ("feature.png?assets=visual&max_size=64", &triangle, 204),
        ("feature?assets=visual", &triangle, 204),
        ("feature/64x32.png?assets=visual", &triangle, 204),
        ("feature.png", &triangle, 422),
        ("info", &triangle, 405),
        ("nope", &triangle, 404),
        ("feature.png?assets=visual", &triangle["geometry"], 422),
        ("feature.png?assets=visual", &empty_obj, 422),
        ("statistics?assets=visual", &triangle, 200),
        (
            "statistics?assets=visual&max_size=64&categorical=true&c=1&p=5&histogram_bins=4&cover_scale=2",
            &triangle,
            200,
        ),
        ("statistics?assets=visual", &collection, 200),
        ("statistics", &triangle, 422),
        ("statistics?assets=visual", &triangle["geometry"], 422),
        (
            "statistics?assets=visual&histogram_bins=ten",
            &triangle,
            422,
        ),
        ("statistics?assets=visual&cover_scale=0", &triangle, 422),
        ("statistics?assets=visual&width=wide", &triangle, 422),
        ("statistics?assets=visual&dst_crs=epsg:3857", &triangle, 200),
        (
            "statistics?assets=visual&dst_crs=epsg:32632",
            &triangle,
            400,
        ),
        (
            "statistics?assets=visual&algorithm=hillshade",
            &triangle,
            200,
        ),
        (
            "statistics?assets=visual&algorithm=hillshade&algorithm_params=%7B%22azimuth%22%3A400%7D",
            &triangle,
            400,
        ),
        (
            "statistics?assets=visual&pixel_selection=mean",
            &triangle,
            200,
        ),
        (
            "statistics?assets=visual&pixel_selection=lastbandhigh",
            &triangle,
            200,
        ),
        (
            "statistics?assets=visual&pixel_selection=nope",
            &triangle,
            422,
        ),
        ("statistics/extra?assets=visual", &triangle, 404),
    ] {
        assert_eq!(
            http.post_json(&format!("{spfx}/{path}"), body)
                .await
                .status()
                .as_u16(),
            status,
            "POST {path}"
        );
    }
    assert_eq!(
        http.client
            .post(http.url(&format!("{spfx}/feature.png?assets=visual")))
            .body("nope")
            .send()
            .await
            .unwrap()
            .status()
            .as_u16(),
        422
    );
}

#[tokio::test]
async fn collection_routes_match_titiler_pgstac_shapes() {
    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        eprintln!("COGZILLA_TEST_DATABASE_URL not set; skipping pgSTAC collection test");
        return;
    };
    let cid = "cogzilla-test-collection";
    let db = writer(&url).await;
    let col_doc = collection_doc(
        cid,
        [5.0, 43.5, 12.0, 48.0],
        Some(json!({ "visual": {}, "thumbnail": {}, "red": {}, "nir08": {} })),
    );
    upsert(&db, "upsert_collection", &col_doc).await;

    let (_, http) = start_pgstac(&url, None).await;
    let cpfx = format!("/collections/{cid}");
    let col = format!("{}{cpfx}", http.base);

    let info = http.get_json(&format!("{cpfx}/info")).await;
    let search = &info["search"];
    assert_eq!(
        search["search"],
        json!({ "collections": [cid], "filter-lang": "cql2-json" })
    );
    assert_eq!(
        search["metadata"],
        json!({
            "type": "mosaic",
            "name": format!("Mosaic for '{cid}' Collection"),
            "bounds": [5.0, 43.5, 12.0, 48.0],
            "assets": ["red", "nir08", "visual", "thumbnail"]
        })
    );
    assert!(search.get("_where").is_none());
    assert_eq!(info["links"][0]["href"], json!(format!("{col}/info")));
    assert_eq!(
        info["links"][1]["href"],
        json!(format!("{col}/{{tileMatrixSetId}}/tilejson.json"))
    );
    let hash = search["hash"].as_str().unwrap().to_string();
    assert_eq!(hash.len(), 32);
    assert_eq!(
        http.get_json(&format!("{cpfx}/info")).await["search"]["hash"],
        json!(hash)
    );

    let narrowed = http.get_json(&format!("{cpfx}/info?bbox=6,44,8,46&ids=a,b&datetime=2024-06-01T00:00:00Z/..&sortby=%2Bproperties.eo:cloud_cover,-datetime&query=%7B%22eo%3Acloud_cover%22%3A%7B%22lt%22%3A20%7D%7D")).await;
    let s = &narrowed["search"]["search"];
    assert_eq!(s["bbox"], json!([6.0, 44.0, 8.0, 46.0]));
    assert_eq!(s["ids"], json!(["a", "b"]));
    assert_eq!(s["datetime"], "2024-06-01T00:00:00Z/..");
    assert_eq!(
        s["sortby"],
        json!([{ "field": "properties.eo:cloud_cover", "direction": "asc" }, { "field": "datetime", "direction": "desc" }])
    );
    assert_eq!(s["query"], json!({ "eo:cloud_cover": { "lt": 20 } }));
    assert_eq!(
        narrowed["search"]["metadata"]["bounds"],
        json!([6.0, 44.0, 8.0, 46.0])
    );
    assert_ne!(narrowed["search"]["hash"], json!(hash));

    let tj = http
        .get_json(&format!(
            "{cpfx}/WebMercatorQuad/tilejson.json?assets=visual"
        ))
        .await;
    assert_eq!(tj["bounds"], json!([5.0, 43.5, 12.0, 48.0]));
    assert_eq!(
        tj["tiles"][0],
        json!(format!(
            "{col}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}?assets=visual&tilesize=512"
        ))
    );
    let set = http
        .get_json(&format!("{cpfx}/tiles/WebMercatorQuad?minzoom=8&maxzoom=8"))
        .await;
    assert_eq!(
        set["tileMatrixSetLimits"],
        json!([{ "tileMatrix": "8", "minTileRow": 88, "maxTileRow": 93, "minTileCol": 131, "maxTileCol": 136 }])
    );
    assert_eq!(
        http.get_json(&format!("{cpfx}/tiles")).await["tilesets"][0]["links"][0]["href"],
        json!(format!("{col}/tiles/WebMercatorQuad"))
    );
    http.assert_status(
        &format!("{cpfx}/WebMercatorQuad/map.html?assets=visual"),
        200,
    )
    .await;

    for path in [
        "tiles/WebMercatorQuad/8/133/91/assets",
        "bbox/6,44,8,46/assets",
        "point/8.5,45.75/assets",
    ] {
        assert_eq!(
            http.get_json(&format!("{cpfx}/{path}")).await,
            json!([]),
            "{path}"
        );
    }
    http.assert_404_detail(
        "/collections/cogzilla-no-such-collection",
        &[
            "info",
            "WebMercatorQuad/tilejson.json?assets=visual",
            "tiles/WebMercatorQuad/8/133/91?assets=visual",
            "tiles",
        ],
        "CollectionId `cogzilla-no-such-collection` not found",
    )
    .await;
    http.assert_statuses(
        &cpfx,
        &[
            ("tiles/WebMercatorQuad/8/133/91.png?assets=visual", 204),
            ("tiles/WebMercatorQuad/8/133/91.png", 422),
            ("info?bbox=6,44,8", 422),
            ("info?query=not-json", 422),
            ("info?filter=eo:cloud_cover%3C", 422),
            ("info?filter=eo:cloud_cover", 422),
            ("info?filter=a%3D1&filter-lang=cql2-nope", 422),
            ("tiles/Nope/8/133/91?assets=visual", 422),
            ("items/some-item/info", 404),
            ("nope", 404),
        ],
    )
    .await;
}

#[tokio::test]
async fn item_routes_match_titiler_pgstac_shapes() {
    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        eprintln!("COGZILLA_TEST_DATABASE_URL not set; skipping pgSTAC item test");
        return;
    };
    let (cid, iid) = ("cogzilla-test-items", "cogzilla-test-item");
    let tiff = "image/tiff; application=geotiff; profile=cloud-optimized";
    let db = writer(&url).await;
    upsert(
        &db,
        "upsert_collection",
        &collection_doc(cid, [5.0, 43.5, 12.0, 48.0], None),
    )
    .await;
    upsert(
        &db,
        "upsert_item",
        &item_doc(
            cid,
            iid,
            "2024-06-01",
            [6.0, 44.0, 8.0, 46.0],
            json!({ "renders": { "rgb": { "title": "True colour", "assets": ["visual"] }, "math": { "expression": "b1*2" } } }),
            json!({
                "visual": { "href": "https://example.invalid/cogzilla-test/visual.tif", "type": tiff },
                "red": { "href": "https://example.invalid/cogzilla-test/red.tif", "type": tiff },
                "red-jp2": { "href": "https://example.invalid/cogzilla-test/red.jp2", "type": "image/jp2" },
                "untyped": { "href": "https://example.invalid/cogzilla-test/untyped.tif" },
                "thumbnail": { "href": "https://example.invalid/cogzilla-test/thumb.jpg", "type": "image/jpeg" },
                "metadata": { "href": "https://example.invalid/cogzilla-test/meta.xml", "type": "application/xml" }
            }),
        ),
    )
    .await;

    let (_, http) = start_pgstac(&url, None).await;
    let ipfx = format!("/collections/{cid}/items/{iid}");
    let it = format!("{}{ipfx}", http.base);

    assert_eq!(
        http.get_json(&format!("{ipfx}/assets")).await,
        json!(["red", "visual", "red-jp2", "untyped"])
    );

    let renders = http.get_json(&format!("{ipfx}/renders")).await;
    assert_eq!(renders["links"][0]["href"], json!(format!("{it}/renders")));
    let rgb = &renders["renders"]["rgb"];
    assert_eq!(rgb["valid"], true);
    assert_eq!(
        rgb["params"],
        json!({ "title": "True colour", "assets": ["visual"] })
    );
    assert_eq!(rgb["links"].as_array().unwrap().len(), 3);
    assert_eq!(
        rgb["links"][1]["href"],
        json!(format!(
            "{it}/%7BtileMatrixSetId%7D/tilejson.json?url=%3CItem+id%3D{iid}%3E&title=True+colour&assets=visual"
        ))
    );
    assert_eq!(renders["renders"]["math"]["valid"], false);
    assert_eq!(
        renders["renders"]["math"]["links"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(&http.get_json(&format!("{ipfx}/renders/rgb")).await, rgb);
    http.assert_404_detail(&ipfx, &["renders/nope"], "Render not found")
        .await;

    let wmts = http.get(&format!("{ipfx}/WMTSCapabilities.xml")).await;
    assert_eq!(wmts.status().as_u16(), 200);
    let xml = String::from_utf8(wmts.bytes().await.unwrap().to_vec()).unwrap();
    assert!(xml.contains("<ows:Identifier>TiTiler_WebMercatorQuad_rgb</ows:Identifier>"));
    assert_eq!(xml.matches("<Layer>").count(), 1);

    let set = http
        .get_json(&format!("{ipfx}/tiles/WebMercatorQuad?assets=visual"))
        .await;
    assert_eq!(set["boundingBox"]["lowerLeft"], json!([6.0, 44.0]));
    assert_eq!(set["boundingBox"]["upperRight"], json!([8.0, 46.0]));
    assert_eq!(set["tileMatrixSetLimits"].as_array().unwrap().len(), 25);
    assert_eq!(
        set["tileMatrixSetLimits"][7],
        json!({ "tileMatrix": "7", "minTileRow": 45, "maxTileRow": 46, "minTileCol": 66, "maxTileCol": 66 })
    );
    assert_eq!(
        set["links"][0]["href"],
        json!(format!("{it}/tiles/WebMercatorQuad"))
    );
    assert_eq!(
        set["links"][1]["href"],
        json!(format!(
            "{it}/tiles/WebMercatorQuad/%7Bz%7D/%7Bx%7D/%7By%7D?assets=visual"
        ))
    );
    assert_eq!(
        http.get_json(&format!("{ipfx}/tiles")).await["tilesets"][0]["links"][0]["href"],
        json!(format!("{it}/tiles/WebMercatorQuad"))
    );

    let map = http
        .get(&format!("{ipfx}/WebMercatorQuad/map.html?assets=visual"))
        .await;
    assert_eq!(map.status().as_u16(), 200);
    assert!(
        String::from_utf8_lossy(&map.bytes().await.unwrap()).contains(&format!(
            "{ipfx}/WebMercatorQuad/tilejson.json?assets=visual"
        ))
    );

    let wmts = http
        .get(&format!("{ipfx}/WMTSCapabilities.xml?assets=visual"))
        .await;
    assert_eq!(wmts.status().as_u16(), 200);
    let xml = String::from_utf8(wmts.bytes().await.unwrap().to_vec()).unwrap();
    assert!(xml.contains("<ows:Identifier>TiTiler_WebMercatorQuad_default</ows:Identifier>"));
    assert!(xml.contains(&format!("template=\"{it}/tiles/WebMercatorQuad/{{TileMatrix}}/{{TileCol}}/{{TileRow}}.png?assets=visual\"")));
    assert_eq!(
        (
            xml.matches("<Layer>").count(),
            xml.matches("<TileMatrixLimits>").count()
        ),
        (2, 50)
    );
    assert!(xml.contains("<ows:UpperCorner>8.0 46.0</ows:UpperCorner>"));

    for (path, msg) in [
        (
            format!("/collections/{cid}/items/nope/assets"),
            format!("No item 'nope' found in '{cid}' collection"),
        ),
        (
            format!("/collections/nope/items/{iid}/info?assets=visual"),
            format!("No item '{iid}' found in 'nope' collection"),
        ),
        (
            format!("{ipfx}/info?assets=nope"),
            "'nope' is not valid, should be one of ['red', 'visual', 'red-jp2', 'untyped']".into(),
        ),
        (
            format!("{ipfx}/tiles/WebMercatorQuad/5/0/0.png?assets=visual"),
            "Tile(x=0, y=0, z=5) is outside bounds".into(),
        ),
    ] {
        let resp = http.get(&path).await;
        assert_eq!(resp.status().as_u16(), 404, "{path}");
        assert_eq!(body_json(resp).await["detail"], json!(msg), "{path}");
    }

    for path in [
        "info",
        "info.geojson",
        "statistics",
        "asset_statistics",
        "point/7,45",
        "preview.png",
        "bbox/6,44,7,45.png",
        "WebMercatorQuad/tilejson.json",
        "tiles/WebMercatorQuad/7/66/45.png",
        "tiles/WebMercatorQuad/7/66/45?expression=visual_b1",
    ] {
        let resp = http.get(&format!("{ipfx}/{path}")).await;
        assert_eq!(resp.status().as_u16(), 422, "{path}");
        assert_eq!(
            body_json(resp).await["detail"][0]["loc"],
            json!(["query", "assets"]),
            "{path}"
        );
    }

    let unreadable = http
        .get(&format!(
            "{ipfx}/tiles/WebMercatorQuad/7/66/45.png?assets=visual"
        ))
        .await;
    assert!(unreadable.status().as_u16() >= 400);
    assert!(body_json(unreadable).await["detail"].is_string());
    let nope = http.get(&format!("{ipfx}/nope")).await;
    assert_eq!(nope.status().as_u16(), 404);
    assert!(body_json(nope).await["detail"].is_string());
    http.assert_status(&ipfx, 404).await;
}

/// The lean lookup against `geojsonsearch` on four items made for the purpose: two halves
/// of a box, a sliver between sample points, and one item under everything.
#[tokio::test]
async fn lean_lookup_lists_the_items_a_picture_samples() {
    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        eprintln!("COGZILLA_TEST_DATABASE_URL not set; skipping lean lookup test");
        return;
    };
    let (cid, flat) = ("cogzilla-test-lean", "cogzilla-test-lean-flat");
    let db = writer(&url).await;
    for id in [cid, flat] {
        db.execute("SELECT pgstac.delete_collection($1)", &[&id])
            .await
            .ok();
        upsert(
            &db,
            "upsert_collection",
            &collection_doc(id, [-1.0, -1.0, 11.0, 11.0], None),
        )
        .await;
    }
    db.execute(
        "UPDATE pgstac.collections SET partition_trunc = 'month' WHERE id = $1",
        &[&cid],
    )
    .await
    .unwrap();
    let visual = |name: &str| json!({ "visual": { "href": format!("https://example.invalid/lean/{name}.tif") } });
    for id in [cid, flat] {
        for (name, day, bbox, assets) in [
            ("lean-a", "2024-06-05", [-1.0, -1.0, 5.0, 11.0], visual("a")),
            ("lean-b", "2024-06-04", [5.12, 0.0, 5.28, 10.0], visual("b")),
            ("lean-c", "2024-05-20", [5.0, -1.0, 11.0, 11.0], visual("c")),
            (
                "lean-d",
                "2024-04-01",
                [-1.0, -1.0, 11.0, 11.0],
                json!({ "other": { "href": "https://example.invalid/lean/d.tif" } }),
            ),
        ] {
            upsert(
                &db,
                "upsert_item",
                &item_doc(id, name, day, bbox, json!({}), assets),
            )
            .await;
        }
    }

    let (_, http) = start_pgstac(&url, Some(LeanMode::On)).await;
    let ids = |v: &Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|i| i["id"].as_str().unwrap().to_string())
            .collect()
    };
    let boxed = format!("/collections/{cid}/bbox/0,0,10,10/assets");

    let reference = http.get_json(&boxed).await;
    assert_eq!(ids(&reference), ["lean-a", "lean-b", "lean-c"]);
    assert!(reference[0]["bbox"].is_array());
    let lean = http
        .get_json(&format!(
            "{boxed}?item_lookup=lean&width=10&height=10&assets=visual"
        ))
        .await;
    assert_eq!(ids(&lean), ["lean-a", "lean-c"]);
    assert_eq!(
        lean[1],
        json!({ "id": "lean-c", "collection": cid, "assets": { "visual": { "href": "https://example.invalid/lean/c.tif" } } })
    );
    for (qs, expect) in [
        (
            "item_lookup=lean&width=100&height=100",
            vec!["lean-a", "lean-b", "lean-c"],
        ),
        (
            "item_lookup=lean&width=10&height=10&skipcovered=false",
            vec!["lean-a", "lean-b", "lean-c"],
        ),
        (
            "item_lookup=lean&width=10&height=10&skipcovered=false&exitwhenfull=false",
            vec!["lean-a", "lean-b", "lean-c", "lean-d"],
        ),
        (
            "item_lookup=lean&width=10&height=10&items_limit=1",
            vec!["lean-a"],
        ),
    ] {
        assert_eq!(
            ids(&http.get_json(&format!("{boxed}?{qs}")).await),
            expect,
            "{qs}"
        );
    }
    let aside = http
        .get_json(&format!(
            "{boxed}?item_lookup=lean&width=10&height=10&assets=other"
        ))
        .await;
    assert_eq!(ids(&aside), ["lean-a", "lean-b", "lean-c"]);
    assert!(aside[0]["bbox"].is_array());

    // Single-partition collection answers the same, plus odd-row split test.
    let flat_box = format!("/collections/{flat}/bbox/0,0,10,10/assets");
    assert_eq!(
        ids(&http.get_json(&flat_box).await),
        ["lean-a", "lean-b", "lean-c"]
    );
    let flat_lean = http
        .get_json(&format!(
            "{flat_box}?item_lookup=lean&width=10&height=10&assets=visual"
        ))
        .await;
    assert_eq!(ids(&flat_lean), ["lean-a", "lean-c"]);
    assert_eq!(
        flat_lean[0]["assets"]["visual"]["href"],
        "https://example.invalid/lean/a.tif"
    );
    assert_eq!(
        ids(&http
            .get_json(&format!(
                "/collections/{flat}/point/2,2/assets?item_lookup=lean"
            ))
            .await),
        ["lean-a", "lean-d"]
    );
    for (name, day, bounds) in [
        ("lean-n", "2024-07-02", [-1.0, 5.0, 11.0, 11.0]),
        ("lean-s", "2024-07-01", [-1.0, -1.0, 11.0, 5.0]),
    ] {
        upsert(
            &db,
            "upsert_item",
            &item_doc(flat, name, day, bounds, json!({}), visual(name)),
        )
        .await;
    }
    assert_eq!(
        ids(&http
            .get_json(&format!("{flat_box}?item_lookup=lean&width=9&height=9"))
            .await),
        ["lean-n", "lean-s"]
    );

    for qs in ["?item_lookup=lean", ""] {
        assert_eq!(
            ids(&http
                .get_json(&format!("/collections/{cid}/point/2,2/assets{qs}"))
                .await),
            ["lean-a", "lean-d"]
        );
    }

    for (direction, expect) in [("asc", vec!["lean-a", "lean-c"]), ("desc", vec!["lean-d"])] {
        let body =
            json!({ "collections": [cid], "sortby": [{ "field": "id", "direction": direction }] });
        let registered = body_json(http.post_json("/searches/register", &body).await).await;
        let sid = registered["id"].as_str().unwrap();
        let path = format!("/searches/{sid}/bbox/0,0,10,10/assets");
        assert_eq!(
            ids(&http
                .get_json(&format!("{path}?item_lookup=lean&width=10&height=10"))
                .await),
            expect,
            "{direction}"
        );
        let theirs = ids(&http.get_json(&path).await);
        assert_eq!(
            theirs.iter().filter(|i| *i != "lean-b").collect::<Vec<_>>(),
            expect,
            "{direction}"
        );
    }

    let tile = http
        .get_json(&format!(
            "/collections/{cid}/tiles/WebMercatorQuad/6/32/31/assets?item_lookup=lean"
        ))
        .await;
    let theirs = http
        .get_json(&format!(
            "/collections/{cid}/tiles/WebMercatorQuad/6/32/31/assets"
        ))
        .await;
    assert!(!ids(&tile).is_empty());
    assert!(
        ids(&tile).iter().all(|i| ids(&theirs).contains(i)),
        "{tile} {theirs}"
    );

    http.assert_statuses(
        &format!("/collections/{cid}"),
        &[
            ("bbox/0,0,10,10/assets?item_lookup=nope", 400),
            (
                "tiles/WebMercatorQuad/6/32/31.png?assets=visual&item_lookup=nope",
                400,
            ),
            ("bbox/0,0,10,10.png?assets=visual&item_lookup=nope", 400),
            ("point/2,2?assets=visual&item_lookup=nope", 400),
        ],
    )
    .await;

    for id in [cid, flat] {
        db.execute("SELECT pgstac.delete_collection($1)", &[&id])
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn issue_1269_search_register_auth_size_limit_and_readonly_collections() {
    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        eprintln!("COGZILLA_TEST_DATABASE_URL not set; skipping issue #1269 pgSTAC test");
        return;
    };
    let cid = "cogzilla-test-1269-readonly";
    let db = writer(&url).await;
    db.execute("SELECT pgstac.delete_collection($1)", &[&cid])
        .await
        .ok();
    upsert(
        &db,
        "upsert_collection",
        &collection_doc(cid, [5.0, 43.5, 12.0, 48.0], None),
    )
    .await;
    upsert(
        &db,
        "upsert_item",
        &item_doc(
            cid,
            "item-1269",
            "2024-06-05",
            [6.0, 44.0, 8.0, 46.0],
            json!({}),
            json!({ "visual": { "href": "https://example.invalid/1269/v.tif" } }),
        ),
    )
    .await;

    async fn search_count(db: &tokio_postgres::Client, cid: &str) -> i64 {
        db.query_one(
            "SELECT count(*) FROM pgstac.searches WHERE search->'collections' @> jsonb_build_array($1::text)",
            &[&cid],
        )
        .await
        .unwrap()
        .get::<_, i64>(0)
    }

    // 1. Admin token protection + body size cap on POST /searches/register.
    let engine = Arc::new(
        TileEngine::new(8 * 1024 * 1024).with_admin_token(Some("pgstac-secret-1269".into())),
    );
    let config = PgStacConfig::from_connection_string(&url).unwrap();
    assert!(engine.set_pgstac(Arc::new(PgStac::new(config).unwrap())));
    let http = PgHttp::start(engine).await;

    let before_auth = search_count(&db, cid).await;
    let unique_body = json!({ "collections": [cid], "metadata": { "tag": "issue-1269-auth" } });

    // Without token -> 401 and no row added.
    let resp = http.post_json("/searches/register", &unique_body).await;
    assert_eq!(resp.status().as_u16(), 401);
    assert_eq!(search_count(&db, cid).await, before_auth);

    // Wrong token -> 401 and no row added.
    let resp = http
        .client
        .post(http.url("/searches/register"))
        .header("content-type", "application/json")
        .header("authorization", "Bearer wrong-token")
        .body(unique_body.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 401);
    assert_eq!(search_count(&db, cid).await, before_auth);

    // Oversized body (> 1 MiB) even with valid token -> 413 and no row added.
    // Under load, the server may reply 413 and close the connection before the client
    // finishes streaming the 2 MiB body, surfacing a send/reset error in reqwest (#2298).
    let huge = json!({
        "collections": [cid],
        "metadata": { "blob": "x".repeat(2 * 1024 * 1024) }
    });
    match http
        .client
        .post(http.url("/searches/register"))
        .header("content-type", "application/json")
        .header("authorization", "Bearer pgstac-secret-1269")
        .body(huge.to_string())
        .send()
        .await
    {
        Ok(resp) => assert_eq!(resp.status().as_u16(), 413),
        Err(err) => assert!(
            err.is_body() || err.is_request(),
            "expected 413 or early server close while sending oversized body, got: {err}"
        ),
    }
    assert_eq!(search_count(&db, cid).await, before_auth);

    // Valid Bearer token -> 200 and search is registered.
    let resp = http
        .client
        .post(http.url("/searches/register"))
        .header("content-type", "application/json")
        .header("authorization", "Bearer pgstac-secret-1269")
        .body(unique_body.to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    let reg = body_json(resp).await;
    assert_eq!(reg["id"].as_str().unwrap().len(), 32);

    // 2. Explicit opt-out allows public POST /searches/register even with admin token set.
    let opt_out_engine = Arc::new(
        TileEngine::new(8 * 1024 * 1024)
            .with_admin_token(Some("pgstac-secret-1269".into()))
            .with_allow_public_search_register(true),
    );
    let config = PgStacConfig::from_connection_string(&url).unwrap();
    assert!(opt_out_engine.set_pgstac(Arc::new(PgStac::new(config).unwrap())));
    let opt_out_http = PgHttp::start(opt_out_engine).await;
    assert_eq!(
        opt_out_http
            .post_json("/searches/register", &unique_body)
            .await
            .status()
            .as_u16(),
        200
    );

    // 3. Collection GET routes with 50 distinct datetime/filter queries add 0 rows to pgstac.searches.
    let before_gets = search_count(&db, cid).await;
    for day in 1..=25u32 {
        let dt = format!("2024-06-{day:02}T00:00:00Z/2024-06-{day:02}T23:59:59Z");
        let resp = http
            .get(&format!(
                "/collections/{cid}/tiles/WebMercatorQuad/8/0/0.png?assets=visual&datetime={dt}"
            ))
            .await;
        assert_eq!(
            resp.status().as_u16(),
            204,
            "tile day={day}: {}",
            resp.status()
        );

        let assets = http
            .get_json(&format!(
                "/collections/{cid}/bbox/6,44,8,46/assets?datetime={dt}"
            ))
            .await;
        if day == 5 {
            assert_eq!(assets.as_array().unwrap().len(), 1);
            assert_eq!(assets[0]["id"], "item-1269");
        } else {
            assert_eq!(assets, json!([]));
        }
    }
    // Also exercise info, tilejson, lean lookup, and point assets with distinct filters.
    for i in 1..=10u32 {
        let dt = format!("2023-01-{i:02}T00:00:00Z/2025-01-{i:02}T00:00:00Z");
        assert_eq!(
            http.get(&format!("/collections/{cid}/info?datetime={dt}"))
                .await
                .status()
                .as_u16(),
            200
        );
        assert_eq!(
            http.get(&format!(
                "/collections/{cid}/WebMercatorQuad/tilejson.json?assets=visual&datetime={dt}"
            ))
            .await
            .status()
            .as_u16(),
            200
        );
        let lean_assets = http
            .get_json(&format!(
                "/collections/{cid}/bbox/6,44,8,46/assets?item_lookup=lean&width=10&height=10&assets=visual&datetime={dt}"
            ))
            .await;
        assert_eq!(lean_assets.as_array().unwrap().len(), 1);
        let pt_assets = http
            .get_json(&format!(
                "/collections/{cid}/point/7,45/assets?datetime={dt}"
            ))
            .await;
        assert_eq!(pt_assets.as_array().unwrap().len(), 1);
    }

    let after_gets = search_count(&db, cid).await;
    assert_eq!(
        after_gets, before_gets,
        "read-only collection GET requests must not insert rows into pgstac.searches"
    );

    db.execute("SELECT pgstac.delete_collection($1)", &[&cid])
        .await
        .unwrap();
}

/// Empirical Oracle #7: pgSTAC lean-path 512-row page/cursor boundary & empty-leading-chunk oracle.
///
/// Seeds >512 items (520) with unique timestamps and distinct hrefs, sweeps limits 511/512/513 with
/// `skipcovered=false&exitwhenfull=false`, and asserts exact ordered `(id, href)` parity between
/// `item_lookup=lean` and `item_lookup=reference` (`geojsonsearch`) while proving a lean plan was
/// compiled. Also tests compiling a lean plan over an empty leading time chunk, inserting a row
/// into that chunk, and verifying exact reference parity at the scan limit.
#[tokio::test]
async fn lean_lookup_preserves_order_across_512_row_boundary_and_empty_leading_chunk() {
    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        return;
    };
    let db = writer(&url).await;
    let cid = "cogzilla-oracle-lean-512";
    let _ = db
        .execute("SELECT pgstac.delete_collection($1)", &[&cid])
        .await;
    upsert(
        &db,
        "upsert_collection",
        &collection_doc(cid, [5.0, 43.0, 9.0, 47.0], None),
    )
    .await;

    // Bulk-seed 520 items (crossing FIRST_PAGE = 512) with unique 1-minute timestamps & hrefs.
    let mut items = Vec::with_capacity(520);
    for i in 0..520u32 {
        let hour = i / 60;
        let minute = i % 60;
        let ts = format!("2024-06-01T{hour:02}:{minute:02}:00Z");
        let id = format!("lean512-{i:04}");
        let href = format!("https://example.com/lean-512/{id}.tif");
        items.push(json!({
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": id,
            "collection": cid,
            "bbox": [6.0, 44.0, 8.0, 46.0],
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[6.0, 44.0], [8.0, 44.0], [8.0, 46.0], [6.0, 46.0], [6.0, 44.0]]]
            },
            "properties": { "datetime": ts },
            "links": [],
            "assets": { "visual": { "href": href, "type": "image/tiff; application=geotiff" } }
        }));
    }
    db.execute(
        "SELECT pgstac.upsert_items($1::text::jsonb)",
        &[&serde_json::Value::Array(items).to_string()],
    )
    .await
    .unwrap();

    let (engine, http) = start_pgstac(&url, Some(LeanMode::On)).await;

    let extract_id_href = |arr: &Value| -> Vec<(String, String)> {
        arr.as_array()
            .expect("assets response must be JSON array")
            .iter()
            .map(|item| {
                let id = item["id"].as_str().unwrap_or_default().to_string();
                let href = item["assets"]["visual"]["href"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                (id, href)
            })
            .collect()
    };

    for limit in [511usize, 512, 513] {
        let lean_path = format!(
            "/collections/{cid}/bbox/6,44,8,46/assets?assets=visual&item_lookup=lean&items_limit={limit}&scan_limit=600&skipcovered=false&exitwhenfull=false"
        );
        let ref_path = format!(
            "/collections/{cid}/bbox/6,44,8,46/assets?assets=visual&item_lookup=geojsonsearch&items_limit={limit}&scan_limit=600&skipcovered=false&exitwhenfull=false"
        );
        let lean_json = http.get_json(&lean_path).await;
        let ref_json = http.get_json(&ref_path).await;
        // Prove lean actually served the response (lean items omit `bbox`, whereas
        // `geojsonsearch` returns full items with `bbox`).
        assert!(
            lean_json
                .as_array()
                .expect("lean response must be JSON array")
                .iter()
                .all(|item| item.get("bbox").is_none()),
            "expected lean path (no bbox field) at limit={limit}"
        );
        let lean_pairs = extract_id_href(&lean_json);
        let ref_pairs = extract_id_href(&ref_json);
        assert_eq!(lean_pairs.len(), limit, "lean limit={limit} count mismatch");
        assert_eq!(
            lean_pairs, ref_pairs,
            "lean vs geojsonsearch ordered (id, href) mismatch at limit={limit} (crossing 512-row boundary)"
        );
    }

    // Verify a lean plan was actually compiled & cached (not silently bypassed).
    let pg_stats = engine.pgstac().expect("pgstac configured").stats();
    assert!(
        pg_stats.cache_plans >= 1,
        "expected compiled lean plan in cache_plans, got {pg_stats:?}"
    );

    // Clean up Part 1's June 2024 items BEFORE Part 2 so the June 2024 partition chunk is empty.
    let _ = db
        .execute("SELECT pgstac.delete_collection($1)", &[&cid])
        .await;

    // Part 2: Monthly-partitioned collection with an empty leading time chunk -> compile lean
    // plan -> insert newer row into that leading chunk -> query with a distinct bbox (bypassing
    // the 60s item cache) and verify exact parity with `geojsonsearch`.
    let cid_empty = "cogzilla-oracle-lean-empty-lead";
    let _ = db
        .execute("SELECT pgstac.delete_collection($1)", &[&cid_empty])
        .await;
    let mut empty_col = collection_doc(cid_empty, [5.0, 43.0, 9.0, 47.0], None);
    empty_col["partition_trunc"] = json!("month");
    upsert(&db, "upsert_collection", &empty_col).await;
    upsert(
        &db,
        "upsert_item",
        &item_doc(
            cid_empty,
            "older-may",
            "2024-05-10",
            [6.0, 44.0, 8.0, 46.0],
            json!({}),
            json!({ "visual": { "href": "https://example.com/older-may.tif" } }),
        ),
    )
    .await;

    // Compile lean plan over 2024-05..2024-07 while the leading June/July chunks are empty.
    // Use scan_limit=10 (> 1 row) so lean serves the response instead of standing aside on Limit.
    let range_before = "assets=visual&datetime=2024-05-01T00:00:00Z/2024-07-31T23:59:59Z&items_limit=1&scan_limit=10&skipcovered=false&exitwhenfull=false";
    let before_json = http
        .get_json(&format!(
            "/collections/{cid_empty}/bbox/6,44,8,46/assets?item_lookup=lean&{range_before}"
        ))
        .await;
    let before = extract_id_href(&before_json);
    assert_eq!(before.len(), 1);
    assert_eq!(before[0].0, "older-may");

    // Insert a newer item into the previously empty leading June chunk, then re-query with a
    // distinct bbox (`6.01,44.01,7.99,45.99`) so the 60s item cache cannot short-circuit the plan.
    upsert(
        &db,
        "upsert_item",
        &item_doc(
            cid_empty,
            "newer-june",
            "2024-06-15",
            [6.0, 44.0, 8.0, 46.0],
            json!({}),
            json!({ "visual": { "href": "https://example.com/newer-june.tif" } }),
        ),
    )
    .await;

    let range_after = "assets=visual&datetime=2024-05-01T00:00:00Z/2024-07-31T23:59:59Z&items_limit=1&scan_limit=1&skipcovered=false&exitwhenfull=false";
    let lean_after = extract_id_href(
        &http
            .get_json(&format!(
                "/collections/{cid_empty}/bbox/6.01,44.01,7.99,45.99/assets?item_lookup=lean&{range_after}"
            ))
            .await,
    );
    let ref_after = extract_id_href(
        &http
            .get_json(&format!(
                "/collections/{cid_empty}/bbox/6.01,44.01,7.99,45.99/assets?item_lookup=geojsonsearch&{range_after}"
            ))
            .await,
    );
    assert_eq!(
        lean_after, ref_after,
        "stale lean plan with newly populated leading chunk must match geojsonsearch at scan_limit=1"
    );
    assert_eq!(
        lean_after[0].0, "newer-june",
        "newly inserted item in leading chunk must be returned"
    );

    let _ = db
        .execute("SELECT pgstac.delete_collection($1)", &[&cid_empty])
        .await;
}

/// Every pgSTAC GET route that advertises `resampling`, `rescale`, or `return_mask` in
/// `/openapi.json` accepts exactly the values it advertises (#1985).
#[tokio::test]
async fn pgstac_routes_accept_exactly_what_openapi_advertises() {
    use cogzilla_tiff::geotiff::{GeoTiffGridSpec, write_geotiff_typed_f64};
    use cogzilla_tiler::SampleType;

    let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") else {
        eprintln!("COGZILLA_TEST_DATABASE_URL not set; skipping pgSTAC parameter contract test");
        return;
    };
    let tif =
        std::env::temp_dir().join(format!("cogzilla_pgstac_params_{}.tif", std::process::id()));
    let px: Vec<f64> = (0..3 * 256 * 256).map(|i| f64::from(i % 97)).collect();
    let grid = GeoTiffGridSpec::uncompressed(256, 256, [6.0, 44.0, 8.0, 46.0], 4326, false);
    std::fs::write(
        &tif,
        write_geotiff_typed_f64(&px, 3, SampleType::Float32, grid).as_ref(),
    )
    .unwrap();

    let (cid, iid) = ("cogzilla-test-params", "cogzilla-test-params-item");
    let db = writer(&url).await;
    upsert(
        &db,
        "upsert_collection",
        &collection_doc(cid, [6.0, 44.0, 8.0, 46.0], None),
    )
    .await;
    let asset = json!({ "href": tif.to_string_lossy(), "type": "image/tiff; application=geotiff; profile=cloud-optimized" });
    upsert(
        &db,
        "upsert_item",
        &item_doc(
            cid,
            iid,
            "2024-06-01",
            [6.0, 44.0, 8.0, 46.0],
            json!({}),
            json!({ "visual": asset }),
        ),
    )
    .await;
    let (_, http) = start_pgstac(&url, None).await;
    let reg = body_json(
        http.post_json("/searches/register", &json!({ "collections": [cid] }))
            .await,
    )
    .await;
    let sid = reg["id"].as_str().unwrap().to_string();

    let spec = http.get_json("/openapi.json").await;
    let fill = |path: &str| {
        path.replace("{search_id}", &sid)
            .replace("{collection_id}", cid)
            .replace("{item_id}", iid)
            .replace("{tileMatrixSetId}", "WebMercatorQuad")
            .replace("{z}/{x}/{y}", "7/66/45")
            .replace("{lon},{lat}", "7,45")
            .replace("{minx},{miny},{maxx},{maxy}", "6.5,44.5,7.5,45.5")
            .replace("{width}x{height}", "64x64")
            .replace("{format}", "png")
    };
    let candidates = |name: &str| -> Vec<&str> {
        match name {
            "resampling" => vec![
                "nearest",
                "bilinear",
                "cubic",
                "cubic_spline",
                "cubicspline",
                "lanczos",
                "average",
                "mode",
                "gauss",
                "rms",
                "min",
                "max",
                "med",
                "q1",
                "q3",
                "sum",
                "Bilinear",
                "bogus",
            ],
            "return_mask" => vec!["true", "false", "maybe"],
            _ => vec![],
        }
    };
    let (mut checked, mut mismatches) = (0, Vec::new());
    for (path, ops) in spec["paths"].as_object().unwrap() {
        let Some(params) = ops["get"]["parameters"].as_array() else {
            continue;
        };
        if !(path.starts_with("/searches/") || path.starts_with("/collections/"))
            || fill(path).contains('{')
        {
            continue;
        }
        let base = if path.ends_with("/wms") {
            let layer = if path.starts_with("/collections/") {
                cid
            } else {
                sid.as_str()
            };
            format!(
                "{}?assets=visual&REQUEST=GetMap&VERSION=1.3.0&LAYERS={layer}&STYLES=&CRS=CRS:84&BBOX=6.5,44.5,7.5,45.5&WIDTH=64&HEIGHT=64&FORMAT=image/png",
                fill(path)
            )
        } else {
            format!("{}?assets=visual", fill(path))
        };
        let http = &http;
        let status = |query: String| {
            let uri = format!("{base}{query}");
            async move {
                let resp = http.get(&uri).await;
                let code = resp.status().as_u16();
                (
                    code,
                    if code >= 400 {
                        String::from_utf8_lossy(&resp.bytes().await.unwrap())
                            .chars()
                            .take(200)
                            .collect()
                    } else {
                        String::new()
                    },
                )
            }
        };
        let (baseline, detail) = status(String::new()).await;
        if !(200..300).contains(&baseline) {
            mismatches.push(format!(
                "GET {path} fails without these parameters: {baseline} {detail}"
            ));
            continue;
        }
        for p in params {
            let name = p["name"].as_str().unwrap();
            let schema = &p["schema"];
            let mut cases: Vec<(String, bool)> = match name {
                "resampling" => {
                    let folds = p["description"]
                        .as_str()
                        .unwrap()
                        .contains("case-insensitive");
                    candidates(name)
                        .into_iter()
                        .map(|v| {
                            let listed = if folds {
                                v.to_ascii_lowercase()
                            } else {
                                v.to_string()
                            };
                            (
                                v.to_string(),
                                schema["enum"].as_array().unwrap().contains(&json!(listed)),
                            )
                        })
                        .collect()
                }
                "return_mask" => candidates(name)
                    .into_iter()
                    .map(|v| (v.to_string(), v != "maybe"))
                    .collect(),
                "rescale" => {
                    let mut cases: Vec<(String, bool)> = p["examples"]
                        .as_object()
                        .unwrap()
                        .values()
                        .map(|e| {
                            (
                                e["value"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .map(|v| v.as_str().unwrap())
                                    .collect::<Vec<_>>()
                                    .join("&rescale="),
                                true,
                            )
                        })
                        .collect();
                    if p["description"]
                        .as_str()
                        .unwrap()
                        .contains("Percentile stretches ('auto', p<lo>,p<hi>) are rejected")
                    {
                        cases.extend([("auto".to_string(), false), ("p2,p98".to_string(), false)]);
                    }
                    cases
                }
                _ => continue,
            };
            if name == "rescale" {
                cases.push(("0,".to_string(), false));
            }
            for (value, accepted) in cases {
                let (got, detail) = status(format!("&{name}={value}")).await;
                let ok = if accepted {
                    got == baseline
                } else {
                    (400..500).contains(&got)
                };
                if !ok {
                    mismatches.push(format!("GET {path} {name}={value}: {got} {detail} (without it {baseline}), advertised {}", if accepted { "accepted" } else { "rejected" }));
                }
                checked += 1;
            }
        }
    }
    for base in [format!("/searches/{sid}"), format!("/collections/{cid}")] {
        for (tile, expected) in [("7/66/45", "image/png"), ("10/531/368", "image/jpeg")] {
            let response = http
                .get(&format!(
                    "{base}/tiles/WebMercatorQuad/{tile}?assets=visual&resampling=bilinear"
                ))
                .await;
            assert_eq!(response.status().as_u16(), 200);
            assert_eq!(response.headers()["content-type"], expected);
        }
    }
    assert!(checked > 100, "only {checked} cases checked");
    assert!(
        mismatches.is_empty(),
        "{} of {checked} cases disagree with /openapi.json:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
    let _ = std::fs::remove_file(&tif);
}
