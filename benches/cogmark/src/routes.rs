//! In-process HTTP dispatch includes request parsing, source reads, and response encoding.
use super::*;
use cogzilla_server::handle_bytes_request;
use serde_json::{Value, json};
use tempfile::TempDir;

const XYZ: &str = "WebMercatorQuad/2/2/1.png";
pub struct Routes {
    dir: TempDir,
    pub engine: Arc<TileEngine>,
    assets: Vec<PathBuf>,
}

impl Routes {
    pub fn new(count: usize) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let assets = (0..count)
            .map(|i| {
                let path = dir.path().join(format!("scene-{i}.tif"));
                std::fs::write(&path, fixtures::tiff(fixtures::BOUNDS, 4326, i as u32, 256))
                    .unwrap();
                path
            })
            .collect();
        // Disable encoded response caching to measure an actual warm render.
        let engine = Arc::new(TileEngine::with_store_and_tile_cache(
            Arc::new(CogStore::new(16 << 20)),
            0,
        ));
        Self {
            dir,
            engine,
            assets,
        }
    }

    fn doc(&self, name: &str, doc: Value) -> PathBuf {
        let path = self.dir.path().join(name);
        std::fs::write(&path, doc.to_string()).unwrap();
        path
    }

    fn source_url(&self, path: &str, asset: &std::path::Path, params: &str) -> String {
        let url = reqwest::Url::parse_with_params(
            "http://localhost",
            &[("url", asset.to_str().unwrap())],
        )
        .unwrap();
        format!("{path}?{}&{params}", url.query().unwrap())
    }

    pub fn mixed_requests(&self) -> Vec<Request<Bytes>> {
        let coords: Vec<_> = (1..=16)
            .map(|i| [f64::from(i) * 4., f64::from(i) * 3.])
            .collect();
        let zone = |x: f64| json!({"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":[[[x,10.],[x+10.,10.],[x+10.,20.],[x,20.],[x,10.]]]}});
        [
            ("/cog/point/4,3".to_owned(), None),
            ("/cog/points".into(), Some(json!({"coordinates":coords}))),
            (
                "/cog/statistics".into(),
                Some(json!({"type":"FeatureCollection","features":[zone(10.),zone(30.)]})),
            ),
            (format!("/cog/tiles/{XYZ}"), None),
        ]
        .into_iter()
        .map(|(path, body)| {
            request(
                &self.source_url(&path, &self.assets[0], "rescale=0,255"),
                body,
            )
        })
        .collect()
    }
}

fn request(url: &str, body: Option<Value>) -> Request<Bytes> {
    Request::builder()
        .uri(url)
        .method(if body.is_some() { "POST" } else { "GET" })
        .header("content-type", "application/json")
        .body(body.map_or_else(Bytes::new, |v| Bytes::from(v.to_string())))
        .unwrap()
}

pub async fn measure(engine: &Arc<TileEngine>, request: &Request<Bytes>) -> f64 {
    let start = Instant::now();
    let response = handle_bytes_request(engine.clone(), request.clone()).await;
    let elapsed = fixtures::elapsed_us(start);
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "{}: {}",
        request.uri().path(),
        String::from_utf8_lossy(response.body())
    );
    let bytes = response.body();
    if request.uri().path().ends_with(".png") {
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    } else {
        let body: Value = serde_json::from_slice(bytes).unwrap();
        if request.uri().path().ends_with("statistics") {
            let input: Value = serde_json::from_slice(request.body()).unwrap();
            assert_eq!(
                body["features"].as_array().unwrap().len(),
                input["features"].as_array().unwrap().len()
            );
            for feature in body["features"].as_array().unwrap() {
                assert!(
                    feature["properties"]["statistics"]["b1"]["count"]
                        .as_f64()
                        .unwrap()
                        > 0.
                );
            }
        } else if request.uri().path().ends_with("/points") {
            let rows = body["values"].as_array().unwrap();
            assert_eq!(rows.len(), 16);
            assert!(rows.iter().all(|r| r[0].is_number()));
        } else {
            assert!(body["values"][0].is_number());
        }
    }
    elapsed
}

pub async fn stats(metrics: &mut metrics::Metrics) {
    let routes = Routes::new(1);
    let mut requests = routes.mixed_requests();
    requests.pop(); // The mixed RSS workload also contains a PNG tile.
    let mut single_zone: Value = serde_json::from_slice(requests[2].body()).unwrap();
    single_zone["features"].as_array_mut().unwrap().truncate(1);
    requests.push(request(&requests[2].uri().to_string(), Some(single_zone)));
    let labels = [
        "BM-17-point-control",
        "BM-17-points-16",
        "BM-17-statistics-two-polygons",
        "BM-17-statistics-one-polygon-control",
    ];
    let mut samples = vec![Vec::new(); requests.len()];
    for i in metrics::timings(requests.len()) {
        measure(&routes.engine, &requests[i]).await;
        samples[i].push(measure(&routes.engine, &requests[i]).await);
    }
    for (id, times) in labels.into_iter().zip(samples) {
        metrics.time(id, times);
    }
}

pub async fn mosaic(metrics: &mut metrics::Metrics) {
    let routes = Routes::new(16);
    let mut cases = Vec::new();
    let mut item = json!({"type":"Feature","id":"cogmark","stac_version":"1.0.0","properties":{"datetime":"2020-01-01T00:00:00Z"},"links":[],"bbox":fixtures::BOUNDS,"geometry":{"type":"Polygon","coordinates":[[[0,0],[90,0],[90,66],[0,66],[0,0]]]},"assets":{}});
    for (i, name) in ["red", "green", "blue"].iter().enumerate() {
        item["assets"][name] = json!({"href":routes.assets[i],"type":"image/tiff; application=geotiff","roles":["data"]});
    }
    let stac = routes.doc("item.json", item.clone());
    for (name, params) in [
        ("stac-one-control", "assets=red"),
        ("stac-rgb", "assets=red&assets=green&assets=blue"),
    ] {
        cases.push((
            name.to_owned(),
            routes.source_url(
                &format!("/stac/tiles/{XYZ}"),
                &stac,
                &format!("{params}&rescale=0,255"),
            ),
        ));
    }
    for (n, selection) in [
        (1, "mean"),
        (2, "first"),
        (2, "mean"),
        (4, "mean"),
        (16, "mean"),
    ] {
        let doc = json!({"mosaicjson":"0.0.3","minzoom":2,"maxzoom":2,"quadkey_zoom":2,"bounds":fixtures::BOUNDS,"tiles":{"12":routes.assets[..n]}});
        let path = routes.doc(&format!("mosaic-{n}.json"), doc);
        cases.push((
            format!("mosaicjson-{selection}-{n}"),
            routes.source_url(
                &format!("/mosaicjson/tiles/{XYZ}"),
                &path,
                &format!("pixel_selection={selection}&rescale=0,255"),
            ),
        ));
    }
    let pg = if let Ok(url) = std::env::var("COGZILLA_TEST_DATABASE_URL") {
        let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
            .await
            .unwrap();
        tokio::spawn(conn);
        let config = cogzilla_pgstac::PgStacConfig::from_connection_string(&url).unwrap();
        assert!(
            routes
                .engine
                .set_pgstac(Arc::new(cogzilla_pgstac::PgStac::new(config).unwrap()))
        );
        let cid = format!(
            "cogmark-{}",
            routes.dir.path().file_name().unwrap().to_string_lossy()
        );
        let mut tx = db;
        let transaction = tx.transaction().await.unwrap();
        let collection = json!({"id":cid,"type":"Collection","description":"cogmark fixture","stac_version":"1.0.0","license":"proprietary","links":[],"extent":{"spatial":{"bbox":[fixtures::BOUNDS]},"temporal":{"interval":[[null,null]]}}});
        transaction
            .execute("SELECT pgstac.create_collection($1)", &[&collection])
            .await
            .unwrap();
        for (i, path) in routes.assets[..4].iter().enumerate() {
            item["collection"] = json!(cid);
            item["id"] = json!(format!("scene-{i}"));
            item["assets"] = json!({"data":{"href":path}});
            transaction
                .execute("SELECT pgstac.upsert_item($1)", &[&item])
                .await
                .unwrap();
        }
        transaction.commit().await.unwrap();
        cases.push((
            "pgstac-mean-4".into(),
            format!(
                "/collections/{cid}/tiles/{XYZ}?assets=data&pixel_selection=mean&rescale=0,255"
            ),
        ));
        Some((tx, cid))
    } else {
        for state in ["cold", "warm"] {
            metrics.skipped(
                &format!("BM-16-pgstac-mean-4-{state}"),
                "COGZILLA_TEST_DATABASE_URL unset",
            );
        }
        None
    };
    let mut samples = vec![Vec::new(); cases.len() * 2];
    let result = std::panic::AssertUnwindSafe(async {
        for i in metrics::timings(samples.len()) {
            let req = request(&cases[i / 2].1, None);
            routes.engine.clear_caches();
            if i % 2 == 1 {
                measure(&routes.engine, &req).await;
            }
            samples[i].push(measure(&routes.engine, &req).await);
        }
    });
    use futures_util::FutureExt;
    let result = result.catch_unwind().await;
    if let Some((db, cid)) = pg {
        db.execute("SELECT pgstac.delete_collection($1)", &[&cid])
            .await
            .unwrap();
    }
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
    for (i, times) in samples.into_iter().enumerate() {
        let state = if i % 2 == 0 { "cold" } else { "warm" };
        metrics.time(&format!("BM-16-{}-{state}", cases[i / 2].0), times);
    }
}
