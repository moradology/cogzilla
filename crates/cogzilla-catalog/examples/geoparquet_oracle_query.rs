//! Query a local GeoParquet file through `cogzilla-catalog`'s `GeoparquetCatalog`
//! boundary and emit selected scene IDs, ordering, and touched row-group indices
//! as JSON for independent DuckDB/PyArrow reference comparison (`#1021`).

use std::env;
use std::error::Error;
use std::fs;
use std::process;
use std::sync::{Arc, Mutex};

use cogzilla_catalog::{
    CatalogQuery, GeoparquetCatalog, GeoparquetOptions, SceneCatalog, wgs84_bbox_to_3857,
};
use cogzilla_io::{ByteStore, Bytes, IoError, MemoryByteStore, RangeResponse, RemoteValidator, TileByteReq};
use cogzilla_parquet::ParquetFile;
use serde_json::{Value, json};

#[derive(Clone, Debug)]
struct RecordingByteStore {
    inner: MemoryByteStore,
    ranges: Arc<Mutex<Vec<(u64, u64)>>>,
}

impl RecordingByteStore {
    fn new() -> Self {
        Self {
            inner: MemoryByteStore::new(),
            ranges: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn insert(&self, uri: impl Into<String>, bytes: impl Into<Bytes>) {
        self.inner.insert(uri, bytes);
    }

    fn record_range(&self, offset: u64, len: u64) {
        if let Ok(mut g) = self.ranges.lock() {
            g.push((offset, len));
        }
    }

    fn clear_ranges(&self) {
        if let Ok(mut g) = self.ranges.lock() {
            g.clear();
        }
    }

    fn recorded_ranges(&self) -> Vec<(u64, u64)> {
        self.ranges
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl ByteStore for RecordingByteStore {
    async fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> Result<RangeResponse, IoError> {
        self.record_range(offset, len);
        self.inner.get_range(uri, offset, len).await
    }

    async fn get_range_validated(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
        validator: Option<&RemoteValidator>,
    ) -> Result<RangeResponse, IoError> {
        self.record_range(offset, len);
        self.inner
            .get_range_validated(uri, offset, len, validator)
            .await
    }

    async fn get_ranges(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
    ) -> Result<Vec<Bytes>, IoError> {
        for req in reqs {
            self.record_range(req.offset, u64::from(req.len));
        }
        self.inner.get_ranges(uri, reqs, max_concurrency).await
    }

    async fn get_ranges_validated(
        &self,
        uri: &str,
        reqs: &[TileByteReq],
        max_concurrency: usize,
        validator: Option<&RemoteValidator>,
    ) -> Result<Vec<Bytes>, IoError> {
        for req in reqs {
            self.record_range(req.offset, u64::from(req.len));
        }
        self.inner
            .get_ranges_validated(uri, reqs, max_concurrency, validator)
            .await
    }

    async fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        let resp = self.inner.get_suffix(uri, suffix_len).await?;
        if let Some(ref r) = resp
            && let Some(total) = r.total_size
        {
            let len = r.bytes.len() as u64;
            self.record_range(total.saturating_sub(len), len);
        }
        Ok(resp)
    }

    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.inner.get_size(uri).await
    }

    async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<Bytes, IoError> {
        let bytes = self.inner.get_bytes_capped(uri, max_bytes).await?;
        self.record_range(0, bytes.len() as u64);
        Ok(bytes)
    }

    fn store_id(&self) -> u64 {
        self.inner.store_id()
    }
}

fn row_group_byte_spans(bytes: &[u8]) -> Result<Vec<(u64, u64)>, Box<dyn Error>> {
    let pf = ParquetFile::from_slice(bytes)?;
    let meta = pf.metadata();
    let mut spans = Vec::with_capacity(meta.row_groups.len());
    for rg in &meta.row_groups {
        let mut min_off = u64::MAX;
        let mut max_end = 0u64;
        for col in &rg.columns {
            if let Some(cm) = &col.meta_data {
                let start = cm
                    .dictionary_page_offset
                    .filter(|&d| d > 0)
                    .map(|d| d.min(cm.data_page_offset))
                    .unwrap_or(cm.data_page_offset) as u64;
                let end = start.saturating_add(cm.total_compressed_size.max(0) as u64);
                min_off = min_off.min(start);
                max_end = max_end.max(end);
            }
        }
        if min_off == u64::MAX {
            spans.push((0, 0));
        } else {
            spans.push((min_off, max_end));
        }
    }
    Ok(spans)
}

async fn run(parquet_path: &str, queries_json: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(parquet_path)?;
    let rg_spans = row_group_byte_spans(&bytes)?;
    let specs: Vec<Value> = serde_json::from_str(queries_json)?;

    let uri = "https://oracle.example/geoparquet_oracle.parquet";
    let store = Arc::new(RecordingByteStore::new());
    store.insert(uri, bytes);

    let mut results = Vec::with_capacity(specs.len());
    for spec in &specs {
        let name = spec
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unnamed")
            .to_string();
        let assets: Vec<String> = spec
            .get("assets")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_else(|| vec!["red".to_string()]);
        let sort_by_datetime = spec
            .get("sort_by_datetime")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let catalog = GeoparquetCatalog::open(
            Arc::clone(&store),
            uri,
            GeoparquetOptions {
                assets,
                sort_by_datetime,
                ..Default::default()
            },
        )
        .await?;
        store.clear_ranges();

        let bbox_arr = spec
            .get("bbox_wgs84")
            .and_then(Value::as_array)
            .ok_or("query spec missing bbox_wgs84")?;
        if bbox_arr.len() != 4 {
            return Err("bbox_wgs84 must have 4 elements".into());
        }
        let wgs = [
            bbox_arr[0].as_f64().ok_or("bbox_wgs84[0] must be f64")?,
            bbox_arr[1].as_f64().ok_or("bbox_wgs84[1] must be f64")?,
            bbox_arr[2].as_f64().ok_or("bbox_wgs84[2] must be f64")?,
            bbox_arr[3].as_f64().ok_or("bbox_wgs84[3] must be f64")?,
        ];

        let mut query = CatalogQuery {
            bbox_3857: wgs84_bbox_to_3857(wgs),
            sort_by_datetime: Some(sort_by_datetime),
            allow_coverage_pruning: false,
            ..Default::default()
        };
        if let Some(dt) = spec.get("datetime").and_then(Value::as_str) {
            query.datetime = Some(dt.to_string());
        }
        if let Some(cql2) = spec.get("filter").and_then(Value::as_str) {
            query.filter = Some(cql2.to_string());
        }
        if let Some(lang) = spec.get("filter_lang").and_then(Value::as_str) {
            query.filter_lang = Some(lang.to_string());
        }
        if let Some(limit) = spec.get("limit").and_then(Value::as_u64) {
            query.scan_limit = Some(limit as usize);
        }

        let scenes = catalog.query_scenes_3857_async(&query).await?;
        let recorded = store.recorded_ranges();
        let touched_row_groups: Vec<usize> = rg_spans
            .iter()
            .enumerate()
            .filter_map(|(rg_idx, &(s0, s1))| {
                let hit = recorded.iter().any(|&(off, len)| {
                    let end = off.saturating_add(len);
                    off < s1 && end > s0
                });
                hit.then_some(rg_idx)
            })
            .collect();

        let ids: Vec<Option<String>> = scenes.iter().map(|s| s.id.clone()).collect();
        results.push(json!({
            "name": name,
            "ids": ids,
            "touched_row_groups": touched_row_groups,
        }));
    }

    Ok(json!({
        "path": parquet_path,
        "num_row_groups": rg_spans.len(),
        "results": results,
    }))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: geoparquet_oracle_query <file.parquet> <queries.json>");
        process::exit(2);
    }

    let queries_json = match fs::read_to_string(&args[1]) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error reading {}: {err}", args[1]);
            process::exit(1);
        }
    };

    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("failed to create tokio runtime: {err}");
            process::exit(1);
        }
    };

    match rt.block_on(run(&args[0], &queries_json)) {
        Ok(out) => println!("{out}"),
        Err(err) => {
            eprintln!("geoparquet_oracle_query error: {err}");
            process::exit(1);
        }
    }
}
