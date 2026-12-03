//! Independent multi-row-group GeoParquet pruning, null-predicate safety, and
//! scene-selection boundary tests (`Part of #1021`, covering `#1187` and `#1188`).
//!
//! Constructs deterministic 3-row-group STAC-GeoParquet files in-memory with
//! 64 KiB padding between row groups and exercises [`GeoparquetCatalog`] over a
//! recording [`ByteStore`] wrapper to verify:
//! - Row-group I/O pruning for bbox, datetime, and CQL2 predicates (RG 0 untouched)
//! - Nullable predicate columns (`eo:cloud_cover`, `datetime`, `platform`) never
//!   silently match `<`, `=`, `LIKE`, or datetime intervals and never crash pruning
//! - Exact selected scene IDs, deterministic ordering (`sort_by_datetime` on/off),
//!   and `scan_limit` reaching the last row group
//! - CQL2-Text / CQL2-JSON evaluation, `IS NULL` / `IS NOT NULL`, `LIKE`, and
//!   explicit rejection of unsupported CQL2 ops (`#1187`)
//! - Coverage-pruning opt-in and bidirectional query-cache isolation (`#1188`).

#![cfg(all(feature = "native-io", not(target_arch = "wasm32")))]

use std::sync::{Arc, Mutex};

use cogzilla_catalog::{
    CatalogError, CatalogQuery, GeoparquetCatalog, GeoparquetOptions, SampleGrid, SceneCatalog,
    parse_iso_datetime_bounds_ns, wgs84_bbox_to_3857,
};
use cogzilla_io::{ByteStore, Bytes, IoError, MemoryByteStore, RangeResponse};
use cogzilla_parquet::compact::{CompactType, CompactWriter};
use cogzilla_parquet::writer::{compress_page, wrap_data_page_v1};
use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};

// ---------------------------------------------------------------------------
// Recording ByteStore wrapper around MemoryByteStore
// ---------------------------------------------------------------------------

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

    fn clear_recorded_ranges(&self) {
        self.ranges.lock().unwrap().clear();
    }

    fn recorded_ranges(&self) -> Vec<(u64, u64)> {
        self.ranges.lock().unwrap().clone()
    }

    fn touched_span(&self, span: (usize, usize)) -> bool {
        let s0 = span.0 as u64;
        let s1 = span.1 as u64;
        self.recorded_ranges().iter().any(|&(off, len)| {
            let e = off.saturating_add(len);
            off < s1 && e > s0
        })
    }
}

impl ByteStore for RecordingByteStore {
    async fn get_range(
        &self,
        uri: &str,
        offset: u64,
        len: u64,
    ) -> Result<RangeResponse, IoError> {
        self.ranges.lock().unwrap().push((offset, len));
        self.inner.get_range(uri, offset, len).await
    }

    async fn get_suffix(
        &self,
        uri: &str,
        suffix_len: u64,
    ) -> Result<Option<RangeResponse>, IoError> {
        self.inner.get_suffix(uri, suffix_len).await
    }

    async fn get_size(&self, uri: &str) -> Result<Option<u64>, IoError> {
        self.inner.get_size(uri).await
    }

    async fn get_bytes_capped(&self, uri: &str, max_bytes: usize) -> Result<Bytes, IoError> {
        self.inner.get_bytes_capped(uri, max_bytes).await
    }

    fn store_id(&self) -> u64 {
        self.inner.store_id()
    }
}

// ---------------------------------------------------------------------------
// Deterministic multi-row-group nullable STAC-GeoParquet builder
// ---------------------------------------------------------------------------

struct NullableStacRow<'a> {
    id: &'a str,
    collection: &'a str,
    bbox: [f64; 4],
    datetime_ms: Option<i64>,
    cloud_cover: Option<f64>,
    platform: Option<&'a str>,
    red_href: &'a str,
    nir_href: &'a str,
}

fn iso_to_ms(iso: &str) -> i64 {
    let (ns, _) = parse_iso_datetime_bounds_ns(iso).expect("valid ISO-8601 timestamp");
    (ns / 1_000_000) as i64
}

fn encode_uleb128(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn encode_rle_defs(present: &[bool]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < present.len() {
        let val = present[i];
        let mut run = 1usize;
        while i + run < present.len() && present[i + run] == val {
            run += 1;
        }
        encode_uleb128((run as u32) << 1, &mut out);
        out.push(u8::from(val));
        i += run;
    }
    out
}

fn req_f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let comp = compress_page(&raw, CompressionCodec::Zstd, 3).unwrap();
    wrap_data_page_v1(raw.len(), &comp, vals.len(), Encoding::Plain)
}

fn req_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
    let mut raw = Vec::new();
    for s in vals {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
    }
    let comp = compress_page(&raw, CompressionCodec::Zstd, 3).unwrap();
    wrap_data_page_v1(raw.len(), &comp, vals.len(), Encoding::Plain)
}

fn opt_i64_page(vals: &[Option<i64>]) -> (Vec<u8>, usize, usize) {
    let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
    let defs = encode_rle_defs(&present);
    let mut raw = Vec::new();
    raw.extend_from_slice(&(defs.len() as u32).to_le_bytes());
    raw.extend_from_slice(&defs);
    for v in vals.iter().flatten() {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let comp = compress_page(&raw, CompressionCodec::Zstd, 3).unwrap();
    wrap_data_page_v1(raw.len(), &comp, vals.len(), Encoding::Plain)
}

fn opt_f64_page(vals: &[Option<f64>]) -> (Vec<u8>, usize, usize) {
    let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
    let defs = encode_rle_defs(&present);
    let mut raw = Vec::new();
    raw.extend_from_slice(&(defs.len() as u32).to_le_bytes());
    raw.extend_from_slice(&defs);
    for v in vals.iter().flatten() {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let comp = compress_page(&raw, CompressionCodec::Zstd, 3).unwrap();
    wrap_data_page_v1(raw.len(), &comp, vals.len(), Encoding::Plain)
}

fn opt_str_page(vals: &[Option<&str>]) -> (Vec<u8>, usize, usize) {
    let present: Vec<bool> = vals.iter().map(Option::is_some).collect();
    let defs = encode_rle_defs(&present);
    let mut raw = Vec::new();
    raw.extend_from_slice(&(defs.len() as u32).to_le_bytes());
    raw.extend_from_slice(&defs);
    for s in vals.iter().flatten() {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
    }
    let comp = compress_page(&raw, CompressionCodec::Zstd, 3).unwrap();
    wrap_data_page_v1(raw.len(), &comp, vals.len(), Encoding::Plain)
}

/// Build a multi-row-group STAC-GeoParquet file with nullable `datetime`,
/// `eo:cloud_cover`, and `platform` columns, exact v2 statistics + `null_count`,
/// `ColumnOrder::TypeDefinedOrder`, and 64 KiB padding between row groups.
///
/// Returns `(file_bytes, rg_byte_spans)`.
fn build_nullable_multi_rg_geoparquet(
    rg_rows: &[Vec<NullableStacRow<'_>>],
) -> (Vec<u8>, Vec<(usize, usize)>) {
    struct ColOut {
        pt: PhysicalType,
        path: Vec<&'static str>,
        off: i64,
        uncomp: usize,
        comp: usize,
        nvals: usize,
        min_v: Option<Vec<u8>>,
        max_v: Option<Vec<u8>>,
        null_count: i64,
    }

    let mut pfile = Vec::from(*PARQUET_MAGIC);
    let mut all_rg_cols: Vec<Vec<ColOut>> = Vec::with_capacity(rg_rows.len());
    let mut rg_spans: Vec<(usize, usize)> = Vec::with_capacity(rg_rows.len());
    let mut rg_row_counts: Vec<i64> = Vec::with_capacity(rg_rows.len());
    let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut total_rows = 0i64;

    for (i, rows) in rg_rows.iter().enumerate() {
        if i > 0 {
            pfile.resize(pfile.len() + 64 * 1024, 0u8);
        }
        let rg_start = pfile.len();
        let n = rows.len();
        total_rows += n as i64;
        rg_row_counts.push(n as i64);

        let mut xmins = Vec::with_capacity(n);
        let mut ymins = Vec::with_capacity(n);
        let mut xmaxs = Vec::with_capacity(n);
        let mut ymaxs = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        let mut colls = Vec::with_capacity(n);
        let mut dts = Vec::with_capacity(n);
        let mut clouds = Vec::with_capacity(n);
        let mut plats = Vec::with_capacity(n);
        let mut reds = Vec::with_capacity(n);
        let mut nirs = Vec::with_capacity(n);

        for r in rows {
            overall_bbox[0] = overall_bbox[0].min(r.bbox[0]);
            overall_bbox[1] = overall_bbox[1].min(r.bbox[1]);
            overall_bbox[2] = overall_bbox[2].max(r.bbox[2]);
            overall_bbox[3] = overall_bbox[3].max(r.bbox[3]);
            xmins.push(r.bbox[0]);
            ymins.push(r.bbox[1]);
            xmaxs.push(r.bbox[2]);
            ymaxs.push(r.bbox[3]);
            ids.push(r.id);
            colls.push(r.collection);
            dts.push(r.datetime_ms);
            clouds.push(r.cloud_cover);
            plats.push(r.platform);
            reds.push(r.red_href);
            nirs.push(r.nir_href);
        }

        let mut cols = Vec::new();
        let push_req_f64 =
            |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[f64]| {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_f64_page(vals);
                pfile.extend_from_slice(&pg);
                let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
                let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                cols.push(ColOut {
                    pt: PhysicalType::Double,
                    path,
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: vals.len(),
                    min_v: Some(mn.to_le_bytes().to_vec()),
                    max_v: Some(mx.to_le_bytes().to_vec()),
                    null_count: 0,
                });
            };
        let push_req_str =
            |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[&str]| {
                let off = pfile.len() as i64;
                let (pg, u, c) = req_str_page(vals);
                pfile.extend_from_slice(&pg);
                let mn = *vals.iter().min().unwrap();
                let mx = *vals.iter().max().unwrap();
                cols.push(ColOut {
                    pt: PhysicalType::ByteArray,
                    path,
                    off,
                    uncomp: u,
                    comp: c,
                    nvals: vals.len(),
                    min_v: Some(mn.as_bytes().to_vec()),
                    max_v: Some(mx.as_bytes().to_vec()),
                    null_count: 0,
                });
            };

        push_req_f64(&mut pfile, &mut cols, vec!["bbox", "xmin"], &xmins);
        push_req_f64(&mut pfile, &mut cols, vec!["bbox", "ymin"], &ymins);
        push_req_f64(&mut pfile, &mut cols, vec!["bbox", "xmax"], &xmaxs);
        push_req_f64(&mut pfile, &mut cols, vec!["bbox", "ymax"], &ymaxs);
        push_req_str(&mut pfile, &mut cols, vec!["id"], &ids);
        push_req_str(&mut pfile, &mut cols, vec!["collection"], &colls);

        // Optional datetime (TIMESTAMP MILLIS)
        {
            let off = pfile.len() as i64;
            let (pg, u, c) = opt_i64_page(&dts);
            pfile.extend_from_slice(&pg);
            let null_count = dts.iter().filter(|v| v.is_none()).count() as i64;
            let mn = dts.iter().flatten().copied().min();
            let mx = dts.iter().flatten().copied().max();
            cols.push(ColOut {
                pt: PhysicalType::Int64,
                path: vec!["datetime"],
                off,
                uncomp: u,
                comp: c,
                nvals: dts.len(),
                min_v: mn.map(|v| v.to_le_bytes().to_vec()),
                max_v: mx.map(|v| v.to_le_bytes().to_vec()),
                null_count,
            });
        }

        // Optional eo:cloud_cover (DOUBLE)
        {
            let off = pfile.len() as i64;
            let (pg, u, c) = opt_f64_page(&clouds);
            pfile.extend_from_slice(&pg);
            let null_count = clouds.iter().filter(|v| v.is_none()).count() as i64;
            let mn = clouds.iter().flatten().copied().reduce(f64::min);
            let mx = clouds.iter().flatten().copied().reduce(f64::max);
            cols.push(ColOut {
                pt: PhysicalType::Double,
                path: vec!["eo:cloud_cover"],
                off,
                uncomp: u,
                comp: c,
                nvals: clouds.len(),
                min_v: mn.map(|v| v.to_le_bytes().to_vec()),
                max_v: mx.map(|v| v.to_le_bytes().to_vec()),
                null_count,
            });
        }

        // Optional platform (UTF8 BYTE_ARRAY)
        {
            let off = pfile.len() as i64;
            let (pg, u, c) = opt_str_page(&plats);
            pfile.extend_from_slice(&pg);
            let null_count = plats.iter().filter(|v| v.is_none()).count() as i64;
            let mn = plats.iter().flatten().copied().min();
            let mx = plats.iter().flatten().copied().max();
            cols.push(ColOut {
                pt: PhysicalType::ByteArray,
                path: vec!["platform"],
                off,
                uncomp: u,
                comp: c,
                nvals: plats.len(),
                min_v: mn.map(|s| s.as_bytes().to_vec()),
                max_v: mx.map(|s| s.as_bytes().to_vec()),
                null_count,
            });
        }

        push_req_str(&mut pfile, &mut cols, vec!["assets", "red", "href"], &reds);
        push_req_str(&mut pfile, &mut cols, vec!["assets", "nir", "href"], &nirs);

        rg_spans.push((rg_start, pfile.len()));
        all_rg_cols.push(cols);
    }

    // Pad before footer so footer suffix read does not overlap row group 2.
    pfile.resize(pfile.len() + 64 * 1024, 0u8);

    let mut fmd = CompactWriter::new();
    let mut fl = 0i16;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 16);

    let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
        let mut l = 0i16;
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_i32_field(&mut l, 5, kids);
        w.write_stop();
    };
    let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
        let mut l = 0i16;
        w.write_i32_field(&mut l, 1, pt as i32);
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_stop();
    };
    let write_opt_ts_leaf = |w: &mut CompactWriter, name: &str| {
        let mut l = 0i16;
        w.write_i32_field(&mut l, 1, PhysicalType::Int64 as i32);
        w.write_i32_field(&mut l, 3, Repetition::Optional as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_field_hdr(&mut l, 10, CompactType::Struct);
        let mut lt = 0i16;
        w.write_field_hdr(&mut lt, 8, CompactType::Struct); // TIMESTAMP
        let mut ts = 0i16;
        w.write_field_hdr(&mut ts, 1, CompactType::BoolTrue); // isAdjustedToUTC = true
        w.write_field_hdr(&mut ts, 2, CompactType::Struct); // unit
        let mut unit = 0i16;
        w.write_field_hdr(&mut unit, 1, CompactType::Struct); // MILLIS
        w.write_stop();
        w.write_stop();
        w.write_stop();
        w.write_stop();
        w.write_stop();
    };

    write_group(&mut fmd, "schema", Repetition::Required, 7);
    write_group(&mut fmd, "bbox", Repetition::Required, 4);
    write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "id", PhysicalType::ByteArray, Repetition::Required);
    write_leaf(&mut fmd, "collection", PhysicalType::ByteArray, Repetition::Required);
    write_opt_ts_leaf(&mut fmd, "datetime");
    write_leaf(&mut fmd, "eo:cloud_cover", PhysicalType::Double, Repetition::Optional);
    write_leaf(&mut fmd, "platform", PhysicalType::ByteArray, Repetition::Optional);
    write_group(&mut fmd, "assets", Repetition::Required, 2);
    write_group(&mut fmd, "red", Repetition::Required, 1);
    write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);
    write_group(&mut fmd, "nir", Repetition::Required, 1);
    write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

    fmd.write_i64_field(&mut fl, 3, total_rows);
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
    for (rg_cols, &nrows) in all_rg_cols.iter().zip(&rg_row_counts) {
        let mut rl = 0i16;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg_cols.len());
        for c in rg_cols {
            let mut cc = 0i16;
            fmd.write_i64_field(&mut cc, 2, c.off);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0i16;
            fmd.write_i32_field(&mut cm, 1, c.pt as i32);
            fmd.write_field_hdr(&mut cm, 2, CompactType::List);
            fmd.write_list_header(CompactType::I32, 1);
            fmd.write_i32(Encoding::Plain as i32);
            fmd.write_field_hdr(&mut cm, 3, CompactType::List);
            fmd.write_list_header(CompactType::Binary, c.path.len());
            for seg in &c.path {
                fmd.write_binary(seg.as_bytes());
            }
            fmd.write_i32_field(&mut cm, 4, CompressionCodec::Zstd as i32);
            fmd.write_i64_field(&mut cm, 5, c.nvals as i64);
            fmd.write_i64_field(&mut cm, 6, c.uncomp as i64);
            fmd.write_i64_field(&mut cm, 7, c.comp as i64);
            fmd.write_i64_field(&mut cm, 9, c.off);

            fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
            let mut st = 0i16;
            fmd.write_i64_field(&mut st, 3, c.null_count);
            if let Some(ref mx) = c.max_v {
                fmd.write_binary_field(&mut st, 5, mx);
            }
            if let Some(ref mn) = c.min_v {
                fmd.write_binary_field(&mut st, 6, mn);
            }
            if matches!(c.pt, PhysicalType::Float | PhysicalType::Double) {
                fmd.write_i64_field(&mut st, 9, 0);
            }
            fmd.write_stop();
            fmd.write_stop();
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut rl, 2, 256);
        fmd.write_i64_field(&mut rl, 3, nrows);
        fmd.write_stop();
    }

    let geo_json = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": {
                    "id": { "authority": "OGC", "code": "CRS84" },
                    "name": "WGS 84 (CRS84)"
                },
                "bbox": overall_bbox
            }
        }
    });
    fmd.write_field_hdr(&mut fl, 5, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    let mut kl = 0i16;
    fmd.write_str_field(&mut kl, 1, "geo");
    fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
    fmd.write_stop();

    // column_orders (11 TypeDefinedOrder entries)
    fmd.write_field_hdr(&mut fl, 7, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 11);
    for _ in 0..11 {
        let mut co = 0i16;
        fmd.write_field_hdr(&mut co, 1, CompactType::Struct);
        fmd.write_stop();
        fmd.write_stop();
    }
    fmd.write_stop();

    pfile.extend_from_slice(&fmd.buf);
    pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
    pfile.extend_from_slice(PARQUET_MAGIC);
    (pfile, rg_spans)
}

/// Canonical 3-row-group GeoParquet fixture:
/// - RG 0: scenes outside the query bbox `[-4, -4, 4, 4]` and in an earlier year (2023)
/// - RG 1: scenes inside the query bbox, including NULL `eo:cloud_cover`, NULL `datetime`,
///   NULL `platform`, and a high-cloud Landsat scene
/// - RG 2 (last row group): matching scenes with valid bbox + predicate values
fn canonical_three_rg_fixture() -> (Vec<u8>, Vec<(usize, usize)>) {
    let rg0 = vec![
        NullableStacRow {
            id: "rg0_far_jan",
            collection: "sentinel-2-l2a",
            bbox: [50.0, 20.0, 60.0, 30.0],
            datetime_ms: Some(iso_to_ms("2023-01-15T12:00:00Z")),
            cloud_cover: Some(3.0),
            platform: Some("sentinel-2a"),
            red_href: "https://cdn.example/1021/rg0_far_jan_red.tif",
            nir_href: "https://cdn.example/1021/rg0_far_jan_nir.tif",
        },
        NullableStacRow {
            id: "rg0_far_feb",
            collection: "sentinel-2-l2a",
            bbox: [55.0, 22.0, 65.0, 32.0],
            datetime_ms: Some(iso_to_ms("2023-02-15T12:00:00Z")),
            cloud_cover: Some(8.0),
            platform: Some("sentinel-2b"),
            red_href: "https://cdn.example/1021/rg0_far_feb_red.tif",
            nir_href: "https://cdn.example/1021/rg0_far_feb_nir.tif",
        },
    ];

    let rg1 = vec![
        NullableStacRow {
            id: "rg1_null_cloud",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: Some(iso_to_ms("2024-06-10T12:00:00Z")),
            cloud_cover: None,
            platform: Some("sentinel-2a"),
            red_href: "https://cdn.example/1021/rg1_null_cloud_red.tif",
            nir_href: "https://cdn.example/1021/rg1_null_cloud_nir.tif",
        },
        NullableStacRow {
            id: "rg1_null_datetime",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: None,
            cloud_cover: Some(5.0),
            platform: None,
            red_href: "https://cdn.example/1021/rg1_null_datetime_red.tif",
            nir_href: "https://cdn.example/1021/rg1_null_datetime_nir.tif",
        },
        NullableStacRow {
            id: "rg1_high_cloud",
            collection: "landsat-c2-l2",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: Some(iso_to_ms("2024-05-01T12:00:00Z")),
            cloud_cover: Some(85.0),
            platform: Some("landsat-9"),
            red_href: "https://cdn.example/1021/rg1_high_cloud_red.tif",
            nir_href: "https://cdn.example/1021/rg1_high_cloud_nir.tif",
        },
    ];

    let rg2 = vec![
        NullableStacRow {
            id: "rg2_match_mid",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: Some(iso_to_ms("2024-08-15T12:00:00Z")),
            cloud_cover: Some(12.0),
            platform: Some("sentinel-2a"),
            red_href: "https://cdn.example/1021/rg2_match_mid_red.tif",
            nir_href: "https://cdn.example/1021/rg2_match_mid_nir.tif",
        },
        NullableStacRow {
            id: "rg2_match_newest",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: Some(iso_to_ms("2024-11-20T12:00:00Z")),
            cloud_cover: Some(4.0),
            platform: Some("sentinel-2b"),
            red_href: "https://cdn.example/1021/rg2_match_newest_red.tif",
            nir_href: "https://cdn.example/1021/rg2_match_newest_nir.tif",
        },
        NullableStacRow {
            id: "rg2_match_exact_cloud",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: Some(iso_to_ms("2024-09-01T12:00:00Z")),
            cloud_cover: Some(20.0),
            platform: Some("sentinel-2a"),
            red_href: "https://cdn.example/1021/rg2_match_exact_cloud_red.tif",
            nir_href: "https://cdn.example/1021/rg2_match_exact_cloud_nir.tif",
        },
    ];

    build_nullable_multi_rg_geoparquet(&[rg0, rg1, rg2])
}

async fn open_fixture_catalog(
    bytes: Vec<u8>,
    sort_by_datetime: bool,
) -> (Arc<RecordingByteStore>, Arc<GeoparquetCatalog<RecordingByteStore>>) {
    let store = Arc::new(RecordingByteStore::new());
    let uri = "https://cdn.example/1021/pruning_3rg.parquet";
    store.insert(uri, bytes);
    let catalog = GeoparquetCatalog::open(
        Arc::clone(&store),
        uri,
        GeoparquetOptions {
            assets: vec!["red".into()],
            sort_by_datetime,
            ..Default::default()
        },
    )
    .await
    .expect("open 3-RG GeoparquetCatalog");
    store.clear_recorded_ranges();
    (store, catalog)
}

fn scene_ids(scenes: &[cogzilla_catalog::CatalogScene]) -> Vec<String> {
    scenes
        .iter()
        .map(|s| s.id.clone().expect("scene must have id"))
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn multi_rg_bbox_pruning_skips_rg0_and_orders_rg1_rg2_deterministically() {
    let (bytes, spans) = canonical_three_rg_fixture();
    let (store, catalog) = open_fixture_catalog(bytes, true).await;

    let query_bbox = wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);
    let q_sorted = CatalogQuery {
        bbox_3857: query_bbox,
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };

    let scenes = catalog
        .query_scenes_3857_async(&q_sorted)
        .await
        .expect("sorted bbox query");

    // RG 0 lies in [50..65, 20..32] and must be pruned without any I/O into its byte span.
    assert!(
        !store.touched_span(spans[0]),
        "RG 0 outside query bbox must be pruned at the I/O layer"
    );
    assert!(store.touched_span(spans[1]), "RG 1 should be scanned");
    assert!(store.touched_span(spans[2]), "RG 2 should be scanned");

    // Newest-first ordering across RG 1 + RG 2; null datetime sorts last.
    assert_eq!(
        scene_ids(&scenes),
        vec![
            "rg2_match_newest",
            "rg2_match_exact_cloud",
            "rg2_match_mid",
            "rg1_null_cloud",
            "rg1_high_cloud",
            "rg1_null_datetime",
        ]
    );

    // Unsorted (file-order) query preserves row-group + row order.
    let q_unsorted = CatalogQuery {
        bbox_3857: query_bbox,
        sort_by_datetime: Some(false),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let unsorted_scenes = catalog
        .query_scenes_3857_async(&q_unsorted)
        .await
        .expect("unsorted bbox query");
    assert_eq!(
        scene_ids(&unsorted_scenes),
        vec![
            "rg1_null_cloud",
            "rg1_null_datetime",
            "rg1_high_cloud",
            "rg2_match_mid",
            "rg2_match_newest",
            "rg2_match_exact_cloud",
        ]
    );
}

#[tokio::test]
async fn null_predicates_never_silently_match_lt_eq_and_never_crash_pruning() {
    let (bytes, spans) = canonical_three_rg_fixture();
    let (store, catalog) = open_fixture_catalog(bytes, true).await;
    let query_bbox = wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);

    // 1. `< 20`: must exclude null `eo:cloud_cover` (rg1_null_cloud), exact 20.0, and 85.0.
    let q_lt = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("eo:cloud_cover < 20".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let lt_scenes = catalog.query_scenes_3857_async(&q_lt).await.unwrap();
    assert!(!store.touched_span(spans[0]));
    assert_eq!(
        scene_ids(&lt_scenes),
        vec!["rg2_match_newest", "rg2_match_mid", "rg1_null_datetime"]
    );

    // 2. `= 20`: must exclude null `eo:cloud_cover` and match only rg2_match_exact_cloud.
    let q_eq = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("eo:cloud_cover = 20".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let eq_scenes = catalog.query_scenes_3857_async(&q_eq).await.unwrap();
    assert_eq!(scene_ids(&eq_scenes), vec!["rg2_match_exact_cloud"]);

    // 3. CQL2-JSON compound predicate: excludes both null cloud_cover and null platform.
    let cql2_json = serde_json::json!({
        "op": "and",
        "args": [
            { "op": "<", "args": [{ "property": "eo:cloud_cover" }, 20] },
            { "op": "=", "args": [{ "property": "platform" }, "sentinel-2a"] }
        ]
    })
    .to_string();
    let q_json = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some(cql2_json),
        filter_lang: Some("cql2-json".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let json_scenes = catalog.query_scenes_3857_async(&q_json).await.unwrap();
    assert_eq!(scene_ids(&json_scenes), vec!["rg2_match_mid"]);

    // 4. `IS NULL` explicitly selects only the null row.
    let q_is_null = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("eo:cloud_cover IS NULL".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let null_scenes = catalog.query_scenes_3857_async(&q_is_null).await.unwrap();
    assert_eq!(scene_ids(&null_scenes), vec!["rg1_null_cloud"]);

    // 5. `IS NOT NULL` + `LIKE`: excludes null cloud_cover, null platform, and landsat-9.
    let q_not_null = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("eo:cloud_cover IS NOT NULL AND platform LIKE 'sentinel-2%'".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let not_null_scenes = catalog.query_scenes_3857_async(&q_not_null).await.unwrap();
    assert_eq!(
        scene_ids(&not_null_scenes),
        vec!["rg2_match_newest", "rg2_match_exact_cloud", "rg2_match_mid"]
    );
}

#[tokio::test]
async fn all_null_predicate_row_group_prunes_cleanly_without_crashing_and_reaches_rg2() {
    // Dedicated 3-RG file where RG 1 has ONLY null `eo:cloud_cover` and null `datetime`
    // (no min/max stats at all, null_count == num_rows).
    let rg0 = vec![NullableStacRow {
        id: "rg0_outside",
        collection: "sentinel-2-l2a",
        bbox: [50.0, 20.0, 60.0, 30.0],
        datetime_ms: Some(iso_to_ms("2023-01-01T00:00:00Z")),
        cloud_cover: Some(1.0),
        platform: Some("sentinel-2a"),
        red_href: "https://cdn.example/1021/allnull_rg0_red.tif",
        nir_href: "https://cdn.example/1021/allnull_rg0_nir.tif",
    }];
    let rg1 = vec![
        NullableStacRow {
            id: "rg1_all_null_a",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: None,
            cloud_cover: None,
            platform: None,
            red_href: "https://cdn.example/1021/allnull_rg1a_red.tif",
            nir_href: "https://cdn.example/1021/allnull_rg1a_nir.tif",
        },
        NullableStacRow {
            id: "rg1_all_null_b",
            collection: "sentinel-2-l2a",
            bbox: [-10.0, -10.0, 10.0, 10.0],
            datetime_ms: None,
            cloud_cover: None,
            platform: None,
            red_href: "https://cdn.example/1021/allnull_rg1b_red.tif",
            nir_href: "https://cdn.example/1021/allnull_rg1b_nir.tif",
        },
    ];
    let rg2 = vec![NullableStacRow {
        id: "rg2_valid",
        collection: "sentinel-2-l2a",
        bbox: [-10.0, -10.0, 10.0, 10.0],
        datetime_ms: Some(iso_to_ms("2024-10-01T00:00:00Z")),
        cloud_cover: Some(7.5),
        platform: Some("sentinel-2b"),
        red_href: "https://cdn.example/1021/allnull_rg2_red.tif",
        nir_href: "https://cdn.example/1021/allnull_rg2_nir.tif",
    }];

    let (bytes, spans) = build_nullable_multi_rg_geoparquet(&[rg0, rg1, rg2]);
    let (store, catalog) = open_fixture_catalog(bytes, true).await;
    let query_bbox = wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);

    let q_cloud = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("eo:cloud_cover < 10".into()),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let hits = catalog.query_scenes_3857_async(&q_cloud).await.unwrap();
    assert!(!store.touched_span(spans[0]));
    assert!(
        !store.touched_span(spans[1]),
        "all-null RG 1 should be pruned by DefiniteSkip for `eo:cloud_cover < 10`"
    );
    assert!(store.touched_span(spans[2]));
    assert_eq!(scene_ids(&hits), vec!["rg2_valid"]);

    // Datetime filter on the same file must also exclude RG 1 and return RG 2.
    let q_dt = CatalogQuery {
        bbox_3857: query_bbox,
        datetime: Some("2024-01-01T00:00:00Z/2024-12-31T23:59:59Z".into()),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let dt_hits = catalog.query_scenes_3857_async(&q_dt).await.unwrap();
    assert_eq!(scene_ids(&dt_hits), vec!["rg2_valid"]);
}

#[tokio::test]
async fn datetime_pruning_skips_earlier_rg0_and_excludes_null_datetime_in_rg1() {
    let (bytes, spans) = canonical_three_rg_fixture();
    let (store, catalog) = open_fixture_catalog(bytes, true).await;

    // Query bbox covers ALL 3 row groups spatially; only datetime can prune RG 0!
    let wide_bbox = wgs84_bbox_to_3857([-10.0, -10.0, 66.0, 33.0]);
    let q = CatalogQuery {
        bbox_3857: wide_bbox,
        datetime: Some("2024-07-01T00:00:00Z/2024-12-31T23:59:59Z".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };

    let scenes = catalog.query_scenes_3857_async(&q).await.unwrap();
    assert!(
        !store.touched_span(spans[0]),
        "RG 0 (2023) must be pruned by datetime statistics even when spatially overlapping"
    );
    assert!(store.touched_span(spans[2]), "RG 2 (Aug-Nov 2024) must be scanned");
    assert_eq!(
        scene_ids(&scenes),
        vec!["rg2_match_newest", "rg2_match_exact_cloud", "rg2_match_mid"]
    );
}

#[tokio::test]
async fn scan_limit_reaches_last_row_group_when_sorted_and_stops_early_when_unsorted() {
    let (bytes, _) = canonical_three_rg_fixture();
    let (_, catalog) = open_fixture_catalog(bytes, true).await;
    let query_bbox = wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);

    // Sorted top-2 must reach RG 2 (the last row group) and pick the 2 newest scenes.
    let q_sorted_top2 = CatalogQuery {
        bbox_3857: query_bbox,
        sort_by_datetime: Some(true),
        scan_limit: Some(2),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let top2 = catalog.query_scenes_3857_async(&q_sorted_top2).await.unwrap();
    assert_eq!(
        scene_ids(&top2),
        vec!["rg2_match_newest", "rg2_match_exact_cloud"]
    );

    // Unsorted limit-2 stops in RG 1 (file order).
    let q_unsorted_lim2 = CatalogQuery {
        bbox_3857: query_bbox,
        sort_by_datetime: Some(false),
        scan_limit: Some(2),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let first2 = catalog
        .query_scenes_3857_async(&q_unsorted_lim2)
        .await
        .unwrap();
    assert_eq!(scene_ids(&first2), vec!["rg1_null_cloud", "rg1_null_datetime"]);

    // Combined CQL2 filter + scan_limit = 1 + sort_by_datetime = true.
    let q_filtered_top1 = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("eo:cloud_cover < 15".into()),
        sort_by_datetime: Some(true),
        scan_limit: Some(1),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let top1 = catalog
        .query_scenes_3857_async(&q_filtered_top1)
        .await
        .unwrap();
    assert_eq!(scene_ids(&top1), vec!["rg2_match_newest"]);
}

#[tokio::test]
async fn cql2_unsupported_ops_rejected_and_collection_and_like_semantics_1187() {
    let (bytes, spans) = canonical_three_rg_fixture();
    let (store, catalog) = open_fixture_catalog(bytes, true).await;
    let query_bbox = wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);

    // Unsupported CQL2-Text operator must return InvalidCql2 rather than silently matching.
    let q_bad_text = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("S_INTERSECTS(geometry, POINT(0 0))".into()),
        ..Default::default()
    };
    assert!(
        matches!(
            catalog.query_scenes_3857_async(&q_bad_text).await,
            Err(CatalogError::InvalidCql2(_))
        ),
        "unsupported spatial op must fail with CatalogError::InvalidCql2"
    );

    // Unsupported CQL2-JSON spatial operator must also fail explicitly.
    let q_bad_json = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some(
            serde_json::json!({
                "op": "s_intersects",
                "args": [
                    { "property": "geometry" },
                    { "type": "Point", "coordinates": [0.0, 0.0] }
                ]
            })
            .to_string(),
        ),
        filter_lang: Some("cql2-json".into()),
        ..Default::default()
    };
    assert!(
        matches!(
            catalog.query_scenes_3857_async(&q_bad_json).await,
            Err(CatalogError::InvalidCql2(_))
        ),
        "unsupported CQL2-JSON spatial op must fail with CatalogError::InvalidCql2"
    );

    // Supported CQL2-JSON temporal `t_before` excludes NULL datetime and >= cutoff timestamps.
    let q_t_before = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some(
            serde_json::json!({
                "op": "t_before",
                "args": [
                    { "property": "datetime" },
                    { "timestamp": "2024-09-01T00:00:00Z" }
                ]
            })
            .to_string(),
        ),
        filter_lang: Some("cql2-json".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let before_scenes = catalog.query_scenes_3857_async(&q_t_before).await.unwrap();
    assert_eq!(
        scene_ids(&before_scenes),
        vec!["rg2_match_mid", "rg1_null_cloud", "rg1_high_cloud"]
    );

    // Collection pruning skips RG 0 and RG 2 (both sentinel-2-l2a only) and selects rg1_high_cloud.
    store.clear_recorded_ranges();
    let q_coll = CatalogQuery {
        bbox_3857: query_bbox,
        collections: vec!["landsat-c2-l2".into()],
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let coll_scenes = catalog.query_scenes_3857_async(&q_coll).await.unwrap();
    assert!(!store.touched_span(spans[0]), "RG 0 pruned by bbox/collection");
    assert!(!store.touched_span(spans[2]), "RG 2 pruned by collection stats");
    assert_eq!(scene_ids(&coll_scenes), vec!["rg1_high_cloud"]);

    // Single-char wildcard `_` in LIKE matches sentinel-2a and sentinel-2b, never NULL.
    let q_like = CatalogQuery {
        bbox_3857: query_bbox,
        filter: Some("platform LIKE 'sentinel-2_'".into()),
        sort_by_datetime: Some(true),
        allow_coverage_pruning: false,
        ..Default::default()
    };
    let like_scenes = catalog.query_scenes_3857_async(&q_like).await.unwrap();
    assert_eq!(
        scene_ids(&like_scenes),
        vec![
            "rg2_match_newest",
            "rg2_match_exact_cloud",
            "rg2_match_mid",
            "rg1_null_cloud",
        ]
    );
}

#[tokio::test]
async fn coverage_pruning_opt_in_and_query_cache_isolation_across_multi_rg_1188() {
    let (bytes, _) = canonical_three_rg_fixture();
    let (_, catalog) = open_fixture_catalog(bytes, true).await;
    let query_bbox = wgs84_bbox_to_3857([-4.0, -4.0, 4.0, 4.0]);
    let grid = SampleGrid::for_image(32, 32, true);

    // 1. Pruned query (Selection::First) returns only the single newest covering scene (from RG 2).
    let q_pruned = CatalogQuery {
        bbox_3857: query_bbox,
        grid,
        allow_coverage_pruning: true,
        sort_by_datetime: Some(true),
        ..Default::default()
    };
    let pruned = catalog.query_scenes_3857_async(&q_pruned).await.unwrap();
    assert_eq!(scene_ids(&pruned), vec!["rg2_match_newest"]);

    // 2. Identical bbox + grid WITHOUT coverage pruning must NOT hit the pruned cache entry.
    let q_unpruned = CatalogQuery {
        allow_coverage_pruning: false,
        ..q_pruned.clone()
    };
    let unpruned = catalog.query_scenes_3857_async(&q_unpruned).await.unwrap();
    assert_eq!(
        scene_ids(&unpruned),
        vec![
            "rg2_match_newest",
            "rg2_match_exact_cloud",
            "rg2_match_mid",
            "rg1_null_cloud",
            "rg1_high_cloud",
            "rg1_null_datetime",
        ]
    );

    // 3. Re-querying with pruning enabled must still return 1 scene (bidirectional isolation).
    let pruned_again = catalog.query_scenes_3857_async(&q_pruned).await.unwrap();
    assert_eq!(scene_ids(&pruned_again), vec!["rg2_match_newest"]);

    // 4. `query_wgs84` enables coverage pruning only when `grid` is `Some`.
    let wgs_pruned = catalog
        .query_wgs84([-4.0, -4.0, 4.0, 4.0], grid)
        .await
        .unwrap();
    assert_eq!(
        wgs_pruned,
        vec!["https://cdn.example/1021/rg2_match_newest_red.tif"]
    );
    let wgs_all = catalog
        .query_wgs84([-4.0, -4.0, 4.0, 4.0], None)
        .await
        .unwrap();
    assert_eq!(wgs_all.len(), 6);
    assert_eq!(
        wgs_all[0],
        "https://cdn.example/1021/rg2_match_newest_red.tif"
    );
}
