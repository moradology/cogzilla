//! Relocated HTTP E2E tests for STAC-GeoParquet mosaic registration, stateless queries,
//! SSRF protection, multi-asset route parity, and CQL2 pruning (#853).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cogzilla_catalog::cql2::parse_rfc3339_to_utc_ns;
use cogzilla_parquet::compact::{CompactType, CompactWriter};
use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
    let mut hdr = CompactWriter::new();
    let mut last = 0;
    hdr.write_i32_field(&mut last, 1, 0);
    hdr.write_i32_field(&mut last, 2, raw.len() as i32);
    hdr.write_i32_field(&mut last, 3, comp.len() as i32);
    hdr.write_field_hdr(&mut last, 5, CompactType::Struct);
    let mut dh = 0;
    hdr.write_i32_field(&mut dh, 1, num_values as i32);
    hdr.write_i32_field(&mut dh, 2, Encoding::Plain as i32);
    hdr.write_i32_field(&mut dh, 3, Encoding::Rle as i32);
    hdr.write_i32_field(&mut dh, 4, Encoding::Rle as i32);
    hdr.write_stop();
    hdr.write_stop();
    let mut page = hdr.buf;
    page.extend_from_slice(comp);
    let clen = page.len();
    (page, raw.len(), clen)
}

fn req_f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

fn req_i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

fn req_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
    let mut raw = Vec::new();
    for s in vals {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
    }
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

fn opt_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
    let mut raw = Vec::new();
    let bits = if vals.len() >= 8 {
        0xffu8
    } else {
        ((1u16 << vals.len()) - 1) as u8
    };
    let def_rle = [0x03u8, bits];
    raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
    raw.extend_from_slice(&def_rle);
    for s in vals {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
    }
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

fn map_str_page(entries: &[&[&str]], max_def: u16) -> (Vec<u8>, usize, usize) {
    let mut reps = Vec::new();
    let mut defs = Vec::new();
    let mut raw_vals = Vec::new();
    for row_items in entries {
        for (ei, s) in row_items.iter().enumerate() {
            reps.push(if ei == 0 { 0u8 } else { 1u8 });
            defs.push(max_def as u8);
            raw_vals.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw_vals.extend_from_slice(s.as_bytes());
        }
    }
    let mut raw = Vec::new();
    let mut rep_bits = 0u8;
    for (i, &r) in reps.iter().enumerate() {
        rep_bits |= (r & 1) << i;
    }
    let rep_rle = [0x03u8, rep_bits];
    raw.extend_from_slice(&(rep_rle.len() as u32).to_le_bytes());
    raw.extend_from_slice(&rep_rle);

    let def_rle = [((reps.len() as u8) << 1), max_def as u8];
    raw.extend_from_slice(&(def_rle.len() as u32).to_le_bytes());
    raw.extend_from_slice(&def_rle);

    raw.extend_from_slice(&raw_vals);
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(reps.len(), &raw, &comp)
}

fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut pfile = Vec::from(*PARQUET_MAGIC);

    struct ColOut {
        pt: PhysicalType,
        path: Vec<&'static str>,
        off: i64,
        uncomp: usize,
        comp: usize,
        nvals: usize,
        min_v: Option<Vec<u8>>,
        max_v: Option<Vec<u8>>,
    }
    let mut all_rg_cols: Vec<Vec<ColOut>> = Vec::with_capacity(specs.len());
    let mut rg_spans: Vec<(usize, usize)> = Vec::with_capacity(specs.len());
    let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

    for (i, (bb, visual_href)) in specs.iter().enumerate() {
        overall_bbox[0] = overall_bbox[0].min(bb[0]);
        overall_bbox[1] = overall_bbox[1].min(bb[1]);
        overall_bbox[2] = overall_bbox[2].max(bb[2]);
        overall_bbox[3] = overall_bbox[3].max(bb[3]);
        if i > 0 {
            pfile.resize(pfile.len() + 64 * 1024, 0u8);
        }
        let rg_start = pfile.len();
        let mut cols = Vec::new();
        for (name, val) in [("xmin", bb[0]), ("ymin", bb[1]), ("xmax", bb[2]), ("ymax", bb[3])] {
            let off = pfile.len() as i64;
            let (pg, u, c) = req_f64_page(&[val]);
            pfile.extend_from_slice(&pg);
            cols.push(ColOut {
                pt: PhysicalType::Double,
                path: vec!["bbox", name],
                off,
                uncomp: u,
                comp: c,
                nvals: 1,
                min_v: Some(val.to_le_bytes().to_vec()),
                max_v: Some(val.to_le_bytes().to_vec()),
            });
        }

        let assets = ["thumb", "visual"];
        let hrefs = ["https://cdn.example/thumb.tif", *visual_href];
        let koff = pfile.len() as i64;
        let (kpg, ku, kc) = map_str_page(&[&assets], 2);
        pfile.extend_from_slice(&kpg);
        cols.push(ColOut {
            pt: PhysicalType::ByteArray,
            path: vec!["assets", "key_value", "key"],
            off: koff,
            uncomp: ku,
            comp: kc,
            nvals: 2,
            min_v: None,
            max_v: None,
        });

        let hoff = pfile.len() as i64;
        let (hpg, hu, hc) = map_str_page(&[&hrefs], 3);
        pfile.extend_from_slice(&hpg);
        cols.push(ColOut {
            pt: PhysicalType::ByteArray,
            path: vec!["assets", "key_value", "value", "href"],
            off: hoff,
            uncomp: hu,
            comp: hc,
            nvals: 2,
            min_v: None,
            max_v: None,
        });

        rg_spans.push((rg_start, pfile.len()));
        all_rg_cols.push(cols);
    }
    pfile.resize(pfile.len() + 64 * 1024, 0u8);
    let _ = opt_str_page;

    let mut fmd = CompactWriter::new();
    let mut fl = 0;
    fmd.write_i32_field(&mut fl, 1, 2);
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 11);
    let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
        let mut l = 0;
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_i32_field(&mut l, 5, kids);
        w.write_stop();
    };
    let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
        let mut l = 0;
        w.write_i32_field(&mut l, 1, pt as i32);
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_stop();
    };
    write_group(&mut fmd, "schema", Repetition::Required, 2);
    write_group(&mut fmd, "bbox", Repetition::Required, 4);
    write_leaf(&mut fmd, "xmin", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "ymin", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "xmax", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "ymax", PhysicalType::Double, Repetition::Required);
    write_group(&mut fmd, "assets", Repetition::Optional, 1);
    write_group(&mut fmd, "key_value", Repetition::Repeated, 2);
    write_leaf(&mut fmd, "key", PhysicalType::ByteArray, Repetition::Required);
    write_group(&mut fmd, "value", Repetition::Optional, 1);
    write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

    fmd.write_i64_field(&mut fl, 3, specs.len() as i64);
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
    for rg_cols in &all_rg_cols {
        let mut rl = 0;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg_cols.len());
        for c in rg_cols {
            let mut cc = 0;
            fmd.write_i64_field(&mut cc, 2, c.off);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0;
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
            if let (Some(mn), Some(mx)) = (&c.min_v, &c.max_v) {
                fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                let mut st = 0;
                fmd.write_binary_field(&mut st, 5, mx);
                fmd.write_binary_field(&mut st, 6, mn);
                fmd.write_stop();
            }
            fmd.write_stop();
            fmd.write_stop();
        }
        fmd.write_i64_field(&mut rl, 2, 128);
        fmd.write_i64_field(&mut rl, 3, 1);
        fmd.write_stop();
    }
    let geo_json = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                "bbox": overall_bbox
            }
        }
    });
    fmd.write_field_hdr(&mut fl, 5, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    let mut kl = 0;
    fmd.write_str_field(&mut kl, 1, "geo");
    fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
    fmd.write_stop();
    fmd.write_stop();

    pfile.extend_from_slice(&fmd.buf);
    pfile.extend_from_slice(&(fmd.buf.len() as u32).to_le_bytes());
    pfile.extend_from_slice(PARQUET_MAGIC);
    (pfile, rg_spans)
}

struct RichStacRow<'a> {
    id: &'a str,
    collection: &'a str,
    bbox: [f64; 4],
    datetime_ms: i64,
    cloud_cover: f64,
    platform: &'a str,
    red_href: &'a str,
    nir_href: &'a str,
}

/// Build a multi-RowGroup STAC-GeoParquet file with `STRUCT<red, nir>` assets, `TIMESTAMP(MILLIS)`,
/// `eo:cloud_cover`, `platform`, `collection`, `id`, and explicit `ColumnOrder::TypeDefinedOrder`.
fn build_rich_stac_geoparquet(
    rg_rows: &[Vec<RichStacRow<'_>>],
    pad_between_rgs: bool,
) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut pfile = Vec::from(*PARQUET_MAGIC);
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
    let mut all_rg_cols: Vec<Vec<ColOut>> = Vec::with_capacity(rg_rows.len());
    let mut rg_spans: Vec<(usize, usize)> = Vec::with_capacity(rg_rows.len());
    let mut rg_row_counts: Vec<i64> = Vec::with_capacity(rg_rows.len());
    let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut total_rows = 0i64;

    for (i, rows) in rg_rows.iter().enumerate() {
        if pad_between_rgs && i > 0 {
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
        let push_f64 = |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[f64]| {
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
        let push_str = |pfile: &mut Vec<u8>, cols: &mut Vec<ColOut>, path: Vec<&'static str>, vals: &[&str]| {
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

        push_f64(&mut pfile, &mut cols, vec!["bbox", "xmin"], &xmins);
        push_f64(&mut pfile, &mut cols, vec!["bbox", "ymin"], &ymins);
        push_f64(&mut pfile, &mut cols, vec!["bbox", "xmax"], &xmaxs);
        push_f64(&mut pfile, &mut cols, vec!["bbox", "ymax"], &ymaxs);
        push_str(&mut pfile, &mut cols, vec!["id"], &ids);
        push_str(&mut pfile, &mut cols, vec!["collection"], &colls);
        {
            let off = pfile.len() as i64;
            let (pg, u, c) = req_i64_page(&dts);
            pfile.extend_from_slice(&pg);
            let mn = *dts.iter().min().unwrap();
            let mx = *dts.iter().max().unwrap();
            cols.push(ColOut {
                pt: PhysicalType::Int64,
                path: vec!["datetime"],
                off,
                uncomp: u,
                comp: c,
                nvals: dts.len(),
                min_v: Some(mn.to_le_bytes().to_vec()),
                max_v: Some(mx.to_le_bytes().to_vec()),
                null_count: 0,
            });
        }
        push_f64(&mut pfile, &mut cols, vec!["eo:cloud_cover"], &clouds);
        push_str(&mut pfile, &mut cols, vec!["platform"], &plats);
        push_str(&mut pfile, &mut cols, vec!["assets", "red", "href"], &reds);
        push_str(&mut pfile, &mut cols, vec!["assets", "nir", "href"], &nirs);

        rg_spans.push((rg_start, pfile.len()));
        all_rg_cols.push(cols);
    }

    if pad_between_rgs {
        pfile.resize(pfile.len() + 64 * 1024, 0u8);
    }

    let mut fmd = CompactWriter::new();
    let mut fl = 0;
    fmd.write_i32_field(&mut fl, 1, 2);
    // 16 schema elements: root, bbox(4), id, collection, datetime, eo:cloud_cover, platform, assets(2 structs -> 2 leaves)
    fmd.write_field_hdr(&mut fl, 2, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 16);
    let write_group = |w: &mut CompactWriter, name: &str, rep: Repetition, kids: i32| {
        let mut l = 0;
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_i32_field(&mut l, 5, kids);
        w.write_stop();
    };
    let write_leaf = |w: &mut CompactWriter, name: &str, pt: PhysicalType, rep: Repetition| {
        let mut l = 0;
        w.write_i32_field(&mut l, 1, pt as i32);
        w.write_i32_field(&mut l, 3, rep as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_stop();
    };
    let write_ts_leaf = |w: &mut CompactWriter, name: &str| {
        let mut l = 0;
        w.write_i32_field(&mut l, 1, PhysicalType::Int64 as i32);
        w.write_i32_field(&mut l, 3, Repetition::Required as i32);
        w.write_str_field(&mut l, 4, name);
        w.write_field_hdr(&mut l, 10, CompactType::Struct);
        let mut lt = 0;
        w.write_field_hdr(&mut lt, 8, CompactType::Struct);
        let mut ts = 0;
        w.write_field_hdr(&mut ts, 1, CompactType::BoolTrue);
        w.write_field_hdr(&mut ts, 2, CompactType::Struct);
        let mut unit = 0;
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
    write_ts_leaf(&mut fmd, "datetime");
    write_leaf(&mut fmd, "eo:cloud_cover", PhysicalType::Double, Repetition::Required);
    write_leaf(&mut fmd, "platform", PhysicalType::ByteArray, Repetition::Required);
    write_group(&mut fmd, "assets", Repetition::Required, 2);
    write_group(&mut fmd, "red", Repetition::Required, 1);
    write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);
    write_group(&mut fmd, "nir", Repetition::Required, 1);
    write_leaf(&mut fmd, "href", PhysicalType::ByteArray, Repetition::Required);

    fmd.write_i64_field(&mut fl, 3, total_rows);
    fmd.write_field_hdr(&mut fl, 4, CompactType::List);
    fmd.write_list_header(CompactType::Struct, all_rg_cols.len());
    for (rg_cols, &nrows) in all_rg_cols.iter().zip(&rg_row_counts) {
        let mut rl = 0;
        fmd.write_field_hdr(&mut rl, 1, CompactType::List);
        fmd.write_list_header(CompactType::Struct, rg_cols.len());
        for c in rg_cols {
            let mut cc = 0;
            fmd.write_i64_field(&mut cc, 2, c.off);
            fmd.write_field_hdr(&mut cc, 3, CompactType::Struct);
            let mut cm = 0;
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
            if let (Some(mn), Some(mx)) = (&c.min_v, &c.max_v) {
                fmd.write_field_hdr(&mut cm, 12, CompactType::Struct);
                let mut st = 0;
                fmd.write_i64_field(&mut st, 3, c.null_count);
                fmd.write_binary_field(&mut st, 5, mx);
                fmd.write_binary_field(&mut st, 6, mn);
                fmd.write_stop();
            }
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
                "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                "bbox": overall_bbox
            }
        }
    });
    fmd.write_field_hdr(&mut fl, 5, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 1);
    let mut kl = 0;
    fmd.write_str_field(&mut kl, 1, "geo");
    fmd.write_str_field(&mut kl, 2, &geo_json.to_string());
    fmd.write_stop();

    // column_orders (field 7): 11 TypeDefinedOrder entries
    fmd.write_field_hdr(&mut fl, 7, CompactType::List);
    fmd.write_list_header(CompactType::Struct, 11);
    for _ in 0..11 {
        let mut co = 0;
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

fn mk_synthetic_scene_tif(bbox: [f64; 4], w: u32, h: u32, west_cool: bool) -> Vec<u8> {
    let pixels = (w as usize) * (h as usize);
    let mut rgba = vec![255u8; 4 * pixels];
    for r in 0..h as usize {
        for c in 0..w as usize {
            let u = c as f64 / (w.saturating_sub(1).max(1) as f64);
            let v = r as f64 / (h.saturating_sub(1).max(1) as f64);
            let wave = ((u * 8.0).sin() * (v * 6.0).cos()) * 20.0;
            let idx = (r * (w as usize) + c) * 4;
            if west_cool {
                rgba[idx] = (30.0 + 60.0 * u + wave).clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = (95.0 + 95.0 * (1.0 - v) + wave * 0.6).clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = (155.0 + 75.0 * v).clamp(0.0, 255.0) as u8;
            } else {
                rgba[idx] = (175.0 + 65.0 * u + wave * 0.5).clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = (110.0 + 80.0 * (1.0 - v) + wave * 0.8).clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = (45.0 + 40.0 * (1.0 - u)).clamp(0.0, 255.0) as u8;
            }
        }
    }
    cogzilla_server::geotiff::encode_geotiff_rgba(w, h, &rgba, bbox, 4326, false).to_vec()
}

fn run_on_large_stack<F>(f: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let handle = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(f);
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn geoparquet_http_mosaic_register_stateless_and_ssrf_e2e() {
    run_on_large_stack(geoparquet_http_mosaic_register_stateless_and_ssrf_e2e_impl());
}

async fn geoparquet_http_mosaic_register_stateless_and_ssrf_e2e_impl() {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request, StatusCode};

    let tif_scene0 = mk_synthetic_scene_tif([-100.0, -20.0, -50.0, 20.0], 64, 64, true);
    let tif_scene1 = mk_synthetic_scene_tif([-2.0, -2.0, 25.0, 44.0], 128, 128, true);
    let tif_scene2 = mk_synthetic_scene_tif([22.0, -2.0, 48.0, 44.0], 128, 128, false);
    let tif_scene3 = mk_synthetic_scene_tif([-2.0, -2.0, 48.0, 44.0], 64, 64, false);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let u0 = format!("{base}/scene0.tif");
    let u1 = format!("{base}/scene1.tif");
    let u2 = format!("{base}/scene2.tif");
    let u3 = format!("{base}/scene3.tif");
    let (pfile, spans) = build_custom_stac_geoparquet(&[
        ([-100.0, -20.0, -50.0, 20.0], &u0),
        ([-2.0, -2.0, 25.0, 44.0], &u1),
        ([22.0, -2.0, 48.0, 44.0], &u2),
        ([-2.0, -2.0, 48.0, 44.0], &u3),
    ]);
    let (ssrf_pfile, _) = build_custom_stac_geoparquet(&[
        ([-2.0, -2.0, 48.0, 44.0], "file:///etc/passwd"),
    ]);

    let rg0_span = spans[0];
    let rg3_span = spans[3];
    let rg0_reads = Arc::new(AtomicU64::new(0));
    let rg3_reads = Arc::new(AtomicU64::new(0));
    let scene0_hits = Arc::new(AtomicU64::new(0));
    let scene3_hits = Arc::new(AtomicU64::new(0));

    let mut routes = HashMap::new();
    routes.insert("/catalog.parquet".to_string(), pfile);
    routes.insert("/ssrf.parquet".to_string(), ssrf_pfile);
    routes.insert("/scene0.tif".to_string(), tif_scene0);
    routes.insert("/scene1.tif".to_string(), tif_scene1);
    routes.insert("/scene2.tif".to_string(), tif_scene2);
    routes.insert("/scene3.tif".to_string(), tif_scene3);
    let routes = Arc::new(routes);
    let r0_s = Arc::clone(&rg0_reads);
    let r3_s = Arc::clone(&rg3_reads);
    let s0_s = Arc::clone(&scene0_hits);
    let s3_s = Arc::clone(&scene3_hits);
    let routes_s = Arc::clone(&routes);

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let routes_h = Arc::clone(&routes_s);
            let r0_h = Arc::clone(&r0_s);
            let r3_h = Arc::clone(&r3_s);
            let s0_h = Arc::clone(&s0_s);
            let s3_h = Arc::clone(&s3_s);
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req_str.lines();
                    let first = lines.next().unwrap_or("");
                    let mut parts = first.split_whitespace();
                    let method_str = parts.next().unwrap_or("GET");
                    let target = parts.next().unwrap_or("/");
                    let mut range_hdr = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("range")
                        {
                            range_hdr = Some(v.trim().to_string());
                        }
                    }
                    if target == "/scene0.tif" {
                        s0_h.fetch_add(1, Ordering::Relaxed);
                    } else if target == "/scene3.tif" {
                        s3_h.fetch_add(1, Ordering::Relaxed);
                    }
                    let (hdr, body) = if let Some(blob) = routes_h.get(target) {
                        if let Some(r) = range_hdr {
                            let spec = r.strip_prefix("bytes=").unwrap_or("");
                            let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                                let t: usize = suf.parse().unwrap_or(0);
                                (blob.len().saturating_sub(t), blob.len().saturating_sub(1))
                            } else if let Some((ss, ee)) = spec.split_once('-') {
                                (
                                    ss.parse().unwrap_or(0),
                                    ee.parse::<usize>().unwrap_or(blob.len() - 1).min(blob.len() - 1),
                                )
                            } else {
                                (0, blob.len().saturating_sub(1))
                            };
                            if target == "/catalog.parquet" {
                                if s < rg0_span.1 && e >= rg0_span.0 {
                                    r0_h.fetch_add(1, Ordering::Relaxed);
                                }
                                if s < rg3_span.1 && e >= rg3_span.0 {
                                    r3_h.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            let slice = if method_str == "HEAD" {
                                Vec::new()
                            } else {
                                blob[s..=e].to_vec()
                            };
                            (
                                format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nETag: \"gp-1\"\r\n\r\n",
                                    blob.len(),
                                    e - s + 1
                                ),
                                slice,
                            )
                        } else {
                            let body = if method_str == "HEAD" {
                                Vec::new()
                            } else {
                                blob.clone()
                            };
                            (
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"gp-1\"\r\n\r\n",
                                    blob.len()
                                ),
                                body,
                            )
                        }
                    } else {
                        ("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".into(), Vec::new())
                    };
                    if sock.write_all(hdr.as_bytes()).await.is_err()
                        || (!body.is_empty() && sock.write_all(&body).await.is_err())
                    {
                        break;
                    }
                }
            });
        }
    });

    let engine = Arc::new(cogzilla_server::TileEngine::new(8 * 1024 * 1024));
    let cat_url = format!("{base}/catalog.parquet");

    let reg_body = serde_json::json!({
        "name": "s2_med",
        "geoparquet_url": cat_url,
        "assets": ["visual"]
    })
    .to_string();
    let r_reg = Box::pin(cogzilla_server::http::handle_request(
        engine.clone(),
        Request::builder()
            .method(Method::POST)
            .uri("/mosaic/register")
            .body(Full::new(Bytes::from(reg_body)))
            .unwrap(),
    ))
    .await
    .unwrap();
    assert_eq!(r_reg.status(), StatusCode::OK);
    let reg_json: Value = serde_json::from_slice(&r_reg.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(reg_json["scenes"], 4);
    assert_eq!(reg_json["bounds"], serde_json::json!([-100.0, -20.0, 48.0, 44.0]));

    let r_bounds = Box::pin(cogzilla_server::http::handle_request(
        engine.clone(),
        Request::builder()
            .uri("/mosaic/s2_med/bounds")
            .body(Full::new(Bytes::new()))
            .unwrap(),
    ))
    .await
    .unwrap();
    assert_eq!(r_bounds.status(), StatusCode::OK);

    let r_tile = Box::pin(cogzilla_server::http::handle_request(
        engine.clone(),
        Request::builder()
            .uri("/mosaic/s2_med/tiles/WebMercatorQuad/3/4/3.png")
            .body(Full::new(Bytes::new()))
            .unwrap(),
    ))
    .await
    .unwrap();
    assert_eq!(r_tile.status(), StatusCode::OK);
    let x_assets = r_tile
        .headers()
        .get("x-assets")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(x_assets.contains("scene1.tif") && x_assets.contains("scene2.tif"), "unexpected X-Assets: {x_assets}");
    assert!(!x_assets.contains("scene0.tif") && !x_assets.contains("scene3.tif"), "pruned/skipped assets leaked: {x_assets}");
    let png_bytes = r_tile.into_body().collect().await.unwrap().to_bytes();
    assert!(png_bytes.starts_with(b"\x89PNG"));
    assert_eq!(rg0_reads.load(Ordering::Relaxed), 0, "RG0 pruned by bbox stats");
    assert_eq!(rg3_reads.load(Ordering::Relaxed), 0, "RG3 skipped by Coverage early exit");
    assert_eq!(scene0_hits.load(Ordering::Relaxed), 0);
    assert_eq!(scene3_hits.load(Ordering::Relaxed), 0);

    let r_stateless = Box::pin(cogzilla_server::http::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/mosaic/tiles/WebMercatorQuad/3/4/3.png?url={cat_url}&assets=visual"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    ))
    .await
    .unwrap();
    assert_eq!(r_stateless.status(), StatusCode::OK);
    let png2 = r_stateless.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(png2, png_bytes);

    let r_ssrf = Box::pin(cogzilla_server::http::handle_request(
        engine.clone(),
        Request::builder()
            .uri(format!("/mosaic/tiles/WebMercatorQuad/3/4/3.png?url={base}/ssrf.parquet&assets=visual"))
            .body(Full::new(Bytes::new()))
            .unwrap(),
    ))
    .await
    .unwrap();
    assert_eq!(r_ssrf.status(), StatusCode::FORBIDDEN);

    if let Ok(path) = std::env::var("COGZILLA_WRITE_GEOPARQUET_PREVIEW")
        && !path.is_empty()
    {
        std::fs::write(&path, &png_bytes).unwrap();
        eprintln!("GEOPARQUET_PNG_BYTES={}", png_bytes.len());
        eprintln!("GEOPARQUET_X_ASSETS={x_assets}");
    }

    srv.abort();
}

fn mk_single_band_tif(bbox: [f64; 4], w: u32, h: u32, val: f64) -> Vec<u8> {
    let raw: Vec<u8> = std::iter::repeat_n((val as f32).to_le_bytes(), (w as usize) * (h as usize))
        .flatten()
        .collect();
    cogzilla_server::geotiff::encode_geotiff_f32(w, h, &raw, bbox, 4326, false).to_vec()
}

#[test]
fn partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e() {
    run_on_large_stack(partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e_impl());
}

async fn partitioned_mosaic_full_route_parity_multi_asset_and_cql2_e2e_impl() {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::{Method, Request, StatusCode};

    let tif_may_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 100.0);
    let tif_may_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 100.0);
    let tif_cloudy_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 200.0);
    let tif_cloudy_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 32, 32, 200.0);
    // Clear June scene: red=20.0, nir=60.0 -> (nir-red)/(nir+red) = +0.5, ndvi(b1=red,b2=nir) = -0.5
    let tif_clear_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 20.0);
    let tif_clear_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 60.0);
    let tif_clear2_red = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 20.0);
    let tif_clear2_nir = mk_single_band_tif([-8.0, -8.0, 8.0, 8.0], 64, 64, 60.0);

    let ts_may = parse_rfc3339_to_utc_ns("2024-05-10T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun1 = parse_rfc3339_to_utc_ns("2024-06-10T12:00:00Z").unwrap().0 / 1_000_000;
    let ts_jun2 = parse_rfc3339_to_utc_ns("2024-06-15T12:00:00Z").unwrap().0 / 1_000_000;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");

    let (part_may, _) = build_rich_stac_geoparquet(
        &[vec![RichStacRow {
            id: "may_item",
            collection: "s2",
            bbox: [-8.0, -8.0, 8.0, 8.0],
            datetime_ms: ts_may as i64,
            cloud_cover: 2.0,
            platform: "sentinel-2b",
            red_href: &format!("{base}/may_red.tif"),
            nir_href: &format!("{base}/may_nir.tif"),
        }]],
        false,
    );
    let (part_jun, jun_spans) = build_rich_stac_geoparquet(
        &[
            vec![RichStacRow {
                id: "jun_cloudy",
                collection: "s2",
                bbox: [-8.0, -8.0, 8.0, 8.0],
                datetime_ms: ts_jun1 as i64,
                cloud_cover: 60.0,
                platform: "sentinel-2b",
                red_href: &format!("{base}/cloudy_red.tif"),
                nir_href: &format!("{base}/cloudy_nir.tif"),
            }],
            vec![
                RichStacRow {
                    id: "jun_clear_1",
                    collection: "s2",
                    bbox: [-8.0, -8.0, 8.0, 8.0],
                    datetime_ms: ts_jun2 as i64,
                    cloud_cover: 5.0,
                    platform: "sentinel-2b",
                    red_href: &format!("{base}/clear_red.tif"),
                    nir_href: &format!("{base}/clear_nir.tif"),
                },
                RichStacRow {
                    id: "jun_clear_2",
                    collection: "s2",
                    bbox: [-8.0, -8.0, 8.0, 8.0],
                    datetime_ms: ts_jun2 as i64,
                    cloud_cover: 9.0,
                    platform: "sentinel-2b",
                    red_href: &format!("{base}/clear2_red.tif"),
                    nir_href: &format!("{base}/clear2_nir.tif"),
                },
            ],
        ],
        true,
    );

    let manifest = serde_json::json!({
        "assets": ["red", "nir"],
        "partitions": [
            {
                "uri": "part_may.parquet",
                "bbox": [-8.0, -8.0, 8.0, 8.0],
                "datetime": "2024-05-01T00:00:00Z/2024-05-31T23:59:59Z",
                "collection": "s2",
                "properties_bounds": { "eo:cloud_cover": { "min": 0.0, "max": 5.0 } },
                "num_rows": 1
            },
            {
                "uri": "part_jun.parquet",
                "bbox": [-8.0, -8.0, 8.0, 8.0],
                "datetime": "2024-06-01T00:00:00Z/2024-06-30T23:59:59Z",
                "collection": "s2",
                "properties_bounds": { "eo:cloud_cover": { "min": 5.0, "max": 60.0 } },
                "num_rows": 3
            }
        ]
    })
    .to_string()
    .into_bytes();

    let may_hits = Arc::new(AtomicU64::new(0));
    let cloudy_rg_hits = Arc::new(AtomicU64::new(0));
    let mut routes = HashMap::new();
    routes.insert("/manifest.json".to_string(), manifest);
    routes.insert("/part_may.parquet".to_string(), part_may);
    routes.insert("/part_jun.parquet".to_string(), part_jun.clone());
    routes.insert("/may_red.tif".to_string(), tif_may_red);
    routes.insert("/may_nir.tif".to_string(), tif_may_nir);
    routes.insert("/cloudy_red.tif".to_string(), tif_cloudy_red);
    routes.insert("/cloudy_nir.tif".to_string(), tif_cloudy_nir);
    routes.insert("/clear_red.tif".to_string(), tif_clear_red);
    routes.insert("/clear_nir.tif".to_string(), tif_clear_nir);
    routes.insert("/clear2_red.tif".to_string(), tif_clear2_red);
    routes.insert("/clear2_nir.tif".to_string(), tif_clear2_nir);
    let routes = Arc::new(routes);
    let may_h = Arc::clone(&may_hits);
    let crg_h = Arc::clone(&cloudy_rg_hits);
    let rg0_span = jun_spans[0];
    let jun_footer_start = part_jun.len() - 4096;

    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let routes_h = Arc::clone(&routes);
            let may_c = Arc::clone(&may_h);
            let crg_c = Arc::clone(&crg_h);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = sock.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let mut lines = req_str.lines();
                    let first = lines.next().unwrap_or("");
                    let target = first.split_whitespace().nth(1).unwrap_or("/");
                    let mut range_hdr = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("range")
                        {
                            range_hdr = Some(v.trim().to_string());
                        }
                    }
                    if target == "/part_may.parquet" {
                        may_c.fetch_add(1, Ordering::Relaxed);
                    }
                    let Some(blob) = routes_h.get(target) else {
                        let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n").await;
                        continue;
                    };
                    let (hdr, body) = if let Some(r) = range_hdr {
                        let spec = r.strip_prefix("bytes=").unwrap();
                        let (s, e) = if let Some(suf) = spec.strip_prefix('-') {
                            let t: usize = suf.parse().unwrap();
                            (blob.len().saturating_sub(t), blob.len() - 1)
                        } else {
                            let (ss, ee) = spec.split_once('-').unwrap();
                            (ss.parse().unwrap(), ee.parse::<usize>().unwrap().min(blob.len() - 1))
                        };
                        if target == "/part_jun.parquet" && s < jun_footer_start && s < rg0_span.1 && e >= rg0_span.0 {
                            crg_c.fetch_add(1, Ordering::Relaxed);
                        }
                        (
                            format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\n\r\n",
                                blob.len(),
                                e - s + 1
                            ),
                            blob[s..=e].to_vec(),
                        )
                    } else {
                        (
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", blob.len()),
                            blob.clone(),
                        )
                    };
                    if sock.write_all(hdr.as_bytes()).await.is_err()
                        || sock.write_all(&body).await.is_err()
                    {
                        break;
                    }
                }
            });
        }
    });

    let engine = Arc::new(cogzilla_server::engine::TileEngine::new(16 * 1024 * 1024));
    let reg_body = serde_json::json!({
        "name": "part_s2",
        "geoparquet_url": format!("{base}/manifest.json"),
    })
    .to_string();
    let r_reg = Box::pin(cogzilla_server::http::handle_request(
        engine.clone(),
        Request::builder()
            .method(Method::POST)
            .uri("/mosaic/register")
            .body(Full::new(Bytes::from(reg_body)))
            .unwrap(),
    ))
    .await
    .unwrap();
    assert_eq!(r_reg.status(), StatusCode::OK);

    let filter_qs = "assets=red&assets=nir&datetime=2024-06-01/2024-06-30&filter=eo:cloud_cover%20%3C%3D%2015";
    let get_req = |uri: String| {
        let eng = engine.clone();
        async move {
            let resp = Box::pin(cogzilla_server::http::handle_request(
                eng,
                Request::builder()
                    .method(Method::GET)
                    .uri(uri)
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            ))
            .await
            .unwrap();
            let st = resp.status();
            let hdrs = resp.headers().clone();
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            (st, hdrs, body)
        }
    };
    let post_req = |uri: String, body_json: Value| {
        let eng = engine.clone();
        async move {
            let resp = Box::pin(cogzilla_server::http::handle_request(
                eng,
                Request::builder()
                    .method(Method::POST)
                    .uri(uri)
                    .body(Full::new(Bytes::from(body_json.to_string())))
                    .unwrap(),
            ))
            .await
            .unwrap();
            let st = resp.status();
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            (st, body)
        }
    };

    // Metadata, TileJSON, WMTS, map.html, assets
    let (st, _, body) = get_req("/mosaic/part_s2/info".into()).await;
    assert_eq!(st, StatusCode::OK);
    let info: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["backend"], "geoparquet-manifest");
    assert_eq!(info["partitions"], 2);

    let (st, _, body) = get_req("/mosaic/part_s2/info.geojson".into()).await;
    assert_eq!(st, StatusCode::OK);
    let ig: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(ig["type"], "Feature");

    let (st, _, body) = get_req(format!("/mosaic/part_s2/assets?{filter_qs}")).await;
    assert_eq!(st, StatusCode::OK);
    let alist: Value = serde_json::from_slice(&body).unwrap();
    let a_str = alist.to_string();
    assert!(a_str.contains("clear_red.tif") && a_str.contains("clear_nir.tif"), "{a_str}");
    assert!(!a_str.contains("may_") && !a_str.contains("cloudy_"), "pruned assets leaked: {a_str}");

    let (st, _, body) = get_req(format!("/mosaic/part_s2/tilejson.json?{filter_qs}&expression=ndvi")).await;
    assert_eq!(st, StatusCode::OK);
    let tj: Value = serde_json::from_slice(&body).unwrap();
    assert!(tj["tiles"][0].as_str().unwrap().contains("/mosaic/part_s2/tiles/WebMercatorQuad/"));

    let (st, _, body) = get_req(format!("/mosaic/part_s2/WMTSCapabilities.xml?{filter_qs}")).await;
    assert_eq!(st, StatusCode::OK);
    assert!(String::from_utf8_lossy(&body).contains("<Capabilities"));

    let (st, _, _) = get_req(format!("/mosaic/part_s2/map.html?{filter_qs}")).await;
    assert_eq!(st, StatusCode::OK);

    // Tiles: WebMercatorQuad PNG + NPY (both preset `ndvi` and named `(nir-red)/(nir+red)`),
    // non-WebMercator WorldCRS84Quad PNG, medoid multi-asset, and out-of-bounds empty PNG
    let (st, hdrs, png) = get_req(format!(
        "/mosaic/part_s2/tiles/WebMercatorQuad/5/16/16.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(png.starts_with(b"\x89PNG"));
    let xa = hdrs.get("x-assets").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(xa.contains("clear_red.tif") && xa.contains("clear_nir.tif"), "unexpected x-assets: {xa}");

    let (st, _, png_crs84) = get_req(format!(
        "/mosaic/part_s2/tiles/WorldCRS84Quad/3/8/4.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(png_crs84.starts_with(b"\x89PNG"));

    let (st, _, png_medoid) = get_req(format!(
        "/mosaic/part_s2/tiles/WebMercatorQuad/5/16/16.png?{filter_qs}&expression=(nir-red)/(nir%2Bred)&pixel_selection=medoid&colormap_name=viridis&rescale=-1,1"
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(png_medoid.starts_with(b"\x89PNG"));

    let (st, _, oob_png) = get_req("/mosaic/part_s2/tiles/WebMercatorQuad/10/0/0.png".into()).await;
    assert_eq!(st, StatusCode::OK);
    assert!(oob_png.starts_with(b"\x89PNG"));

    // Point, POST points, POST profile with multi-asset `?expression=ndvi`
    let (st, _, pt_body) = get_req(format!("/mosaic/part_s2/point/0,0?{filter_qs}&expression=ndvi")).await;
    assert_eq!(st, StatusCode::OK);
    let pt_json: Value = serde_json::from_slice(&pt_body).unwrap();
    let pt_val = pt_json["assets"][0]["values"][0].as_f64().unwrap();
    assert!((pt_val - (-0.5)).abs() < 1e-4, "expected ndvi(20,60)=-0.5, got {pt_val}");

    let (st, pts_body) = post_req(
        format!("/mosaic/part_s2/points?{filter_qs}&expression=ndvi"),
        serde_json::json!({ "coordinates": [[0.0, 0.0], [1.0, 1.0]] }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "POST /points failed: {}", String::from_utf8_lossy(&pts_body));
    let pts_json: Value = serde_json::from_slice(&pts_body).unwrap();
    assert!((pts_json["values"][0][0].as_f64().unwrap() - (-0.5)).abs() < 1e-4);

    let (st, prof_body) = post_req(
        format!("/mosaic/part_s2/profile?{filter_qs}&expression=(nir-red)/(nir%2Bred)&samples=4"),
        serde_json::json!({ "type": "LineString", "coordinates": [[-1.0, 0.0], [1.0, 0.0]] }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "POST /profile failed: {}", String::from_utf8_lossy(&prof_body));
    let prof_json: Value = serde_json::from_slice(&prof_body).unwrap();
    assert!((prof_json["values"][0][0].as_f64().unwrap() - 0.5).abs() < 1e-4);

    // BBox, Feature, GET statistics, POST statistics
    let (st, _, bbox_png) = get_req(format!(
        "/mosaic/part_s2/bbox/-2,-2,2,2/32x32.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"
    ))
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(bbox_png.starts_with(b"\x89PNG"));

    let poly = serde_json::json!({
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0]]]
        },
        "properties": {}
    });
    let (st, feat_png) = post_req(
        format!("/mosaic/part_s2/feature/32x32.png?{filter_qs}&expression=ndvi&colormap_name=viridis&rescale=-1,1"),
        poly.clone(),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(feat_png.starts_with(b"\x89PNG"));

    let (st, _, stats_get_body) = get_req(format!(
        "/mosaic/part_s2/statistics?{filter_qs}&expression=ndvi&max_size=64"
    ))
    .await;
    assert_eq!(st, StatusCode::OK, "GET /statistics failed: {}", String::from_utf8_lossy(&stats_get_body));
    let stats_get: Value = serde_json::from_slice(&stats_get_body).unwrap();
    let mean_get = stats_get["b1"]["mean"].as_f64().unwrap();
    assert!((mean_get - (-0.5)).abs() < 1e-4, "expected mean -0.5, got {mean_get}");

    let (st, stats_post_body) = post_req(
        format!("/mosaic/part_s2/statistics?{filter_qs}&expression=(nir-red)/(nir%2Bred)&max_size=64"),
        poly,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "POST /statistics failed: {}", String::from_utf8_lossy(&stats_post_body));
    let stats_post: Value = serde_json::from_slice(&stats_post_body).unwrap();
    let mean_post = stats_post["properties"]["statistics"]["b1"]["mean"].as_f64().unwrap();
    assert!((mean_post - 0.5).abs() < 1e-4, "expected mean 0.5, got {mean_post}");

    // Verify May partition and cloudy June RowGroup were completely pruned!
    assert_eq!(may_hits.load(Ordering::Relaxed), 0, "May partition must be pruned across all HTTP routes");
    assert_eq!(cloudy_rg_hits.load(Ordering::Relaxed), 0, "Cloudy June RG0 must be pruned by CQL2 ColumnStats");

    srv.abort();
}
