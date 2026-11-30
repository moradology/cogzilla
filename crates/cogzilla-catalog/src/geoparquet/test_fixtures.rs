use cogzilla_parquet::compact::{CompactType, CompactWriter};
use cogzilla_parquet::{CompressionCodec, Encoding, PARQUET_MAGIC, PhysicalType, Repetition};

pub(super) fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
    cogzilla_parquet::writer::wrap_data_page_v1(raw.len(), comp, num_values, Encoding::Plain)
}

pub(super) fn req_f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

pub(super) fn req_i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let comp = cogzilla_codec::compress_zstd(&raw, 3).unwrap();
    wrap_v1(vals.len(), &raw, &comp)
}

pub(super) fn req_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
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

pub fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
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

#[derive(Debug)]
pub struct RichStacRow<'a> {
    pub id: &'a str,
    pub collection: &'a str,
    pub bbox: [f64; 4],
    pub datetime_ms: i64,
    pub cloud_cover: f64,
    pub platform: &'a str,
    pub red_href: &'a str,
    pub nir_href: &'a str,
}

/// Build a multi-RowGroup STAC-GeoParquet file with `STRUCT<red, nir>` assets, `TIMESTAMP(MILLIS)`,
/// `eo:cloud_cover`, `platform`, `collection`, `id`, and explicit `ColumnOrder::TypeDefinedOrder`.
pub fn build_rich_stac_geoparquet(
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
