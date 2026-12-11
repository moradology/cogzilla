use crate::parquet_fixture::{
    FixtureChunk, FixtureColumnOrders, FixtureSchema, ParquetFixtureBuilder,
};
use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};

pub(super) fn wrap_v1(num_values: usize, raw: &[u8], comp: &[u8]) -> (Vec<u8>, usize, usize) {
    crate::parquet_fixture::writer::wrap_data_page_v1(raw.len(), comp, num_values, Encoding::Plain)
}

fn wrap_zstd_v1(num_values: usize, raw: &[u8]) -> (Vec<u8>, usize, usize) {
    let comp = cogzilla_codec::compress_zstd(raw, 3)
        .unwrap_or_else(|e| panic!("zstd fixture compression failed: {e}"));
    wrap_v1(num_values, raw, &comp)
}

pub(super) fn req_f64_page(vals: &[f64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    wrap_zstd_v1(vals.len(), &raw)
}

pub(super) fn req_i64_page(vals: &[i64]) -> (Vec<u8>, usize, usize) {
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    wrap_zstd_v1(vals.len(), &raw)
}

pub(super) fn req_str_page(vals: &[&str]) -> (Vec<u8>, usize, usize) {
    let mut raw = Vec::new();
    for s in vals {
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
    }
    wrap_zstd_v1(vals.len(), &raw)
}

fn map_str_page(entries: &[&[&str]], max_def: u16) -> (Vec<u8>, usize, usize) {
    let mut reps = Vec::new();
    let mut raw_vals = Vec::new();
    for row_items in entries {
        for (ei, s) in row_items.iter().enumerate() {
            reps.push(if ei == 0 { 0u8 } else { 1u8 });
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
    wrap_zstd_v1(reps.len(), &raw)
}

fn stac_geo_json(overall_bbox: [f64; 4]) -> String {
    serde_json::json!({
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
    })
    .to_string()
}

#[allow(clippy::too_many_arguments)]
fn push_zstd_chunk(
    fb: &mut ParquetFixtureBuilder,
    cols: &mut Vec<FixtureChunk>,
    pt: PhysicalType,
    path: &[&str],
    page: (Vec<u8>, usize, usize),
    num_values: usize,
    min_value: Option<Vec<u8>>,
    max_value: Option<Vec<u8>>,
    null_count: Option<i64>,
) {
    let offset = fb.write_page_bytes(&page.0);
    cols.push(FixtureChunk {
        pt,
        path: path.iter().map(|s| (*s).to_string()).collect(),
        codec: CompressionCodec::Zstd,
        encoding: Encoding::Plain,
        offset,
        uncomp: page.1,
        comp: page.2,
        num_values,
        min_value,
        max_value,
        null_count,
    });
}

pub fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut fb = ParquetFixtureBuilder::new();
    let mut overall_bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    for (i, (bb, visual_href)) in specs.iter().enumerate() {
        overall_bbox[0] = overall_bbox[0].min(bb[0]);
        overall_bbox[1] = overall_bbox[1].min(bb[1]);
        overall_bbox[2] = overall_bbox[2].max(bb[2]);
        overall_bbox[3] = overall_bbox[3].max(bb[3]);
        if i > 0 {
            fb.pad(64 * 1024);
        }
        let rg_start = fb.len();
        let mut cols = Vec::new();
        for (name, val) in [
            ("xmin", bb[0]),
            ("ymin", bb[1]),
            ("xmax", bb[2]),
            ("ymax", bb[3]),
        ] {
            let b = val.to_le_bytes().to_vec();
            push_zstd_chunk(
                &mut fb,
                &mut cols,
                PhysicalType::Double,
                &["bbox", name],
                req_f64_page(&[val]),
                1,
                Some(b.clone()),
                Some(b),
                None,
            );
        }
        let assets = ["thumb", "visual"];
        let hrefs = ["https://cdn.example/thumb.tif", *visual_href];
        push_zstd_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::ByteArray,
            &["assets", "key_value", "key"],
            map_str_page(&[&assets], 2),
            2,
            None,
            None,
            None,
        );
        push_zstd_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::ByteArray,
            &["assets", "key_value", "value", "href"],
            map_str_page(&[&hrefs], 3),
            2,
            None,
            None,
            None,
        );
        fb.push_row_group(rg_start, 1, 128, cols);
    }
    fb.pad(64 * 1024);
    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 2),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::group("assets", Repetition::Optional, 1),
        FixtureSchema::group("key_value", Repetition::Repeated, 2),
        FixtureSchema::leaf("key", PhysicalType::ByteArray, Repetition::Required),
        FixtureSchema::group("value", Repetition::Optional, 1),
        FixtureSchema::leaf("href", PhysicalType::ByteArray, Repetition::Required),
    ]);
    fb.add_kv("geo", stac_geo_json(overall_bbox));
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(6));
    fb.finish()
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
    build_rich_stac_geoparquet_with_datetime_null_counts(rg_rows, pad_between_rgs, &[])
}

/// [`build_rich_stac_geoparquet`], overriding the `datetime` column's `null_count` statistic per
/// row group (`dt_null_counts[i]`; missing entries default to `Some(0)`).
pub fn build_rich_stac_geoparquet_with_datetime_null_counts(
    rg_rows: &[Vec<RichStacRow<'_>>],
    pad_between_rgs: bool,
    dt_null_counts: &[Option<i64>],
) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut fb = ParquetFixtureBuilder::new();
    let mut overall_bbox = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    for (i, rows) in rg_rows.iter().enumerate() {
        if pad_between_rgs && i > 0 {
            fb.pad(64 * 1024);
        }
        let rg_start = fb.len();
        let n = rows.len();
        let (mut xmins, mut ymins, mut xmaxs, mut ymaxs) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let (mut ids, mut colls, mut dts, mut clouds, mut plats, mut reds, mut nirs) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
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
        let push_f64 = |fb: &mut ParquetFixtureBuilder,
                        cols: &mut Vec<FixtureChunk>,
                        path: &[&str],
                        vals: &[f64]| {
            let mn = vals
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .to_le_bytes()
                .to_vec();
            let mx = vals
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .to_le_bytes()
                .to_vec();
            push_zstd_chunk(
                fb,
                cols,
                PhysicalType::Double,
                path,
                req_f64_page(vals),
                vals.len(),
                Some(mn),
                Some(mx),
                Some(0),
            );
        };
        let push_str = |fb: &mut ParquetFixtureBuilder,
                        cols: &mut Vec<FixtureChunk>,
                        path: &[&str],
                        vals: &[&str]| {
            let mn = vals.iter().min().map(|s| s.as_bytes().to_vec());
            let mx = vals.iter().max().map(|s| s.as_bytes().to_vec());
            push_zstd_chunk(
                fb,
                cols,
                PhysicalType::ByteArray,
                path,
                req_str_page(vals),
                vals.len(),
                mn,
                mx,
                Some(0),
            );
        };

        push_f64(&mut fb, &mut cols, &["bbox", "xmin"], &xmins);
        push_f64(&mut fb, &mut cols, &["bbox", "ymin"], &ymins);
        push_f64(&mut fb, &mut cols, &["bbox", "xmax"], &xmaxs);
        push_f64(&mut fb, &mut cols, &["bbox", "ymax"], &ymaxs);
        push_str(&mut fb, &mut cols, &["id"], &ids);
        push_str(&mut fb, &mut cols, &["collection"], &colls);
        push_zstd_chunk(
            &mut fb,
            &mut cols,
            PhysicalType::Int64,
            &["datetime"],
            req_i64_page(&dts),
            dts.len(),
            dts.iter().min().map(|v| v.to_le_bytes().to_vec()),
            dts.iter().max().map(|v| v.to_le_bytes().to_vec()),
            dt_null_counts.get(i).copied().unwrap_or(Some(0)),
        );
        push_f64(&mut fb, &mut cols, &["eo:cloud_cover"], &clouds);
        push_str(&mut fb, &mut cols, &["platform"], &plats);
        push_str(&mut fb, &mut cols, &["assets", "red", "href"], &reds);
        push_str(&mut fb, &mut cols, &["assets", "nir", "href"], &nirs);

        fb.push_row_group(rg_start, n as i64, 256, cols);
    }

    if pad_between_rgs {
        fb.pad(64 * 1024);
    }
    fb.set_schema(vec![
        FixtureSchema::group("schema", Repetition::Required, 7),
        FixtureSchema::group("bbox", Repetition::Required, 4),
        FixtureSchema::leaf("xmin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymin", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("xmax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::leaf("ymax", PhysicalType::Double, Repetition::Required),
        FixtureSchema::utf8_leaf("id", Repetition::Required),
        FixtureSchema::utf8_leaf("collection", Repetition::Required),
        FixtureSchema::timestamp_millis("datetime"),
        FixtureSchema::leaf("eo:cloud_cover", PhysicalType::Double, Repetition::Required),
        FixtureSchema::utf8_leaf("platform", Repetition::Required),
        FixtureSchema::group("assets", Repetition::Required, 2),
        FixtureSchema::group("red", Repetition::Required, 1),
        FixtureSchema::utf8_leaf("href", Repetition::Required),
        FixtureSchema::group("nir", Repetition::Required, 1),
        FixtureSchema::utf8_leaf("href", Repetition::Required),
    ]);
    fb.add_kv("geo", stac_geo_json(overall_bbox));
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(11));
    fb.finish()
}
