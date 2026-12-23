pub(super) use crate::parquet_fixture::StacFixtureRow;
use crate::parquet_fixture::{
    FixtureChunk, FixtureColumnOrders, FixtureSchema, ParquetFixtureBuilder, StacFixtureLayout,
    build_stac_fixture, stac_geo_json, union_bbox,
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

pub fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut fb = ParquetFixtureBuilder::new();
    for (i, (bb, visual_href)) in specs.iter().enumerate() {
        if i > 0 {
            fb.pad(64 * 1024);
        }
        let rg_start = fb.len();
        let mut cols = Vec::new();
        fb.push_bbox_columns(&mut cols, CompressionCodec::Zstd, &[*bb]);
        let hrefs = ["https://cdn.example/thumb.tif", *visual_href];
        for (path, entries, max_def) in [
            (&["assets", "key_value", "key"][..], ["thumb", "visual"], 2),
            (&["assets", "key_value", "value", "href"], hrefs, 3),
        ] {
            let (page, uncomp, comp) = map_str_page(&[&entries], max_def);
            cols.push(FixtureChunk {
                pt: PhysicalType::ByteArray,
                path: path.iter().map(|s| (*s).to_string()).collect(),
                codec: CompressionCodec::Zstd,
                encoding: Encoding::Plain,
                offset: fb.write_page_bytes(&page),
                uncomp,
                comp,
                num_values: 2,
                min_value: None,
                max_value: None,
                null_count: None,
            });
        }
        cols.iter_mut().for_each(|c| c.null_count = None);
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
    fb.add_kv("geo", stac_geo_json(union_bbox(specs.iter().map(|s| s.0))));
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(6));
    fb.finish()
}

/// Build a multi-RowGroup STAC-GeoParquet file with `STRUCT<red, nir>` assets, `TIMESTAMP(MILLIS)`,
/// `eo:cloud_cover`, `platform`, `collection`, `id`, and explicit `ColumnOrder::TypeDefinedOrder`.
pub fn build_rich_stac_geoparquet(
    rg_rows: &[Vec<StacFixtureRow<'_>>],
    pad_between_rgs: bool,
) -> (Vec<u8>, Vec<(usize, usize)>) {
    build_rich_stac_geoparquet_with_datetime_null_counts(rg_rows, pad_between_rgs, &[])
}

/// [`build_rich_stac_geoparquet`], overriding the `datetime` column's `null_count` statistic per
/// row group (`dt_null_counts[i]`; missing entries default to `Some(0)`).
pub fn build_rich_stac_geoparquet_with_datetime_null_counts(
    rg_rows: &[Vec<StacFixtureRow<'_>>],
    pad: bool,
    datetime_null_counts: &[Option<i64>],
) -> (Vec<u8>, Vec<(usize, usize)>) {
    build_stac_fixture(
        rg_rows,
        StacFixtureLayout {
            codec: CompressionCodec::Zstd,
            nullable: false,
            utf8: true,
            pad,
            datetime_null_counts,
        },
    )
}
