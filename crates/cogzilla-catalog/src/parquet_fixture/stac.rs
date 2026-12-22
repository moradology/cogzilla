//! Multi-row-group STAC-GeoParquet fixtures.

use parqour::{CompressionCodec, PhysicalType, Repetition};

use super::{
    FixtureColumnOrders, FixtureSchema, FixtureValues, LevelEncoder, ParquetFixtureBuilder,
    encode_rle_bits, union_bbox,
};

/// One scene of [`build_stac_fixture`].
#[derive(Debug, Clone)]
pub struct StacFixtureRow<'a> {
    pub id: &'a str,
    pub collection: &'a str,
    pub bbox: [f64; 4],
    pub datetime_ms: Option<i64>,
    pub cloud_cover: Option<f64>,
    pub platform: Option<&'a str>,
    pub red_href: &'a str,
    pub nir_href: &'a str,
}

/// Physical layout of [`build_stac_fixture`].
#[derive(Debug, Clone, Copy)]
pub struct StacFixtureLayout<'a> {
    pub codec: CompressionCodec,
    /// Write `datetime`, `eo:cloud_cover` and `platform` as `OPTIONAL`; otherwise every row must
    /// set them.
    pub nullable: bool,
    /// Annotate string leaves as UTF-8 instead of leaving bare `BYTE_ARRAY`s.
    pub utf8: bool,
    /// Put 64 KiB between row groups and before the footer, so reads cannot be coalesced.
    pub pad: bool,
    /// `null_count` statistic of `datetime` per row group, where it should not be the real one.
    pub datetime_null_counts: &'a [Option<i64>],
}

/// GeoParquet 1.1 `geo` metadata for a WKB polygon column in CRS84.
#[must_use]
pub fn stac_geo_json(bbox: [f64; 4]) -> String {
    serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Polygon"],
                "crs": { "id": { "authority": "OGC", "code": "CRS84" }, "name": "WGS 84 (CRS84)" },
                "bbox": bbox
            }
        }
    })
    .to_string()
}

/// Build a STAC-GeoParquet file with `STRUCT<red, nir>` assets, `TIMESTAMP(MILLIS)` datetimes,
/// exact v2 statistics and `ColumnOrder::TypeDefinedOrder`.
///
/// Returns `(file_bytes, row_group_byte_spans)`.
#[must_use]
pub fn build_stac_fixture(
    row_groups: &[Vec<StacFixtureRow<'_>>],
    layout: StacFixtureLayout<'_>,
) -> (Vec<u8>, Vec<(usize, usize)>) {
    const PAD: usize = 64 * 1024;
    let codec = layout.codec;
    let levels = layout.nullable.then_some(encode_rle_bits as LevelEncoder);
    let mut fb = ParquetFixtureBuilder::new();
    for (i, rows) in row_groups.iter().enumerate() {
        if layout.pad && i > 0 {
            fb.pad(PAD);
        }
        let start = fb.len();
        let mut cols = Vec::new();
        let boxes: Vec<_> = rows.iter().map(|r| r.bbox).collect();
        fb.push_bbox_columns(&mut cols, codec, &boxes);
        let ids = FixtureValues::strs(rows.iter().map(|r| r.id));
        fb.push_column(&mut cols, codec, &["id"], &ids, None);
        let collections = FixtureValues::strs(rows.iter().map(|r| r.collection));
        fb.push_column(&mut cols, codec, &["collection"], &collections, None);
        let datetimes = FixtureValues::I64(rows.iter().map(|r| r.datetime_ms).collect());
        let chunk = fb.push_column(&mut cols, codec, &["datetime"], &datetimes, levels);
        if let Some(&null_count) = layout.datetime_null_counts.get(i) {
            chunk.null_count = null_count;
        }
        let clouds = FixtureValues::F64(rows.iter().map(|r| r.cloud_cover).collect());
        fb.push_column(&mut cols, codec, &["eo:cloud_cover"], &clouds, levels);
        let platforms = FixtureValues::opt_strs(rows.iter().map(|r| r.platform));
        fb.push_column(&mut cols, codec, &["platform"], &platforms, levels);
        let reds = FixtureValues::strs(rows.iter().map(|r| r.red_href));
        fb.push_column(&mut cols, codec, &["assets", "red", "href"], &reds, None);
        let nirs = FixtureValues::strs(rows.iter().map(|r| r.nir_href));
        fb.push_column(&mut cols, codec, &["assets", "nir", "href"], &nirs, None);
        fb.push_row_group(start, rows.len() as i64, 256, cols);
    }
    if layout.pad {
        fb.pad(PAD);
    }

    let required = Repetition::Required;
    let maybe = if layout.nullable {
        Repetition::Optional
    } else {
        required
    };
    let string = |name, rep| {
        if layout.utf8 {
            FixtureSchema::utf8_leaf(name, rep)
        } else {
            FixtureSchema::leaf(name, PhysicalType::ByteArray, rep)
        }
    };
    let double = |name| FixtureSchema::leaf(name, PhysicalType::Double, required);
    fb.set_schema(vec![
        FixtureSchema::group("schema", required, 7),
        FixtureSchema::group("bbox", required, 4),
        double("xmin"),
        double("ymin"),
        double("xmax"),
        double("ymax"),
        string("id", required),
        string("collection", required),
        FixtureSchema::Leaf {
            name: "datetime".into(),
            pt: PhysicalType::Int64,
            rep: maybe,
            timestamp_millis: true,
        },
        FixtureSchema::leaf("eo:cloud_cover", PhysicalType::Double, maybe),
        string("platform", maybe),
        FixtureSchema::group("assets", required, 2),
        FixtureSchema::group("red", required, 1),
        string("href", required),
        FixtureSchema::group("nir", required, 1),
        string("href", required),
    ]);
    fb.add_kv(
        "geo",
        stac_geo_json(union_bbox(row_groups.iter().flatten().map(|r| r.bbox))),
    );
    fb.set_column_orders(FixtureColumnOrders::TypeDefined(11));
    fb.finish()
}
