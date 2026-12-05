use cogzilla_parquet::fixture::{Chunk, ColumnOrders, Fixture, Node, StatsOverride};
use cogzilla_parquet::writer::WriteColumnData;
use cogzilla_parquet::{CompressionCodec, LogicalType, PhysicalType, Repetition, TimeUnit};

pub fn build_custom_stac_geoparquet(specs: &[([f64; 4], &str)]) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut fixture = Fixture::new(vec![Node::bbox(), Node::assets_map()]);
    fixture.codec = CompressionCodec::Zstd;
    fixture.padding_between = 64 * 1024;
    fixture.padding_before_footer = 64 * 1024;
    fixture.column_orders = ColumnOrders::Omit;

    for (bb, visual_href) in specs {
        overall_bbox[0] = overall_bbox[0].min(bb[0]);
        overall_bbox[1] = overall_bbox[1].min(bb[1]);
        overall_bbox[2] = overall_bbox[2].max(bb[2]);
        overall_bbox[3] = overall_bbox[3].max(bb[3]);

        let mut chunks = Vec::with_capacity(6);
        for (ch, &val) in Chunk::bbox_chunks(&[*bb]).into_iter().zip(bb.iter()) {
            let b = val.to_le_bytes().to_vec();
            chunks.push(ch.with_stats(StatsOverride::V2 {
                min: Some(b.clone()),
                max: Some(b),
                null_count: None,
                nan_count: Some(0),
            }));
        }
        chunks.push(Chunk::map_strings(&[["thumb", "visual"]]));
        chunks.push(Chunk::map_strings(&[[
            "https://cdn.example/thumb.tif",
            *visual_href,
        ]]));
        fixture.push_row_group(1, chunks);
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
    fixture.metadata.insert("geo".into(), geo_json.to_string());
    fixture
        .finish()
        .unwrap_or_else(|e| panic!("build_custom_stac_geoparquet failed: {e}"))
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
    let mut overall_bbox = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut fixture = Fixture::new(vec![
        Node::bbox(),
        Node::leaf("id", Repetition::Required, PhysicalType::ByteArray),
        Node::leaf("collection", Repetition::Required, PhysicalType::ByteArray),
        Node::leaf("datetime", Repetition::Required, PhysicalType::Int64).logical(
            LogicalType::Timestamp {
                is_adjusted_to_utc: true,
                unit: TimeUnit::Millis,
            },
        ),
        Node::leaf("eo:cloud_cover", Repetition::Required, PhysicalType::Double),
        Node::leaf("platform", Repetition::Required, PhysicalType::ByteArray),
        Node::assets_struct(&["red", "nir"]),
    ]);
    fixture.codec = CompressionCodec::Zstd;
    if pad_between_rgs {
        fixture.padding_between = 64 * 1024;
        fixture.padding_before_footer = 64 * 1024;
    }

    for rows in rg_rows {
        let mut boxes = Vec::with_capacity(rows.len());
        let mut ids = Vec::with_capacity(rows.len());
        let mut colls = Vec::with_capacity(rows.len());
        let mut dts = Vec::with_capacity(rows.len());
        let mut clouds = Vec::with_capacity(rows.len());
        let mut plats = Vec::with_capacity(rows.len());
        let mut reds = Vec::with_capacity(rows.len());
        let mut nirs = Vec::with_capacity(rows.len());

        for r in rows {
            overall_bbox[0] = overall_bbox[0].min(r.bbox[0]);
            overall_bbox[1] = overall_bbox[1].min(r.bbox[1]);
            overall_bbox[2] = overall_bbox[2].max(r.bbox[2]);
            overall_bbox[3] = overall_bbox[3].max(r.bbox[3]);
            boxes.push(r.bbox);
            ids.push(Some(r.id.to_string()));
            colls.push(Some(r.collection.to_string()));
            dts.push(Some(r.datetime_ms));
            clouds.push(Some(r.cloud_cover));
            plats.push(Some(r.platform.to_string()));
            reds.push(Some(r.red_href.to_string()));
            nirs.push(Some(r.nir_href.to_string()));
        }

        let mut chunks = Vec::with_capacity(11);
        chunks.extend(Chunk::bbox_chunks(&boxes));
        chunks.push(Chunk::plain(WriteColumnData::Utf8(ids)));
        chunks.push(Chunk::plain(WriteColumnData::Utf8(colls)));
        chunks.push(Chunk::plain(WriteColumnData::Int64(dts)));
        chunks.push(Chunk::plain(WriteColumnData::Float64(clouds)));
        chunks.push(Chunk::plain(WriteColumnData::Utf8(plats)));
        chunks.push(Chunk::plain(WriteColumnData::Utf8(reds)));
        chunks.push(Chunk::plain(WriteColumnData::Utf8(nirs)));
        if rows.is_empty() {
            chunks = chunks
                .into_iter()
                .map(|c| c.with_stats(StatsOverride::None))
                .collect();
        }
        fixture.push_row_group(rows.len(), chunks);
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
    fixture.metadata.insert("geo".into(), geo_json.to_string());
    fixture
        .finish()
        .unwrap_or_else(|e| panic!("build_rich_stac_geoparquet failed: {e}"))
}
