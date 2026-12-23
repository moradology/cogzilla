#![allow(clippy::unwrap_used)] // test fixture code: a failure here should stop the test

use std::collections::BTreeMap;

use crate::parquet_fixture::writer::{compress_page, encode_data_page_v1};
use crate::parquet_fixture::{
    FixtureChunk, FixtureColumnOrders, FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder,
    wrap_data_page_v2, wrap_dict_page,
};
use parqour::{CompressionCodec, Encoding, PhysicalType, Repetition};

use cogzilla_zonal::zone_types::{ZoneGeometry, ZoneValue};

/// Column definition for [`build_geoparquet`].
#[derive(Debug, Clone)]
pub enum TestColKind {
    Int32 { signed: bool },
    Int64 { signed: bool },
    Double,
    Bool,
    String,
    Json,
    Uuid16,
}

impl TestColKind {
    fn physical_type(&self) -> PhysicalType {
        match self {
            Self::Int32 { .. } => PhysicalType::Int32,
            Self::Int64 { .. } => PhysicalType::Int64,
            Self::Double => PhysicalType::Double,
            Self::Bool => PhysicalType::Boolean,
            Self::String | Self::Json => PhysicalType::ByteArray,
            Self::Uuid16 => PhysicalType::FixedLenByteArray,
        }
    }
}

pub fn encode_wkb(geom: &ZoneGeometry, little: bool, srid: Option<u32>) -> Vec<u8> {
    encode_wkb_opts(geom, little, false, false, srid, false)
}

pub fn encode_wkb_opts(
    geom: &ZoneGeometry,
    little: bool,
    has_z: bool,
    has_m: bool,
    srid: Option<u32>,
    iso_z_m: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    let push_u32 = |buf: &mut Vec<u8>, v: u32| {
        if little {
            buf.extend_from_slice(&v.to_le_bytes());
        } else {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    };
    let push_f64 = |buf: &mut Vec<u8>, v: f64| {
        if little {
            buf.extend_from_slice(&v.to_le_bytes());
        } else {
            buf.extend_from_slice(&v.to_be_bytes());
        }
    };
    let write_hdr = |buf: &mut Vec<u8>, base_kind: u32, with_srid: Option<u32>| {
        buf.push(u8::from(little));
        let mut code = base_kind;
        if iso_z_m {
            if has_z && has_m {
                code += 3000;
            } else if has_z {
                code += 1000;
            } else if has_m {
                code += 2000;
            }
        } else {
            if has_z {
                code |= 0x8000_0000;
            }
            if has_m {
                code |= 0x4000_0000;
            }
        }
        if with_srid.is_some() {
            code |= 0x2000_0000;
        }
        push_u32(buf, code);
        if let Some(s) = with_srid {
            push_u32(buf, s);
        }
    };
    let push_pt = |buf: &mut Vec<u8>, [x, y]: [f64; 2]| {
        push_f64(buf, x);
        push_f64(buf, y);
        if has_z {
            push_f64(buf, 12.5);
        }
        if has_m {
            push_f64(buf, 99.0);
        }
    };

    match geom {
        ZoneGeometry::Null => {
            write_hdr(&mut out, 1, srid);
            push_pt(&mut out, [f64::NAN, f64::NAN]);
        }
        ZoneGeometry::Point(p) => {
            write_hdr(&mut out, 1, srid);
            push_pt(&mut out, *p);
        }
        ZoneGeometry::LineString(pts) => {
            write_hdr(&mut out, 2, srid);
            push_u32(&mut out, pts.len() as u32);
            for &p in pts {
                push_pt(&mut out, p);
            }
        }
        ZoneGeometry::Polygon(rings) => {
            write_hdr(&mut out, 3, srid);
            push_u32(&mut out, rings.len() as u32);
            for ring in rings {
                push_u32(&mut out, ring.len() as u32);
                for &p in ring {
                    push_pt(&mut out, p);
                }
            }
        }
        ZoneGeometry::MultiPoint(pts) => {
            write_hdr(&mut out, 4, srid);
            push_u32(&mut out, pts.len() as u32);
            for &p in pts {
                out.extend_from_slice(&encode_wkb_opts(
                    &ZoneGeometry::Point(p),
                    little,
                    has_z,
                    has_m,
                    None,
                    iso_z_m,
                ));
            }
        }
        ZoneGeometry::MultiLineString(lines) => {
            write_hdr(&mut out, 5, srid);
            push_u32(&mut out, lines.len() as u32);
            for l in lines {
                out.extend_from_slice(&encode_wkb_opts(
                    &ZoneGeometry::LineString(l.clone()),
                    little,
                    has_z,
                    has_m,
                    None,
                    iso_z_m,
                ));
            }
        }
        ZoneGeometry::MultiPolygon(polys) => {
            write_hdr(&mut out, 6, srid);
            push_u32(&mut out, polys.len() as u32);
            for p in polys {
                out.extend_from_slice(&encode_wkb_opts(
                    &ZoneGeometry::Polygon(p.clone()),
                    little,
                    has_z,
                    has_m,
                    None,
                    iso_z_m,
                ));
            }
        }
        ZoneGeometry::GeometryCollection(parts) => {
            write_hdr(&mut out, 7, srid);
            push_u32(&mut out, parts.len() as u32);
            for part in parts {
                out.extend_from_slice(&encode_wkb_opts(part, little, has_z, has_m, None, iso_z_m));
            }
        }
        other => panic!("test WKB encoder does not support {other:?}"),
    }
    out
}

/// Append `raw` as one `PLAIN` v1 page of a `REQUIRED` column without statistics.
fn push_plain_column<'c>(
    fb: &mut ParquetFixtureBuilder,
    chunks: &'c mut Vec<FixtureChunk>,
    codec: CompressionCodec,
    path: &[&str],
    pt: PhysicalType,
    raw: &[u8],
    num_values: usize,
) -> &'c mut FixtureChunk {
    let (page, uncomp, comp) =
        encode_data_page_v1(raw, num_values, Encoding::Plain, codec).unwrap();
    chunks.push(FixtureChunk {
        pt,
        path: path.iter().map(|s| (*s).to_string()).collect(),
        codec,
        encoding: Encoding::Plain,
        offset: fb.write_page_bytes(&page),
        uncomp,
        comp,
        num_values,
        min_value: None,
        max_value: None,
        null_count: None,
    });
    chunks.last_mut().unwrap()
}

/// Append `values` as a dictionary page plus one `RLE_DICTIONARY` `DataPageV2`, returning the
/// dictionary page offset.
fn push_dict_v2_column(
    fb: &mut ParquetFixtureBuilder,
    chunks: &mut Vec<FixtureChunk>,
    codec: CompressionCodec,
    name: &str,
    values: &[&[u8]],
) -> i64 {
    let n = values.len();
    let mut dict_raw = Vec::new();
    for v in values {
        dict_raw.extend_from_slice(&(v.len() as u32).to_le_bytes());
        dict_raw.extend_from_slice(v);
    }
    let dict_comp = compress_page(&dict_raw, codec).unwrap();
    let dict_page = wrap_dict_page(dict_raw.len(), &dict_comp, n, Encoding::Plain);

    // Bit-packed indices 0..n at bit_width = 8, one group of 8 values per run.
    let mut val_raw = vec![8u8];
    for start in (0..n).step_by(8) {
        val_raw.push(0x03); // (1 << 1) | 1
        val_raw.extend((start..start + 8).map(|i| if i < n { i as u8 } else { 0 }));
    }
    let val_comp = compress_page(&val_raw, codec).unwrap();
    let data_page = wrap_data_page_v2(
        n,
        0,
        n,
        Encoding::RleDictionary,
        &[],
        &val_comp,
        val_raw.len(),
        true,
    );

    let dict_offset = fb.write_page_bytes(&dict_page);
    chunks.push(FixtureChunk {
        pt: PhysicalType::ByteArray,
        path: vec![name.to_string()],
        codec,
        encoding: Encoding::RleDictionary,
        offset: fb.write_page_bytes(&data_page),
        uncomp: dict_raw.len() + val_raw.len(),
        comp: dict_page.len() + data_page.len(),
        num_values: n,
        min_value: None,
        max_value: None,
        null_count: None,
    });
    dict_offset
}

const BBOX_FIELDS: [&str; 4] = ["xmin", "ymin", "xmax", "ymax"];

#[derive(Debug)]
pub struct RowSpec {
    pub wkb: Vec<u8>,
    pub bbox: Option<[f64; 4]>,
    pub props: BTreeMap<String, ZoneValue>,
}

#[derive(Debug)]
pub struct GeoParquetBuildConfig<'a> {
    pub geom_col: &'a str,
    pub geo_json: Option<String>,
    pub include_bbox_cols: bool,
    pub codec: CompressionCodec,
    pub use_dict_v2_for_geom: bool,
    pub pad_between_row_groups: usize,
}

impl Default for GeoParquetBuildConfig<'_> {
    fn default() -> Self {
        Self {
            geom_col: "geometry",
            geo_json: None,
            include_bbox_cols: false,
            codec: CompressionCodec::Uncompressed,
            use_dict_v2_for_geom: false,
            pad_between_row_groups: 0,
        }
    }
}

/// Build a valid GeoParquet file with multiple RowGroups and optional `bbox` struct columns,
/// returning `(file_bytes, row_group_byte_ranges)`.
pub fn build_geoparquet(
    row_groups: &[Vec<RowSpec>],
    prop_cols: &[(&str, TestColKind)],
    cfg: &GeoParquetBuildConfig<'_>,
) -> (Vec<u8>, Vec<(u64, u64)>) {
    let mut builder = ParquetFixtureBuilder::new();
    let mut rg_spans: Vec<(u64, u64)> = Vec::new();

    for (rg_i, rows) in row_groups.iter().enumerate() {
        if rg_i > 0 {
            builder.pad(cfg.pad_between_row_groups);
        }
        let rg_start = builder.len() as u64;
        let n = rows.len();
        let mut chunks = Vec::new();
        let mut geom_dict_offset = None;

        // 1) geometry column
        if cfg.use_dict_v2_for_geom {
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.wkb.as_slice()).collect();
            geom_dict_offset = Some(push_dict_v2_column(
                &mut builder,
                &mut chunks,
                cfg.codec,
                cfg.geom_col,
                &refs,
            ));
        } else {
            let mut raw = Vec::new();
            for r in rows {
                raw.extend_from_slice(&(r.wkb.len() as u32).to_le_bytes());
                raw.extend_from_slice(&r.wkb);
            }
            let pt = PhysicalType::ByteArray;
            let path = &[cfg.geom_col];
            push_plain_column(&mut builder, &mut chunks, cfg.codec, path, pt, &raw, n);
        }

        // 2) optional bbox.{xmin, ymin, xmax, ymax}
        if cfg.include_bbox_cols {
            for (axis, name) in BBOX_FIELDS.into_iter().enumerate() {
                let mut raw = Vec::with_capacity(n * 8);
                let mut min_v = f64::INFINITY;
                let mut max_v = f64::NEG_INFINITY;
                for r in rows {
                    let v = r.bbox.map_or(0.0, |b| b[axis]);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let chunk = push_plain_column(
                    &mut builder,
                    &mut chunks,
                    cfg.codec,
                    &["bbox", name],
                    PhysicalType::Double,
                    &raw,
                    n,
                );
                if n > 0 {
                    chunk.min_value = Some(min_v.to_le_bytes().to_vec());
                    chunk.max_value = Some(max_v.to_le_bytes().to_vec());
                }
            }
        }

        // 3) property columns
        for (cname, kind) in prop_cols {
            let mut raw = Vec::new();
            match kind {
                TestColKind::Int32 { .. } => {
                    for r in rows {
                        let v = match r.props.get(*cname) {
                            Some(ZoneValue::Int(i)) => *i as i32,
                            Some(ZoneValue::UInt(u)) => *u as i32,
                            _ => 0,
                        };
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                TestColKind::Int64 { .. } => {
                    for r in rows {
                        let v = match r.props.get(*cname) {
                            Some(ZoneValue::Int(i)) => *i,
                            Some(ZoneValue::UInt(u)) => *u as i64,
                            _ => 0,
                        };
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                TestColKind::Double => {
                    for r in rows {
                        let v = match r.props.get(*cname) {
                            Some(ZoneValue::Float(f)) => *f,
                            _ => 0.0,
                        };
                        raw.extend_from_slice(&v.to_le_bytes());
                    }
                }
                TestColKind::Bool => {
                    let need = n.div_ceil(8);
                    raw.resize(need, 0u8);
                    for (idx, r) in rows.iter().enumerate() {
                        if matches!(r.props.get(*cname), Some(ZoneValue::Bool(true))) {
                            raw[idx / 8] |= 1 << (idx % 8);
                        }
                    }
                }
                TestColKind::String | TestColKind::Json => {
                    for r in rows {
                        let s = match r.props.get(*cname) {
                            Some(ZoneValue::String(s)) | Some(ZoneValue::Json(s)) => s.as_bytes(),
                            _ => b"",
                        };
                        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
                        raw.extend_from_slice(s);
                    }
                }
                TestColKind::Uuid16 => {
                    for r in rows {
                        if let Some(ZoneValue::String(s)) = r.props.get(*cname) {
                            let hex_only: String = s.chars().filter(|c| *c != '-').collect();
                            let mut bytes = [0u8; 16];
                            for k in 0..16 {
                                bytes[k] = u8::from_str_radix(&hex_only[k * 2..k * 2 + 2], 16)
                                    .unwrap_or(0);
                            }
                            raw.extend_from_slice(&bytes);
                        } else {
                            raw.extend_from_slice(&[0u8; 16]);
                        }
                    }
                }
            }
            let pt = kind.physical_type();
            push_plain_column(&mut builder, &mut chunks, cfg.codec, &[cname], pt, &raw, n);
        }

        rg_spans.push((rg_start, builder.len() as u64));
        let mut dict_offsets = vec![None; chunks.len()];
        dict_offsets[0] = geom_dict_offset;
        builder.push_row_group(0, n as i64, 64, chunks);
        if geom_dict_offset.is_some() {
            builder.with_last_rg_dict_offsets(dict_offsets);
        }
    }

    let root_children = (1 + usize::from(cfg.include_bbox_cols) + prop_cols.len()) as i32;
    let mut schema = vec![
        FixtureSchema::group("schema", Repetition::Required, root_children),
        FixtureSchema::leaf(cfg.geom_col, PhysicalType::ByteArray, Repetition::Required),
    ];
    if cfg.include_bbox_cols {
        schema.push(FixtureSchema::group("bbox", Repetition::Required, 4));
        for axis in BBOX_FIELDS {
            schema.push(FixtureSchema::leaf(
                axis,
                PhysicalType::Double,
                Repetition::Required,
            ));
        }
    }
    for (cname, kind) in prop_cols {
        let leaf = match *kind {
            TestColKind::Int32 { signed } => FixtureSchema::typed_leaf(
                *cname,
                PhysicalType::Int32,
                Repetition::Required,
                None,
                (!signed).then_some(13),
                FixtureLogicalType::Integer {
                    bit_width: 32,
                    is_signed: signed,
                },
            ),
            TestColKind::Int64 { signed } => FixtureSchema::typed_leaf(
                *cname,
                PhysicalType::Int64,
                Repetition::Required,
                None,
                (!signed).then_some(14),
                FixtureLogicalType::Integer {
                    bit_width: 64,
                    is_signed: signed,
                },
            ),
            TestColKind::Double => {
                FixtureSchema::leaf(*cname, PhysicalType::Double, Repetition::Required)
            }
            TestColKind::Bool => {
                FixtureSchema::leaf(*cname, PhysicalType::Boolean, Repetition::Required)
            }
            TestColKind::String => FixtureSchema::typed_leaf(
                *cname,
                PhysicalType::ByteArray,
                Repetition::Required,
                None,
                Some(0),
                FixtureLogicalType::None,
            ),
            TestColKind::Json => FixtureSchema::typed_leaf(
                *cname,
                PhysicalType::ByteArray,
                Repetition::Required,
                None,
                None,
                FixtureLogicalType::Json,
            ),
            TestColKind::Uuid16 => FixtureSchema::typed_leaf(
                *cname,
                PhysicalType::FixedLenByteArray,
                Repetition::Required,
                Some(16),
                None,
                FixtureLogicalType::Uuid,
            ),
        };
        schema.push(leaf);
    }
    builder.set_schema(schema);

    if let Some(ref geo) = cfg.geo_json {
        builder.add_kv("geo", geo);
    }
    let num_leaves = 1 + 4 * usize::from(cfg.include_bbox_cols) + prop_cols.len();
    builder.set_column_orders(FixtureColumnOrders::TypeDefined(num_leaves));
    (builder.finish().0, rg_spans)
}
