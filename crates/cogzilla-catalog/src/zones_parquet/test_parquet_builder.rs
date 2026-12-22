use std::collections::BTreeMap;

use crate::parquet_fixture::PARQUET_MAGIC;
use crate::parquet_fixture::thrift::{CompactType, CompactWriter};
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

fn compress_payload(raw: &[u8], codec: CompressionCodec) -> Vec<u8> {
    crate::parquet_fixture::writer::compress_page(raw, codec, 3)
        .unwrap_or_else(|e| panic!("test fixture compress_page failed: {e}"))
}

fn write_data_page_v1(
    raw_values: &[u8],
    num_values: usize,
    encoding: Encoding,
    codec: CompressionCodec,
) -> (Vec<u8>, usize, usize) {
    crate::parquet_fixture::writer::encode_data_page_v1(raw_values, num_values, encoding, codec)
        .unwrap_or_else(|e| panic!("test fixture encode_data_page_v1 failed: {e}"))
}

fn write_data_page_v2_uncompressed_rle_dict_bytes(
    strings: &[&[u8]],
    codec: CompressionCodec,
) -> (Vec<u8>, usize, usize, usize, usize) {
    // Build dictionary page (PLAIN) + DataPageV2 (RLE_DICTIONARY) for nullable/required BYTE_ARRAY
    let mut dict_raw = Vec::new();
    for s in strings {
        dict_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        dict_raw.extend_from_slice(s);
    }
    let dict_comp = compress_payload(&dict_raw, codec);
    let mut dhdr = CompactWriter::new();
    let mut l = 0i16;
    dhdr.write_i32_field(&mut l, 1, 2); // DICTIONARY_PAGE
    dhdr.write_i32_field(&mut l, 2, dict_raw.len() as i32);
    dhdr.write_i32_field(&mut l, 3, dict_comp.len() as i32);
    dhdr.write_field_hdr(&mut l, 7, CompactType::Struct);
    let mut dl = 0i16;
    dhdr.write_i32_field(&mut dl, 1, strings.len() as i32);
    dhdr.write_i32_field(&mut dl, 2, i32::from(Encoding::Plain));
    dhdr.write_stop();
    dhdr.write_stop();
    let mut out = dhdr.buf;
    out.extend_from_slice(&dict_comp);
    let dict_total_len = out.len();

    // DataPageV2 values: RLE_DICTIONARY bit_width=8, bit-packed indices 0..n
    let mut val_raw = Vec::new();
    val_raw.push(8u8); // bit_width = 8
    let mut i = 0usize;
    while i < strings.len() {
        let chunk = (strings.len() - i).min(8);
        // bit-packed 1 group of 8 bytes
        val_raw.push(0x03); // (1 << 1) | 1
        for k in 0..8 {
            let idx = if k < chunk { (i + k) as u8 } else { 0 };
            val_raw.push(idx);
        }
        i += chunk;
    }
    let val_comp = compress_payload(&val_raw, codec);

    let mut ph = CompactWriter::new();
    let mut pl = 0i16;
    ph.write_i32_field(&mut pl, 1, 3); // DATA_PAGE_V2
    ph.write_i32_field(&mut pl, 2, val_raw.len() as i32);
    ph.write_i32_field(&mut pl, 3, val_comp.len() as i32);
    ph.write_field_hdr(&mut pl, 8, CompactType::Struct);
    let mut v2 = 0i16;
    ph.write_i32_field(&mut v2, 1, strings.len() as i32); // num_values
    ph.write_i32_field(&mut v2, 2, 0); // num_nulls
    ph.write_i32_field(&mut v2, 3, strings.len() as i32); // num_rows
    ph.write_i32_field(&mut v2, 4, i32::from(Encoding::RleDictionary));
    ph.write_i32_field(&mut v2, 5, 0); // def_levels_byte_len
    ph.write_i32_field(&mut v2, 6, 0); // rep_levels_byte_len
    ph.write_bool_field(&mut v2, 7, true); // is_compressed
    ph.write_stop();
    ph.write_stop();
    out.extend_from_slice(&ph.buf);
    out.extend_from_slice(&val_comp);
    let total_uncomp = dict_raw.len() + val_raw.len();
    let total_comp = out.len();
    (out, dict_total_len, total_uncomp, total_comp, strings.len())
}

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
    let mut file = Vec::from(*PARQUET_MAGIC);
    type ColChunkMeta = (i64, i64, Option<i64>, i64, i64, Option<(Vec<u8>, Vec<u8>)>);
    let mut rg_metas: Vec<(Vec<ColChunkMeta>, i64)> = Vec::new();
    let mut rg_spans: Vec<(u64, u64)> = Vec::new();

    for (rg_i, rows) in row_groups.iter().enumerate() {
        if rg_i > 0 && cfg.pad_between_row_groups > 0 {
            file.resize(file.len() + cfg.pad_between_row_groups, 0u8);
        }
        let rg_start = file.len() as u64;
        let n = rows.len();
        let mut col_chunks = Vec::new();

        // 1) geometry column
        if cfg.use_dict_v2_for_geom {
            let refs: Vec<&[u8]> = rows.iter().map(|r| r.wkb.as_slice()).collect();
            let dict_off = file.len() as i64;
            let (bytes, dict_len, uncomp, comp, _) =
                write_data_page_v2_uncompressed_rle_dict_bytes(&refs, cfg.codec);
            file.extend_from_slice(&bytes);
            let data_off = dict_off + dict_len as i64;
            col_chunks.push((
                data_off,
                comp as i64,
                Some(dict_off),
                uncomp as i64,
                n as i64,
                None,
            ));
        } else {
            let mut raw = Vec::new();
            for r in rows {
                raw.extend_from_slice(&(r.wkb.len() as u32).to_le_bytes());
                raw.extend_from_slice(&r.wkb);
            }
            let off = file.len() as i64;
            let (bytes, uncomp, comp) = write_data_page_v1(&raw, n, Encoding::Plain, cfg.codec);
            file.extend_from_slice(&bytes);
            col_chunks.push((off, comp as i64, None, uncomp as i64, n as i64, None));
        }

        // 2) optional bbox.{xmin, ymin, xmax, ymax}
        if cfg.include_bbox_cols {
            for axis in 0..4 {
                let mut raw = Vec::with_capacity(n * 8);
                let mut min_v = f64::INFINITY;
                let mut max_v = f64::NEG_INFINITY;
                for r in rows {
                    let v = r.bbox.map_or(0.0, |b| b[axis]);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let off = file.len() as i64;
                let (bytes, uncomp, comp) = write_data_page_v1(&raw, n, Encoding::Plain, cfg.codec);
                file.extend_from_slice(&bytes);
                let stats = if n > 0 {
                    Some((min_v.to_le_bytes().to_vec(), max_v.to_le_bytes().to_vec()))
                } else {
                    None
                };
                col_chunks.push((off, comp as i64, None, uncomp as i64, n as i64, stats));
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
            let off = file.len() as i64;
            let (bytes, uncomp, comp) = write_data_page_v1(&raw, n, Encoding::Plain, cfg.codec);
            file.extend_from_slice(&bytes);
            col_chunks.push((off, comp as i64, None, uncomp as i64, n as i64, None));
        }

        let rg_end = file.len() as u64;
        rg_spans.push((rg_start, rg_end));
        rg_metas.push((col_chunks, n as i64));
    }

    // Build FileMetaData via ParquetFixtureBuilder
    use crate::parquet_fixture::{
        FixtureChunk, FixtureColumnOrders, FixtureLogicalType, FixtureSchema, ParquetFixtureBuilder,
    };
    let mut builder = ParquetFixtureBuilder::from_prefix(file);
    let root_children = (1 + usize::from(cfg.include_bbox_cols) + prop_cols.len()) as i32;
    let mut schema = vec![
        FixtureSchema::group("schema", Repetition::Required, root_children),
        FixtureSchema::leaf(cfg.geom_col, PhysicalType::ByteArray, Repetition::Required),
    ];
    if cfg.include_bbox_cols {
        schema.push(FixtureSchema::group("bbox", Repetition::Required, 4));
        for axis in ["xmin", "ymin", "xmax", "ymax"] {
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

    let mut leaf_specs: Vec<(Vec<String>, PhysicalType)> =
        vec![(vec![cfg.geom_col.to_string()], PhysicalType::ByteArray)];
    if cfg.include_bbox_cols {
        for axis in ["xmin", "ymin", "xmax", "ymax"] {
            leaf_specs.push((vec!["bbox".into(), axis.into()], PhysicalType::Double));
        }
    }
    for (n, k) in prop_cols {
        let pt = match k {
            TestColKind::Int32 { .. } => PhysicalType::Int32,
            TestColKind::Int64 { .. } => PhysicalType::Int64,
            TestColKind::Double => PhysicalType::Double,
            TestColKind::Bool => PhysicalType::Boolean,
            TestColKind::String | TestColKind::Json => PhysicalType::ByteArray,
            TestColKind::Uuid16 => PhysicalType::FixedLenByteArray,
        };
        leaf_specs.push((vec![(*n).to_string()], pt));
    }

    for (chunks, nrows) in &rg_metas {
        let mut fchunks = Vec::with_capacity(chunks.len());
        let mut dict_offs = Vec::with_capacity(chunks.len());
        for (ci, (data_off, comp_sz, dict_off, uncomp_sz, nvals, stats)) in
            chunks.iter().enumerate()
        {
            let (path, pt) = &leaf_specs[ci];
            dict_offs.push(*dict_off);
            fchunks.push(FixtureChunk {
                pt: *pt,
                path: path.clone(),
                codec: cfg.codec,
                encoding: if dict_off.is_some() {
                    Encoding::RleDictionary
                } else {
                    Encoding::Plain
                },
                offset: *data_off,
                uncomp: *uncomp_sz as usize,
                comp: *comp_sz as usize,
                num_values: *nvals as usize,
                min_value: stats.as_ref().map(|(mn, _)| mn.clone()),
                max_value: stats.as_ref().map(|(_, mx)| mx.clone()),
                null_count: None,
            });
        }
        builder.push_row_group(0, *nrows, 64, fchunks);
        if dict_offs.iter().any(Option::is_some) {
            builder.with_last_rg_dict_offsets(dict_offs);
        }
    }
    if let Some(ref geo) = cfg.geo_json {
        builder.add_kv("geo", geo);
    }
    builder.set_column_orders(FixtureColumnOrders::TypeDefined(leaf_specs.len()));
    (builder.finish().0, rg_spans)
}
