use super::*;
use cogzilla_raster::flatbuffers::{FbBuilder, FbField as TableField};

fn finish_fb_with_table<F>(build: F) -> Vec<u8>
where
    F: FnOnce(&mut FbBuilder) -> usize,
{
    let mut r = FbBuilder::new();
    let root = build(&mut r);
    r.finish(root)
}

/// Input polygon feature tuple for [`build_polygon_fgb`]: `(bbox, rings, properties)`.
pub type PolygonFgbFeature = ([f64; 4], Vec<Vec<[f64; 2]>>, BTreeMap<String, ZoneValue>);

/// Encode a size-prefixed FlatGeobuf file with Polygon / MultiPolygon features, typed columns,
/// optional CRS EPSG/WKT, and optional packed Hilbert R-tree spatial index (`index_node_size > 0`).
pub fn build_polygon_fgb(
    features: &[PolygonFgbFeature],
    columns: &[(&str, ColumnType)],
    epsg: Option<i32>,
    wkt: Option<&str>,
    index_node_size: u16,
) -> Vec<u8> {
    let mut encoded_feats: Vec<([f64; 4], Vec<u8>)> = Vec::with_capacity(features.len());
    let mut global_env = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];

    for (bbox, rings, props) in features {
        for k in 0..2 {
            global_env[k] = global_env[k].min(bbox[k]);
            global_env[k + 2] = global_env[k + 2].max(bbox[k + 2]);
        }
        let mut prop_bytes = Vec::new();
        for (c_idx, (cname, ctype)) in columns.iter().enumerate() {
            if let Some(val) = props.get(*cname) {
                prop_bytes.extend_from_slice(&(c_idx as u16).to_le_bytes());
                match (ctype, val) {
                    (ColumnType::Int, ZoneValue::Int(v)) => {
                        prop_bytes.extend_from_slice(&(*v as i32).to_le_bytes());
                    }
                    (ColumnType::Long, ZoneValue::Int(v)) => {
                        prop_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    (ColumnType::Double, ZoneValue::Float(v)) => {
                        prop_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    (ColumnType::String, ZoneValue::String(s)) => {
                        prop_bytes.extend_from_slice(&(s.len() as u32).to_le_bytes());
                        prop_bytes.extend_from_slice(s.as_bytes());
                    }
                    _ => {}
                }
            }
        }
        let mut xy = Vec::new();
        let mut ends = Vec::new();
        let mut running = 0u32;
        for r in rings {
            for &[x, y] in r {
                xy.push(x);
                xy.push(y);
            }
            running += r.len() as u32;
            ends.push(running);
        }
        let f_buf = finish_fb_with_table(|r| {
            let ends_off = (rings.len() > 1).then(|| r.push_u32_vec(&ends));
            let xy_off = r.push_f64_vec(&xy);
            let mut gfields = Vec::new();
            if let Some(eo) = ends_off {
                gfields.push((0, TableField::Offset(eo)));
            }
            gfields.push((1, TableField::Offset(xy_off)));
            gfields.push((6, TableField::U8(GeometryType::Polygon as u8)));
            let geom_tbl = r.push_table(8, &gfields);
            let prop_off = (!prop_bytes.is_empty()).then(|| r.push_bytes(&prop_bytes));
            let mut ffields = vec![(0, TableField::Offset(geom_tbl))];
            if let Some(po) = prop_off {
                ffields.push((1, TableField::Offset(po)));
            }
            r.push_table(3, &ffields)
        });
        let mut prefixed = Vec::with_capacity(4 + f_buf.len());
        prefixed.extend_from_slice(&(f_buf.len() as u32).to_le_bytes());
        prefixed.extend_from_slice(&f_buf);
        encoded_feats.push((*bbox, prefixed));
    }

    // Build Header FlatBuffer
    let hdr_buf = finish_fb_with_table(|r| {
        let name_off = r.push_str("zones");
        let env_off = (!features.is_empty()).then(|| r.push_f64_vec(&global_env));
        let mut col_offs = Vec::with_capacity(columns.len());
        for &(cname, ctype) in columns {
            let cn = r.push_str(cname);
            let ct = r.push_table(
                2,
                &[
                    (0, TableField::Offset(cn)),
                    (1, TableField::U8(ctype as u8)),
                ],
            );
            col_offs.push(ct);
        }
        let cols_vec = r.push_offset_vec(&col_offs);
        let crs_tbl = if epsg.is_some() || wkt.is_some() {
            let org_off = epsg.map(|_| r.push_str("EPSG"));
            let wkt_off = wkt.map(|w| r.push_str(w));
            let mut cf = Vec::new();
            if let Some(oo) = org_off {
                cf.push((0, TableField::Offset(oo)));
            }
            if let Some(code) = epsg {
                cf.push((1, TableField::I32(code)));
            }
            if let Some(wo) = wkt_off {
                cf.push((4, TableField::Offset(wo)));
            }
            Some(r.push_table(6, &cf))
        } else {
            None
        };
        let mut hf = vec![
            (0, TableField::Offset(name_off)),
            (2, TableField::U8(GeometryType::Polygon as u8)),
            (7, TableField::Offset(cols_vec)),
            (8, TableField::U64(features.len() as u64)),
            (9, TableField::U16(index_node_size)),
        ];
        if let Some(eo) = env_off {
            hf.push((1, TableField::Offset(eo)));
        }
        if let Some(ct) = crs_tbl {
            hf.push((10, TableField::Offset(ct)));
        }
        r.push_table(11, &hf)
    });

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC_FGB_V3);
    out.push(0x01);
    out.extend_from_slice(&(hdr_buf.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_buf);

    if index_node_size > 0 && !encoded_feats.is_empty() {
        let Ok(levels) = packed_rtree_level_bounds(encoded_feats.len() as u64, index_node_size)
        else {
            unreachable!("test tree size fits in u64");
        };
        let b = usize::from(index_node_size.max(2));
        let Some(&(leaf_start, total_nodes_u64)) = levels.last() else {
            unreachable!("packed_rtree_level_bounds is non-empty for non-empty features");
        };
        let total_nodes = total_nodes_u64 as usize;
        let mut nodes: Vec<([f64; 4], u64)> = vec![([0.0; 4], 0); total_nodes];
        let mut rel_off = 0u64;
        for (i, (bbox, bytes)) in encoded_feats.iter().enumerate() {
            nodes[leaf_start as usize + i] = (*bbox, rel_off);
            rel_off += bytes.len() as u64;
        }
        for lvl in (0..levels.len() - 1).rev() {
            let (ps, pe) = levels[lvl];
            let (cs, ce) = levels[lvl + 1];
            for k in 0..(pe - ps) as usize {
                let c0 = (cs as usize) + k * b;
                let c1 = ((cs as usize) + (k + 1) * b).min(ce as usize);
                let mut pb = [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ];
                for child in &nodes[c0..c1] {
                    pb[0] = pb[0].min(child.0[0]);
                    pb[1] = pb[1].min(child.0[1]);
                    pb[2] = pb[2].max(child.0[2]);
                    pb[3] = pb[3].max(child.0[3]);
                }
                nodes[ps as usize + k] = (pb, c0 as u64);
            }
        }
        for (bbox, off) in nodes {
            for v in bbox {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&off.to_le_bytes());
        }
    }

    for (_, fbytes) in encoded_feats {
        out.extend_from_slice(&fbytes);
    }
    out
}
