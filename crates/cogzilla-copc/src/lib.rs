#![forbid(unsafe_code)]

//! Pure-Rust, IO-free Cloud-Optimized Point Cloud (`COPC v1.0`, `.copc.laz`) parser,
//! octree hierarchy traversal planner, LAZ 1.4 PDRF 6/7/8 chunk decoder, and
//! halo-padded raster splatting / IDW void-fill crate.

pub mod header;
pub mod laz;
pub mod octree;
pub mod splat;
pub mod writer;

use thiserror::Error;

pub use header::{
    COPC_HIERARCHY_RECORD_ID, COPC_INFO_RECORD_ID, COPC_INFO_VLR_SIZE, COPC_USER_ID,
    CopcHeaderMetadata, CopcInfo, EVLR_HEADER_SIZE, LAS_HEADER_SIZE, LASZIP_RECORD_ID,
    LASZIP_USER_ID, LasHeader, OGC_WKT_RECORD_ID, OGC_WKT_USER_ID, PrefixParseResult,
    SPECULATIVE_OPEN_BYTES, VLR_HEADER_SIZE, VlrHeader,
};
pub use laz::{CopcPoint, decode_copc_chunk, parse_laz_vlr};
pub use ::laz::LazVlr;
pub use octree::{
    ChunkRef, HierarchyEntry, HierarchyPageRef, OctreePlan, OctreeState, VoxelKey,
    parse_hierarchy_page, select_octree_depth,
};
pub use splat::{
    ClassMask, CopcMode, ReturnFilter, SplatGridSpec, SplatOptions, idw_fill_in_place,
    sample_point_value, splat_points_to_band, splat_points_to_f32,
};
pub use writer::{CopcBuilder, RawCopcPoint};

/// Errors produced when parsing, validating, decoding, or building a `.copc.laz` file.
#[derive(Debug, Error)]
pub enum CopcError {
    #[error("invalid LAS/COPC header: {0}")]
    InvalidHeader(String),
    #[error("unsupported LAS/COPC format: {0}")]
    UnsupportedFormat(String),
    #[error("invalid VLR/EVLR table: {0}")]
    InvalidVlr(String),
    #[error("invalid COPC octree hierarchy: {0}")]
    InvalidHierarchy(String),
    #[error("LAZ decompression error: {0}")]
    LazDecode(String),
    #[error("unsupported or invalid WKT CRS: {0}")]
    UnsupportedCrs(String),
    #[error("COPC {kind} cap exceeded ({actual} > {limit})")]
    SizeCapExceeded {
        kind: &'static str,
        limit: u64,
        actual: u64,
    },
}

#[cfg(test)]
mod tests {
    use cogzilla_proj::CrsModel;

    use super::*;
    use crate::header::parse_copc_prefix;
    use crate::octree::plan_octree_traversal;

    const USGS_FTUS_WKT: &str = r#"COMPD_CS["NAD83(2011) / UTM zone 10N + NAVD88 height (ftUS)",PROJCS["NAD83(2011) / UTM zone 10N",GEOGCS["NAD83(2011)",DATUM["NAD83_National_Spatial_Reference_System_2011",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-123],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],AUTHORITY["EPSG","6339"]],VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],UNIT["US survey foot",0.3048006096012192,AUTHORITY["EPSG","9003"]],AXIS["Gravity-related height",UP],AUTHORITY["EPSG","6360"]]]"#;

    fn meta_prefix_cutoff(blob: &[u8]) -> usize {
        let hdr = LasHeader::parse(blob).unwrap();
        hdr.offset_to_point_data as usize
    }

    #[test]
    fn roundtrips_pdrf_6_7_8_inline_and_evlr_with_foot_to_metre_z() {
        for (pdrf, in_evlr) in [(6u8, false), (7u8, false), (8u8, true)] {
            let mut b = CopcBuilder::new([500_000.0, 4_900_000.0, 100.0], 64.0, 8.0)
                .with_pdrf(pdrf)
                .with_wkt(USGS_FTUS_WKT)
                .with_root_in_evlr(in_evlr);

            let mut pts = Vec::new();
            let mut pt0 = RawCopcPoint::new(499_980.0, 4_899_980.0, 100.0, 2, 1200);
            pt0.return_number = 2;
            pt0.number_of_returns = 2;
            pts.push(pt0);

            let mut pt1 = RawCopcPoint::new(500_010.0, 4_900_010.0, 150.0, 5, 3400);
            pt1.return_number = 1;
            pt1.number_of_returns = 2;
            pts.push(pt1);

            b.add_chunk(VoxelKey::ROOT, pts);
            let blob = b.build().unwrap();

            let prefix_len = if in_evlr {
                // Simulate a 128 KiB speculative prefix that stopped before the trailing EVLR.
                meta_prefix_cutoff(&blob)
            } else {
                blob.len().min(SPECULATIVE_OPEN_BYTES as usize)
            };
            let res = parse_copc_prefix(&blob[..prefix_len]).unwrap();
            let PrefixParseResult::Parsed {
                meta,
                root_hier_bytes,
            } = res
            else {
                panic!("expected Parsed prefix");
            };
            assert_eq!(meta.las.point_data_format, pdrf);
            let parsed_crs = meta.parsed_crs.as_ref().unwrap();
            assert_eq!(parsed_crs.epsg, Some(6339));
            let expected_ft = 1200.0 / 3937.0;
            assert!((parsed_crs.z_unit_metres - expected_ft).abs() < 1e-12);

            let hier_bytes = if in_evlr {
                assert!(root_hier_bytes.is_none());
                let off = meta.copc_info.root_hier_offset as usize;
                let sz = meta.copc_info.root_hier_size as usize;
                blob[off..off + sz].to_vec()
            } else {
                root_hier_bytes.expect("inline root hierarchy captured in 1 RTT")
            };
            let root_entries = parse_hierarchy_page(&hier_bytes).unwrap();
            assert_eq!(root_entries.len(), 1);

            let laz_vlr = parse_laz_vlr(&meta.laz_vlr_bytes).unwrap();
            let c_off = root_entries[0].offset as usize;
            let c_len = root_entries[0].byte_size as usize;
            let decoded = decode_copc_chunk(
                &blob[c_off..c_off + c_len],
                root_entries[0].point_count as usize,
                &meta.las,
                &laz_vlr,
                parsed_crs.z_unit_metres,
            )
            .unwrap();
            assert_eq!(decoded.len(), 2);
            assert!((decoded[0].z_m - 100.0 * expected_ft).abs() < 1e-3);
            assert!((decoded[1].z_m - 150.0 * expected_ft).abs() < 1e-3);
            assert_eq!(decoded[0].classification, 2);
            assert_eq!(decoded[1].classification, 5);
            assert_eq!(decoded[0].return_number, 2);
            assert_eq!(decoded[1].return_number, 1);
        }
    }

    #[test]
    fn additive_octree_traversal_and_preflight_caps_and_chm_idw() {
        // Build a 2-level octree with child page:
        // - root (0, 0, 0, 0): ground points (class 2) at z = 10.0 m
        // - child page under (1, 0, 0, 0): vegetation points (class 5) at z = 25.0 m
        let mut b = CopcBuilder::new([500_000.0, 4_900_000.0, 15.0], 32.0, 8.0);
        let mut root_pts = Vec::new();
        // Ground returns spanning [-20..20] around center, leaving an interior gap at x=0..4, y=0..4
        for iy in -16..16 {
            for ix in -16..16 {
                if (0..3).contains(&ix) && (0..3).contains(&iy) {
                    continue; // canopy gap in ground returns -> IDW must fill!
                }
                root_pts.push(RawCopcPoint::new(
                    500_000.5 + f64::from(ix),
                    4_900_000.5 + f64::from(iy),
                    10.0,
                    2,
                    500,
                ));
            }
        }
        b.add_chunk(VoxelKey::ROOT, root_pts);

        // Child page in SW quadrant (1, 0, 0, 0): [499968..500000] x [4899968..4900000]
        // plus dense tree canopy at [-4..4] -> wait: put canopy in child (1, 1, 1, 0) NE + (1, 0, 0, 0) SW
        let mut veg_pts = Vec::new();
        for iy in -6..=6 {
            for ix in -6..=6 {
                veg_pts.push(RawCopcPoint::new(
                    500_000.5 + f64::from(ix),
                    4_900_000.5 + f64::from(iy),
                    25.0,
                    5,
                    1500,
                ));
            }
        }
        b.add_child_page(
            VoxelKey {
                level: 1,
                x: 0,
                y: 0,
                z: 0,
            },
            vec![(
                VoxelKey {
                    level: 1,
                    x: 1,
                    y: 1,
                    z: 0,
                },
                veg_pts,
            )],
        );

        let blob = b.build().unwrap();
        let PrefixParseResult::Parsed {
            meta,
            root_hier_bytes,
        } = parse_copc_prefix(&blob).unwrap()
        else {
            panic!("expected Parsed");
        };
        let root_entries = parse_hierarchy_page(&root_hier_bytes.unwrap()).unwrap();
        let mut octree = OctreeState::new(root_entries);

        let depth = select_octree_depth(meta.copc_info.spacing, 4.0, 8);
        assert_eq!(depth, 1);

        let query_bbox = [499_980.0, 4_899_980.0, 500_020.0, 4_900_020.0];
        let plan1 = plan_octree_traversal(&octree, &meta.copc_info, query_bbox, depth, 0, 0).unwrap();
        assert_eq!(plan1.pending_pages.len(), 1);

        for pg in &plan1.pending_pages {
            let off = pg.offset as usize;
            let len = pg.byte_size as usize;
            let entries = parse_hierarchy_page(&blob[off..off + len]).unwrap();
            octree.insert_child_page(pg.offset, pg.byte_size, entries);
        }

        // Pre-flight cap checks reject before decoding chunks!
        let err_pts = plan_octree_traversal(&octree, &meta.copc_info, query_bbox, depth, 50, 0)
            .unwrap_err();
        assert!(matches!(
            err_pts,
            CopcError::SizeCapExceeded { kind: "points", .. }
        ));
        let err_chk = plan_octree_traversal(&octree, &meta.copc_info, query_bbox, depth, 0, 1)
            .unwrap_err();
        assert!(matches!(
            err_chk,
            CopcError::SizeCapExceeded { kind: "chunks", .. }
        ));

        let plan2 =
            plan_octree_traversal(&octree, &meta.copc_info, query_bbox, depth, 100_000, 100)
                .unwrap();
        assert!(plan2.pending_pages.is_empty());
        assert_eq!(plan2.chunks.len(), 2); // BOTH level 0 and level 1 unioned!

        let laz_vlr = parse_laz_vlr(&meta.laz_vlr_bytes).unwrap();
        let mut decoded_chunks = Vec::new();
        for ch in &plan2.chunks {
            let off = ch.offset as usize;
            let len = ch.byte_size as usize;
            decoded_chunks.push(
                decode_copc_chunk(
                    &blob[off..off + len],
                    ch.point_count as usize,
                    &meta.las,
                    &laz_vlr,
                    1.0,
                )
                .unwrap(),
            );
        }
        let refs: Vec<&[CopcPoint]> = decoded_chunks.iter().map(|v| v.as_slice()).collect();

        // Splat 40x40 1m grid over [499980..500020] x [4899980..4900020] (includes exterior void [-20..-16])
        let crs = CrsModel::from_epsg(32610).unwrap();
        let spec = SplatGridSpec {
            width: 40,
            height: 40,
            dst_bbox: query_bbox,
            src_cull_bbox: query_bbox,
            cell_area_m2: 1.0,
        };

        // 1. DTM: ground gap at center (col=21, row=18) is filled to ~10.0m, exterior (col=0, row=0) stays NaN!
        let dtm = splat_points_to_f32(&refs, &crs, &crs, &spec, &SplatOptions::new(CopcMode::Dtm));
        assert!(dtm[0].is_nan(), "exterior void must remain NaN");
        let gap_dtm = dtm[18 * 40 + 21];
        assert!(
            gap_dtm.is_finite() && (gap_dtm - 10.0).abs() < 1e-3,
            "IDW should fill interior canopy gap, got {gap_dtm}"
        );

        // 2. CHM: at gap cell (col=21, row=18), DSM=25.0m, IDW-filled DTM=10.0m => CHM=15.0m!
        let chm = splat_points_to_f32(&refs, &crs, &crs, &spec, &SplatOptions::new(CopcMode::Chm));
        assert!(chm[0].is_nan(), "exterior void must remain NaN in CHM");
        let gap_chm = chm[18 * 40 + 21];
        assert!(
            gap_chm.is_finite() && (gap_chm - 15.0).abs() < 1e-3,
            "CHM should be 15.0m over ground gap, got {gap_chm}"
        );

        // 3. Intensity & Density
        let intensity = splat_points_to_f32(
            &refs,
            &crs,
            &crs,
            &spec,
            &SplatOptions::new(CopcMode::Intensity),
        );
        assert!((intensity[18 * 40 + 21] - 1500.0).abs() < 1e-3);

        let density = splat_points_to_f32(
            &refs,
            &crs,
            &crs,
            &spec,
            &SplatOptions::new(CopcMode::Density),
        );
        assert!(density[10 * 40 + 10] >= 1.0);
        assert!(density[0].is_nan());
    }
}

