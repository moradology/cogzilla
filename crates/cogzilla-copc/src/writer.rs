//! Spec-compliant COPC v1.0 (`.copc.laz`) builder for unit and HTTP integration tests.

use std::io::Cursor;

use laz::record::{LayeredPointRecordCompressor, RecordCompressor};
use laz::{LazItemRecordBuilder, LazItemType, LazVlrBuilder};

use crate::CopcError;
use crate::header::{
    COPC_HIERARCHY_RECORD_ID, COPC_INFO_RECORD_ID, COPC_INFO_VLR_SIZE, COPC_USER_ID,
    EVLR_HEADER_SIZE, LAS_HEADER_SIZE, LASZIP_RECORD_ID, LASZIP_USER_ID, OGC_WKT_RECORD_ID,
    OGC_WKT_USER_ID, VLR_HEADER_SIZE,
};
use crate::octree::{HIERARCHY_ENTRY_SIZE, VoxelKey};

/// Raw unscaled point record input for [`CopcBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct RawCopcPoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub intensity: u16,
    pub return_number: u8,
    pub number_of_returns: u8,
    pub classification: u8,
    pub gps_time: f64,
    pub rgb: [u16; 3],
    pub nir: u16,
}

impl RawCopcPoint {
    pub fn new(x: f64, y: f64, z: f64, classification: u8, intensity: u16) -> Self {
        Self {
            x,
            y,
            z,
            intensity,
            return_number: 1,
            number_of_returns: 1,
            classification,
            gps_time: 100.0,
            rgb: [65535, 32768, 16384],
            nir: 40000,
        }
    }
}

/// Specification-compliant COPC v1.0 `.copc.laz` writer supporting PDRF 6/7/8,
/// multi-level octrees, child hierarchy pages, trailing EVLR root hierarchy, and WKT 2112 VLRs.
pub struct CopcBuilder {
    pdrf: u8,
    scale: [f64; 3],
    offset: [f64; 3],
    center: [f64; 3],
    halfsize: f64,
    spacing: f64,
    wkt: Option<String>,
    root_in_evlr: bool,
    chunks: Vec<(VoxelKey, Vec<RawCopcPoint>)>,
    /// Optional child pages keyed by the parent subtree VoxelKey whose entry gets `point_count = -1`.
    child_pages: Vec<(VoxelKey, Vec<(VoxelKey, Vec<RawCopcPoint>)>)>,
}

impl CopcBuilder {
    pub fn new(center: [f64; 3], halfsize: f64, spacing: f64) -> Self {
        Self {
            pdrf: 6,
            scale: [0.001, 0.001, 0.001],
            offset: [center[0], center[1], 0.0],
            center,
            halfsize,
            spacing,
            wkt: None,
            root_in_evlr: false,
            chunks: Vec::new(),
            child_pages: Vec::new(),
        }
    }

    pub fn with_pdrf(mut self, pdrf: u8) -> Self {
        self.pdrf = pdrf;
        self
    }

    pub fn with_scale_offset(mut self, scale: [f64; 3], offset: [f64; 3]) -> Self {
        self.scale = scale;
        self.offset = offset;
        self
    }

    pub fn with_wkt(mut self, wkt: impl Into<String>) -> Self {
        self.wkt = Some(wkt.into());
        self
    }

    pub fn with_root_in_evlr(mut self, in_evlr: bool) -> Self {
        self.root_in_evlr = in_evlr;
        self
    }

    pub fn add_chunk(&mut self, key: VoxelKey, points: Vec<RawCopcPoint>) {
        self.chunks.push((key, points));
    }

    pub fn add_child_page(
        &mut self,
        subtree_key: VoxelKey,
        entries: Vec<(VoxelKey, Vec<RawCopcPoint>)>,
    ) {
        self.child_pages.push((subtree_key, entries));
    }

    fn record_len(&self) -> u16 {
        match self.pdrf {
            6 => 30,
            7 => 36,
            8 => 38,
            _ => 30,
        }
    }

    fn laz_items(&self) -> Vec<laz::LazItem> {
        let mut b = LazItemRecordBuilder::new();
        b.add_item(LazItemType::Point14);
        match self.pdrf {
            7 => {
                b.add_item(LazItemType::RGB14);
            }
            8 => {
                b.add_item(LazItemType::RGBNIR14);
            }
            _ => {}
        }
        b.build()
    }

    fn encode_point(&self, pt: &RawCopcPoint, out: &mut [u8]) {
        let xi = ((pt.x - self.offset[0]) / self.scale[0]).round() as i32;
        let yi = ((pt.y - self.offset[1]) / self.scale[1]).round() as i32;
        let zi = ((pt.z - self.offset[2]) / self.scale[2]).round() as i32;
        out[0..4].copy_from_slice(&xi.to_le_bytes());
        out[4..8].copy_from_slice(&yi.to_le_bytes());
        out[8..12].copy_from_slice(&zi.to_le_bytes());
        out[12..14].copy_from_slice(&pt.intensity.to_le_bytes());
        out[14] = (pt.return_number & 0x0F) | ((pt.number_of_returns & 0x0F) << 4);
        out[15] = 0;
        out[16] = pt.classification;
        out[17] = 0;
        out[18..20].copy_from_slice(&0i16.to_le_bytes());
        out[20..22].copy_from_slice(&1u16.to_le_bytes());
        out[22..30].copy_from_slice(&pt.gps_time.to_le_bytes());
        if self.pdrf >= 7 {
            out[30..32].copy_from_slice(&pt.rgb[0].to_le_bytes());
            out[32..34].copy_from_slice(&pt.rgb[1].to_le_bytes());
            out[34..36].copy_from_slice(&pt.rgb[2].to_le_bytes());
        }
        if self.pdrf == 8 {
            out[36..38].copy_from_slice(&pt.nir.to_le_bytes());
        }
    }

    fn compress_chunk(&self, pts: &[RawCopcPoint], items: &[laz::LazItem]) -> Result<Vec<u8>, CopcError> {
        let mut comp = LayeredPointRecordCompressor::new(Cursor::new(Vec::new()));
        comp.set_fields_from(&items.to_vec())
            .map_err(|e| CopcError::LazDecode(e.to_string()))?;
        let mut rec = vec![0u8; self.record_len() as usize];
        for pt in pts {
            self.encode_point(pt, &mut rec);
            comp.compress_next(&rec)
                .map_err(|e| CopcError::LazDecode(e.to_string()))?;
        }
        comp.done()
            .map_err(|e| CopcError::LazDecode(e.to_string()))?;
        Ok(comp.into_inner().into_inner())
    }

    pub fn build(&self) -> Result<Vec<u8>, CopcError> {
        if !matches!(self.pdrf, 6..=8) {
            return Err(CopcError::UnsupportedFormat(format!(
                "CopcBuilder only supports PDRF 6, 7, 8 (got {})",
                self.pdrf
            )));
        }
        let items = self.laz_items();
        let laz_vlr = LazVlrBuilder::new(items.clone())
            .with_variable_chunk_size()
            .build();
        let mut laz_vlr_bytes = Vec::new();
        laz_vlr
            .write_to(&mut laz_vlr_bytes)
            .map_err(|e| CopcError::LazDecode(e.to_string()))?;

        let wkt_bytes: Option<Vec<u8>> = self.wkt.as_ref().map(|s| {
            let mut v = s.as_bytes().to_vec();
            v.push(0);
            v
        });

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        let mut total_points: u64 = 0;

        for (_, pts) in &self.chunks {
            for pt in pts {
                min_x = min_x.min(pt.x);
                max_x = max_x.max(pt.x);
                min_y = min_y.min(pt.y);
                max_y = max_y.max(pt.y);
                min_z = min_z.min(pt.z);
                max_z = max_z.max(pt.z);
                total_points += 1;
            }
        }
        for (_, sub) in &self.child_pages {
            for (_, pts) in sub {
                for pt in pts {
                    min_x = min_x.min(pt.x);
                    max_x = max_x.max(pt.x);
                    min_y = min_y.min(pt.y);
                    max_y = max_y.max(pt.y);
                    min_z = min_z.min(pt.z);
                    max_z = max_z.max(pt.z);
                    total_points += 1;
                }
            }
        }
        if total_points == 0 {
            min_x = self.center[0] - self.halfsize;
            max_x = self.center[0] + self.halfsize;
            min_y = self.center[1] - self.halfsize;
            max_y = self.center[1] + self.halfsize;
            min_z = self.center[2] - self.halfsize;
            max_z = self.center[2] + self.halfsize;
        }

        // Compress all root chunks and child-page chunks
        let mut root_compressed = Vec::with_capacity(self.chunks.len());
        for (key, pts) in &self.chunks {
            root_compressed.push((*key, pts.len(), self.compress_chunk(pts, &items)?));
        }

        let mut child_compressed = Vec::with_capacity(self.child_pages.len());
        for (parent_key, entries) in &self.child_pages {
            let mut sub = Vec::with_capacity(entries.len());
            for (k, pts) in entries {
                sub.push((*k, pts.len(), self.compress_chunk(pts, &items)?));
            }
            child_compressed.push((*parent_key, sub));
        }

        let root_entry_count = self.chunks.len() + self.child_pages.len();
        let root_hier_size = (root_entry_count * HIERARCHY_ENTRY_SIZE) as u64;
        let child_hier_total: u64 = child_compressed
            .iter()
            .map(|(_, sub)| (sub.len() * HIERARCHY_ENTRY_SIZE) as u64)
            .sum();

        // Standard VLRs before point data:
        // 1. ("copc", 1)
        // 2. ("laszip encoded", 22204)
        // 3. optional ("LASF_Projection", 2112)
        // 4. optional ("copc", 1000) if !root_in_evlr
        let mut num_vlrs = 2u32;
        let mut vlrs_len = (VLR_HEADER_SIZE + COPC_INFO_VLR_SIZE)
            + (VLR_HEADER_SIZE + laz_vlr_bytes.len());
        if let Some(ref w) = wkt_bytes {
            num_vlrs += 1;
            vlrs_len += VLR_HEADER_SIZE + w.len();
        }
        let root_vlr_data_offset = if self.root_in_evlr {
            None
        } else {
            num_vlrs += 1;
            let off = LAS_HEADER_SIZE + vlrs_len + VLR_HEADER_SIZE;
            vlrs_len += VLR_HEADER_SIZE + (root_hier_size as usize) + (child_hier_total as usize);
            Some(off as u64)
        };

        let offset_to_point_data = (LAS_HEADER_SIZE + vlrs_len) as u32;
        let mut point_blob = Vec::new();
        let chunk_table_reserved_offset = 0i64.to_le_bytes();
        point_blob.extend_from_slice(&chunk_table_reserved_offset);

        let point_data_base = u64::from(offset_to_point_data);
        let mut root_entries_bin = Vec::with_capacity(root_hier_size as usize);
        for (key, pt_cnt, bytes) in &root_compressed {
            let chunk_off = point_data_base + (point_blob.len() as u64);
            point_blob.extend_from_slice(bytes);
            push_hier_entry(
                &mut root_entries_bin,
                *key,
                chunk_off,
                bytes.len() as i32,
                *pt_cnt as i32,
            );
        }

        let mut child_pages_bin: Vec<(VoxelKey, Vec<u8>)> = Vec::with_capacity(child_compressed.len());
        for (parent_key, sub) in &child_compressed {
            let mut page_bin = Vec::with_capacity(sub.len() * HIERARCHY_ENTRY_SIZE);
            for (k, pt_cnt, bytes) in sub {
                let chunk_off = point_data_base + (point_blob.len() as u64);
                point_blob.extend_from_slice(bytes);
                push_hier_entry(
                    &mut page_bin,
                    *k,
                    chunk_off,
                    bytes.len() as i32,
                    *pt_cnt as i32,
                );
            }
            child_pages_bin.push((*parent_key, page_bin));
        }

        let (root_hier_offset, start_of_first_evlr, num_evlrs, child_base_offset) =
            if let Some(off) = root_vlr_data_offset {
                (off, 0u64, 0u32, off + root_hier_size)
            } else {
                let evlr_start = point_data_base + (point_blob.len() as u64);
                let root_off = evlr_start + (EVLR_HEADER_SIZE as u64);
                (root_off, evlr_start, 1u32, root_off + root_hier_size)
            };

        let mut cur_child_off = child_base_offset;
        let mut child_blob = Vec::with_capacity(child_hier_total as usize);
        for (parent_key, page_bin) in &child_pages_bin {
            let page_len = page_bin.len() as i32;
            push_hier_entry(&mut root_entries_bin, *parent_key, cur_child_off, page_len, -1);
            cur_child_off += page_bin.len() as u64;
            child_blob.extend_from_slice(page_bin);
        }

        // Assemble LAS 1.4 header
        let mut out = vec![0u8; LAS_HEADER_SIZE];
        out[0..4].copy_from_slice(b"LASF");
        out[24] = 1;
        out[25] = 4;
        out[26..38].copy_from_slice(b"cogzilla-tst");
        out[58..70].copy_from_slice(b"cogzilla-cop");
        out[94..96].copy_from_slice(&(LAS_HEADER_SIZE as u16).to_le_bytes());
        out[96..100].copy_from_slice(&offset_to_point_data.to_le_bytes());
        out[100..104].copy_from_slice(&num_vlrs.to_le_bytes());
        out[104] = self.pdrf | 0x80;
        out[105..107].copy_from_slice(&self.record_len().to_le_bytes());
        out[107..111].copy_from_slice(&(total_points.min(u64::from(u32::MAX)) as u32).to_le_bytes());
        out[131..139].copy_from_slice(&self.scale[0].to_le_bytes());
        out[139..147].copy_from_slice(&self.scale[1].to_le_bytes());
        out[147..155].copy_from_slice(&self.scale[2].to_le_bytes());
        out[155..163].copy_from_slice(&self.offset[0].to_le_bytes());
        out[163..171].copy_from_slice(&self.offset[1].to_le_bytes());
        out[171..179].copy_from_slice(&self.offset[2].to_le_bytes());
        out[179..187].copy_from_slice(&max_x.to_le_bytes());
        out[187..195].copy_from_slice(&min_x.to_le_bytes());
        out[195..203].copy_from_slice(&max_y.to_le_bytes());
        out[203..211].copy_from_slice(&min_y.to_le_bytes());
        out[211..219].copy_from_slice(&max_z.to_le_bytes());
        out[219..227].copy_from_slice(&min_z.to_le_bytes());
        out[235..243].copy_from_slice(&start_of_first_evlr.to_le_bytes());
        out[243..247].copy_from_slice(&num_evlrs.to_le_bytes());
        out[247..255].copy_from_slice(&total_points.to_le_bytes());

        // VLR 1: ("copc", 1)
        let mut info_payload = vec![0u8; COPC_INFO_VLR_SIZE];
        info_payload[0..8].copy_from_slice(&self.center[0].to_le_bytes());
        info_payload[8..16].copy_from_slice(&self.center[1].to_le_bytes());
        info_payload[16..24].copy_from_slice(&self.center[2].to_le_bytes());
        info_payload[24..32].copy_from_slice(&self.halfsize.to_le_bytes());
        info_payload[32..40].copy_from_slice(&self.spacing.to_le_bytes());
        info_payload[40..48].copy_from_slice(&root_hier_offset.to_le_bytes());
        info_payload[48..56].copy_from_slice(&root_hier_size.to_le_bytes());
        info_payload[56..64].copy_from_slice(&100.0f64.to_le_bytes());
        info_payload[64..72].copy_from_slice(&100.0f64.to_le_bytes());
        push_vlr(&mut out, COPC_USER_ID, COPC_INFO_RECORD_ID, "COPC info", &info_payload);

        // VLR 2: ("laszip encoded", 22204)
        push_vlr(&mut out, LASZIP_USER_ID, LASZIP_RECORD_ID, "laszip", &laz_vlr_bytes);

        // VLR 3: optional ("LASF_Projection", 2112)
        if let Some(ref w) = wkt_bytes {
            push_vlr(&mut out, OGC_WKT_USER_ID, OGC_WKT_RECORD_ID, "OGC WKT", w);
        }

        // VLR 4 (if inline): ("copc", 1000) containing root + child hierarchy pages
        if !self.root_in_evlr {
            let mut combined = Vec::with_capacity(root_entries_bin.len() + child_blob.len());
            combined.extend_from_slice(&root_entries_bin);
            combined.extend_from_slice(&child_blob);
            push_vlr(
                &mut out,
                COPC_USER_ID,
                COPC_HIERARCHY_RECORD_ID,
                "COPC hierarchy",
                &combined,
            );
        }

        debug_assert_eq!(out.len(), offset_to_point_data as usize);
        out.extend_from_slice(&point_blob);

        if self.root_in_evlr {
            let mut combined = Vec::with_capacity(root_entries_bin.len() + child_blob.len());
            combined.extend_from_slice(&root_entries_bin);
            combined.extend_from_slice(&child_blob);
            push_evlr(
                &mut out,
                COPC_USER_ID,
                COPC_HIERARCHY_RECORD_ID,
                "COPC hierarchy EVLR",
                &combined,
            );
        }

        Ok(out)
    }
}

fn push_hier_entry(
    out: &mut Vec<u8>,
    key: VoxelKey,
    offset: u64,
    byte_size: i32,
    point_count: i32,
) {
    out.extend_from_slice(&key.level.to_le_bytes());
    out.extend_from_slice(&key.x.to_le_bytes());
    out.extend_from_slice(&key.y.to_le_bytes());
    out.extend_from_slice(&key.z.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&byte_size.to_le_bytes());
    out.extend_from_slice(&point_count.to_le_bytes());
}

fn push_vlr(out: &mut Vec<u8>, user_id: &str, record_id: u16, desc: &str, payload: &[u8]) {
    let mut hdr = [0u8; VLR_HEADER_SIZE];
    let uid = user_id.as_bytes();
    hdr[2..2 + uid.len().min(16)].copy_from_slice(&uid[..uid.len().min(16)]);
    hdr[18..20].copy_from_slice(&record_id.to_le_bytes());
    hdr[20..22].copy_from_slice(&(payload.len() as u16).to_le_bytes());
    let db = desc.as_bytes();
    hdr[22..22 + db.len().min(32)].copy_from_slice(&db[..db.len().min(32)]);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
}

fn push_evlr(out: &mut Vec<u8>, user_id: &str, record_id: u16, desc: &str, payload: &[u8]) {
    let mut hdr = [0u8; EVLR_HEADER_SIZE];
    let uid = user_id.as_bytes();
    hdr[2..2 + uid.len().min(16)].copy_from_slice(&uid[..uid.len().min(16)]);
    hdr[18..20].copy_from_slice(&record_id.to_le_bytes());
    hdr[20..28].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    let db = desc.as_bytes();
    hdr[28..28 + db.len().min(32)].copy_from_slice(&db[..db.len().min(32)]);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(payload);
}
