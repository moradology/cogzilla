//! COPC v1.0 octree hierarchy page parser (`record_id = 1000`), voxel math,
//! zoom-matched depth selector, and `0..=d` additive union traversal planner.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::CopcError;
use crate::header::CopcInfo;

pub const HIERARCHY_ENTRY_SIZE: usize = 32;
pub const MAX_OCTREE_DEPTH: u8 = 24;
pub const MAX_HIERARCHY_PAGE_BYTES: usize = 32 * 1024 * 1024;

/// 3D COPC voxel key `(level, x, y, z)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct VoxelKey {
    pub level: i32,
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl VoxelKey {
    pub const ROOT: Self = Self {
        level: 0,
        x: 0,
        y: 0,
        z: 0,
    };

    /// 2D voxel footprint `[min_x, min_y, max_x, max_y]` in source CRS coordinates.
    #[inline]
    pub fn bounds_xy(&self, center_x: f64, center_y: f64, halfsize: f64) -> Option<[f64; 4]> {
        if self.level < 0 || self.level > i32::from(MAX_OCTREE_DEPTH) {
            return None;
        }
        let denom = (1u64 << (self.level as u32)) as f64;
        let size_d = (2.0 * halfsize) / denom;
        let min_x = center_x - halfsize + f64::from(self.x) * size_d;
        let min_y = center_y - halfsize + f64::from(self.y) * size_d;
        Some([min_x, min_y, min_x + size_d, min_y + size_d])
    }

    /// 3D voxel bounds `[min_x, min_y, min_z, max_x, max_y, max_z]` in source CRS coordinates.
    #[inline]
    pub fn bounds_xyz(
        &self,
        center_x: f64,
        center_y: f64,
        center_z: f64,
        halfsize: f64,
    ) -> Option<[f64; 6]> {
        if self.level < 0 || self.level > i32::from(MAX_OCTREE_DEPTH) {
            return None;
        }
        let denom = (1u64 << (self.level as u32)) as f64;
        let size_d = (2.0 * halfsize) / denom;
        let min_x = center_x - halfsize + f64::from(self.x) * size_d;
        let min_y = center_y - halfsize + f64::from(self.y) * size_d;
        let min_z = center_z - halfsize + f64::from(self.z) * size_d;
        Some([
            min_x,
            min_y,
            min_z,
            min_x + size_d,
            min_y + size_d,
            min_z + size_d,
        ])
    }
}

/// 32-byte COPC octree hierarchy entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HierarchyEntry {
    pub key: VoxelKey,
    pub offset: u64,
    pub byte_size: i32,
    pub point_count: i32,
}

/// Parse a raw COPC octree hierarchy page (multiple of 32 bytes).
pub fn parse_hierarchy_page(bytes: &[u8]) -> Result<Vec<HierarchyEntry>, CopcError> {
    if bytes.len() > MAX_HIERARCHY_PAGE_BYTES {
        return Err(CopcError::SizeCapExceeded {
            kind: "hierarchy_page_bytes",
            limit: MAX_HIERARCHY_PAGE_BYTES as u64,
            actual: bytes.len() as u64,
        });
    }
    if !bytes.len().is_multiple_of(HIERARCHY_ENTRY_SIZE) {
        return Err(CopcError::InvalidHierarchy(format!(
            "hierarchy page byte length {} is not a multiple of {HIERARCHY_ENTRY_SIZE}",
            bytes.len()
        )));
    }
    let mut entries = Vec::with_capacity(bytes.len() / HIERARCHY_ENTRY_SIZE);
    for chunk in bytes.chunks_exact(HIERARCHY_ENTRY_SIZE) {
        let level = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let x = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let y = i32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let z = i32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let offset = u64::from_le_bytes([
            chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
        ]);
        let byte_size = i32::from_le_bytes([chunk[24], chunk[25], chunk[26], chunk[27]]);
        let point_count = i32::from_le_bytes([chunk[28], chunk[29], chunk[30], chunk[31]]);
        if level < 0 || level > i32::from(MAX_OCTREE_DEPTH) {
            return Err(CopcError::InvalidHierarchy(format!(
                "invalid voxel level {level} in hierarchy entry"
            )));
        }
        if byte_size < 0 {
            return Err(CopcError::InvalidHierarchy(format!(
                "negative byte_size {byte_size} for voxel ({level}, {x}, {y}, {z})"
            )));
        }
        if point_count < -1 {
            return Err(CopcError::InvalidHierarchy(format!(
                "invalid point_count {point_count} for voxel ({level}, {x}, {y}, {z})"
            )));
        }
        entries.push(HierarchyEntry {
            key: VoxelKey { level, x, y, z },
            offset,
            byte_size,
            point_count,
        });
    }
    Ok(entries)
}

/// Select the target COPC octree depth `d = max(0, ceil(log2(root_spacing / target_gsd)))`,
/// clamped to `max_depth` (and [`MAX_OCTREE_DEPTH`]).
#[inline]
pub fn select_octree_depth(root_spacing: f64, target_gsd: f64, max_depth: u8) -> u8 {
    if !root_spacing.is_finite()
        || root_spacing <= 0.0
        || !target_gsd.is_finite()
        || target_gsd <= 0.0
    {
        return 0;
    }
    let ratio = root_spacing / target_gsd;
    if ratio <= 1.0 {
        return 0;
    }
    let d = ratio.log2().ceil().max(0.0);
    let capped = max_depth.min(MAX_OCTREE_DEPTH);
    if d >= f64::from(capped) {
        capped
    } else {
        d as u8
    }
}

/// Reference to a child hierarchy page that still needs to be fetched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HierarchyPageRef {
    pub key: VoxelKey,
    pub offset: u64,
    pub byte_size: u64,
}

/// Reference to a LAZ-compressed voxel point chunk to fetch & decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkRef {
    pub key: VoxelKey,
    pub offset: u64,
    pub byte_size: u64,
    pub point_count: u64,
}

/// Result of planning an octree `0..=target_depth` traversal over a 2D spatial footprint.
#[derive(Debug, Clone)]
pub struct OctreePlan {
    pub chunks: Vec<ChunkRef>,
    pub pending_pages: Vec<HierarchyPageRef>,
    pub total_points: u64,
    pub total_chunks: u64,
}

/// Loaded octree hierarchy pages ready for zero-allocation or incremental traversal.
#[derive(Debug, Clone)]
pub struct OctreeState {
    pub root_page: Vec<HierarchyEntry>,
    pub child_pages: HashMap<(u64, u64), Vec<HierarchyEntry>>,
}

impl OctreeState {
    pub fn new(root_page: Vec<HierarchyEntry>) -> Self {
        Self {
            root_page,
            child_pages: HashMap::new(),
        }
    }

    pub fn insert_child_page(&mut self, offset: u64, byte_size: u64, entries: Vec<HierarchyEntry>) {
        self.child_pages.insert((offset, byte_size), entries);
    }

    /// Maximum octree depth visible across currently loaded pages.
    pub fn loaded_max_depth(&self) -> u8 {
        let mut max_l = 0i32;
        for e in &self.root_page {
            max_l = max_l.max(e.key.level);
        }
        for page in self.child_pages.values() {
            for e in page {
                max_l = max_l.max(e.key.level);
            }
        }
        max_l.clamp(0, i32::from(MAX_OCTREE_DEPTH)) as u8
    }
}

#[inline]
fn bboxes_overlap_2d(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1]
}

/// Traverse all loaded COPC hierarchy pages across `0..=target_depth`, collecting:
/// - `chunks`: every intersecting LAZ chunk (`point_count > 0`) at levels `0..=target_depth`,
/// - `pending_pages`: any intersecting child hierarchy page (`point_count == -1`) at levels
///   `0..=target_depth` that is not yet in `state.child_pages`.
///
/// Pre-flight DoS bounds (`max_points`, `max_chunks`; `0` = unlimited) are enforced before
/// returning chunks so oversized low-zoom/dense requests fail fast (`400`) without fetching
/// any LAZ chunk bytes.
pub fn plan_octree_traversal(
    state: &OctreeState,
    info: &CopcInfo,
    query_bbox_xy: [f64; 4],
    target_depth: u8,
    max_points: u64,
    max_chunks: u64,
) -> Result<OctreePlan, CopcError> {
    let max_level = i32::from(target_depth.min(MAX_OCTREE_DEPTH));
    let mut chunks = Vec::new();
    let mut pending_pages = Vec::new();
    let mut seen_chunks: HashSet<(u64, u64)> = HashSet::new();
    let mut seen_pages: HashSet<(u64, u64)> = HashSet::new();
    let mut total_points: u64 = 0;
    let mut total_chunks: u64 = 0;

    // Breadth-first queue of pages to scan: start with root page.
    let mut page_queue: Vec<&[HierarchyEntry]> = vec![&state.root_page];
    let mut q_idx = 0usize;

    while q_idx < page_queue.len() {
        let entries = page_queue[q_idx];
        q_idx += 1;
        for &entry in entries {
            if entry.key.level > max_level {
                continue;
            }
            let Some(vbounds) = entry.key.bounds_xy(info.center_x, info.center_y, info.halfsize)
            else {
                continue;
            };
            if !bboxes_overlap_2d(vbounds, query_bbox_xy) {
                continue;
            }
            if entry.point_count == -1 {
                if entry.byte_size <= 0 {
                    continue;
                }
                let page_id = (entry.offset, entry.byte_size as u64);
                if !seen_pages.insert(page_id) {
                    continue;
                }
                if let Some(child_entries) = state.child_pages.get(&page_id) {
                    page_queue.push(child_entries.as_slice());
                } else {
                    pending_pages.push(HierarchyPageRef {
                        key: entry.key,
                        offset: entry.offset,
                        byte_size: entry.byte_size as u64,
                    });
                }
            } else if entry.point_count > 0 && entry.byte_size > 0 {
                let chunk_id = (entry.offset, entry.byte_size as u64);
                if !seen_chunks.insert(chunk_id) {
                    continue;
                }
                let pc = entry.point_count as u64;
                total_points = total_points.saturating_add(pc);
                total_chunks = total_chunks.saturating_add(1);
                if max_points > 0 && total_points > max_points {
                    return Err(CopcError::SizeCapExceeded {
                        kind: "points",
                        limit: max_points,
                        actual: total_points,
                    });
                }
                if max_chunks > 0 && total_chunks > max_chunks {
                    return Err(CopcError::SizeCapExceeded {
                        kind: "chunks",
                        limit: max_chunks,
                        actual: total_chunks,
                    });
                }
                chunks.push(ChunkRef {
                    key: entry.key,
                    offset: entry.offset,
                    byte_size: entry.byte_size as u64,
                    point_count: pc,
                });
            }
        }
    }

    // Sort chunks by file offset for sequential/coalesced I/O locality.
    chunks.sort_by_key(|c| c.offset);

    Ok(OctreePlan {
        chunks,
        pending_pages,
        total_points,
        total_chunks,
    })
}
