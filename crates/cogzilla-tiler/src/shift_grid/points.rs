//! Geoid undulations at a set of points with bounded memory (#789).
//!
//! Instead of decoding the window a request covers (a world tile over EGM2008 would be
//! ~35 M nodes), the sampler lists the lattice nodes the points need, groups them by block,
//! and keeps only those node values while blocks are decoded one at a time. Memory is
//! proportional to the number of points, never to the area they span.

use super::{Bands, BlockRef, GtgHeader, Window, bad};
use crate::TilerError;
use cogzilla_proj::grids::GridLattice;
use cogzilla_tiff::PlanarConfig;
use std::collections::HashMap;

/// A node of grid `grid`: its row-major index in the full grid.
type NodeKey = (usize, usize);

/// Candidate grids for one point, finest first: `(grid, nodes, weights)`.
type Candidates = Vec<(usize, [usize; 4], [f64; 4])>;

/// Undulation sampling plan for a list of points.
#[derive(Debug)]
pub struct GeoidPlan {
    candidates: Vec<Candidates>,
    /// Nodes each block holds, keyed by block offset.
    by_block: HashMap<u64, (u64, Vec<NodeKey>)>,
    /// Per grid: the band holding undulations, scale, offset, nodata, f32-ness.
    grids: Vec<Option<GridInfo>>,
    values: HashMap<NodeKey, f64>,
}

#[derive(Debug, Clone, Copy)]
struct GridInfo {
    band: usize,
    scale: f64,
    offset: f64,
    nodata: Option<f64>,
    f32_samples: bool,
}

impl GtgHeader {
    /// Plan undulation sampling at `points` (lon/lat degrees).
    pub fn geoid_plan(&self, points: &[(f64, f64)]) -> Result<GeoidPlan, TilerError> {
        let mut grids = Vec::with_capacity(self.grids.len());
        let mut lattices = Vec::with_capacity(self.grids.len());
        for g in &self.grids {
            Self::check_geometry(g)?;
            let Bands::Geoid { band } = self.bands(g, true)? else {
                return Err(bad("not a geoid grid"));
            };
            let ifd = &g.index.ifds[0];
            let full = Window {
                x0: 0,
                x1: ifd.width as usize,
                y0: 0,
                y1: ifd.height as usize,
                w: ifd.width as usize,
            };
            let (w, n, sx, sy, wd, ht, pip) = Self::geometry(g, full);
            lattices.push(
                GridLattice::new(w, n, sx, sy, wd, ht, pip)
                    .map_err(|_| bad("grid must be at least 2×2"))?,
            );
            grids.push(Some(GridInfo {
                band,
                scale: g.index.scales_f64.get(band).copied().unwrap_or(1.0),
                offset: g.index.offsets_f64.get(band).copied().unwrap_or(0.0),
                nodata: g
                    .index
                    .nodata_f64
                    .or(g.index.nodata.map(f64::from))
                    .filter(|v| v.is_finite()),
                f32_samples: ifd.sample_type == cogzilla_tiff::SampleType::Float32,
            }));
        }
        let mut order: Vec<usize> = (0..lattices.len()).collect();
        order.sort_by(|&a, &b| lattices[a].cell_area().total_cmp(&lattices[b].cell_area()));
        let mut by_block: HashMap<u64, (u64, Vec<NodeKey>)> = HashMap::new();
        let mut seen: std::collections::HashSet<NodeKey> = std::collections::HashSet::new();
        let mut candidates = Vec::with_capacity(points.len());
        for &(lon, lat) in points {
            let mut c = Candidates::new();
            for &gi in &order {
                let Some((nodes, w)) = lattices[gi].nodes(lon, lat) else {
                    continue;
                };
                c.push((gi, nodes, w));
                for node in nodes {
                    if seen.insert((gi, node)) {
                        let (off, len) =
                            self.block_of(gi, node, grids[gi].map_or(0, |i| i.band))?;
                        by_block
                            .entry(off)
                            .or_insert_with(|| (len, Vec::new()))
                            .1
                            .push((gi, node));
                    }
                }
            }
            candidates.push(c);
        }
        Ok(GeoidPlan {
            candidates,
            by_block,
            grids,
            values: HashMap::new(),
        })
    }

    /// The block holding band `band` of node `node` of grid `gi`.
    fn block_of(&self, gi: usize, node: usize, band: usize) -> Result<BlockRef, TilerError> {
        let ifd = &self.grids[gi].index.ifds[0];
        let (w, tw, th) = (
            ifd.width as usize,
            ifd.tile_width.max(1) as usize,
            ifd.tile_height.max(1) as usize,
        );
        let (x, y) = (node % w, node / w);
        let across = (ifd.tiles_across as usize).max(1);
        let per_plane = across * ifd.tiles_down as usize;
        let tile = (y / th) * across + x / tw;
        let k = if ifd.planar_config == PlanarConfig::Planar {
            band * per_plane + tile
        } else {
            tile
        };
        match (ifd.tile_offsets.get(k), ifd.tile_byte_counts.get(k)) {
            (Some(&off), Some(&len)) if len > 0 => Ok((off, u64::from(len))),
            _ => Err(bad("missing block")),
        }
    }
}

impl GeoidPlan {
    /// Lattice nodes the points need (at most four per point and candidate grid).
    pub fn node_count(&self) -> usize {
        self.by_block.values().map(|(_, n)| n.len()).sum()
    }

    /// Blocks to read, in file order.
    pub fn blocks(&self) -> Vec<BlockRef> {
        let mut v: Vec<BlockRef> = self.by_block.iter().map(|(&o, &(l, _))| (o, l)).collect();
        v.sort_unstable();
        v
    }

    /// Decode one block and keep the node values the points need.
    pub fn absorb(&mut self, header: &GtgHeader, off: u64, bytes: &[u8]) -> Result<(), TilerError> {
        let Some((_, nodes)) = self.by_block.get(&off) else {
            return Ok(());
        };
        let Some(&(gi, _)) = nodes.first() else {
            return Ok(());
        };
        let Some(info) = self.grids[gi] else {
            return Ok(());
        };
        let ifd = &header.grids[gi].index.ifds[0];
        let (w, h) = (ifd.width as usize, ifd.height as usize);
        let (tw, th) = (
            ifd.tile_width.max(1) as usize,
            ifd.tile_height.max(1) as usize,
        );
        let (x0, y0) = {
            let (x, y) = (nodes[0].1 % w, nodes[0].1 / w);
            ((x / tw) * tw, (y / th) * th)
        };
        let rows = if ifd.is_stripped {
            (h - y0).min(th)
        } else {
            th
        };
        let tile = cogzilla_codec::decode_tile_rows_exact(bytes, &ifd.layout, None, rows as u32)
            .map_err(bad)?;
        // Planar blocks hold one band; chunky blocks hold all.
        let b = if ifd.planar_config == PlanarConfig::Planar {
            0
        } else {
            info.band
        };
        let band = tile
            .bands
            .get(b)
            .ok_or_else(|| bad("block lacks the undulation band"))?;
        let bw = band.width as usize;
        let get = |i: usize| match (band.data.as_f32_slice(), band.data.as_f64_slice()) {
            (Some(s), _) => s.get(i).map(|&v| f64::from(v)),
            (_, Some(s)) => s.get(i).copied(),
            _ => None,
        };
        for &(g, node) in nodes {
            let (x, y) = (node % w - x0, node / w - y0);
            let v = get(y * bw + x).unwrap_or(f64::NAN);
            let hole = info
                .nodata
                .is_some_and(|nd| v == nd || (info.f32_samples && (v as f32) == (nd as f32)));
            self.values.insert(
                (g, node),
                if hole {
                    f64::NAN
                } else {
                    v * info.scale + info.offset
                },
            );
        }
        Ok(())
    }

    /// Undulation per point from the finest grid with four valid nodes; `None` elsewhere.
    pub fn finish(self) -> Vec<Option<f64>> {
        self.candidates
            .iter()
            .map(|c| {
                c.iter().find_map(|&(g, nodes, w)| {
                    let mut acc = 0.0;
                    for (n, wk) in nodes.iter().zip(w) {
                        let v = *self.values.get(&(g, *n))?;
                        if !v.is_finite() {
                            return None;
                        }
                        acc += wk * v;
                    }
                    Some(acc)
                })
            })
            .collect()
    }
}
