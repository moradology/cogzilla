//! On-the-fly scanline & exact-coverage vector-to-raster label burner (`burn_zones_to_grid`).
//!
//! Zero-GDAL GeoAI primitive for burning GeoJSON / FlatGeobuf / GeoParquet [`ZoneFeature`]
//! geometries onto any `(CrsModel, Affine2D, width, height)` target raster grid (`GeoBox`).

use std::collections::HashMap;

use crate::zones::{ZoneFeature, ZoneGeometry, ZoneValue};
use cogzilla_proj::CrsModel;
use cogzilla_raster::Affine2D;

use crate::ZonalError;
use crate::coverage::{
    COV_EPS, GridProjector, RasterWindow, TouchedPolicy, TouchedRasterizer,
    rasterize_exact_coverage, ring_area_px,
};

/// Default memory cap (512 MiB) for burned label tensors.
pub const DEFAULT_MAX_BURN_BYTES: usize = 512 * 1024 * 1024;

const MAX_GEOM_COLLECTION_DEPTH: usize = 8;
const MAX_GEOM_COLLECTION_LEAVES: usize = 64;

/// Overlap resolution rule when multiple features cover the same pixel in discrete burn modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BurnMerge {
    #[default]
    Last,
    First,
    MaxClassId,
    MinClassId,
}

impl BurnMerge {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::First => "first",
            Self::MaxClassId => "max_class_id",
            Self::MinClassId => "min_class_id",
        }
    }
}

impl std::fmt::Display for BurnMerge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for BurnMerge {
    type Err = cogzilla_raster::ParseEnumError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "last" => Ok(Self::Last),
            "first" => Ok(Self::First),
            "max_class_id" | "max" => Ok(Self::MaxClassId),
            "min_class_id" | "min" => Ok(Self::MinClassId),
            _ => Err(cogzilla_raster::ParseEnumError(format!(
                "unknown burn merge mode '{s}' (expected one of: last, first, max_class_id, min_class_id)"
            ))),
        }
    }
}

/// Vector-to-raster label burning mode.
#[derive(Debug, Clone)]
pub enum BurnMode<'a> {
    /// Burn constant value `fill_value` into pixels covered by any feature (binary mask).
    Constant {
        fill_value: i32,
        background: i32,
        all_touched: bool,
    },
    /// Burn integer class ID read from feature property `attribute` (with optional string->ID map).
    ClassId {
        attribute: &'a str,
        class_map: Option<&'a HashMap<String, i32>>,
        background: i32,
        all_touched: bool,
        merge: BurnMerge,
    },
    /// Burn 1-based sequential instance IDs (`1..=N`, `0` = background) for instance/panoptic masks.
    InstanceId {
        all_touched: bool,
        merge: BurnMerge,
    },
    /// Burn exact sub-pixel fractional area weights `[0.0 ..= 1.0]` per class into a `(K, H, W)` f32 tensor.
    ExactFractional {
        /// `None` => `K = 1` single foreground coverage plane.
        attribute: Option<&'a str>,
        /// Must be `>= 1` when `attribute` is `Some`; ignored (forced to `1`) when `None`.
        num_classes: usize,
        class_map: Option<&'a HashMap<String, usize>>,
        /// Defaults to [`DEFAULT_MAX_BURN_BYTES`].
        max_bytes: Option<usize>,
    },
}

impl BurnMode<'_> {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Constant { .. } => "constant",
            Self::ClassId { .. } => "class_id",
            Self::InstanceId { .. } => "instance_id",
            Self::ExactFractional { .. } => "exact_fractional",
        }
    }
}

impl std::fmt::Display for BurnMode<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output tensor produced by [`burn_zones_to_grid`] and [`burn_zone_iter_to_grid`].
#[derive(Debug, Clone, PartialEq)]
pub enum BurnedLabels {
    I32 {
        data: Vec<i32>,
        width: u32,
        height: u32,
    },
    U32 {
        data: Vec<u32>,
        width: u32,
        height: u32,
    },
    /// `(K, H, W)` plane-major `f32` fractional coverage tensor with values in `[0.0, 1.0]`.
    FractionalF32 {
        data: Vec<f32>,
        classes: usize,
        width: u32,
        height: u32,
    },
}

/// Burn a slice of [`ZoneFeature`] geometries onto a target raster grid.
pub fn burn_zones_to_grid(
    target_crs: &CrsModel,
    target_affine: Affine2D,
    width: u32,
    height: u32,
    features: &[ZoneFeature],
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, ZonalError> {
    burn_feature_refs(
        target_crs,
        target_affine,
        width,
        height,
        features.iter().map(Ok),
        source_crs,
        mode,
    )
}

/// Streaming variant accepting GeoParquet / FlatGeobuf feature iterators without materializing `&[ZoneFeature]`.
pub fn burn_zone_iter_to_grid(
    target_crs: &CrsModel,
    target_affine: Affine2D,
    width: u32,
    height: u32,
    features: impl IntoIterator<Item = Result<ZoneFeature, ZonalError>>,
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, ZonalError> {
    let mut ctx = BurnContext::new(target_crs, target_affine, width, height, source_crs, mode)?;
    for feat_res in features {
        let feat = feat_res?;
        ctx.burn_feature(&feat)?;
    }
    Ok(ctx.finish())
}

fn burn_feature_refs<'f>(
    target_crs: &CrsModel,
    target_affine: Affine2D,
    width: u32,
    height: u32,
    features: impl IntoIterator<Item = Result<&'f ZoneFeature, ZonalError>>,
    source_crs: &CrsModel,
    mode: BurnMode<'_>,
) -> Result<BurnedLabels, ZonalError> {
    let mut ctx = BurnContext::new(target_crs, target_affine, width, height, source_crs, mode)?;
    for feat_res in features {
        let feat = feat_res?;
        ctx.burn_feature(feat)?;
    }
    Ok(ctx.finish())
}

#[inline]
fn same_crs(a: &CrsModel, b: &CrsModel) -> bool {
    std::ptr::eq(a, b)
        || (std::mem::discriminant(a) == std::mem::discriminant(b)
            && format!("{a:?}") == format!("{b:?}"))
}

/// Compact 1-bit-per-pixel occupied bitset so `BurnMerge::First` (and `MaxClassId`/`MinClassId`)
/// distinguish "burned with value == background" from "never burned".
struct OccupiedBits {
    words: Vec<u64>,
}

impl OccupiedBits {
    fn new(pixels: usize) -> Self {
        Self {
            words: vec![0u64; pixels.div_ceil(64)],
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }
}

enum BurnTarget {
    I32 {
        data: Vec<i32>,
        occupied: Option<OccupiedBits>,
        merge: BurnMerge,
        all_touched: bool,
    },
    U32 {
        data: Vec<u32>,
        occupied: Option<OccupiedBits>,
        merge: BurnMerge,
        all_touched: bool,
        next_instance_id: u32,
    },
    FractionalF32 {
        data: Vec<f32>,
        classes: usize,
    },
}

struct BurnContext<'a> {
    projector: GridProjector<'a>,
    source_crs: &'a CrsModel,
    same_crs: bool,
    mode: BurnMode<'a>,
    target: BurnTarget,
}

impl<'a> BurnContext<'a> {
    fn new(
        target_crs: &'a CrsModel,
        target_affine: Affine2D,
        width: u32,
        height: u32,
        source_crs: &'a CrsModel,
        mode: BurnMode<'a>,
    ) -> Result<Self, ZonalError> {
        if width == 0 || height == 0 {
            return Err(ZonalError::BadRequest(format!(
                "burn grid dimensions must be non-zero (got {width}x{height})"
            )));
        }
        let w = width as usize;
        let h = height as usize;
        let projector = GridProjector::from_affine(target_affine, w, h, target_crs)?;
        let pixels = w.checked_mul(h).ok_or(ZonalError::AllocationLimitExceeded {
            requested_bytes: usize::MAX,
            max_bytes: DEFAULT_MAX_BURN_BYTES,
        })?;

        let check_u32_alloc = || -> Result<(), ZonalError> {
            let req = pixels.saturating_mul(std::mem::size_of::<u32>());
            if req > DEFAULT_MAX_BURN_BYTES {
                return Err(ZonalError::AllocationLimitExceeded {
                    requested_bytes: req,
                    max_bytes: DEFAULT_MAX_BURN_BYTES,
                });
            }
            Ok(())
        };
        let target = match &mode {
            BurnMode::Constant {
                background,
                all_touched,
                ..
            } => {
                check_u32_alloc()?;
                BurnTarget::I32 {
                    data: vec![*background; pixels],
                    occupied: None,
                    merge: BurnMerge::Last,
                    all_touched: *all_touched,
                }
            }
            BurnMode::ClassId {
                background,
                all_touched,
                merge,
                ..
            } => {
                check_u32_alloc()?;
                BurnTarget::I32 {
                    data: vec![*background; pixels],
                    occupied: (*merge != BurnMerge::Last).then(|| OccupiedBits::new(pixels)),
                    merge: *merge,
                    all_touched: *all_touched,
                }
            }
            BurnMode::InstanceId { all_touched, merge } => {
                check_u32_alloc()?;
                BurnTarget::U32 {
                    data: vec![0u32; pixels],
                    occupied: (*merge != BurnMerge::Last).then(|| OccupiedBits::new(pixels)),
                    merge: *merge,
                    all_touched: *all_touched,
                    next_instance_id: 0,
                }
            }
            BurnMode::ExactFractional {
                attribute,
                num_classes,
                max_bytes,
                ..
            } => {
                let classes = if attribute.is_some() {
                    if *num_classes == 0 {
                        return Err(ZonalError::BadRequest(
                            "ExactFractional with attribute requires num_classes >= 1".into(),
                        ));
                    }
                    *num_classes
                } else {
                    1
                };
                let cap = max_bytes.unwrap_or(DEFAULT_MAX_BURN_BYTES);
                let total_elems = classes.checked_mul(pixels);
                let req = total_elems
                    .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                    .unwrap_or(usize::MAX);
                if req > cap {
                    return Err(ZonalError::AllocationLimitExceeded {
                        requested_bytes: req,
                        max_bytes: cap,
                    });
                }
                BurnTarget::FractionalF32 {
                    data: vec![0.0f32; total_elems.unwrap_or(0)],
                    classes,
                }
            }
        };

        Ok(Self {
            projector,
            source_crs,
            same_crs: same_crs(source_crs, target_crs),
            mode,
            target,
        })
    }

    fn finish(self) -> BurnedLabels {
        let width = self.projector.width as u32;
        let height = self.projector.height as u32;
        match self.target {
            BurnTarget::I32 { data, .. } => BurnedLabels::I32 {
                data,
                width,
                height,
            },
            BurnTarget::U32 { data, .. } => BurnedLabels::U32 {
                data,
                width,
                height,
            },
            BurnTarget::FractionalF32 { data, classes } => BurnedLabels::FractionalF32 {
                data,
                classes,
                width,
                height,
            },
        }
    }

    fn burn_feature(&mut self, feat: &ZoneFeature) -> Result<(), ZonalError> {
        if matches!(feat.geometry, ZoneGeometry::Null) {
            return Ok(());
        }

        // Resolve feature label / class before geometry work so missing/null attributes skip cleanly
        // (and do not increment the instance counter).
        enum FeatureLabel {
            I32(i32),
            Instance,
            ClassIdx(usize),
        }

        let label = match &self.mode {
            BurnMode::Constant { fill_value, .. } => FeatureLabel::I32(*fill_value),
            BurnMode::ClassId {
                attribute,
                class_map,
                ..
            } => match parse_class_id_i32(feat.properties.get(*attribute), *class_map)? {
                Some(v) => FeatureLabel::I32(v),
                None => return Ok(()),
            },
            BurnMode::InstanceId { .. } => FeatureLabel::Instance,
            BurnMode::ExactFractional {
                attribute,
                num_classes,
                class_map,
                ..
            } => {
                if let Some(attr) = attribute {
                    match parse_class_id_usize(
                        feat.properties.get(*attr),
                        *num_classes,
                        *class_map,
                    )? {
                        Some(idx) => FeatureLabel::ClassIdx(idx),
                        None => return Ok(()),
                    }
                } else {
                    FeatureLabel::ClassIdx(0)
                }
            }
        };

        // Flatten GeometryCollection iteratively with bounded depth and leaf count.
        let leaves = flatten_zone_geometry(&feat.geometry)?;
        if leaves.is_empty() {
            return Ok(());
        }

        // Validate all input coordinates are finite before projection/rasterization.
        validate_finite_leaves(&leaves)?;

        // Check ExactFractional unsupported geometry (pure non-polygon features).
        if matches!(self.target, BurnTarget::FractionalF32 { .. }) {
            let has_poly = leaves
                .iter()
                .any(|g| matches!(g, ZoneGeometry::Polygon(_) | ZoneGeometry::MultiPolygon(_)));
            if !has_poly {
                let kind = geometry_kind_name(leaves[0]);
                return Err(ZonalError::UnsupportedGeometry {
                    kind,
                    mode: "ExactFractional",
                });
            }
        }

        // Project all parts of this feature to pixel coordinates.
        let projected = self.project_leaves(&leaves);

        // Assign instance ID once per non-empty feature (shared across all MultiPolygon / GC parts).
        let instance_id = if matches!(label, FeatureLabel::Instance) {
            if let BurnTarget::U32 {
                ref mut next_instance_id,
                ..
            } = self.target
            {
                *next_instance_id = next_instance_id.checked_add(1).ok_or_else(|| {
                    ZonalError::BadRequest("instance id overflow (exceeds u32::MAX)".into())
                })?;
                *next_instance_id
            } else {
                0
            }
        } else {
            0
        };

        // Fast bbox reject against [0..width, 0..height).
        let (width, height) = (self.projector.width, self.projector.height);
        let Some((c0, c1, r0, r1)) = projected.clamped_window(width, height) else {
            return Ok(());
        };
        let win_w = c1 - c0;
        let win_h = r1 - r0;

        let window = RasterWindow {
            c0,
            r0,
            win_w,
            win_h,
            width,
            height,
        };
        match (&mut self.target, label) {
            (BurnTarget::FractionalF32 { data, .. }, FeatureLabel::ClassIdx(class_idx)) => {
                if projected.polys_px.is_empty() {
                    return Ok(());
                }
                let cov =
                    rasterize_exact_coverage(&projected.polys_px, &[], &[], c0, r0, win_w, win_h);
                let plane_offset = class_idx * (width * height);
                for lr in 0..win_h {
                    let dst_row = plane_offset + (r0 + lr) * width + c0;
                    let src_row = lr * win_w;
                    for lc in 0..win_w {
                        let c = cov[src_row + lc];
                        if c > COV_EPS {
                            let dst = &mut data[dst_row + lc];
                            *dst = (*dst + c as f32).min(1.0);
                        }
                    }
                }
            }
            (
                BurnTarget::I32 {
                    data,
                    occupied,
                    merge,
                    all_touched,
                },
                FeatureLabel::I32(val),
            ) => {
                let merge = *merge;
                rasterize_discrete(&projected, window, *all_touched, &mut |col, row| {
                    write_discrete(data, occupied.as_mut(), row * width + col, val, merge)
                });
            }
            (
                BurnTarget::U32 {
                    data,
                    occupied,
                    merge,
                    all_touched,
                    ..
                },
                FeatureLabel::Instance,
            ) => {
                let merge = *merge;
                rasterize_discrete(&projected, window, *all_touched, &mut |col, row| {
                    write_discrete(data, occupied.as_mut(), row * width + col, instance_id, merge)
                });
            }
            _ => unreachable!(),
        }

        Ok(())
    }

    fn project_leaves(&self, leaves: &[&ZoneGeometry]) -> ProjectedFeature {
        let mut out = ProjectedFeature::default();
        let total_verts: usize = leaves.iter().map(|g| count_geom_verts(g)).sum();
        for g in leaves {
            match g {
                ZoneGeometry::Polygon(rings) => self.project_polygon(rings, total_verts, &mut out),
                ZoneGeometry::MultiPolygon(polys) => {
                    for rings in polys {
                        self.project_polygon(rings, total_verts, &mut out);
                    }
                }
                ZoneGeometry::LineString(pts) => self.project_line(pts, total_verts, &mut out),
                ZoneGeometry::MultiLineString(lines) => {
                    for pts in lines {
                        self.project_line(pts, total_verts, &mut out);
                    }
                }
                ZoneGeometry::Point(pt) => self.project_point(*pt, &mut out),
                ZoneGeometry::MultiPoint(pts) => {
                    for &pt in pts {
                        self.project_point(pt, &mut out);
                    }
                }
                ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
            }
        }
        out
    }

    fn target_lon_shifts(&self, points: &[[f64; 2]]) -> Vec<f64> {
        if !self.projector.is_geo {
            return vec![0.0];
        }
        let coords: Vec<_> = points.iter().map(|&[x, y]| (x, y)).collect();
        self.projector.lon_shifts(&coords)
    }

    fn project_polygon(
        &self,
        rings: &[Vec<[f64; 2]>],
        total_verts: usize,
        out: &mut ProjectedFeature,
    ) {
        if rings.is_empty() {
            return;
        }
        if self.same_crs {
            let shifts = self.target_lon_shifts(&rings[0]);
            self.collect_shifted_polygon(&shifts, rings.len(), out, |ring_idx, shift| {
                rings[ring_idx]
                    .iter()
                    .filter_map(|&[x, y]| {
                        let (px, py) = self.projector.target_to_pixel(x + shift, y);
                        (px.is_finite() && py.is_finite()).then_some((px, py))
                    })
                    .collect()
            });
            return;
        }

        // Cross-CRS projection: source_crs -> lon/lat -> target_crs -> pixel.
        let mut rings_ll: Vec<Vec<(f64, f64)>> = Vec::with_capacity(rings.len());
        for (ring_idx, ring) in rings.iter().enumerate() {
            let ll: Vec<(f64, f64)> = ring
                .iter()
                .filter_map(|&[x, y]| {
                    let (lon, lat) = self.source_crs.to_lonlat_deg(x, y);
                    (lon.is_finite() && lat.is_finite()).then_some((lon, lat))
                })
                .collect();
            if ll.len() < 3 {
                if ring_idx == 0 {
                    return;
                }
                continue;
            }
            rings_ll.push(ll);
        }
        if rings_ll.is_empty() {
            return;
        }

        let shifts = self.projector.lon_shifts(&rings_ll[0]);
        self.collect_shifted_polygon(&shifts, rings_ll.len(), out, |ring_idx, shift| {
            self.projector
                .project_ring_finite(&rings_ll[ring_idx], shift, total_verts)
        });
    }

    fn collect_shifted_polygon(
        &self,
        shifts: &[f64],
        ring_count: usize,
        out: &mut ProjectedFeature,
        mut project_ring: impl FnMut(usize, f64) -> Vec<(f64, f64)>,
    ) {
        for &shift in shifts {
            let mut rings_px: Vec<Vec<(f64, f64)>> = Vec::with_capacity(ring_count);
            let mut outer_ok = true;
            for ring_idx in 0..ring_count {
                let rpx = project_ring(ring_idx, shift);
                if rpx.len() < 3 || ring_area_px(&rpx) <= COV_EPS {
                    if ring_idx == 0 {
                        // Never promote a hole ring to exterior when outer ring is degenerate.
                        outer_ok = false;
                        break;
                    }
                    continue;
                }
                for &(px, py) in &rpx {
                    out.include_pt(px, py);
                }
                rings_px.push(rpx);
            }
            if outer_ok && !rings_px.is_empty() {
                out.polys_px.push(rings_px);
            }
        }
    }

    fn project_line(&self, pts: &[[f64; 2]], total_verts: usize, out: &mut ProjectedFeature) {
        if pts.len() < 2 {
            return;
        }
        if self.same_crs {
            for shift in self.target_lon_shifts(pts) {
                let mut line = Vec::with_capacity(pts.len());
                for &[x, y] in pts {
                    let (px, py) = self.projector.target_to_pixel(x + shift, y);
                    if px.is_finite() && py.is_finite() {
                        out.include_cell_pt(px, py);
                        line.push((px, py));
                    }
                }
                if line.len() >= 2 {
                    out.lines_px.push(line);
                }
            }
            return;
        }

        let ll: Vec<(f64, f64)> = pts
            .iter()
            .filter_map(|&[x, y]| {
                let (lon, lat) = self.source_crs.to_lonlat_deg(x, y);
                (lon.is_finite() && lat.is_finite()).then_some((lon, lat))
            })
            .collect();
        if ll.len() < 2 {
            return;
        }
        for shift in self.projector.lon_shifts(&ll) {
            let lpx = self.projector.project_ring_finite(&ll, shift, total_verts);
            if lpx.len() >= 2 {
                for &(px, py) in &lpx {
                    out.include_cell_pt(px, py);
                }
                out.lines_px.push(lpx);
            }
        }
    }

    fn project_point(&self, [x, y]: [f64; 2], out: &mut ProjectedFeature) {
        if self.same_crs {
            let (px, py) = self.projector.target_to_pixel(self.projector.shift_point_lon(x), y);
            if px.is_finite() && py.is_finite() {
                out.include_cell_pt(px, py);
                out.pts_px.push((px, py));
            }
            return;
        }
        let (lon, lat) = self.source_crs.to_lonlat_deg(x, y);
        if !lon.is_finite() || !lat.is_finite() {
            return;
        }
        let (tx, ty) = if self.projector.is_geo {
            (self.projector.shift_point_lon(lon), lat)
        } else {
            self.projector.target_crs.from_lonlat_deg(lon, lat)
        };
        let (px, py) = self.projector.target_to_pixel(tx, ty);
        if px.is_finite() && py.is_finite() {
            out.include_cell_pt(px, py);
            out.pts_px.push((px, py));
        }
    }
}

struct ProjectedFeature {
    polys_px: Vec<Vec<Vec<(f64, f64)>>>,
    lines_px: Vec<Vec<(f64, f64)>>,
    pts_px: Vec<(f64, f64)>,
    min_c: f64,
    max_c: f64,
    min_r: f64,
    max_r: f64,
}

impl Default for ProjectedFeature {
    fn default() -> Self {
        Self {
            polys_px: Vec::new(),
            lines_px: Vec::new(),
            pts_px: Vec::new(),
            min_c: f64::INFINITY,
            max_c: f64::NEG_INFINITY,
            min_r: f64::INFINITY,
            max_r: f64::NEG_INFINITY,
        }
    }
}

impl ProjectedFeature {
    #[inline]
    fn include_pt(&mut self, px: f64, py: f64) {
        self.min_c = self.min_c.min(px);
        self.max_c = self.max_c.max(px);
        self.min_r = self.min_r.min(py);
        self.max_r = self.max_r.max(py);
    }

    #[inline]
    fn include_cell_pt(&mut self, px: f64, py: f64) {
        self.min_c = self.min_c.min(px);
        self.max_c = self.max_c.max(px + 1.0);
        self.min_r = self.min_r.min(py);
        self.max_r = self.max_r.max(py + 1.0);
    }

    fn clamped_window(&self, width: usize, height: usize) -> Option<(usize, usize, usize, usize)> {
        if !self.min_c.is_finite() || !self.min_r.is_finite() {
            return None;
        }
        let wf = width as f64;
        let hf = height as f64;
        if self.max_c < 0.0 || self.min_c >= wf || self.max_r < 0.0 || self.min_r >= hf {
            return None;
        }
        let c0 = self.min_c.floor().clamp(0.0, wf) as usize;
        let c1 = self.max_c.ceil().clamp(c0 as f64, wf) as usize;
        let r0 = self.min_r.floor().clamp(0.0, hf) as usize;
        let r1 = self.max_r.ceil().clamp(r0 as f64, hf) as usize;
        if c1 <= c0 || r1 <= r0 {
            None
        } else {
            Some((c0, c1, r0, r1))
        }
    }
}

#[inline]
fn write_discrete<T: Copy + Ord>(
    data: &mut [T],
    occupied: Option<&mut OccupiedBits>,
    idx: usize,
    val: T,
    merge: BurnMerge,
) {
    match merge {
        BurnMerge::Last => data[idx] = val,
        BurnMerge::First => {
            if let Some(occ) = occupied
                && !occ.get(idx)
            {
                occ.set(idx);
                data[idx] = val;
            }
        }
        BurnMerge::MaxClassId => {
            if let Some(occ) = occupied {
                if !occ.get(idx) {
                    occ.set(idx);
                    data[idx] = val;
                } else if val > data[idx] {
                    data[idx] = val;
                }
            }
        }
        BurnMerge::MinClassId => {
            if let Some(occ) = occupied {
                if !occ.get(idx) {
                    occ.set(idx);
                    data[idx] = val;
                } else if val < data[idx] {
                    data[idx] = val;
                }
            }
        }
    }
}

/// Rasterize projected polygons, lines, and points in discrete (`Constant`/`ClassId`/`InstanceId`) mode.
fn rasterize_discrete(
    projected: &ProjectedFeature,
    window: RasterWindow,
    all_touched: bool,
    emit: &mut impl FnMut(usize, usize),
) {
    if !projected.polys_px.is_empty() && !all_touched {
        // Center-point even-odd scanline fill per polygon across [outer, hole1, ...].
        let RasterWindow {
            c0,
            r0,
            win_w,
            win_h,
            ..
        } = window;
        let mut xs = Vec::new();
        for poly in &projected.polys_px {
            let mut p_min_r = f64::INFINITY;
            let mut p_max_r = f64::NEG_INFINITY;
            if let Some(outer) = poly.first() {
                for &(_, py) in outer {
                    p_min_r = p_min_r.min(py);
                    p_max_r = p_max_r.max(py);
                }
            }
            if !p_min_r.is_finite() {
                continue;
            }
            let row_start = (p_min_r.floor() as isize).max(r0 as isize) as usize;
            let row_end = ((p_max_r.ceil() as isize).min((r0 + win_h) as isize)).max(0) as usize;
            for row in row_start..row_end {
                let y = row as f64 + 0.5;
                xs.clear();
                for ring in poly {
                    let n = ring.len();
                    if n < 3 {
                        continue;
                    }
                    for i in 0..n {
                        let (x0, y0) = ring[i];
                        let (x1, y1) = ring[(i + 1) % n];
                        if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                            let t = (y - y0) / (y1 - y0);
                            xs.push(x0 + t * (x1 - x0));
                        }
                    }
                }
                if xs.len() < 2 {
                    continue;
                }
                xs.sort_unstable_by(f64::total_cmp);
                for pair in xs.chunks_exact(2) {
                    let x_lo = pair[0];
                    let x_hi = pair[1];
                    // Pixel center c + 0.5 in [x_lo, x_hi) => c >= ceil(x_lo - 0.5), c < ceil(x_hi - 0.5).
                    let cs = ((x_lo - 0.5).ceil() as isize).max(c0 as isize) as usize;
                    let ce = (((x_hi - 0.5).ceil() as isize).min((c0 + win_w) as isize)).max(0)
                        as usize;
                    for col in cs..ce {
                        emit(col, row);
                    }
                }
            }
        }
    }

    let mut rast = TouchedRasterizer::new(window, TouchedPolicy::Burn, emit);
    if all_touched {
        rast.polygons(&projected.polys_px);
    }
    for line in &projected.lines_px {
        rast.line(line);
    }
    for &pt in &projected.pts_px {
        rast.point(pt);
    }
}

fn flatten_zone_geometry(geom: &ZoneGeometry) -> Result<Vec<&ZoneGeometry>, ZonalError> {
    let mut flat = Vec::new();
    let mut stack = vec![(geom, 0usize)];
    while let Some((g, depth)) = stack.pop() {
        match g {
            ZoneGeometry::Null => {}
            ZoneGeometry::GeometryCollection(children) => {
                if depth >= MAX_GEOM_COLLECTION_DEPTH {
                    return Err(ZonalError::InvalidGeometry(format!(
                        "GeometryCollection exceeds max nesting depth {MAX_GEOM_COLLECTION_DEPTH}"
                    )));
                }
                if children
                    .len()
                    .saturating_add(stack.len())
                    .saturating_add(flat.len())
                    > MAX_GEOM_COLLECTION_LEAVES
                {
                    return Err(ZonalError::InvalidGeometry(format!(
                        "GeometryCollection exceeds max {MAX_GEOM_COLLECTION_LEAVES} leaf geometries"
                    )));
                }
                for child in children.iter().rev() {
                    stack.push((child, depth + 1));
                }
            }
            other => {
                flat.push(other);
                if flat.len() > MAX_GEOM_COLLECTION_LEAVES {
                    return Err(ZonalError::InvalidGeometry(format!(
                        "GeometryCollection exceeds max {MAX_GEOM_COLLECTION_LEAVES} leaf geometries"
                    )));
                }
            }
        }
    }
    Ok(flat)
}

fn validate_finite_leaves(leaves: &[&ZoneGeometry]) -> Result<(), ZonalError> {
    let check = |[x, y]: [f64; 2]| -> Result<(), ZonalError> {
        if !x.is_finite() || !y.is_finite() {
            return Err(ZonalError::InvalidGeometry(format!(
                "non-finite input coordinate [{x}, {y}]"
            )));
        }
        Ok(())
    };
    for g in leaves {
        match g {
            ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => {}
            ZoneGeometry::Point(pt) => check(*pt)?,
            ZoneGeometry::MultiPoint(pts) | ZoneGeometry::LineString(pts) => {
                for &pt in pts {
                    check(pt)?;
                }
            }
            ZoneGeometry::MultiLineString(lines) | ZoneGeometry::Polygon(lines) => {
                for ring in lines {
                    for &pt in ring {
                        check(pt)?;
                    }
                }
            }
            ZoneGeometry::MultiPolygon(polys) => {
                for poly in polys {
                    for ring in poly {
                        for &pt in ring {
                            check(pt)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn count_geom_verts(g: &ZoneGeometry) -> usize {
    match g {
        ZoneGeometry::Null | ZoneGeometry::GeometryCollection(_) => 0,
        ZoneGeometry::Point(_) => 1,
        ZoneGeometry::MultiPoint(pts) | ZoneGeometry::LineString(pts) => pts.len(),
        ZoneGeometry::MultiLineString(lines) | ZoneGeometry::Polygon(lines) => {
            lines.iter().map(Vec::len).sum()
        }
        ZoneGeometry::MultiPolygon(polys) => polys
            .iter()
            .flat_map(|p| p.iter())
            .map(Vec::len)
            .sum(),
    }
}

fn geometry_kind_name(g: &ZoneGeometry) -> &'static str {
    match g {
        ZoneGeometry::Null => "Null",
        ZoneGeometry::Point(_) => "Point",
        ZoneGeometry::MultiPoint(_) => "MultiPoint",
        ZoneGeometry::LineString(_) => "LineString",
        ZoneGeometry::MultiLineString(_) => "MultiLineString",
        ZoneGeometry::Polygon(_) => "Polygon",
        ZoneGeometry::MultiPolygon(_) => "MultiPolygon",
        ZoneGeometry::GeometryCollection(_) => "GeometryCollection",
    }
}

fn parse_class_id_i32(
    val: Option<&ZoneValue>,
    class_map: Option<&HashMap<String, i32>>,
) -> Result<Option<i32>, ZonalError> {
    let Some(v) = val else {
        return Ok(None);
    };
    match v {
        ZoneValue::Null => Ok(None),
        ZoneValue::Bool(b) => Ok(Some(i32::from(*b))),
        ZoneValue::Int(i) => i32::try_from(*i).map(Some).map_err(|_| ZonalError::InvalidClassId {
            value: i.to_string(),
            num_classes: 0,
        }),
        ZoneValue::UInt(u) => i32::try_from(*u).map(Some).map_err(|_| ZonalError::InvalidClassId {
            value: u.to_string(),
            num_classes: 0,
        }),
        ZoneValue::Float(f) => {
            if !f.is_finite() {
                return Ok(None);
            }
            if f.fract() != 0.0 || *f < i32::MIN as f64 || *f > i32::MAX as f64 {
                return Err(ZonalError::InvalidClassId {
                    value: f.to_string(),
                    num_classes: 0,
                });
            }
            Ok(Some(*f as i32))
        }
        ZoneValue::String(s) | ZoneValue::Json(s) => {
            if let Some(map) = class_map {
                map.get(s).copied().map(Some).ok_or_else(|| ZonalError::InvalidClassId {
                    value: s.clone(),
                    num_classes: map.len(),
                })
            } else {
                s.trim().parse::<i32>().map(Some).map_err(|_| ZonalError::InvalidClassId {
                    value: s.clone(),
                    num_classes: 0,
                })
            }
        }
    }
}

fn parse_class_id_usize(
    val: Option<&ZoneValue>,
    num_classes: usize,
    class_map: Option<&HashMap<String, usize>>,
) -> Result<Option<usize>, ZonalError> {
    let Some(v) = val else {
        return Ok(None);
    };
    let check_bounds = |idx: usize, raw: String| -> Result<Option<usize>, ZonalError> {
        if idx < num_classes {
            Ok(Some(idx))
        } else {
            Err(ZonalError::InvalidClassId {
                value: raw,
                num_classes,
            })
        }
    };
    match v {
        ZoneValue::Null => Ok(None),
        ZoneValue::Bool(b) => check_bounds(usize::from(*b), b.to_string()),
        ZoneValue::Int(i) => {
            if *i < 0 {
                return Err(ZonalError::InvalidClassId {
                    value: i.to_string(),
                    num_classes,
                });
            }
            check_bounds(*i as usize, i.to_string())
        }
        ZoneValue::UInt(u) => check_bounds(*u as usize, u.to_string()),
        ZoneValue::Float(f) => {
            if !f.is_finite() || f.fract() != 0.0 || *f < 0.0 || *f >= num_classes as f64 {
                return Err(ZonalError::InvalidClassId {
                    value: f.to_string(),
                    num_classes,
                });
            }
            Ok(Some(*f as usize))
        }
        ZoneValue::String(s) | ZoneValue::Json(s) => {
            let idx = if let Some(map) = class_map {
                map.get(s).copied().ok_or_else(|| ZonalError::InvalidClassId {
                    value: s.clone(),
                    num_classes,
                })?
            } else {
                s.trim().parse::<usize>().map_err(|_| ZonalError::InvalidClassId {
                    value: s.clone(),
                    num_classes,
                })?
            };
            check_bounds(idx, s.clone())
        }
    }
}

#[cfg(test)]
mod tests;
