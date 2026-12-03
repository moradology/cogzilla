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
    COV_EPS, RingToPixelOpts, densify_ring_lonlat_to_pixel, rasterize_exact_coverage, ring_area_px,
    traverse_segment_dda,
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
    target_crs: &'a CrsModel,
    source_crs: &'a CrsModel,
    c2p: Affine2D,
    same_crs: bool,
    is_target_geo: bool,
    grid_lon_bounds: Option<(f64, f64)>,
    width: usize,
    height: usize,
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
        let Some(c2p) = target_affine.invert() else {
            return Err(ZonalError::SingularTransform);
        };
        let w = width as usize;
        let h = height as usize;
        let pixels = w.checked_mul(h).ok_or(ZonalError::AllocationLimitExceeded {
            requested_bytes: usize::MAX,
            max_bytes: DEFAULT_MAX_BURN_BYTES,
        })?;

        let target = match &mode {
            BurnMode::Constant {
                background,
                all_touched,
                ..
            } => {
                let req = pixels.saturating_mul(std::mem::size_of::<i32>());
                if req > DEFAULT_MAX_BURN_BYTES {
                    return Err(ZonalError::AllocationLimitExceeded {
                        requested_bytes: req,
                        max_bytes: DEFAULT_MAX_BURN_BYTES,
                    });
                }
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
                let req = pixels.saturating_mul(std::mem::size_of::<i32>());
                if req > DEFAULT_MAX_BURN_BYTES {
                    return Err(ZonalError::AllocationLimitExceeded {
                        requested_bytes: req,
                        max_bytes: DEFAULT_MAX_BURN_BYTES,
                    });
                }
                let occupied = (*merge != BurnMerge::Last).then(|| OccupiedBits::new(pixels));
                BurnTarget::I32 {
                    data: vec![*background; pixels],
                    occupied,
                    merge: *merge,
                    all_touched: *all_touched,
                }
            }
            BurnMode::InstanceId { all_touched, merge } => {
                let req = pixels.saturating_mul(std::mem::size_of::<u32>());
                if req > DEFAULT_MAX_BURN_BYTES {
                    return Err(ZonalError::AllocationLimitExceeded {
                        requested_bytes: req,
                        max_bytes: DEFAULT_MAX_BURN_BYTES,
                    });
                }
                let occupied = (*merge != BurnMerge::Last).then(|| OccupiedBits::new(pixels));
                BurnTarget::U32 {
                    data: vec![0u32; pixels],
                    occupied,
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

        let is_target_geo = target_crs.is_geographic();
        let grid_lon_bounds = if is_target_geo {
            let corners = [
                target_affine.forward(0.0, 0.0),
                target_affine.forward(w as f64, 0.0),
                target_affine.forward(0.0, h as f64),
                target_affine.forward(w as f64, h as f64),
            ];
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            for (x, _) in corners {
                if x.is_finite() {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
            }
            (min_x.is_finite() && max_x.is_finite()).then_some((min_x, max_x))
        } else {
            None
        };

        Ok(Self {
            target_crs,
            source_crs,
            c2p,
            same_crs: same_crs(source_crs, target_crs),
            is_target_geo,
            grid_lon_bounds,
            width: w,
            height: h,
            mode,
            target,
        })
    }

    fn finish(self) -> BurnedLabels {
        let width = self.width as u32;
        let height = self.height as u32;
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
        let Some((c0, c1, r0, r1)) = projected.clamped_window(self.width, self.height) else {
            return Ok(());
        };
        let win_w = c1 - c0;
        let win_h = r1 - r0;

        match (&mut self.target, label) {
            (BurnTarget::FractionalF32 { data, .. }, FeatureLabel::ClassIdx(class_idx)) => {
                if projected.polys_px.is_empty() {
                    return Ok(());
                }
                let cov =
                    rasterize_exact_coverage(&projected.polys_px, &[], &[], c0, r0, win_w, win_h);
                let plane_offset = class_idx * (self.width * self.height);
                for lr in 0..win_h {
                    let dst_row = plane_offset + (r0 + lr) * self.width + c0;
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
                let all_touched = *all_touched;
                let w = self.width;
                let h = self.height;
                let mut emit = |col: usize, row: usize| {
                    let idx = row * w + col;
                    write_discrete(data, occupied.as_mut(), idx, val, merge);
                };
                rasterize_discrete(
                    &projected,
                    RasterWindow {
                        c0,
                        r0,
                        win_w,
                        win_h,
                        width: w,
                        height: h,
                    },
                    all_touched,
                    &mut emit,
                );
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
                let all_touched = *all_touched;
                let w = self.width;
                let h = self.height;
                let mut emit = |col: usize, row: usize| {
                    let idx = row * w + col;
                    write_discrete(data, occupied.as_mut(), idx, instance_id, merge);
                };
                rasterize_discrete(
                    &projected,
                    RasterWindow {
                        c0,
                        r0,
                        win_w,
                        win_h,
                        width: w,
                        height: h,
                    },
                    all_touched,
                    &mut emit,
                );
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

    fn lon_shifts_for_ring(&self, lonlat: &[(f64, f64)]) -> Vec<f64> {
        let Some((w, e)) = self.grid_lon_bounds else {
            return vec![0.0];
        };
        let mut rmin = f64::INFINITY;
        let mut rmax = f64::NEG_INFINITY;
        for &(lon, _) in lonlat {
            if lon.is_finite() {
                rmin = rmin.min(lon);
                rmax = rmax.max(lon);
            }
        }
        if !rmin.is_finite() {
            return vec![0.0];
        }
        let mut shifts = Vec::new();
        for s in [-360.0_f64, 0.0, 360.0] {
            if rmax + s >= w - 1e-9 && rmin + s <= e + 1e-9 {
                shifts.push(s);
            }
        }
        if shifts.is_empty() {
            shifts.push(0.0);
        }
        shifts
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
            let shifts = if self.is_target_geo {
                let outer_ll: Vec<(f64, f64)> = rings[0].iter().map(|&[x, y]| (x, y)).collect();
                self.lon_shifts_for_ring(&outer_ll)
            } else {
                vec![0.0]
            };
            for shift in shifts {
                let mut rings_px: Vec<Vec<(f64, f64)>> = Vec::with_capacity(rings.len());
                let mut outer_ok = true;
                for (ring_idx, ring) in rings.iter().enumerate() {
                    let mut rpx: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
                    for &[x, y] in ring {
                        let (px, py) = self.c2p.forward(x + shift, y);
                        if px.is_finite() && py.is_finite() {
                            rpx.push((px, py));
                        }
                    }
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
            return;
        }

        // Cross-CRS projection: source_crs -> lon/lat -> target_crs -> pixel.
        let mut rings_ll: Vec<Vec<(f64, f64)>> = Vec::with_capacity(rings.len());
        for (ring_idx, ring) in rings.iter().enumerate() {
            let mut ll: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
            for &[x, y] in ring {
                let (lon, lat) = self.source_crs.to_lonlat_deg(x, y);
                if lon.is_finite() && lat.is_finite() {
                    ll.push((lon, lat));
                }
            }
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

        let shifts = self.lon_shifts_for_ring(&rings_ll[0]);
        let densify_lonlat = !self.is_target_geo;
        for shift in shifts {
            let mut rings_px: Vec<Vec<(f64, f64)>> = Vec::with_capacity(rings_ll.len());
            let mut outer_ok = true;
            for (ring_idx, ll) in rings_ll.iter().enumerate() {
                let raw_px = densify_ring_lonlat_to_pixel(
                    ll,
                    &RingToPixelOpts {
                        crs: self.target_crs,
                        crs_to_pixel: &self.c2p,
                        gcp_poly: None,
                        is_geo_dataset: self.is_target_geo,
                        densify_lonlat,
                        lon_shift_deg: shift,
                        total_vertices_hint: total_verts,
                    },
                );
                let rpx: Vec<(f64, f64)> = raw_px
                    .into_iter()
                    .filter(|&(px, py)| px.is_finite() && py.is_finite())
                    .collect();
                if rpx.len() < 3 || ring_area_px(&rpx) <= COV_EPS {
                    if ring_idx == 0 {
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
            let mut lpx: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
            for &[x, y] in pts {
                let (px, py) = self.c2p.forward(x, y);
                if px.is_finite() && py.is_finite() {
                    out.include_cell_pt(px, py);
                    lpx.push((px, py));
                }
            }
            if lpx.len() >= 2 {
                out.lines_px.push(lpx);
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
        let shifts = self.lon_shifts_for_ring(&ll);
        let densify_lonlat = !self.is_target_geo;
        for shift in shifts {
            let lpx: Vec<(f64, f64)> = densify_ring_lonlat_to_pixel(
                &ll,
                &RingToPixelOpts {
                    crs: self.target_crs,
                    crs_to_pixel: &self.c2p,
                    gcp_poly: None,
                    is_geo_dataset: self.is_target_geo,
                    densify_lonlat,
                    lon_shift_deg: shift,
                    total_vertices_hint: total_verts,
                },
            )
            .into_iter()
            .filter(|&(px, py)| px.is_finite() && py.is_finite())
            .collect();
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
            let (px, py) = self.c2p.forward(x, y);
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
        let (tx, ty) = if self.is_target_geo {
            let adj_lon = if let Some((w, e)) = self.grid_lon_bounds {
                if lon < w && lon + 360.0 <= e {
                    lon + 360.0
                } else if lon > e && lon - 360.0 >= w {
                    lon - 360.0
                } else {
                    lon
                }
            } else {
                lon
            };
            (adj_lon, lat)
        } else {
            self.target_crs.from_lonlat_deg(lon, lat)
        };
        let (px, py) = self.c2p.forward(tx, ty);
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

#[derive(Clone, Copy)]
struct RasterWindow {
    c0: usize,
    r0: usize,
    win_w: usize,
    win_h: usize,
    width: usize,
    height: usize,
}

/// Rasterize projected polygons, lines, and points in discrete (`Constant`/`ClassId`/`InstanceId`) mode.
fn rasterize_discrete(
    projected: &ProjectedFeature,
    window: RasterWindow,
    all_touched: bool,
    emit: &mut impl FnMut(usize, usize),
) {
    let RasterWindow {
        c0,
        r0,
        win_w,
        win_h,
        width,
        height,
    } = window;
    if !projected.polys_px.is_empty() {
        if all_touched {
            // Exact sub-pixel coverage > 0 captures all interior + edge-touched cells with
            // non-zero overlap, and DDA along outer+hole ring edges guarantees zero-area boundary
            // touches are also marked.
            let cov = rasterize_exact_coverage(&projected.polys_px, &[], &[], c0, r0, win_w, win_h);
            for lr in 0..win_h {
                let row = r0 + lr;
                let base = lr * win_w;
                for lc in 0..win_w {
                    if cov[base + lc] > 0.0 {
                        emit(c0 + lc, row);
                    }
                }
            }
            for poly in &projected.polys_px {
                for ring in poly {
                    let n = ring.len();
                    for i in 0..n {
                        let (x0, y0) = ring[i];
                        let (x1, y1) = ring[(i + 1) % n];
                        traverse_segment_dda(x0, y0, x1, y1, width, height, emit);
                    }
                }
            }
        } else {
            // Center-point even-odd scanline fill per polygon across [outer, hole1, ...].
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
    }

    for line in &projected.lines_px {
        for seg in line.windows(2) {
            traverse_segment_dda(seg[0].0, seg[0].1, seg[1].0, seg[1].1, width, height, emit);
        }
    }

    for &(px, py) in &projected.pts_px {
        let col = px.floor() as isize;
        let row = py.floor() as isize;
        if col >= 0 && col < width as isize && row >= 0 && row < height as isize {
            emit(col as usize, row as usize);
        }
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
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<[f64; 2]> {
        vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    }

    fn feat(geom: ZoneGeometry, props: Vec<(&str, ZoneValue)>) -> ZoneFeature {
        let mut properties = BTreeMap::new();
        for (k, v) in props {
            properties.insert(k.to_string(), v);
        }
        ZoneFeature {
            id: None,
            properties,
            geometry: geom,
            srid: None,
        }
    }

    fn utm_grid(x0: f64, y_top: f64, res: f64) -> (CrsModel, Affine2D) {
        let crs = CrsModel::from_epsg(32610).unwrap();
        let affine = Affine2D {
            a: res,
            b: 0.0,
            c: x0,
            d: 0.0,
            e: -res,
            f: y_top,
        };
        (crs, affine)
    }

    #[test]
    fn utm_donut_center_vs_all_touched_vs_exact_fractional() {
        let (utm, affine) = utm_grid(500_000.0, 4_200_100.0, 10.0);
        // 10x10 grid covering [500_000..500_100] x [4_200_000..4_200_100] (10m pixels).
        // Outer square: [500_012..500_088] x [4_200_012..4_200_088] => 76m x 76m = 5776 m²
        // Inner hole:   [500_035..500_065] x [4_200_035..4_200_065] => 30m x 30m =  900 m²
        // Exact analytical area = 5776 - 900 = 4876 m² = 48.76 px.
        let outer = rect(500_012.0, 4_200_012.0, 500_088.0, 4_200_088.0);
        let hole = rect(500_035.0, 4_200_035.0, 500_065.0, 4_200_065.0);
        let f = feat(ZoneGeometry::Polygon(vec![outer, hole]), vec![]);

        let center = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            std::slice::from_ref(&f),
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap();
        let touched = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            std::slice::from_ref(&f),
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: true,
            },
        )
        .unwrap();
        let exact = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            std::slice::from_ref(&f),
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 0, // ignored when attribute is None
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap();

        let BurnedLabels::I32 { data: c_data, .. } = center else {
            panic!("expected I32");
        };
        let BurnedLabels::I32 { data: t_data, .. } = touched else {
            panic!("expected I32");
        };
        let BurnedLabels::FractionalF32 {
            data: e_data,
            classes,
            ..
        } = exact
        else {
            panic!("expected FractionalF32");
        };
        assert_eq!(classes, 1);

        // Center pixel (5, 5) is deep inside the hole -> must be 0 in all three modes!
        assert_eq!(c_data[5 * 10 + 5], 0);
        assert_eq!(t_data[5 * 10 + 5], 0);
        assert_eq!(e_data[5 * 10 + 5], 0.0);

        // all_touched must cover strictly more pixels than center-point on fractional boundaries.
        let c_sum: i32 = c_data.iter().sum();
        let t_sum: i32 = t_data.iter().sum();
        assert!(t_sum > c_sum, "all_touched ({t_sum}) should exceed center ({c_sum})");

        // ExactFractional area sum * res_x * res_y matches 4876.0 m² to < 1e-4.
        let exact_area_m2: f64 = e_data.iter().map(|&v| v as f64).sum::<f64>() * 100.0;
        assert!(
            (exact_area_m2 - 4876.0).abs() < 1e-3,
            "expected 4876.0 m², got {exact_area_m2}"
        );
    }

    #[test]
    fn merge_modes_and_first_with_class_equal_to_background() {
        let (utm, affine) = utm_grid(0.0, 10.0, 1.0);
        // Feature 1 covers [0..6] x [0..10] with class 0 (same as background = 0!).
        // Feature 2 covers [4..10] x [0..10] with class 5.
        let f1 = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 6.0, 10.0)]),
            vec![("cls", ZoneValue::Int(0))],
        );
        let f2 = feat(
            ZoneGeometry::Polygon(vec![rect(4.0, 0.0, 10.0, 10.0)]),
            vec![("cls", ZoneValue::Int(5))],
        );
        let feats = [f1, f2];

        // First: overlap [4..6] MUST stay 0 (occupied by f1), NOT overwritten by f2!
        let BurnedLabels::I32 { data: first, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &feats,
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 0,
                all_touched: false,
                merge: BurnMerge::First,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!(first[5 * 10 + 5], 0, "First must preserve class 0 over background=0");
        assert_eq!(first[5 * 10 + 8], 5);

        // Last: overlap [4..6] becomes 5.
        let BurnedLabels::I32 { data: last, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &feats,
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 0,
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!(last[5 * 10 + 5], 5);

        // MaxClassId: overlap [4..6] becomes max(0, 5) = 5.
        let BurnedLabels::I32 { data: max_id, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &feats,
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 0,
                all_touched: false,
                merge: BurnMerge::MaxClassId,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!(max_id[5 * 10 + 5], 5);

        // MinClassId: overlap [4..6] becomes min(0, 5) = 0; non-overlapping f2 is 5.
        let BurnedLabels::I32 { data: min_id, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &feats,
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 0,
                all_touched: false,
                merge: BurnMerge::MinClassId,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!(min_id[5 * 10 + 5], 0);
        assert_eq!(min_id[5 * 10 + 8], 5);
    }

    #[test]
    fn multipolygon_and_nested_geometry_collection_share_instance_id() {
        let (utm, affine) = utm_grid(0.0, 10.0, 1.0);
        let mp = ZoneGeometry::MultiPolygon(vec![
            vec![rect(0.0, 0.0, 2.0, 2.0)],
            vec![rect(8.0, 8.0, 10.0, 10.0)],
        ]);
        let gc = ZoneGeometry::GeometryCollection(vec![
            ZoneGeometry::Null,
            ZoneGeometry::GeometryCollection(vec![
                ZoneGeometry::Polygon(vec![rect(3.0, 3.0, 5.0, 5.0)]),
                ZoneGeometry::Point([6.5, 6.5]),
            ]),
        ]);
        let feats = [feat(mp, vec![]), feat(gc, vec![])];

        let BurnedLabels::U32 { data, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &feats,
            &utm,
            BurnMode::InstanceId {
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        // Both MultiPolygon parts have instance ID 1.
        assert_eq!(data[9 * 10 + 1], 1);
        assert_eq!(data[10 + 9], 1);
        // Both nested GeometryCollection parts (polygon + point) have instance ID 2.
        assert_eq!(data[6 * 10 + 4], 2);
        assert_eq!(data[3 * 10 + 6], 2);
        // Uncovered pixel is 0.
        assert_eq!(data[0], 0);
    }

    #[test]
    fn error_guards_nan_negative_allocation_singular_and_hole_preservation() {
        let (utm, affine) = utm_grid(0.0, 10.0, 1.0);

        // 1. Singular transform rejected
        let singular = Affine2D {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 0.0,
            f: 0.0,
        };
        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                singular,
                4,
                4,
                &[],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                }
            ),
            Err(ZonalError::SingularTransform)
        ));

        // 2. Oversized ExactFractional tensor rejected by AllocationLimitExceeded
        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                affine,
                100,
                100,
                &[],
                &utm,
                BurnMode::ExactFractional {
                    attribute: Some("cls"),
                    num_classes: 10,
                    class_map: None,
                    max_bytes: Some(1024),
                }
            ),
            Err(ZonalError::AllocationLimitExceeded { .. })
        ));

        // 3. Negative class ID: allowed in ClassId (-1 ignore label), rejected in ExactFractional
        let neg_feat = feat(
            ZoneGeometry::Polygon(vec![rect(1.0, 1.0, 5.0, 5.0)]),
            vec![("cls", ZoneValue::Int(-1))],
        );
        let BurnedLabels::I32 { data: neg_out, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            std::slice::from_ref(&neg_feat),
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 0,
                all_touched: false,
                merge: BurnMerge::MaxClassId,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!(neg_out[7 * 10 + 2], -1);

        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                affine,
                10,
                10,
                std::slice::from_ref(&neg_feat),
                &utm,
                BurnMode::ExactFractional {
                    attribute: Some("cls"),
                    num_classes: 3,
                    class_map: None,
                    max_bytes: None,
                }
            ),
            Err(ZonalError::InvalidClassId { .. })
        ));

        // 4. NaN & Null attributes skipped cleanly in ClassId
        let nan_feat = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
            vec![("cls", ZoneValue::Float(f64::NAN))],
        );
        let null_feat = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
            vec![("cls", ZoneValue::Null)],
        );
        let BurnedLabels::I32 { data: skip_out, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[nan_feat, null_feat],
            &utm,
            BurnMode::ClassId {
                attribute: "cls",
                class_map: None,
                background: 7,
                all_touched: false,
                merge: BurnMerge::Last,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert!(skip_out.iter().all(|&v| v == 7));

        // 5. Degenerate outer ring must NEVER promote hole ring to exterior
        let deg_outer = vec![[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]; // collinear, zero area
        let valid_hole = rect(2.0, 2.0, 8.0, 8.0);
        let hole_feat = feat(ZoneGeometry::Polygon(vec![deg_outer, valid_hole]), vec![]);
        let BurnedLabels::I32 { data: no_promo, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[hole_feat],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert!(no_promo.iter().all(|&v| v == 0));

        // 6. Non-finite input coordinate rejected with InvalidGeometry
        let bad_coord = feat(ZoneGeometry::Point([f64::NAN, 5.0]), vec![]);
        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                affine,
                10,
                10,
                &[bad_coord],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                }
            ),
            Err(ZonalError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn burn_zone_iter_streaming_and_antimeridian() {
        let geo = CrsModel::Geographic;
        // Grid spanning [178..182] x [-2..2] (crosses +180 antimeridian)
        let affine = Affine2D {
            a: 0.5,
            b: 0.0,
            c: 178.0,
            d: 0.0,
            e: -0.5,
            f: 2.0,
        };
        // Feature encoded on the western side [-180..-178.5] x [-1..1], shifting +360 into [180..181.5]
        let f_west = feat(
            ZoneGeometry::Polygon(vec![rect(-180.0, -1.0, -178.5, 1.0)]),
            vec![("cls", ZoneValue::String("water".into()))],
        );
        let mut class_map = HashMap::new();
        class_map.insert("water".to_string(), 1usize);

        let iter = vec![Ok(f_west)].into_iter();
        let BurnedLabels::FractionalF32 {
            data: geo_data,
            classes: geo_classes,
            width,
            height,
        } = burn_zone_iter_to_grid(
            &geo,
            affine,
            8,
            8,
            iter,
            &geo,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 2,
                class_map: Some(&class_map),
                max_bytes: None,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!((geo_classes, width, height), (2, 8, 8));
        // 1.5 deg * 2.0 deg / (0.5 * 0.5 deg²/px) = 12.0 px on class plane 1
        let geo_plane1_sum: f32 = geo_data[64..].iter().sum();
        assert!(
            (geo_plane1_sum as f64 - 12.0).abs() < 1e-3,
            "expected 12.0 px on same-CRS antimeridian plane 1, got {geo_plane1_sum}"
        );

        // Actual geographic antimeridian test: source in EPSG:3857 polygon at [-180..-178.5] lon
        let p0 = CrsModel::Epsg3857.from_lonlat_deg(-179.9, -1.0);
        let p1 = CrsModel::Epsg3857.from_lonlat_deg(-178.5, 1.0);
        let f_merc = feat(
            ZoneGeometry::Polygon(vec![rect(p0.0, p0.1, p1.0, p1.1)]),
            vec![("cls", ZoneValue::String("water".into()))],
        );
        let BurnedLabels::FractionalF32 { data, classes, .. } = burn_zone_iter_to_grid(
            &geo,
            affine,
            8,
            8,
            vec![Ok(f_merc)],
            &CrsModel::Epsg3857,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 2,
                class_map: Some(&class_map),
                max_bytes: None,
            },
        )
        .unwrap()
        else {
            panic!();
        };
        assert_eq!(classes, 2);
        let plane0_sum: f32 = data[..64].iter().sum();
        let plane1_sum: f32 = data[64..].iter().sum();
        assert_eq!(plane0_sum, 0.0);
        // 1.4 deg * 2.0 deg / (0.5 * 0.5 deg²/px) = 11.2 px
        assert!(
            (plane1_sum as f64 - 11.2).abs() < 0.25,
            "expected ~11.2 px on antimeridian plane 1, got {plane1_sum}"
        );
    }

    #[test]
    fn empty_out_of_bounds_and_zero_dimension_burn_edge_cases() {
        let (utm, affine) = utm_grid(0.0, 10.0, 1.0);

        // Zero width or height is rejected with BadRequest.
        for (w, h) in [(0, 4), (4, 0), (0, 0)] {
            assert!(matches!(
                burn_zones_to_grid(
                    &utm,
                    affine,
                    w,
                    h,
                    &[],
                    &utm,
                    BurnMode::Constant {
                        fill_value: 1,
                        background: 0,
                        all_touched: false,
                    }
                ),
                Err(ZonalError::BadRequest(_))
            ));
        }

        // Empty polygon, Null geometry, and completely out-of-bounds polygon leave background untouched.
        let empty_poly = feat(ZoneGeometry::Polygon(vec![]), vec![("cls", ZoneValue::Int(2))]);
        let null_geom = feat(ZoneGeometry::Null, vec![("cls", ZoneValue::Int(2))]);
        let oob_poly = feat(
            ZoneGeometry::Polygon(vec![rect(50.0, 50.0, 60.0, 60.0)]),
            vec![("cls", ZoneValue::Int(2))],
        );
        let feats = [empty_poly, null_geom, oob_poly];

        let BurnedLabels::I32 { data, .. } = burn_zones_to_grid(
            &utm,
            affine,
            8,
            8,
            &feats,
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: -9,
                all_touched: true,
            },
        )
        .unwrap()
        else {
            panic!("expected I32");
        };
        assert!(data.iter().all(|&v| v == -9));

        let BurnedLabels::FractionalF32 { data: fdata, .. } = burn_zones_to_grid(
            &utm,
            affine,
            8,
            8,
            &feats,
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 3,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap()
        else {
            panic!("expected FractionalF32");
        };
        assert!(fdata.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn multi_hole_polygon_and_overlapping_zones_fractional_and_instance_merge() {
        let (utm, affine) = utm_grid(0.0, 10.0, 1.0);

        // Outer [0..10]x[0..10] (100 px) with two disjoint holes:
        // hole1: [1..3]x[1..3] (4 px), hole2: [6..9]x[6..9] (9 px) => exact area = 87.0 px.
        let multi_hole = feat(
            ZoneGeometry::Polygon(vec![
                rect(0.0, 0.0, 10.0, 10.0),
                rect(1.0, 1.0, 3.0, 3.0),
                rect(6.0, 6.0, 9.0, 9.0),
            ]),
            vec![],
        );
        let BurnedLabels::FractionalF32 { data, .. } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[multi_hole],
            &utm,
            BurnMode::ExactFractional {
                attribute: None,
                num_classes: 1,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap()
        else {
            panic!("expected FractionalF32");
        };
        let total: f64 = data.iter().map(|&v| v as f64).sum();
        assert!((total - 87.0).abs() < 1e-4, "expected 87.0 px, got {total}");
        // Centers of both holes must be 0.0 (y=10-row => hole1 y in [1..3] is rows 7..9, hole2 y in [6..9] is rows 1..4).
        assert_eq!(data[8 * 10 + 1], 0.0);
        assert_eq!(data[2 * 10 + 7], 0.0);

        // Overlapping zones on separate classes in ExactFractional accumulate independently per plane.
        let z0 = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 6.0, 10.0)]),
            vec![("cls", ZoneValue::Int(0))],
        );
        let z1 = feat(
            ZoneGeometry::Polygon(vec![rect(4.0, 0.0, 10.0, 10.0)]),
            vec![("cls", ZoneValue::Int(1))],
        );
        let BurnedLabels::FractionalF32 {
            data: frac,
            classes,
            ..
        } = burn_zones_to_grid(
            &utm,
            affine,
            10,
            10,
            &[z0.clone(), z1.clone()],
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 2,
                class_map: None,
                max_bytes: None,
            },
        )
        .unwrap()
        else {
            panic!("expected FractionalF32");
        };
        assert_eq!(classes, 2);
        // Overlap column x=4..6 has 1.0 on BOTH plane 0 and plane 1.
        assert_eq!(frac[5 * 10 + 4], 1.0);
        assert_eq!(frac[100 + 5 * 10 + 4], 1.0);

        // Overlapping zones in InstanceId: First keeps 1, Last/MaxClassId keeps 2, MinClassId keeps 1.
        for (merge, expected_overlap) in [
            (BurnMerge::First, 1u32),
            (BurnMerge::Last, 2u32),
            (BurnMerge::MaxClassId, 2u32),
            (BurnMerge::MinClassId, 1u32),
        ] {
            let BurnedLabels::U32 { data: inst, .. } = burn_zones_to_grid(
                &utm,
                affine,
                10,
                10,
                &[z0.clone(), z1.clone()],
                &utm,
                BurnMode::InstanceId {
                    all_touched: false,
                    merge,
                },
            )
            .unwrap()
            else {
                panic!("expected U32");
            };
            assert_eq!(inst[5 * 10 + 4], expected_overlap, "merge={merge}");
            assert_eq!(inst[5 * 10 + 1], 1, "merge={merge}");
            assert_eq!(inst[5 * 10 + 8], 2, "merge={merge}");
        }
    }

    fn unwrap_i32(labels: BurnedLabels) -> Vec<i32> {
        match labels {
            BurnedLabels::I32 { data, .. } => data,
            other => panic!("expected BurnedLabels::I32, got {other:?}"),
        }
    }

    fn unwrap_u32(labels: BurnedLabels) -> Vec<u32> {
        match labels {
            BurnedLabels::U32 { data, .. } => data,
            other => panic!("expected BurnedLabels::U32, got {other:?}"),
        }
    }

    fn unwrap_f32(labels: BurnedLabels) -> Vec<f32> {
        match labels {
            BurnedLabels::FractionalF32 { data, .. } => data,
            other => panic!("expected BurnedLabels::FractionalF32, got {other:?}"),
        }
    }

    #[test]
    fn concave_l_shape_center_rasterization() {
        let (utm, affine) = utm_grid(0.0, 5.0, 1.0);
        // 6x5 north-up grid: col c has center x = c + 0.5, row r has center y = 4.5 - r.
        // Concave L-shape: vertical stem x in [1..3], y in [0..4] + bottom arm x in [1..5], y in [0..2].
        let l_ring = vec![
            [1.0, 0.0],
            [5.0, 0.0],
            [5.0, 2.0],
            [3.0, 2.0],
            [3.0, 4.0],
            [1.0, 4.0],
            [1.0, 0.0],
        ];
        let f = feat(ZoneGeometry::Polygon(vec![l_ring]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                6,
                5,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            0, 0, 0, 0, 0, 0, // r=0, y=4.5
            0, 1, 1, 0, 0, 0, // r=1, y=3.5
            0, 1, 1, 0, 0, 0, // r=2, y=2.5 (concave notch at c=3,4)
            0, 1, 1, 1, 1, 0, // r=3, y=1.5
            0, 1, 1, 1, 1, 0, // r=4, y=0.5
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn right_triangle_center_rasterization() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // 5x4 north-up grid; hypotenuse 4x + 5y = 20 => x_hi(y) = 5 - 1.25y.
        // No pixel center lies on the hypotenuse.
        let tri = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
        let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                5,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 0, 0, 0, 0, // r=0, y=3.5 -> x_hi=0.625
            1, 1, 0, 0, 0, // r=1, y=2.5 -> x_hi=1.875
            1, 1, 1, 0, 0, // r=2, y=1.5 -> x_hi=3.125
            1, 1, 1, 1, 0, // r=3, y=0.5 -> x_hi=4.375
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn right_triangle_all_touched_rasterization() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let tri = vec![[0.0, 0.0], [5.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
        let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                5,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: true,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 1, 0, 0, 0, // r=0, y in [3..4] -> x_hi in [0..1.25]
            1, 1, 1, 0, 0, // r=1, y in [2..3] -> x_hi in [1.25..2.5]
            1, 1, 1, 1, 0, // r=2, y in [1..2] -> x_hi in [2.5..3.75]
            1, 1, 1, 1, 1, // r=3, y in [0..1] -> x_hi in [3.75..5.0]
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn right_triangle_exact_fractional_coverage() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // 4x4 grid, right triangle x >= 0, y >= 0, x + y <= 4 (exact area = 8.0 px).
        let tri = vec![[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [0.0, 0.0]];
        let f = feat(ZoneGeometry::Polygon(vec![tri]), vec![]);
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected: [f32; 16] = [
            0.5, 0.0, 0.0, 0.0,
            1.0, 0.5, 0.0, 0.0,
            1.0, 1.0, 0.5, 0.0,
            1.0, 1.0, 1.0, 0.5,
        ];
        for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "pixel {i}: expected {want}, got {got}"
            );
        }
        let total: f64 = data.iter().map(|&v| v as f64).sum();
        assert!((total - 8.0).abs() < 1e-5, "expected total 8.0, got {total}");
    }

    #[test]
    fn asymmetric_hole_center_rasterization() {
        let (utm, affine) = utm_grid(0.0, 5.0, 1.0);
        // Outer covers full 5x5 grid; off-center hole in top-left quadrant: x in [1..3], y in [3..4] (row 1, cols 1..2).
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 5.0, 5.0), rect(1.0, 3.0, 3.0, 4.0)]),
            vec![],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                5,
                5,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 3,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            3, 3, 3, 3, 3,
            3, 0, 0, 3, 3,
            3, 3, 3, 3, 3,
            3, 3, 3, 3, 3,
            3, 3, 3, 3, 3,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn asymmetric_multipolygon_exact_fractional() {
        let (utm, affine) = utm_grid(0.0, 5.0, 1.0);
        // Part 1: top-left [0..2] x [3..5] = 4.0 px (rows 0..2, cols 0..2).
        // Part 2: bottom-right [3.5..5.0] x [0..1.5] = 2.25 px (rows 3..5, cols 3..5).
        let mp = ZoneGeometry::MultiPolygon(vec![
            vec![rect(0.0, 3.0, 2.0, 5.0)],
            vec![rect(3.5, 0.0, 5.0, 1.5)],
        ]);
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                5,
                5,
                &[feat(mp, vec![])],
                &utm,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        assert!((data[0] - 1.0).abs() < 1e-5);
        assert!((data[3 * 5 + 3] - 0.25).abs() < 1e-5);
        assert!((data[3 * 5 + 4] - 0.5).abs() < 1e-5);
        assert!((data[4 * 5 + 3] - 0.5).abs() < 1e-5);
        assert!((data[4 * 5 + 4] - 1.0).abs() < 1e-5);
        assert_eq!(data[2 * 5 + 2], 0.0);
        let total: f64 = data.iter().map(|&v| v as f64).sum();
        assert!(
            (total - 6.25).abs() < 1e-5,
            "expected total 6.25, got {total}"
        );
    }

    #[test]
    fn clipping_partially_outside_center() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // Extends past left (x=-2) and top (y=6); inside 4x4 grid covers x in [0..2], y in [2..4] (rows 0..2, cols 0..2).
        let f = feat(ZoneGeometry::Polygon(vec![rect(-2.0, 2.0, 2.0, 6.0)]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 1, 0, 0,
            1, 1, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn clipping_partially_outside_exact_fractional() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // Extends past right (x=6) and bottom (y=-1); clipped to [2.5..4.0] x [0.0..1.5] => 2.25 px.
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(2.5, -1.0, 6.0, 1.5)]),
            vec![],
        );
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected: [f32; 16] = [
            0.0, 0.0, 0.0,  0.0,
            0.0, 0.0, 0.0,  0.0,
            0.0, 0.0, 0.25, 0.5,
            0.0, 0.0, 0.5,  1.0,
        ];
        for (i, (&got, &want)) in data.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "pixel {i}: expected {want}, got {got}"
            );
        }
        let total: f64 = data.iter().map(|&v| v as f64).sum();
        assert!((total - 2.25).abs() < 1e-5, "expected 2.25, got {total}");
    }

    #[test]
    fn oversized_polygon_covers_entire_grid_exact() {
        let (utm, affine) = utm_grid(0.0, 3.0, 1.0);
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(-50.0, -50.0, 50.0, 50.0)]),
            vec![],
        );
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                3,
                &[f],
                &utm,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        assert_eq!(data.len(), 12);
        assert!(data.iter().all(|&v| (v - 1.0).abs() < 1e-5));
    }

    #[test]
    fn subpixel_polygon_missed_by_center_mode() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // Lies strictly inside pixel (c=1, r=1) = [1..2] x [2..3], avoiding center (1.5, 2.5).
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
            vec![],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        assert!(data.iter().all(|&v| v == 0));
    }

    #[test]
    fn subpixel_polygon_captured_by_all_touched() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
            vec![],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: true,
                },
            )
            .unwrap(),
        );
        let mut expected = vec![0; 16];
        expected[4 + 1] = 1;
        assert_eq!(data, expected);
    }

    #[test]
    fn subpixel_polygon_exact_fractional_area() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // 0.3 x 0.3 = 0.09 inside pixel (c=1, r=1).
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(1.1, 2.1, 1.4, 2.4)]),
            vec![],
        );
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        for (i, &v) in data.iter().enumerate() {
            let want = if i == 4 + 1 { 0.09 } else { 0.0 };
            assert!((v - want).abs() < 1e-5, "pixel {i}: expected {want}, got {v}");
        }
    }

    #[test]
    fn multipoint_burns_floor_cells() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // [0.2, 3.8] -> (c=0, r=0); [3.9, 0.1] -> (c=3, r=3).
        let f = feat(ZoneGeometry::MultiPoint(vec![[0.2, 3.8], [3.9, 0.1]]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 9,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        let mut expected = vec![0; 16];
        expected[0] = 9;
        expected[3 * 4 + 3] = 9;
        assert_eq!(data, expected);
    }

    #[test]
    fn out_of_bounds_points_are_clipped() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let f = feat(
            ZoneGeometry::MultiPoint(vec![[-0.5, 2.0], [4.5, 2.0], [2.0, -0.1], [2.0, 4.1]]),
            vec![],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 9,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        assert!(data.iter().all(|&v| v == 0));
    }

    #[test]
    fn linestring_diagonal_dda_rasterization() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // From (0.5, 3.5) -> pixel (0.5, 0.5) to (3.5, 0.5) -> pixel (3.5, 3.5).
        let f = feat(
            ZoneGeometry::LineString(vec![[0.5, 3.5], [3.5, 0.5]]),
            vec![],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn multilinestring_burns_all_segments() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        // Horizontal segment across row 0 (y=3.5) + vertical segment down col 3 (x=3.5).
        let f = feat(
            ZoneGeometry::MultiLineString(vec![
                vec![[0.2, 3.5], [2.8, 3.5]],
                vec![[3.5, 2.8], [3.5, 0.2]],
            ]),
            vec![],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f],
                &utm,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 1, 1, 0,
            0, 0, 0, 1,
            0, 0, 0, 1,
            0, 0, 0, 1,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn exact_fractional_rejects_non_polygon_geometries() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let non_polys = [
            ZoneGeometry::Point([1.5, 1.5]),
            ZoneGeometry::MultiPoint(vec![[1.5, 1.5]]),
            ZoneGeometry::LineString(vec![[0.5, 0.5], [3.5, 3.5]]),
            ZoneGeometry::MultiLineString(vec![vec![[0.5, 0.5], [3.5, 3.5]]]),
        ];
        for geom in non_polys {
            let res = burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[feat(geom, vec![])],
                &utm,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            );
            assert!(
                matches!(
                    res,
                    Err(ZonalError::UnsupportedGeometry {
                        mode: "ExactFractional",
                        ..
                    })
                ),
                "expected UnsupportedGeometry, got {res:?}"
            );
        }
    }

    #[test]
    fn empty_feature_slice_returns_background() {
        let (utm, affine) = utm_grid(0.0, 3.0, 1.0);
        let labels = burn_zones_to_grid(
            &utm,
            affine,
            4,
            3,
            &[],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: -42,
                all_touched: false,
            },
        )
        .unwrap();
        assert_eq!(
            labels,
            BurnedLabels::I32 {
                data: vec![-42; 12],
                width: 4,
                height: 3,
            }
        );
    }

    #[test]
    fn class_id_string_class_map_lookup() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let mut map = HashMap::new();
        map.insert("forest".to_string(), 10);
        map.insert("water".to_string(), 20);

        let f_forest = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]),
            vec![("landcover", ZoneValue::String("forest".into()))],
        );
        let f_water = feat(
            ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]),
            vec![("landcover", ZoneValue::String("water".into()))],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f_forest, f_water],
                &utm,
                BurnMode::ClassId {
                    attribute: "landcover",
                    class_map: Some(&map),
                    background: -1,
                    all_touched: false,
                    merge: BurnMerge::Last,
                },
            )
            .unwrap(),
        );
        assert_eq!(data[0], 10);
        assert_eq!(data[3 * 4 + 3], 20);
        assert_eq!(data[3], -1);

        let f_unknown = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
            vec![("landcover", ZoneValue::String("urban".into()))],
        );
        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f_unknown],
                &utm,
                BurnMode::ClassId {
                    attribute: "landcover",
                    class_map: Some(&map),
                    background: -1,
                    all_touched: false,
                    merge: BurnMerge::Last,
                },
            ),
            Err(ZonalError::InvalidClassId { .. })
        ));
    }

    #[test]
    fn class_id_parses_scalar_zone_values() {
        let (utm, affine) = utm_grid(0.0, 1.0, 1.0);
        let cases = [
            (ZoneValue::Bool(true), 1),
            (ZoneValue::Bool(false), 0),
            (ZoneValue::UInt(42), 42),
            (ZoneValue::Float(3.0), 3),
            (ZoneValue::String(" -7 ".into()), -7),
        ];
        for (val, expected) in cases {
            let f = feat(
                ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
                vec![("cls", val)],
            );
            let data = unwrap_i32(
                burn_zones_to_grid(
                    &utm,
                    affine,
                    1,
                    1,
                    &[f],
                    &utm,
                    BurnMode::ClassId {
                        attribute: "cls",
                        class_map: None,
                        background: 99,
                        all_touched: false,
                        merge: BurnMerge::Last,
                    },
                )
                .unwrap(),
            );
            assert_eq!(data[0], expected);
        }

        let frac_feat = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 1.0)]),
            vec![("cls", ZoneValue::Float(1.5))],
        );
        assert!(matches!(
            burn_zones_to_grid(
                &utm,
                affine,
                1,
                1,
                &[frac_feat],
                &utm,
                BurnMode::ClassId {
                    attribute: "cls",
                    class_map: None,
                    background: 99,
                    all_touched: false,
                    merge: BurnMerge::Last,
                },
            ),
            Err(ZonalError::InvalidClassId { .. })
        ));
    }

    #[test]
    fn exact_fractional_same_class_overlap_clamps_to_one() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let f1 = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 3.0, 4.0)]),
            vec![("cls", ZoneValue::Int(0))],
        );
        let f2 = feat(
            ZoneGeometry::Polygon(vec![rect(1.0, 0.0, 4.0, 4.0)]),
            vec![("cls", ZoneValue::Int(0))],
        );
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &[f1, f2],
                &utm,
                BurnMode::ExactFractional {
                    attribute: Some("cls"),
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        assert!(
            data.iter().all(|&v| (v - 1.0).abs() < 1e-5),
            "overlapping same-class polygons must clamp to 1.0, got {data:?}"
        );
    }

    #[test]
    fn exact_fractional_rejects_zero_num_classes_with_attribute() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let res = burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[],
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 0,
                class_map: None,
                max_bytes: None,
            },
        );
        assert!(matches!(res, Err(ZonalError::BadRequest(_))));
    }

    #[test]
    fn exact_fractional_rejects_out_of_range_class_index() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)]),
            vec![("cls", ZoneValue::Int(3))],
        );
        let res = burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[f],
            &utm,
            BurnMode::ExactFractional {
                attribute: Some("cls"),
                num_classes: 3,
                class_map: None,
                max_bytes: None,
            },
        );
        assert!(matches!(
            res,
            Err(ZonalError::InvalidClassId { num_classes: 3, .. })
        ));
    }

    #[test]
    fn instance_id_skips_null_geometry_without_incrementing() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let feats = [
            feat(ZoneGeometry::Null, vec![]),
            feat(ZoneGeometry::Polygon(vec![rect(0.0, 2.0, 2.0, 4.0)]), vec![]),
            feat(ZoneGeometry::Null, vec![]),
            feat(ZoneGeometry::Polygon(vec![rect(2.0, 0.0, 4.0, 2.0)]), vec![]),
        ];
        let data = unwrap_u32(
            burn_zones_to_grid(
                &utm,
                affine,
                4,
                4,
                &feats,
                &utm,
                BurnMode::InstanceId {
                    all_touched: false,
                    merge: BurnMerge::Last,
                },
            )
            .unwrap(),
        );
        assert_eq!(data[0], 1);
        assert_eq!(data[3 * 4 + 3], 2);
        assert_eq!(data[3], 0);
    }

    #[test]
    fn occupied_bits_multi_word_first_merge() {
        let (utm, affine) = utm_grid(0.0, 10.0, 1.0);
        // Feature 1 covers bottom rows (idx 70..100, in word 1 of OccupiedBits) with class 0 == background.
        // Feature 2 covers the entire grid with class 5.
        let f1 = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 3.0)]),
            vec![("cls", ZoneValue::Int(0))],
        );
        let f2 = feat(
            ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 10.0, 10.0)]),
            vec![("cls", ZoneValue::Int(5))],
        );
        let data = unwrap_i32(
            burn_zones_to_grid(
                &utm,
                affine,
                10,
                10,
                &[f1, f2],
                &utm,
                BurnMode::ClassId {
                    attribute: "cls",
                    class_map: None,
                    background: 0,
                    all_touched: false,
                    merge: BurnMerge::First,
                },
            )
            .unwrap(),
        );
        // Row 8, col 5 -> idx = 85 (> 64) must stay 0 (first feature).
        assert_eq!(data[8 * 10 + 5], 0);
        // Row 2, col 5 -> idx = 25 (only covered by f2) must be 5.
        assert_eq!(data[2 * 10 + 5], 5);
    }

    #[test]
    fn geometry_collection_exceeding_max_depth_rejected() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let mut g = ZoneGeometry::Point([1.5, 1.5]);
        for _ in 0..=MAX_GEOM_COLLECTION_DEPTH {
            g = ZoneGeometry::GeometryCollection(vec![g]);
        }
        let res = burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[feat(g, vec![])],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        );
        assert!(matches!(res, Err(ZonalError::InvalidGeometry(_))));
    }

    #[test]
    fn geometry_collection_exceeding_max_leaves_rejected() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let leaves: Vec<ZoneGeometry> = (0..=MAX_GEOM_COLLECTION_LEAVES)
            .map(|_| ZoneGeometry::Point([1.5, 1.5]))
            .collect();
        let g = ZoneGeometry::GeometryCollection(leaves);
        let res = burn_zones_to_grid(
            &utm,
            affine,
            4,
            4,
            &[feat(g, vec![])],
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        );
        assert!(matches!(res, Err(ZonalError::InvalidGeometry(_))));
    }

    #[test]
    fn burn_zone_iter_propagates_stream_error() {
        let (utm, affine) = utm_grid(0.0, 4.0, 1.0);
        let iter = vec![
            Ok(feat(
                ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 2.0)]),
                vec![],
            )),
            Err(ZonalError::BadRequest("upstream failure".into())),
        ];
        let res = burn_zone_iter_to_grid(
            &utm,
            affine,
            4,
            4,
            iter,
            &utm,
            BurnMode::Constant {
                fill_value: 1,
                background: 0,
                all_touched: false,
            },
        );
        assert!(matches!(res, Err(ZonalError::BadRequest(_))));
    }

    #[test]
    fn non_square_pixel_affine_exact_fractional() {
        let crs = CrsModel::from_epsg(32610).unwrap();
        // Anisotropic pixels: 2m wide (a=2.0), 5m tall (e=-5.0), origin (100, 1020), 5x4 grid.
        let affine = Affine2D {
            a: 2.0,
            b: 0.0,
            c: 100.0,
            d: 0.0,
            e: -5.0,
            f: 1020.0,
        };
        // Polygon [101..107] x [1002.5..1017.5] maps to pixel box [0.5..3.5] x [0.5..3.5] => 9.0 px.
        let f = feat(
            ZoneGeometry::Polygon(vec![rect(101.0, 1002.5, 107.0, 1017.5)]),
            vec![],
        );
        let data = unwrap_f32(
            burn_zones_to_grid(
                &crs,
                affine,
                5,
                4,
                &[f],
                &crs,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        assert!((data[0] - 0.25).abs() < 1e-5); // corner (0,0)
        assert!((data[1] - 0.5).abs() < 1e-5); // top edge (1,0)
        assert!((data[5 + 1] - 1.0).abs() < 1e-5); // interior (1,1)
        assert_eq!(data[4], 0.0); // col 4 untouched
        let total: f64 = data.iter().map(|&v| v as f64).sum();
        assert!((total - 9.0).abs() < 1e-5, "expected 9.0 px, got {total}");
    }

    #[test]
    fn south_up_affine_rasterization() {
        let crs = CrsModel::from_epsg(32610).unwrap();
        // South-up grid: e = +1.0, so world y increases with pixel row index.
        let affine = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: 1.0,
            f: 0.0,
        };
        // Polygon [0..2] x [0..1] must land on row 0 (cols 0..2), NOT row 3.
        let f = feat(ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 2.0, 1.0)]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &crs,
                affine,
                4,
                4,
                &[f],
                &crs,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 1, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn rotated_affine_rasterization() {
        let crs = CrsModel::from_epsg(32610).unwrap();
        // Axis-swapped affine: world_x = py, world_y = px.
        let affine = Affine2D {
            a: 0.0,
            b: 1.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        };
        // World [0..1] x [0..3] => pixel py in [0..1], px in [0..3] => row 0, cols 0..3.
        let f = feat(ZoneGeometry::Polygon(vec![rect(0.0, 0.0, 1.0, 3.0)]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &crs,
                affine,
                4,
                4,
                &[f],
                &crs,
                BurnMode::Constant {
                    fill_value: 1,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        #[rustfmt::skip]
        let expected = vec![
            1, 1, 1, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        assert_eq!(data, expected);
    }

    #[test]
    fn cross_crs_geographic_to_utm_exact_fractional() {
        let (utm, affine) = utm_grid(500_000.0, 4_200_100.0, 10.0);
        // Interior 60m x 60m UTM square [500_020..500_080] x [4_200_020..4_200_080] = 36.0 px.
        let corners_utm = [
            (500_020.0, 4_200_020.0),
            (500_080.0, 4_200_020.0),
            (500_080.0, 4_200_080.0),
            (500_020.0, 4_200_080.0),
            (500_020.0, 4_200_020.0),
        ];
        let ring_ll: Vec<[f64; 2]> = corners_utm
            .iter()
            .map(|&(x, y)| {
                let (lon, lat) = utm.to_lonlat_deg(x, y);
                [lon, lat]
            })
            .collect();
        let f = feat(ZoneGeometry::Polygon(vec![ring_ll]), vec![]);
        let data = unwrap_f32(
            burn_zones_to_grid(
                &utm,
                affine,
                10,
                10,
                &[f],
                &CrsModel::Geographic,
                BurnMode::ExactFractional {
                    attribute: None,
                    num_classes: 1,
                    class_map: None,
                    max_bytes: None,
                },
            )
            .unwrap(),
        );
        let total: f64 = data.iter().map(|&v| v as f64).sum();
        assert!(
            (total - 36.0).abs() < 0.05,
            "expected ~36.0 px for 60m x 60m reprojected square, got {total}"
        );
        assert!((data[5 * 10 + 5] - 1.0).abs() < 1e-4);
        assert_eq!(data[0], 0.0);
    }

    #[test]
    fn cross_crs_mercator_point_to_geographic_grid() {
        let geo = CrsModel::Geographic;
        // 4x4 geographic grid spanning lon [0..4], lat [0..4] (1 deg pixels, north-up).
        let affine = Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 4.0,
        };
        // Point at lon=2.5, lat=1.5 => col=2, row=2 in geographic grid.
        let (mx, my) = CrsModel::Epsg3857.from_lonlat_deg(2.5, 1.5);
        let f = feat(ZoneGeometry::Point([mx, my]), vec![]);
        let data = unwrap_i32(
            burn_zones_to_grid(
                &geo,
                affine,
                4,
                4,
                &[f],
                &CrsModel::Epsg3857,
                BurnMode::Constant {
                    fill_value: 7,
                    background: 0,
                    all_touched: false,
                },
            )
            .unwrap(),
        );
        let mut expected = vec![0; 16];
        expected[2 * 4 + 2] = 7;
        assert_eq!(data, expected);
    }
}
