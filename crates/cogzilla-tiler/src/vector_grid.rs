//! Sampled scalar grids for vector extraction (contours, isobands, polygonize).
//!
//! The tiler samples rasters in three layouts: GDAL pixel centers (`(col + 0.5, row + 0.5)`
//! over the bbox), pixel classes (the same placement, any non-empty size, for polygonize), and
//! tile-corner vertex lattices spanning the exact bbox edges so neighbouring tiles share
//! boundary vertices. [`ContourGrid`] keeps the samples with their layout and hands them to
//! [`isoline`](cogzilla_kernel::vector) as a node grid (contours / isobands) or a cell grid
//! (polygonize).

use crate::error::TilerError;
use cogzilla_kernel::vector::{
    CellGrid, ClassPolygons, Contour, Error as ExtractionError, GridError, Isoband, Limits,
    NodeGrid,
};

// Preserve the public string errors while keeping extraction failures typed for the encoders.
#[derive(Debug, thiserror::Error)]
pub(crate) enum VectorError {
    #[error(transparent)]
    Grid(#[from] GridError),
    #[error(transparent)]
    Extraction(#[from] ExtractionError),
}

impl From<VectorError> for TilerError {
    fn from(err: VectorError) -> Self {
        match err {
            VectorError::Grid(_)
            | VectorError::Extraction(
                ExtractionError::NonFiniteLevel { .. } | ExtractionError::UnsortedBreaks { .. },
            ) => Self::BadRequest(err.to_string()),
            VectorError::Extraction(ExtractionError::LimitExceeded { .. }) => {
                Self::LimitExceeded(err.to_string())
            }
            VectorError::Extraction(_) => Self::Internal(err.to_string()),
        }
    }
}

/// Vertex cap used when a caller passes `0` ("default") for `max_vertices`.
pub const DEFAULT_MAX_CONTOUR_VERTICES: usize = 500_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// Samples at pixel centers; at least 2x2.
    PixelCenters,
    /// Samples at pixel centers; any non-empty size (polygonize traces pixel edges).
    PixelClasses,
    /// Samples on a corner lattice spanning the exact bbox edges; at least 2x2.
    VertexCorners,
}

/// Backing scalar buffer for [`ContourGrid`]: either native `f32` samples (widened on the fly
/// inside `isoline` without copying into `Vec<f64>`) or full-precision `f64` samples.
#[derive(Debug, Clone)]
pub enum ScalarGridValues {
    /// Single-precision scalar samples (`f32`).
    F32(Vec<f32>),
    /// Double-precision scalar samples (`f64`).
    F64(Vec<f64>),
}

impl ScalarGridValues {
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Convert into an owned `Vec<f64>`, widening `f32` samples if needed.
    pub fn into_f64_vec(self) -> Vec<f64> {
        match self {
            Self::F64(v) => v,
            Self::F32(v) => v.into_iter().map(f64::from).collect(),
        }
    }
}

impl From<Vec<f32>> for ScalarGridValues {
    fn from(v: Vec<f32>) -> Self {
        Self::F32(v)
    }
}

impl From<Vec<f64>> for ScalarGridValues {
    fn from(v: Vec<f64>) -> Self {
        Self::F64(v)
    }
}

/// A row-major `width x height` grid of scalar samples over `bbox = [minx, miny, maxx, maxy]`
/// (north-up); non-finite values are nodata.
#[derive(Debug, Clone)]
pub struct ContourGrid {
    bbox: [f64; 4],
    width: usize,
    height: usize,
    values: ScalarGridValues,
    layout: Layout,
}

impl ContourGrid {
    /// A raster rendered over `bbox`, sampled at GDAL pixel centers. Needs at least 2x2.
    pub fn from_pixel_centers(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        Self::from_pixel_centers_values(bbox, width, height, values)
    }

    /// Like [`Self::from_pixel_centers`], backed directly by `f32` samples.
    pub fn from_pixel_centers_f32(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f32>,
    ) -> Result<Self, String> {
        Self::from_pixel_centers_values(bbox, width, height, values)
    }

    /// Like [`Self::from_pixel_centers`], accepting either `Vec<f32>` or `Vec<f64>`.
    pub fn from_pixel_centers_values(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: impl Into<ScalarGridValues>,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "contour grid must be at least 2x2 (got {width}x{height})"
            ));
        }
        Self::new(bbox, width, height, values.into(), Layout::PixelCenters)
    }

    /// Like [`Self::from_pixel_centers`] but accepts any non-empty grid, including a single row
    /// or column: polygonization traces pixel edges and needs no 2x2 cell.
    pub fn from_pixel_classes(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        Self::from_pixel_classes_values(bbox, width, height, values)
    }

    /// Like [`Self::from_pixel_classes`], backed directly by `f32` samples.
    pub fn from_pixel_classes_f32(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f32>,
    ) -> Result<Self, String> {
        Self::from_pixel_classes_values(bbox, width, height, values)
    }

    /// Like [`Self::from_pixel_classes`], accepting either `Vec<f32>` or `Vec<f64>`.
    pub fn from_pixel_classes_values(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: impl Into<ScalarGridValues>,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "pixel grid must be non-empty (got {width}x{height})"
            ));
        }
        Self::new(bbox, width, height, values.into(), Layout::PixelClasses)
    }

    /// A vertex-aligned tile-corner lattice whose first and last samples sit exactly on the
    /// `bbox` edges, so neighbouring tiles evaluate identical boundary vertices. Needs at least
    /// 2x2.
    pub fn from_vertex_corners(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        Self::from_vertex_corners_values(bbox, width, height, values)
    }

    /// Like [`Self::from_vertex_corners`], backed directly by `f32` samples.
    pub fn from_vertex_corners_f32(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f32>,
    ) -> Result<Self, String> {
        Self::from_vertex_corners_values(bbox, width, height, values)
    }

    /// Like [`Self::from_vertex_corners`], accepting either `Vec<f32>` or `Vec<f64>`.
    pub fn from_vertex_corners_values(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: impl Into<ScalarGridValues>,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "contour vertex grid must be at least 2x2 (got {width}x{height})"
            ));
        }
        Self::new(bbox, width, height, values.into(), Layout::VertexCorners)
    }

    fn new(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: ScalarGridValues,
        layout: Layout,
    ) -> Result<Self, String> {
        if values.len() != width.saturating_mul(height) {
            return Err(format!(
                "contour grid value length {} != {width} * {height}",
                values.len()
            ));
        }
        Ok(Self {
            bbox,
            width,
            height,
            values,
            layout,
        })
    }

    /// Bounding box the grid covers.
    pub fn bbox(&self) -> [f64; 4] {
        self.bbox
    }

    /// Samples per row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Finite `(min, max)` over all samples (`None` when every sample is nodata).
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        match &self.values {
            ScalarGridValues::F64(values) => {
                values
                    .iter()
                    .filter(|v| v.is_finite())
                    .fold(None, |acc, &v| match acc {
                        None => Some((v, v)),
                        Some((mn, mx)) => Some((v.min(mn), v.max(mx))),
                    })
            }
            ScalarGridValues::F32(values) => {
                values
                    .iter()
                    .filter(|v| v.is_finite())
                    .fold(None, |acc, &v| {
                        let v = f64::from(v);
                        match acc {
                            None => Some((v, v)),
                            Some((mn, mx)) => Some((v.min(mn), v.max(mx))),
                        }
                    })
            }
        }
    }

    /// Marching-squares isolines at `levels`, in grid coordinates. `max_vertices == 0` uses
    /// [`DEFAULT_MAX_CONTOUR_VERTICES`].
    pub fn contours(&self, levels: &[f64], max_vertices: usize) -> Result<Vec<Contour>, String> {
        self.try_contours(levels, max_vertices)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn try_contours(
        &self,
        levels: &[f64],
        max_vertices: usize,
    ) -> Result<Vec<Contour>, VectorError> {
        let lim = limits(max_vertices);
        match &self.values {
            ScalarGridValues::F64(v) => self.node_grid_f64(v)?.contours_with_limits(levels, lim),
            ScalarGridValues::F32(v) => self.node_grid_f32(v)?.contours_with_limits(levels, lim),
        }
        .map_err(VectorError::from)
    }

    /// Filled bands between consecutive `breaks`, in grid coordinates. `max_vertices == 0`
    /// uses [`DEFAULT_MAX_CONTOUR_VERTICES`].
    pub fn isobands(&self, breaks: &[f64], max_vertices: usize) -> Result<Vec<Isoband>, String> {
        self.try_isobands(breaks, max_vertices)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn try_isobands(
        &self,
        breaks: &[f64],
        max_vertices: usize,
    ) -> Result<Vec<Isoband>, VectorError> {
        let lim = limits(max_vertices);
        match &self.values {
            ScalarGridValues::F64(v) => self.node_grid_f64(v)?.isobands_with_limits(breaks, lim),
            ScalarGridValues::F32(v) => self.node_grid_f32(v)?.isobands_with_limits(breaks, lim),
        }
        .map_err(VectorError::from)
    }

    /// One multipolygon per distinct finite class value, tracing pixel edges. `max_vertices ==
    /// 0` uses [`DEFAULT_MAX_CONTOUR_VERTICES`].
    pub fn polygonize(&self, max_vertices: usize) -> Result<Vec<ClassPolygons>, String> {
        self.try_polygonize(max_vertices).map_err(|e| e.to_string())
    }

    pub(crate) fn try_polygonize(
        &self,
        max_vertices: usize,
    ) -> Result<Vec<ClassPolygons>, VectorError> {
        let bbox = match self.layout {
            Layout::PixelCenters | Layout::PixelClasses => self.bbox,
            // Each vertex sample owns the cell centred on it.
            Layout::VertexCorners => {
                let [minx, miny, maxx, maxy] = self.bbox;
                let hx = 0.5 * (maxx - minx) / (self.width - 1) as f64;
                let hy = 0.5 * (maxy - miny) / (self.height - 1) as f64;
                [minx - hx, miny - hy, maxx + hx, maxy + hy]
            }
        };
        let lim = limits(max_vertices);
        match &self.values {
            ScalarGridValues::F64(v) => CellGrid::new(bbox, self.width, self.height, v.as_slice())?
                .polygonize_with_limits(lim),
            ScalarGridValues::F32(v) => {
                CellGrid::from_f32(bbox, self.width, self.height, v.as_slice())?
                    .polygonize_with_limits(lim)
            }
        }
        .map_err(VectorError::from)
    }

    fn node_grid_f64<'a>(&self, values: &'a [f64]) -> Result<NodeGrid<'a, f64>, VectorError> {
        match self.layout {
            Layout::PixelCenters | Layout::PixelClasses => {
                NodeGrid::pixel_centers(self.bbox, self.width, self.height, values)
            }
            Layout::VertexCorners => NodeGrid::vertices(self.bbox, self.width, self.height, values),
        }
        .map_err(VectorError::from)
    }

    fn node_grid_f32<'a>(&self, values: &'a [f32]) -> Result<NodeGrid<'a, f32>, VectorError> {
        match self.layout {
            Layout::PixelCenters | Layout::PixelClasses => {
                NodeGrid::pixel_centers_f32(self.bbox, self.width, self.height, values)
            }
            Layout::VertexCorners => {
                NodeGrid::vertices_f32(self.bbox, self.width, self.height, values)
            }
        }
        .map_err(VectorError::from)
    }
}

fn limits(max_vertices: usize) -> Limits {
    Limits::vertices(if max_vertices == 0 {
        DEFAULT_MAX_CONTOUR_VERTICES
    } else {
        max_vertices
    })
}

/// `polygon` as `[exterior, holes...]` rings.
pub fn polygon_rings(polygon: cogzilla_kernel::vector::Polygon) -> Vec<Vec<[f64; 2]>> {
    std::iter::once(polygon.exterior)
        .chain(polygon.holes)
        .collect()
}

#[cfg(test)]
mod tests;
