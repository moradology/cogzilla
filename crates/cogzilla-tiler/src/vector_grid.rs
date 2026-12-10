//! Sampled scalar grids for vector extraction (contours, isobands, polygonize).
//!
//! The tiler samples rasters in three layouts: GDAL pixel centers (`(col + 0.5, row + 0.5)`
//! over the bbox), pixel classes (the same placement, any non-empty size, for polygonize), and
//! tile-corner vertex lattices spanning the exact bbox edges so neighbouring tiles share
//! boundary vertices. [`ContourGrid`] keeps the samples with their layout and hands them to
//! [`isoline`](cogzilla_kernel::vector) as a node grid (contours / isobands) or a cell grid
//! (polygonize).

use cogzilla_kernel::vector::{CellGrid, ClassPolygons, Contour, Isoband, Limits, NodeGrid};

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

/// A row-major `width x height` grid of scalar samples over `bbox = [minx, miny, maxx, maxy]`
/// (north-up); non-finite values are nodata.
#[derive(Debug, Clone)]
pub struct ContourGrid {
    bbox: [f64; 4],
    width: usize,
    height: usize,
    values: Vec<f64>,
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
        if width < 2 || height < 2 {
            return Err(format!("contour grid must be at least 2x2 (got {width}x{height})"));
        }
        Self::new(bbox, width, height, values, Layout::PixelCenters)
    }

    /// Like [`Self::from_pixel_centers`] but accepts any non-empty grid, including a single row
    /// or column: polygonization traces pixel edges and needs no 2x2 cell.
    pub fn from_pixel_classes(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
    ) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("pixel grid must be non-empty (got {width}x{height})"));
        }
        Self::new(bbox, width, height, values, Layout::PixelClasses)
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
        if width < 2 || height < 2 {
            return Err(format!(
                "contour vertex grid must be at least 2x2 (got {width}x{height})"
            ));
        }
        Self::new(bbox, width, height, values, Layout::VertexCorners)
    }

    fn new(
        bbox: [f64; 4],
        width: usize,
        height: usize,
        values: Vec<f64>,
        layout: Layout,
    ) -> Result<Self, String> {
        if values.len() != width.saturating_mul(height) {
            return Err(format!(
                "contour grid value length {} != {width} * {height}",
                values.len()
            ));
        }
        Ok(Self { bbox, width, height, values, layout })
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

    /// Row-major samples.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Finite `(min, max)` over all samples (`None` when every sample is nodata).
    pub fn finite_min_max(&self) -> Option<(f64, f64)> {
        self.values
            .iter()
            .filter(|v| v.is_finite())
            .fold(None, |acc, &v| match acc {
                None => Some((v, v)),
                Some((mn, mx)) => Some((v.min(mn), v.max(mx))),
            })
    }

    /// Marching-squares isolines at `levels`, in grid coordinates. `max_vertices == 0` uses
    /// [`DEFAULT_MAX_CONTOUR_VERTICES`].
    pub fn contours(&self, levels: &[f64], max_vertices: usize) -> Result<Vec<Contour>, String> {
        self.node_grid()?
            .contours_with_limits(levels, limits(max_vertices))
            .map_err(|e| e.to_string())
    }

    /// Filled bands between consecutive `breaks`, in grid coordinates. `max_vertices == 0`
    /// uses [`DEFAULT_MAX_CONTOUR_VERTICES`].
    pub fn isobands(&self, breaks: &[f64], max_vertices: usize) -> Result<Vec<Isoband>, String> {
        self.node_grid()?
            .isobands_with_limits(breaks, limits(max_vertices))
            .map_err(|e| e.to_string())
    }

    /// One multipolygon per distinct finite class value, tracing pixel edges. `max_vertices ==
    /// 0` uses [`DEFAULT_MAX_CONTOUR_VERTICES`].
    pub fn polygonize(&self, max_vertices: usize) -> Result<Vec<ClassPolygons>, String> {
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
        CellGrid::new(bbox, self.width, self.height, self.values.as_slice())
            .map_err(|e| e.to_string())?
            .polygonize_with_limits(limits(max_vertices))
            .map_err(|e| e.to_string())
    }

    fn node_grid(&self) -> Result<NodeGrid<'_>, String> {
        let values = self.values.as_slice();
        match self.layout {
            Layout::PixelCenters | Layout::PixelClasses => {
                NodeGrid::pixel_centers(self.bbox, self.width, self.height, values)
            }
            Layout::VertexCorners => NodeGrid::vertices(self.bbox, self.width, self.height, values),
        }
        .map_err(|e| e.to_string())
    }
}

fn limits(max_vertices: usize) -> Limits {
    Limits::vertices(if max_vertices == 0 { DEFAULT_MAX_CONTOUR_VERTICES } else { max_vertices })
}

/// `polygon` as `[exterior, holes...]` rings.
pub fn polygon_rings(polygon: cogzilla_kernel::vector::Polygon) -> Vec<Vec<[f64; 2]>> {
    std::iter::once(polygon.exterior).chain(polygon.holes).collect()
}
